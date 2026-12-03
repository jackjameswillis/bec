# Notes — Microbial GA as a Federated-Style Optimiser for Quantised Networks

Status: working note and paper outline, 2026-12-02.
Scope: MGA only; MNIST/MLP first, federated simulation second.
Companion material: `DESIGN.md` (MGA section), `docs/experiments.md` (MGA
results), `bes/algs/mga.py`, `experiments/run_mga.py`,
`experiments/run_mga_sweep.py`, `papers/mixed_variable_notes.md`,
`papers/mixed_precision_proposal.md`.

This is not a paper draft. It records the thesis, the existing evidence, the
implementation gap versus BES, and the experiments needed. The implementation
gap is large enough that algorithm work comes before paper writing.

---

## 1. Pitch

Binary/quantised networks have a natural unit of communication: the 1-bit
weight genome. The microbial genetic algorithm (Harvey 2011) is a persistent
population of genomes evolved by pairwise tournaments: compare two individuals,
overwrite the loser with a crossover/mutation of the winner, repeat. It needs no
gradients, no global search distribution, and no central server. Each node only
needs forward passes on a genome it can hold in memory, plus occasional
pairwise exchange of bits.

The paper asks whether that makes MGA a practical **decentralised,
communication-constrained optimiser** for quantised networks: a
"federated-learning-style" setting where nodes cannot afford float gradients and
optimiser state, bandwidth is limited, nodes are heterogeneous, and
communication is asynchronous.

Working title candidates:

- *Microbial Genetic Algorithms for Federated Binary Neural Networks*
- *Gradient-Free Federated Learning with 1-Bit Genomes*
- *Asynchronous Microbial Tournaments for Memory-Constrained Quantised Networks*

Terminology caveat: this is **federated-style decentralised optimisation**, not
privacy-preserving FL. There is no secure aggregation and no differential
privacy guarantee; genomes are exchanged in the clear. The paper should say so
explicitly and avoid claiming privacy.

---

## 2. Why MGA fits the constraint model

### 2.1 Per-node memory

Let `D` be the number of weight bits and `P` the population size.

- Evolving a gradient-trained BNN (STE/FedAvg-style) needs float latent weights,
  gradients, and often first/second moments: several `4D`-byte buffers, plus
  activations. The optimiser state does not fit on a small node for wide nets.
- MGA needs one genome for evaluation, one partner genome, and a forward-pass
  activation workspace: `D/8` bytes per genome. The whole population is
  `P * D/8` bytes only if every node replicates it; it can instead be sharded.
- BES (centralised) needs `theta`, Adam moments `m`/`v`, and optionally a
  `T x D` float perturbation table: tens of bytes per weight plus table memory.
  This is the memory ceiling that motivates the comparison.

Exact numbers for the h256x2 net (`D` about 0.4M) and h1024x1 (`D` about 0.8M)
belong in the paper's cost table. Compute them from `mlp.num_bits`, not from
prose.

### 2.2 Communication

- A genome is `D` bits. A float32 model/update is `32D` bits, and a
  gradient-plus-moment exchange is more. Per event, MGA is roughly 32x cheaper
  than exchanging dense float weights, before any compression.
- Tournaments are pairwise and serverless. They fit gossip, ring, or random
  matching topologies and do not require a global barrier.
- The loser can receive the winner genome whole or only the differing bits.
  Define the protocol and count actual bytes; do not assume whole-genome
  transfer.

Important counterweight: MGA may need many more communication events than
FedAvg needs global rounds, because each tournament changes one genome and
progress is slow. The paper must report **bytes to a target accuracy** and
**wall-clock under a latency model**, not bytes per round in isolation.

### 2.3 Quantisation

- The genome is already the deployed object: sign bits. No quantisation-aware
  gradient or straight-through surrogate is needed.
- Continuous sidecars (biases, block/group scales) can ride along with the
  genome as float coordinates. This keeps the bit genome intact while supporting
  the quantised-net recipe used elsewhere in the repo.
- Learned group scales are the highest-value parity feature because the current
  BES paper recipe and the mixed-precision proposal both rely on them.

### 2.4 Non-IID data and heterogeneity

Each node can evaluate candidates on its own local shard, so tournament
selection implicitly selects for genomes that do well under the participating
nodes' objectives. Whether this is robust to non-IID shards, or instead selects
specialists, is an empirical question.

### 2.5 Asynchrony, stragglers, failures

Pairwise replacement is local and idempotent-ish: a slow node can be skipped,
a dropper can be ignored, and there is no global parameter server to stall.
This is the strongest systems argument for MGA over BES and FedAvg. It needs a
stale-fitness protocol (version numbers) to be correct.

---

## 3. Existing evidence in the repo

The current implementation is a synchronous, single-process port of the
`/data/mgab` PyTorch reference. See `bes/algs/mga.py` and `docs/experiments.md`
around lines 431-479.

Recorded results (archived, not in the pruned working tree):

- **mgab collapse reproduced.** mgab's exact recipe (relu, no scale, mutation
  1e-4, bias std 1.0, 2000 iterations) gives a deme-256/crossrate-1.0 collapse:
  peak 0.405 / final 0.180, versus mgab's 0.377 / 0.169 (`results/mga_sweep_exact/`).
- **Sign activations avoid the collapse.** Same recipe with `--activation sign`:
  peak about 0.44 / final about 0.44, plateau-like (`results/mga_sweep_exact_sign/`).
- **Wider sign net improves.** Same recipe, `--hidden 1024`, sign: peak/final
  about 0.65, test about 0.61-0.63 (`results/mga_sweep_exact_h1024/`).
- **MGA is far behind BES at equal budget.** h1024x1, pop 1000, 300 iterations:
  MGA test 0.28 versus BES test 0.9576. The MGA run crawls monotonically without
  collapse (`docs/experiments.md:457-463`).

Interpretation: the current MGA can reproduce literature-style behaviour, but it
is not competitive on the repo's main recipe. Two confounds must be separated
before any paper claim:

1. **Feature gap** versus BES (no group scales, fixed mutation, always-on biases,
   no diagnostics/checkpointing, no async).
2. **Budget mismatch** (population, iterations, communication accounting, and
   whether MGA gets the same number of forward passes or the same wall-clock).

The paper should not be written around the current 0.28-vs-0.96 comparison. That
number is a symptom of the missing implementation and tuning work.

---

## 4. Current capability matrix versus BES

Legend: yes / no / n/a (deliberately not applicable) / new (not present in any
algorithm in the repo).

| Capability | BES | MGA now | Needed for this paper |
|---|---|---|---|
| Persistent binary population | no (resamples) | yes | yes |
| Bernoulli logit search distribution | yes | n/a | n/a |
| Fair-coin init / configurable `p_init` | yes (`p_init`) | yes (`p_init`, default 0.5) | done |
| Continuous biases | yes, with learned mean and `sigma` | yes, per-individual, fixed `bias_std`, `evolve` or `frozen` | done |
| Weight-only mode (BES `sigma=0` analogy) | yes | yes (`bias_mode="frozen"`, zero biases) | done |
| Learned group/block scales | yes (`num_scale`, log-space) | yes (runner, log-space) | **highest priority** |
| Fitness shaping | yes (`none`/`standardize`/`rank`) | n/a (pairwise selection) | optional selection-pressure control |
| Adaptive mutation / step scale | `sigma`, `scale_sigma`, Adam/natural | fixed `mutation_rate` | optional decay/adaptation |
| Antithetic / common random numbers | yes | no | optional; matters for fair node comparisons |
| Noise table vs streaming | yes | streaming, chunked | no change needed |
| Fitness batch schedule | random (runner), cycle (sweep) | random (runner), cycle (sweep) | yes |
| Population-axis chunking | yes | yes via fitness closure | yes |
| Entropy/commitment diagnostics | yes | yes (population bit means) | yes |
| Per-layer diagnostics | yes | yes | yes |
| Save search state | theta `.npz` dump | yes (population `.npz`) | **yes (population checkpoint)** |
| Resume training from state | no | yes (exact RNG/state continuation) | yes for long/federated runs |
| Best-so-far snapshot | yes in shared search loop | yes (packed genome snapshots) | yes |
| Group scales in runner/sweep | yes | yes | yes |
| Local data shards | no | no | new |
| Async/stale tournaments | no | no | new |
| Communication accounting | no | no | new |
| Per-node memory accounting | no | no | new |
| Node dropout / straggler model | no | no | new |

A1 resolved (2026-12-02): `MicrobialGA` now carries per-individual log-space
group scales (`num_scale`, `scale_init`, `scale_std`, `scale_crossrate`),
passes them as the third fitness argument, crossover/mutates them with the
losers, and exposes `best_scale`. `run_mga.py` has `--group`, `--scale-std`,
and `--scale-crossrate`, initialises groups at the static `--scale` value, and
`final_metrics`/history evaluate the best net with its scales. Tests cover the
evaluation pass, clone/noise/freeze semantics, and a grouped entry-point smoke
run.

A2 resolved (2026-12-02): `MicrobialGA(bias_mode="frozen")` keeps the
zero-initialised bias vector fixed (no bias crossover or noise), and
`run_mga.py --bias-mode frozen` exposes the weights-only regime (the BES
`sigma=0` analogue). `evolve` remains the default; the default output stem
gains `_biasfrozen` in frozen mode. Tests cover frozen-bias invariance and a
frozen entry-point run. The sweep runner still always evolves biases.

A4 resolved (2026-12-02): `run_mga.py` now records population-mean
entropy/commitment (overall and per layer), fitness stats, and p-histogram
snapshots under `--diagnostics`; tracks a validation-selected best-so-far
genome/bias/scales (accuracy, then loss) at every evaluation step and reports
final val/test from it; writes packed best-so-far snapshots under `--save-best`;
and supports `--save-state`/`--resume-state` with full population, bias, scale,
fitness, TF/numpy RNG states, fitness-sampler RNG/cycle cursor, best-so-far,
step, config, history, and diagnostics. Checkpoints are written atomically at
the shared snapshot steps and the final step; resume continues the stored JSON
and requires `--iterations` to be the total target. `experiments/plot_mga_run.py`
plots the new best-so-far and diagnostics traces.

Remaining code-level gaps:

1. [resolved 2026-12-03] `best_bits`/`best_bias`/`best_scale` read the fitness
   vector computed before the tournament; on an exact-fitness tie the first
   argmax row can be the overwritten loser (this was not safe synchronously,
   contrary to the earlier note). `tournaments()` now snapshots the best rows
   before mutation and a tie regression test covers it. Async code still needs
   versioned fitness to invalidate genuinely stale entries.
2. `pair()` assumes a global, even population and a perfect matching. It cannot
   express partial participation or an asynchronous event.
3. [resolved 2026-12-03] `run_mga_sweep.py` exposes group scales
   (`--group`, `--scale-std`, `--scale-crossrate`), plus `--bias-mode`,
   `--p-init`, and `--layers` (h256x2 is now expressible). Fitness, monitoring,
   final metrics, tags, and resume config all thread the new settings through;
   each run banks the validation-selected best-so-far and reports its val/test
   metrics, so a late collapse cannot erase the peak genome.

Gradient-specific BES features (`adam`, `natural`, `antithetic` in the strict
sampling sense) are not parity targets. The MGA analogue is adaptive mutation
and selection pressure, not a gradient preconditioner.

---

## 5. Implementation plan

### Phase A — single-node parity and observability

Goal: make MGA comparable to BES on the existing h256x2 recipe, with the same
diagnostics and reproducible checkpoints.

A1. **Group scales in `MicrobialGA`.**
   - Add `num_scale`, `scale_init` (log-space), `scale_std`, `scale_crossrate`
     (default to `crossrate` or a separate rate).
   - Initialise `self.scale` from `mlp.init_scales(shapes, group, scale)`.
   - `evaluate` passes `self.scale` as the third fitness argument.
   - Losers copy winner log-scales per coordinate with probability
     `scale_crossrate`, then add `N(0, scale_std^2)`; winners untouched.
   - Add `best_scale`, and make the runner's `final_metrics` see it.
   - Add `--group`, `--scale-lr` not needed for MGA, but `--scale-std` and
     `--scale-init` are needed. Reuse the static `--scale` mode only for init.
   - Tests: at `scale_std=0` and init equal to the static mode, MGA+group must
     match static-scale MGA numerically (stage-0 equivalence, mirroring the BES
     probe).

A2. **Bias control.** [resolved 2026-12-02]
   - `MicrobialGA(..., bias_mode="evolve"|"frozen")`; frozen keeps the
     zero-initialised biases fixed (no crossover/noise), so the weights-only
     regime matches BES `sigma=0`.
   - `run_mga.py --bias-mode frozen` exposes it and tags frozen output stems.
   - Bias crossover is still tied to `crossrate`; add a separate rate only if
     the paper ablates it.

A3. **Initialisation and mutation controls.** [p_init resolved 2026-12-02;
   schedules/selection pressure open]
   - `p_init` for the initial population (default 0.5): `Bernoulli(p_init)`
     weight-bit init in `MicrobialGA`, `run_mga.py --p-init`, validated in
     `(0, 1)`. The sweep runner still initialises at 0.5.
   - Optional mutation schedule (constant, linear decay, or 1/5-success rule).
   - Optional selection-pressure control: rank-proportional acceptance instead
     of pure winner-takes-all, if ablations show the collapse is a pressure
     problem. Treat this as an experiment, not a default.

A4. **Observability and checkpointing.** [resolved 2026-12-02]
   - Population entropy/commitment, per-layer, plus fitness mean/std/min/max.
     `MicrobialGA.probs()` accumulates population bit means in row chunks;
     `diagnostics_dict`/`diagnostics_packed` reuse the shared layout, with the
     bit-mean std in the `theta_std` slot. Realized mutation/flip fraction is
     still omitted (configured rate only).
   - Best-so-far genome/bias/scales tracked independently of the current
     tournament fitness, selected by full-population validation accuracy
     (loss tie-break). `final_metrics` reports this banked individual.
   - `--save-state PATH`: compressed `.npz` with population, bias, scale,
     fitness, TF/numpy RNG states, fitness-sampler RNG/cycle cursor,
     best-so-far, step counter, config, history, and diagnostics. Written
     atomically at the shared snapshot steps and the final step.
   - `--resume-state PATH`: exact continuation at the saved step boundary;
     validates algorithmic config, continues the stored output JSON, and
     treats `--iterations` as the total target.
   - `--save-best`: packed best-so-far genome/bias/scales plus val metrics at
     the shared snapshot steps (and final), written to `<out-stem>_best.npz`.
     Full final populations live in the `--save-state` checkpoint.

A5. **Tests.** [resolved 2026-12-02]
   - Extended `tests/test_mga.py`: population-mean diagnostics, best-so-far
     tie-breaking, and state-dict round-trip including both RNG streams.
   - Extended `tests/test_fitness.py`: batch-sampler RNG/cycle state round-trip.
   - Extended `tests/test_entrypoints.py`: MGA diagnostics/best-snapshot smoke
     run and a full-vs-partial-vs-resumed checkpoint comparison.

### Phase B — federated / asynchronous simulator

Goal: simulate many nodes with local data, local memory limits, and
communication costs, without changing the core MGA semantics.

B1. **Event-level API.**
   - Decompose `step()` into `pair`, `evaluate(indices)`, `compare`,
     `reproduce(loser, winner)`, `commit`.
   - Add per-individual `version` and `fitness_version` fields. A fitness value
     is valid only if the genome version has not changed.
   - Support evaluating a subset of the population and comparing two genomes
     with possibly stale but version-marked fitness.

B2. **Node abstraction.**
   - A node owns a shard of the population, a local data shard, a local batch
     sampler, a memory budget, and a latency model.
   - Two operating modes: (a) full population replicated on every node (simple
     baseline), (b) population sharded across nodes (the interesting regime).
   - In sharded mode, a tournament needs the partner genome to be fetched.

B3. **Async scheduler.**
   - Random pairwise events; ring/random/gossip topologies.
   - Bounded staleness, node dropout, and straggler delays.
   - Optional periodic synchronisation as an ablation.
   - Correctness rule: never compare a stale fitness against a version that has
     been overwritten.

B4. **Cost accounting.**
   - Bytes sent/received per event, per node, and total.
   - Simulated wall-clock under configurable compute and link latencies.
   - Peak per-node memory in bytes.
   - Forward-pass count, so budgets can be matched to BES/STE.

B5. **Logging.**
   - Keep the existing JSON conventions (`config`, `history`, `val`, `test`,
     `wall_time_s`) and add a `federated` block with communication and memory
     accounting.

### Phase C — experiments

See the matrix in Section 8.

---

## 6. Paper outline

Target: workshop/short paper first (EvoStar/EvoApplications or an FL workshop),
then a full version if the results support it.

1. **Introduction**
   - FL-style deployments with memory- and bandwidth-limited nodes.
   - Quantised networks make 1-bit genomes the natural communication unit.
   - Gradient-free, serverless optimisation as an alternative to FedAvg/STE.
   - Contributions: (i) MGA adaptation to async federated quantised nets,
     (ii) memory/communication analysis, (iii) empirical characterisation
     including negative regimes.

2. **Background and related work**
   - BNNs and STE; why quantisation does not remove float optimiser state.
   - FedAvg/FedProx and their communication/memory assumptions.
   - Evolutionary and gradient-free optimisation for NNs; BES/GaussianES in this
     repo; Harvey's MGA and the `/data/mgab` reference.
   - Distinctness: not a new MGA; the contribution is the federated system
     protocol, the memory/communication trade-off, and the empirical evidence.

3. **Method**
   - Model: sign bits, optional biases, optional learned group scales.
   - MGA: pairing, evaluation, winner/loser, crossover, mutation.
   - Federated protocol: local shards, async events, staleness, dropout.
   - Cost model: bytes per event, per-node memory, forward passes.
   - Explicit non-goals: privacy, secure aggregation, byzantine robustness.

4. **Experimental setup**
   - Datasets: MNIST first; Fashion-MNIST or CIFAR-10-binary if time.
   - Architectures: h64x1 (mgab parity), h256x2 (paper recipe), h1024x1
     (memory-stress).
   - Partitions: IID, label-skew Dirichlet, quantity skew.
   - Nodes: 4/8/16/32; synchronous and async; latency/dropout models.
   - Budgets: equal forward passes, equal bytes, equal wall-clock.
   - Baselines: centralised BES, STE, FedAvg/FedProx with STE, centralised MGA,
     random search or mutation-only ablation.

5. **Results**
   - Accuracy versus total communicated bytes.
   - Accuracy versus per-node memory cap; largest trainable net per cap.
   - Non-IID robustness and worst-shard accuracy.
   - Straggler/dropout tolerance and staleness sensitivity.
   - Ablations: deme, crossrate, mutation, group scales, selection pressure.

6. **Discussion and limitations**
   - MGA's slow progress and the cost of many tournaments.
   - Local-shard overfitting / specialist selection.
   - Group scales weaken the pure-bit-only story; report both.
   - No privacy claim; no real deployment.
   - What would change the conclusion (larger nets, harder data, real links).

7. **Conclusion**
   - When MGA is the right tool: memory-starved, bandwidth-limited, unreliable,
     highly quantised. When it is not: compute-rich, latency-tolerant,
     accuracy-critical regimes.

8. **Reproducibility**
   - Configs, seeds, checkpoints, cost-accounting logs. Point to the repo
     runners and the archived results.

---

## 7. Hypotheses and claims

- **H1 (memory):** under a per-node memory cap, MGA trains nets that gradient
  baselines cannot hold, and does so without a quality collapse in the
  small-net regime.
- **H2 (communication):** at equal target accuracy, MGA's total bytes are
  competitive with float FedAvg/STE because each event carries bits, not
  floats. The claim may fail if MGA needs too many events; report both.
- **H3 (non-IID):** pairwise tournaments degrade more gracefully than FedAvg
  under label-skewed shards, or at least do not collapse.
- **H4 (asynchrony):** bounded-staleness tournaments with dropout still
  converge, with graceful slowdown rather than divergence.
- **H5 (characterisation):** there is a regime where MGA is competitive
  (small nets, tight memory, few nodes, low communication) and a regime where
  it is not. A clear negative result for the latter is publishable.

Do not claim "federated learning" without qualification and do not claim
privacy.

---

## 8. Experiment matrix

| ID | Experiment | Factors | Main comparison | Primary metrics |
|---|---|---|---|---|
| E1 | Centralised parity | h64x1, h256x2, h1024x1; sign/relu; scale modes | MGA vs BES vs STE vs random search | best val/test acc, forward passes, wall-clock |
| E2 | Group scales | group on/off, group size, scale std | MGA+scales vs BES+scales | accuracy, scale drift, memory |
| E3 | Communication budget | nodes 4/8/16/32; IID | MGA vs FedAvg/STE | acc vs total bytes, bytes to target |
| E4 | Non-IID | Dirichlet alpha, quantity skew | MGA vs FedAvg/STE | global/worst-shard acc, variance |
| E5 | Memory ceiling | per-node cap; widen net until OOM | MGA vs STE/FedAvg vs BES | max net width, acc at cap |
| E6 | Asynchrony | staleness bound, dropout, straggler delay | async MGA vs sync MGA | acc vs wall-clock, event count |
| E7 | Ablations | deme, crossrate, mutation schedule, selection pressure, bias mode | within MGA | peak/final acc, collapse magnitude, stability |
| E8 | Seeds/stability | 5+ seeds per cell | all | mean and spread, not single-best |

The sweep runner covers the deme x crossrate core for E7 plus group scales,
bias mode, p-init, and multi-layer nets; it still needs async and the new
accounting to cover the rest.

---

## 9. Metrics and fairness rules

- **Accuracy:** best-so-far genome on validation and test, plus population mean.
  Both `run_mga.py` and `run_mga_sweep.py` now bank a validation-selected
  best-so-far so late collapse does not erase earlier progress.
- **Communication:** bytes per event, per node, total, and bytes to reach a
  target validation accuracy. Define whether a genome or a bit-diff is sent.
- **Compute:** forward-pass count, not iterations. Match BES/STE budgets by
  forward passes in one axis and by wall-clock in another.
- **Memory:** peak per-node bytes, including partner buffers, evaluation
  activations, and population shard. Report the largest net that fits.
- **Wall-clock:** simulated from compute and link latency, with straggler
  distributions. State the model; do not present wall-clock as deployment
  evidence without it.
- **Stability:** peak-to-final collapse, seed variance, worst-shard accuracy.
- **Fairness:** no comparing MGA at 300 iterations to BES at 2000. Report the
  full budget curve.

---

## 10. Baselines

- **Centralised MGA** (current code): upper bound for the federated version.
- **BES** (`experiments/run_es.py`): strong centralised gradient-free baseline
  already in the repo.
- **STE** (`experiments/run_ste.py`): centralised gradient baseline.
- **FedAvg/FedProx + STE:** local STE training, periodic float averaging. This
  is the standard FL baseline and the one that exposes the memory/communication
  cost of float state. Define whether communication is float32 or quantised;
  report both if possible.
- **Random search / mutation-only:** sanity check that selection is doing work.
- Optional: a zero-order federated baseline if a clean implementation is
  available; otherwise acknowledge it as related work.

---

## 11. Risks and validity threats

1. **Terminology.** "Federated" invites privacy and systems assumptions the
   method does not meet. Use "decentralised", "gossip", or
   "federated-style" and state the non-goals.
2. **Slow convergence.** MGA may be too slow at paper scale; the honest
   contribution may be a characterisation, not a win.
3. **Budget gaming.** Equal iterations is not equal compute; equal bytes is not
   equal wall-clock. Report all three.
4. **Local overfitting.** Selecting on local shards can reward specialists.
   Evaluate globally and per shard.
5. **Staleness correctness.** Without versioned fitness, async comparisons are
   invalid. Build this into the API, not the runner.
6. **Group scales.** They add float state and weaken the pure-bit communication
   story. Report pure-bit and bit+scale variants separately.
7. **Data scope.** MNIST-only is a weak FL benchmark. Add at least one harder
   dataset or justify the scope as a controlled study.
8. **Novelty.** MGA is old and the repo port is not new. The paper's novelty must
   be the federated protocol, the cost model, and the empirical regime map.
9. **Reviewer baseline requests.** Expect FedAvg, FedProx, STE, BES, and
   gradient-free FL baselines. Have a defensible reason for each inclusion or
   omission.

---

## 12. Immediate next steps

Ordered; do not start federated experiments before A1-A5 pass tests.

1. [done] Implement group scales in `MicrobialGA` and thread them through
   `run_mga.py`, `final_metrics`, and history (A1; checkpointing moved to A4).
2. [done] Add bias freeze/weights-only mode (A2) and `p_init` (A3); mutation
   schedules and selection-pressure control remain optional follow-ups.
3. [done] Add population diagnostics, best-so-far snapshots, and
   `--save-state`/`--resume-state` (A4).
4. [done] Extend the tests for the above (A5).
5. Run E1/E2 on h256x2 and h1024x1 with 5 seeds; compare against BES and STE
   under equal forward-pass budgets. This decides whether the federated story
   is viable.
6. Only then build the async simulator (B1-B5) and run E3-E6.
7. Add the data partition utilities and the FedAvg/STE baseline.
8. Write the paper around the regime map, not around a single best number.

---

## 13. Key files

- `bes/algs/mga.py` — current MGA; pairing, evaluation, tournaments.
- `bes/algs/es.py` — BES reference for group scales, diagnostics, shaping.
- `bes/mlp.py` — `num_scale`, `init_scales`, `split_scales`,
  `apply_group_scales`, `population_metrics`.
- `bes/fitness.py` — `BNNFitness`; random/cycle schedules; scales argument.
- `bes/algs/_common.py` — diagnostics and rank shaping helpers.
- `experiments/run_mga.py` — single-run MGA runner.
- `experiments/run_mga_sweep.py` — deme x crossrate sweep.
- `experiments/plot_mga_sweep.py` — sweep figure.
- `experiments/plot_mga_run.py` — best-so-far/diagnostics figures per run.
- `experiments/_common.py` — shared metrics, `final_metrics`, `run_search`.
- `tests/test_mga.py` — pairing/tournament tests.
- `docs/experiments.md:431-479` — implementation and recorded MGA results.
- `/data/mgab` — PyTorch MGA reference (`PopMLP.py`, `geography.py`).
- `submission/bernoulli-paper/refs.bib` — `harvey2011microbial`.

## 14. References to add

At minimum: Harvey 2011 (already in `refs.bib`), the mgab reference, the BES
paper, FedAvg (McMahan et al. 2017), FedProx (Li et al. 2020), BNN/STE
(Courbariaux et al. 2016; Bengio et al. 2013), and the Bonsai/block-scale
quantisation source used by the group-scale recipe. Add a gradient-free FL or
zero-order FL comparison if one is adopted as a baseline.
