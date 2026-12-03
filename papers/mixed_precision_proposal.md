# Research Proposal — Mixed-Precision Optimisation of Binary Weights with Bonsai Block Scales

Status: draft for discussion, 2026-12-01.
Scope: short paper (ESANN/workshop style). BES only. MNIST, h256x2 MLP.
Author: (to fill in).

---

## 1. Pitch

Binary-weight networks are usually scaled by a single per-layer constant. Bonsai-style
block quantisation replaces that constant with one learned positive scale per block of
`g` incoming weights. This creates a genuinely **mixed** state: sign bits (discrete) plus
block scales (continuous), optimised jointly. We ask whether learning those scales helps
a gradient-free optimiser (BES), and we map the accuracy–precision tradeoff as the block
size `g` is varied.

The proposal is deliberately an **empirical characterisation**, not a claim of a win. A
single-seed pilot already suggests learned g128 scales are neutral-to-slightly-negative
at 2000 iterations, so "does it help, and when" is the open question.

---

## 2. Terminology (must be fixed in the first two sentences of the paper)

"Mixed precision" in the literature usually means FP16/FP32 arithmetic or per-layer
bit-width allocation. What we study is **mixed discrete + continuous optimisation** of a
block-quantised binary network: 1 bit per weight (the sign) plus a higher-precision
positive scale shared by each block. The problem class is mixed-integer black-box
optimisation / mixed-variable search, not arithmetic precision. See
`papers/mixed_variable_notes.md:8`.

---

## 3. Model

Weights are sign bits `b in {-1,+1}`. For a block size `g`, the incoming weights of each
output row are split into contiguous groups of `g`; each group has a positive scale
`s = exp(log_s)`. The effective weight is

    w_{i,h} = b_{i,h} * exp(log_s_{h, i // g})

(see `bes/mlp.py:138` `apply_group_scales`). Log-space is used so positivity is automatic
and perturbations are multiplicative.

Layer biases are continuous and added after the (group-)scaled pre-activation
(`bes/mlp.py:171` `_forward_chunk`). All biases are present in the code
(`num_bias = 256+256+10 = 522` for h256x2); they are merely frozen at zero when
`--sigma 0`.

Static scale modes: `fixed` = 1/sqrt(fan_in), `he` = sqrt(2/fan_in), `none` = 1. When
group scales are on, the static mode is **disabled in the forward** and instead used only
to initialise every group (`bes/mlp.py:102` `init_scales`); the run therefore starts
numerically identical to the static baseline (the stage-0 equivalence probe).

---

## 4. Optimiser and hyperparameters

BES keeps three coordinate blocks in one population, updated by a population-mean
REINFORCE step (`bes/algs/es.py:41-58`, update at `:317-334`):

| Block   | State                | Score                 | Noise knob      | LR knob       | Default LR |
|---------|----------------------|-----------------------|-----------------|---------------|------------|
| bits    | Bernoulli logits     | `x - s`               | (implicit)      | `--lr`        | 10 (recipe: 100) |
| biases  | Gaussian mean        | `(b - theta)/sigma^2` | `--sigma`       | `--bias-lr`   | falls back to `--lr` |
| scales  | Gaussian log-scale   | `(l - theta)/sig_s^2` | `--scale-sigma` | `--scale-lr`  | falls back to `--lr` |

Defaults: `run_es.py:53-79`, constructor `bes/algs/es.py:146-151`.

### Two traps to design around

1. **`--scale-sigma` defaults to `--sigma`.** Turning on biases with `--sigma 0.1` also
   perturbs the log-scales at 0.1 (~10% multiplicative noise) unless `--scale-sigma` is
   passed explicitly. Always pass both.
2. **`--bias-lr` and `--scale-lr` default to `--lr` (100 here).** The Gaussian score is
   `(b - theta)/sigma^2`, which is far larger than the bounded Bernoulli score, so 100 is
   almost certainly too large for the continuous blocks. Biases/scales effectively
   require their own, much smaller learning rate. This is the origin of the "extra
   learning rates" problem.

`--natural` does not rescue this: it only rescales the bit block; the Gaussian blocks are
already natural-gradient normalised (`bes/algs/es.py:88-94`).

### Consequence for the design

Reintroducing biases is not a small addition. It adds a whole Gaussian block whose noise
and learning rate must be chosen, and its natural default is wrong. Untuned, it will
either do nothing (steps too small) or diverge (steps too large), and either failure will
be misread as "block scales don't help". The tuning protocol is therefore the central
design decision of this proposal.

---

## 5. Research questions and hypotheses

- **RQ1 (representation).** Do learned block scales improve accuracy over static He, at
  matched budget and tuning effort?
- **RQ2 (precision).** How does accuracy vary with block size `g in {16,32,64,128}`, and
  what does that imply for accuracy vs effective bits?
- **RQ3 (continuous parameters).** What do biases add on top of block scales, and is their
  contribution separable from the scales'?

- **H1.** At step 0, group-on and static-He are identical by construction; any effect is
  due to the learned per-group drift, not the representation.
- **H2.** The optimal per-coordinate continuous learning rate is roughly invariant to `g`
  (the population-mean per-coordinate gradient does not depend on the number of
  coordinates), so one tuned setting can be reused across `g` without biasing the
  comparison.
- **H3.** Accuracy is either flat across `g` (block scale is a free precision knob) or has
  a sweet spot; the tradeoff curve distinguishes these.

---

## 6. Experimental design

### 6.1 Fixed across all conditions

h256x2, relu, `--scale he`, CE loss, `--shaping rank`, P=2048, `--table-rows 0`,
**1000 iterations**, no `--adam`, no `--natural`. Bit learning rate `--lr 100` (the
retained paper recipe), not tuned. Evaluation seeds 42-46. Tuning seeds are **held out**
(100, 101), never in the evaluation set. No wall-clock matching (implementation is not
optimised; compare at equal iterations only).

### 6.2 Knob reductions

To keep the design interpretable and the `g` comparison unconfounded:

- **R1 — shared continuous LR.** Set `--bias-lr C --scale-lr C`. Both are Gaussian
  location blocks; one continuous LR is a defensible default and removes a third tuning
  axis. A split `bias_lr != scale_lr` is an ablation at the reference `g`, not the main
  sweep.
- **R2 — two noises.** Keep `--sigma S` (bias, activation units) and `--scale-sigma T`
  (log-scale, dimensionless) separate, because they are different units. Pass both
  explicitly.
- **R3 — anchor the bit LR.** `--lr 100` fixed, so the bit/continuous speed ratio is set
  by `C`.

Remaining continuous knobs: `(C, S, T)` — three, down from five.

### 6.3 Phase 0 — pilot (bracket the ranges)

~6 short runs, 1 seed, 300-500 iterations:

- Confirm the frozen-scale equivalence probe still holds with biases on.
- Bracket `C` and `S` so biases neither freeze nor diverge (watch CE and best-so-far val).
- Check that scales actually move (`theta_scale` drifts from `log he`).

The purpose is to fix the grids before spending the tuning budget. Default candidate
grids, adjusted from the pilot and from the retained plan
(`experiments/run_g128_scale_plan.sh`):
`S in {0.05, 0.1, 0.2}`, `T in {0.02, 0.05, 0.1}`, `C in {0.001, 0.003, 0.01}`.

### 6.4 Phase 1 — tuning (held-out seeds)

Reference group size `g = 128`.

- Coarse grid over `(C, S, T)` on tuning seed 100, select by **final validation
  accuracy** (report best-so-far as a secondary; final is less gameable). Then re-run the
  top few candidates on tuning seed 101 and pick by mean.
- Record the full surface in an appendix so the choice is auditable.
- ~27-33 runs at 1000 iterations.

### 6.5 Phase 2 — main group-size sweep

Configs: `g in {16, 32, 64, 128}` plus baseline `g = 0` (static He, biases at the same
`S`). Use the Phase-1 `(C, S, T)` for **all** `g` (justification: H2, per-coordinate
invariance). 5 eval seeds x 5 configs = **25 runs** at 1000 iterations.

**Confirmed robustness step (hybrid tuning):** after the global comparison, run a per-`g`
1-D re-tune of `C` only (3 values, tuning seeds 100/101) with `S, T` held at their Phase-1
values, and report whether the `g` ranking changes. This separates "g is better when
optimally tuned" from "g is more sensitive to tuning", without a full per-`g` grid. Full
per-`g` joint tuning of `(C, S, T)` is deliberately **not** used (it needs an equal
budget/grid per `g` and turns the tradeoff curve into a per-`g` optimum rather than an
apples-to-apples comparison).

### 6.6 Controls

- **Bias-off control** at `g=0` and `g=128` (`S=0`): quantifies what biases contribute,
  and guards against the reading that bias effects are scale effects. 2 configs x 5 seeds
  = 10 runs.
- Frozen-scale equivalence probe (from Phase 0) reported as a sanity check.

### 6.7 Metrics and statistics

- Validation/test accuracy, mean +/- std over seeds 42-46, paired by seed.
- Best-so-far accuracy at 1000 iterations (secondary).
- **Precision accounting:** effective bits per weight `1 + B_s/g` for a scale stored in
  `B_s` bits (report `B_s = 8` and `16`); compression vs FP32 `32 / (1 + B_s/g)`. Note
  explicitly that training uses fp32 scales and this is a storage-cost model, not a
  claim about the trained arithmetic. Plot accuracy vs `g` and vs effective bits.
- Light sanity: magnitude of `theta_scale` drift from `log he`, to confirm scales moved
  at all (not a primary claim).

### 6.8 Run budget

Approximately: pilot 6 + global tuning ~30 + main 25 + per-`g` `C` re-tune 12-24 + controls
10 = **~83-95 runs** at 1000 iterations (~73-85 without the optional controls). Wall clock is
irrelevant per scope decision.

---

## 7. Threats to validity

- **Single dataset and architecture** (MNIST, 2-layer MLP); conclusions may not transfer
  to conv nets or harder data.
- **ES only**: findings are about BES, not gradient training. STE/QAT with the same block
  scheme is the natural missing baseline; out of scope for this version.
- **1000 iterations is early.** The retained bias-off baseline reaches ~0.9789 only by
  5000 iterations. Learned-scale differences at 1000 may be transient; state this and
  optionally confirm the winner at 2000.
- **Entangled continuous blocks.** Biases and scales are both Gaussian blocks; their
  effects may not be cleanly separable. The bias-off control is the mitigation.
- **Tuning-seed noise.** Selecting on held-out seeds reduces but does not eliminate
  optimism; report the surface.
- **fp32 internal scales.** The precision story is an accounting model; the trained
  scales are fp32.

---

## 8. Decisions status

Resolved:

1. **Tuning protocol = hybrid.** Confirmed. Tune `(C, S, T)` globally once at `g=128` and
   reuse for all `g` (H2), then run a per-`g` 1-D `C` re-tune as the confirmed robustness
   step (§6.5). Full per-`g` joint tuning is not used.

Open:

2. **Bias-off controls** included or not (adds ~10 runs, strengthens interpretation).
3. **Grid values** finalised after the pilot.
4. **Confirmation run** at 2000 iterations for the tuned winner.

---

## 9. Deliverables

1. Pilot note: bracketed grids and the frozen-scale-with-bias equivalence check.
2. Tuning surface (appendix) + selected `(C, S, T)`.
3. Main sweep JSONs (5 seeds x 5 configs) + control runs.
4. Figures: accuracy vs `g`; accuracy vs effective bits; (optional) per-`g` `C`
   sensitivity.
5. Proposal -> paper draft in `submission/`, ESANN-style short paper.

---

## 10. References

Internal:

- `bes/mlp.py` — group scales, static scale modes, forward with biases.
- `bes/algs/es.py` — BES state, scores, update, hyperparameter defaults.
- `experiments/run_es.py` — CLI.
- `experiments/run_g128_scale_plan.sh` — retained exploratory plan and grids.
- `papers/mixed_variable_notes.md` — mixed-variable literature and terminology.
- `submission/bernoulli-paper/total.tex:266` — stated limitation (no continuous params,
  mixed-precision flagged as future work).
- `docs/experiments.md` — scale-mode and bias history.

External (to cite in the paper):

- Bernoulli BES paper (`submission/bernoulli-paper`).
- Gaussian ES follow-up (`submission/gaussian-paper`).
- CatCMA (Hamano et al., GECCO 2024); CMA-ES with Margin (Hamano et al., GECCO 2022).
- RPR (Cavigelli & Benini 2020); GradFreeBits (Bodner et al. 2021).
- Kotzing & Sander 2026 (bilevel mixed discrete-continuous analysis).
- QES (Xu et al. 2026) — quantised-space fine-tuning.
