# Detailed Notes — Mixed-Variable / Mixed-Precision Optimisation

Companion to `papers/bnn_optimization_literature.md`. Focus: optimising a state
that contains **both discrete (binary/categorical/integer) and continuous
variables** — the sense relevant to BES, whose state is Bernoulli logits over
weight bits plus Gaussian coordinates for biases/scales.

Terminology note: "mixed-precision optimisation" in the literature usually means
arithmetic precision (FP16/FP32, QAT) or per-layer bit-width allocation. The
problem class we care about is **mixed-integer black-box optimisation (MI-BBO)**,
**mixed-category BBO (MC-BBO)**, or **mixed discrete-continuous optimisation**;
the gradient-based formulation is a **mixed-integer nonlinear program (MINLP)**.

Papers covered (all full texts read):

1. CatCMA — joint Gaussian × categorical distribution, natural gradient.
2. CMA-ES with Margin — lower-bounding marginal probability for MI-BBO.
3. RPR — random partition relaxation for binary/ternary weights (MINLP).
4. GradFreeBits — CMA-ES bit allocation + SGD weights, alternating retraining.
5. (1+1)-EA-ES-Bilevel — run-time theory of integrated vs bilevel search.

---

## 1. CatCMA: Stochastic Optimization for Mixed-Category Problems

- **Citation:** R. Hamano, S. Saito, M. Nomura, K. Uchida, S. Shirakawa.
  *CatCMA: Stochastic Optimization for Mixed-Category Problems.* GECCO 2024.
  arXiv:2405.09962.
- **Problem:** MC-BBO — minimise `f(x, c)` with continuous `x ∈ R^{N_co}` and
  categorical `c`, where categorical variable `n` has `K_n` categories.
- **State / search distribution:** a **joint** distribution
  `p(x, c) = N(x; m, σ²C) · Π_n Cat(c_n; q_n)`.
  - Gaussian parameters `m, C, σ` for the continuous block.
  - Per-variable categorical probabilities `q_n ∈ Δ^{K_n-1}` for the discrete
    block. No covariance across categorical variables; dependence is learned
    only through the shared fitness/selection signal.
- **Update rule:** derived from the **IGO** (information-geometric
  optimisation) framework, i.e. a natural-gradient update on the joint family.
  Enhancement mechanisms (all needed for competitive performance):
  - rank-one covariance update,
  - cumulative step-size adaptation (CSA) for `σ`,
  - learning-rate adaptation for the categorical block.
- **Margin correction:** categorical probabilities are lower-bounded at
  `q_n^min = (1 - 0.73^{1/N_ca}) / (K_n - 1)` (analytically derived from a
  binomial argument about how many samples must see a non-optimal category).
  Eigenvalue floor `Λ_min = 1e-30`; margin-adaptation constant `α = 1.5`.
- **Key finding on margins:** too small a margin leaves categorical parameters
  partly frozen (never generates optimal categories); too large degrades
  performance. The derived `0.73` setting is the recommended default.
- **Experiments:** benchmarks SphereCOM, RosenbrockCLO, and **MCProximity**
  (continuous optimum depends on the categorical choice — a deliberate
  continuous/discrete interaction). Dims `(N_co, N_ca, K) = (3,3,3), (5,5,5),
  (10,10,10)`; 20 trials. Baselines: CASMOPOLITAN (SOTA BO) and Optuna TPE.
  - CatCMA is superior and more dimension-robust than the BO baselines.
  - CASMOPOLITAN wins at very low budget; CatCMA wins as budget/dimension grow.
  - On MCProximity the baselines stall because the continuous block converges
    before the categorical block; CatCMA's joint adaptation avoids this.
- **BES relevance:** BES's state *is* a joint Bernoulli × Gaussian distribution,
  so CatCMA is the closest principled template. BES uses REINFORCE with a
  mean-fitness baseline and a population-mean update; CatCMA suggests the
  natural-gradient/IGO variant (`--natural` is the existing hook), a **margin on
  the Bernoulli probabilities** to stop bits saturating, and separate adaptation
  of the discrete vs continuous blocks. Caveat: CatCMA's Gaussian covariance is
  over `N_co` (tens), not over `D ~ 10^5` weights; its categorical block is
  per-variable and factorised, which *is* the BES scaling regime.

## 2. CMA-ES with Margin: Lower-Bounding Marginal Probability for MI-BBO

- **Citation:** R. Hamano, S. Saito, M. Nomura, S. Shirakawa.
  *CMA-ES with Margin: Lower-Bounding Marginal Probability for Mixed-Integer
  Black-Box Optimization.* GECCO 2022. arXiv:2205.13482.
- **Problem:** MI-BBO — continuous + integer variables, including the binary
  case.
- **Failure mode identified:** with straightforward discretisation, the variance
  of the Gaussian along an integer dimension shrinks **below the discretisation
  granularity** before the optimum is reached → the dimension freezes on a
  plateau → stagnation. Binary variables are worst because the granularity is
  widest (threshold at 0.5). The pre-existing `CMA-ES-IM` (Hansen 2011), with or
  without a box constraint, does **not** fix this (shown experimentally on
  40-D SphereOneMax).
- **Method:** sample from `N(m, σ² A C A^T)` with `A` initialised to `I`, then
  correct `m` and the diagonal of `A` after each update so that the marginal
  probability of each integer/binary variable leaving its dominant value is at
  least `α`.
  - Binary: enforce `min{Pr(bit=0), Pr(bit=1)} ≥ α` by shifting `m_j` within a
    `χ²` confidence interval of width `CI_j(1-2α)`.
  - Integer: lower-bound the probability of leaving the plateau at `α/2`
    (two-sided correction solving a small linear system for `m_j` and `A_j`).
  - Variance/covariance updates are untouched, so the correction composes with
    standard CMA-ES machinery (and with other step-size rules).
- **Hyperparameter:** `α` should scale with dimension `N` and population `λ`.
  Swept 48 settings `α = N^{-m} λ^{-n}`, `m,n ∈ {0,0.5,1,1.5,2,2.5,3}` on
  SphereInt (N=20/40/60, 100 trials). Recommendation: **`α = (N λ)^{-1}`** —
  larger is unstable, smaller stagnates and worsens with `N`.
- **Experiments:** SphereOneMax, SphereLeadingOnes, EllipsoidOneMax,
  EllipsoidLeadingOnes, SphereInt, EllipsoidInt. Proposed method keeps **100%
  success** as `N` grows; `CMA-ES-IM` success collapses. On easy Sphere
  functions CMA-ES-IM needs fewer evals when it succeeds, but is unreliable.
- **BES relevance:** the Bernoulli logits in BES can drive `p → 0/1`, which is
  exactly the "variance below granularity" freeze. A margin `p ∈ [α, 1-α]`
  (equivalently clipping the logits at `±logit(α)`) is the direct, cheap fix.
  A dimension-aware default `α ≈ (D_eff · P)^{-1}` is the natural analogue.
  The `A` diagonal is also a clean way to give per-coordinate (e.g. per-layer)
  continuous scale adaptation.

## 3. RPR: Random Partition Relaxation (Binary / Ternary Weights)

- **Citation:** L. Cavigelli, L. Benini. *RPR: Random Partition Relaxation for
  Training Binary and Ternary Weight Neural Networks.* 2020. arXiv:2001.01091.
- **Problem:** explicitly posed as a **MINLP**:
  `min f(w_q, w_c) s.t. w_q ∈ L^{d_q}, w_c ∈ R^{d_c}`, with `L = {±1}` or
  `{0, ±1}`. `w_q` are conv/linear weights (first/last layers left
  full-precision), `w_c` are biases / batch-norm parameters.
- **Method (alternating relaxation):**
  1. Start from a pre-trained model.
  2. Randomly partition `w_q` into *constrained* (quantised to nearest level)
     and *relaxed* (kept continuous) sets, with a freezing fraction `FF`.
  3. Optimise the relaxed weights + all continuous params with standard
     SGD/Adam for one epoch.
  4. Draw a new random partition; repeat.
  5. Increase `FF` stepwise to 1.0 (all weights quantised), then keep training
     the continuous parameters.
  - Relaxed weights are warm-started from their underlying continuous values;
    constrained values are always recomputed from the continuous representation.
- **Initialisation detail:** with batch-norm after each layer, weights are
  scale-invariant, so levels are defined on `[-1,1]`. Each filter is rescaled by
  `ŝ = argmin_s ||w - s·w_quant||_2` (grid search over 1000 points, then
  downhill simplex) before quantisation.
- **Hyperparameters (ImageNet):** Adam, lr `1e-3`; `FF = 0.9` until validation
  stabilises (robust for `FF ∈ [0.75, 0.925]`), then `0.95, 0.975, 0.9875, 1.0`
  for 15 epochs each, lr `/10` after 10 epochs; final 30 epochs at `1x, 0.1x,
  0.01x`. GoogLeNet→ternary ≈ 37 + 45 + 30 epochs.
- **Results (ImageNet top-1):**
  - ResNet-18: binary 64.62 (XNOR 60.80, ADMM 64.80); ternary 66.31 (ADMM
    67.00).
  - ResNet-50: binary 65.14 (ADMM 68.70); ternary 71.83 (ADMM 72.50).
  - GoogLeNet: binary 62.01 (beats ADMM 60.30 by 1.70); ternary 64.88 (beats
    ADMM 63.10 by 1.76).
  - Comparable to ADMM but with plain SGD; no custom optimiser needed.
- **BES relevance:** the canonical **alternating relaxation** template for a
  mixed binary+continuous network state. A natural BES hybrid: use BES for the
  global binary search, then RPR-style relaxation (freeze most bits, relax a
  random subset to continuous, SGD-polish, re-quantise) as local refinement.
  Also a strong precedent that a *large* binary state plus a few continuous
  params is practically optimisable by alternation.

## 4. GradFreeBits: Gradient-Free Bit Allocation for Dynamic Low-Precision NNs

- **Citation:** B. Bodner, G. Ben Shalom, E. Treister. *GradFreeBits: Gradient
  Free Bit Allocation for Dynamic Low Precision Neural Networks.* 2021.
  arXiv:2102.09298.
- **Problem:** per-layer **bit-width allocation** (weights and activations) for
  quantised NNs, subject to hardware constraints. Discrete allocation is
  non-differentiable and layers interact.
- **State split:**
  - *Continuous:* network weights, trained by quantisation-aware training (QAT,
    based on Li et al. 2019) with SGD.
  - *Discrete:* log-precision vector `v = concat(r_W, r_X)` over layers (first
    and last layers fixed at 8 bit), `v ∈ [0,3]`, bits `= ceil(v)`.
- **Objective:** `loss + Σ_j ρ_j · max(0, h_j(v) - C_j)` (penalty method), with
  constraints on model size and mean activation bit-width. Non-differentiable
  constraints are fine because the allocation optimiser is black-box.
- **Method:** **alternating retraining** —
  1. QAT pre-training at a static precision.
  2. Gradient-free session: CMA-ES optimises `v` for fixed weights, using
     `N_GF` steps × 512 objective evaluations.
  3. Gradient-based session: QAT optimises weights for the fixed best `v`, for
     `N_GB` epochs.
  4. Repeat; **restart CMA-ES** each round and carry over only the globally best
     (weights, allocation) pair.
- **Variance-reduction tricks (important):**
  - **Moving super-batches:** a queue of mini-batches; after each objective
    evaluation replace exactly one mini-batch. Consecutive super-batches overlap
    heavily → much lower fitness noise than resampling, while still seeing new
    data.
  - **Quantisation-aware pre-training** — critical; without it accuracy drops
    ≈ 3.6%.
- **Hyperparameters:** CIFAR pre-train 400 epochs, batch 128, SGD 0.9, cosine,
  max lr 0.1; `β_1 = β_2 = 0.7`, `ρ_1 = ρ_2 = 0.5`; super-batch 32 mini-batches
  (CIFAR) / 8 (ImageNet); 4 GF steps + 4 (CIFAR10) / 16 (CIFAR100) GB epochs per
  round; 5 (CIFAR10) / 3 (CIFAR100/ImageNet) rounds.
- **Results:** CIFAR10 +0.7% (4-bit ResNet20) and +0.6% (4-bit ResNet56) over
  EBS(D); CIFAR100 +1.6 (4-bit ResNet20), +0.8 (3-bit ResNet20); ImageNet
  ResNet-18 +0.1% at 4-bit, -0.3% at 3-bit vs EBW(D), with the smallest model
  size. Ablation: iterative alternating retraining +0.2%, single-batch
  replacement after each evaluation (SB) +0.2%.
- **BES relevance:** closest DL precedent for "ES on the discrete part, SGD on
  the continuous part". Transferable ideas: (1) CMA-ES is sample-efficient on a
  few dozen discrete coordinates with strong inter-layer dependence; (2) the
  moving-super-batch trick directly addresses BES's noisy random-batch fitness;
  (3) restarting the discrete search after each continuous update avoids chasing
  stale weights. Caveat: its continuous part is SGD, not ES, and its discrete
  part is small (tens of coordinates).

## 5. (1+1)-EA-ES-Bilevel: Run-Time Analysis of Mixed Discrete-Continuous Search

- **Citation:** T. Kötzing, J. Sander. *Analysis of the (1+1)-EA-ES-Bilevel on
  Mixed Discrete-Continuous Optimization Problems with Interactions.* 2026.
  arXiv:2611.24251.
- **Problem:** theory for mixed discrete-continuous optimisation when the two
  variable blocks **interact** (the continuous conditional optimum depends on
  the discrete configuration).
- **Benchmarks:** SphereOneMax, the Type-I/II/III interaction functions of
  Akimoto et al. (2025), and **ProximityOneMax** (a weighted variant of
  MCProximity / Sadowski's F6), unified by the class
  **GeneralizedProximityOneMax**.
  - ProximityOneMax (pairwise, `n_d = n_c = N`): each bit `x_i` selects whether
    the conditional continuous optimum for `y_i` is 0 or 1. For weight `w ∈
    (0,1)`, flipping `x_i` at fixed `y_i` raises the objective from `w` to `1`,
    creating a **transition barrier `1-w`**; the global optimum needs coordinated
    movement in both blocks.
- **Negative result (integrated search):** for the **(1+1)-EA-ES-Integrated**
  (joint offspring; accept/reject both blocks together; `p0/5`-rule step size,
  success factor `1 < α < 1.4`), initialised near a *suboptimal* conditional
  continuous optimum with small step size `σ0`, the expected time to reach
  accuracy `ε` satisfies **`E[T_ε] ≥ 2^N`**. The algorithm gets trapped:
  continuous improvements alone cannot escape (elitism keeps it near the wrong
  conditional optimum), and an accepted bit flip is exponentially unlikely.
  Experiments show the trap is entered frequently from random initialisation,
  even at small `N`.
- **Positive result (bilevel search):** **(1+1)-EA-ES-Bilevel** uses an
  upper-level `(1+1)-EA` on the discrete bits and a lower-level `(1+1)-ES` that
  **optimises the continuous block for a proposed bit configuration before the
  joint accept/reject decision**. With a fixed continuous start and a fixed
  lower-level budget, it reaches `f ≤ ε` in
  `Θ(n_d log n_d · n_c log(R/√ε))` evaluations on GeneralizedProximityOneMax
  (including ProximityOneMax, SphereOneMax, Type-II), with corresponding bounds
  for restricted Type-I/III. `R` bounds the distance from the fixed start to all
  relevant conditional optima.
- **Caveats / open questions:** the bound assumes a fixed continuous starting
  point and a fixed per-call budget; warm-starting, initialising each lower-level
  call at the current continuous solution, and adaptive stopping rules are left
  open (and may change the `R`-dependence).
- **BES relevance:** BES updates the binary bits and the continuous
  biases/scales **jointly** under one fitness — i.e. it is an *integrated*
  algorithm. The theory says integrated search can be exponentially slow when
  the two blocks interact, even with only pairwise coupling. Practical takeaway:
  for a proposed bit change, let the continuous coordinates (biases, group
  scales) adapt — e.g. a short inner loop / extra bias-scale steps — before
  scoring and accepting. This is a principled argument for a bilevel or
  "inner-optimise-then-accept" variant of BES.

---

## Cross-cutting synthesis for BES

The five papers fall into three families:

1. **Joint-distribution ES** (CatCMA, CMA-ES with Margin): model the mixed state
   as one distribution and update it with natural-gradient/IGO; protect the
   discrete block with a probability margin.
2. **Alternating / relaxation** (RPR, GradFreeBits): freeze most discrete
   coordinates, optimise a relaxed or continuous subset, rotate, repeat.
3. **Bilevel** (Kötzing–Sander): optimise continuous coordinates to (approximate)
   convergence for each proposed discrete configuration before accepting.

Directly transferable to BES:

- **Bernoulli margin.** Clamp `p ∈ [α, 1-α]` (clip logits) with
  `α ≈ (D_eff · P)^{-1}` to prevent premature bit saturation. Cheap, low-risk,
  matches the MI-BBO default.
- **Natural-gradient framing.** BES's joint Bernoulli×Gaussian state is exactly
  CatCMA's family (with binary instead of categorical); `--natural` is the hook.
  CatCMA's margin and separate discrete/continuous adaptation rates are the
  concrete upgrades.
- **Bilevel / inner-loop on continuous coordinates.** BES is an *integrated*
  algorithm; the run-time theory predicts traps when bits and biases/scales
  interact. Letting bias/scale coordinates adapt per proposed bit configuration
  before acceptance is the theory-backed fix.
- **Noise reduction.** GradFreeBits' moving super-batches (overlap consecutive
  fitness batches) is a direct, cheap variance reduction for BES's random-batch
  fitness.

Important gap / caveat: none of these methods runs a black-box ES over `D ~ 10^5`
binary weights. CatCMA and CMA-ES-with-Margin are designed for `N` of tens and
use covariance information over the continuous block; their categorical/Bernoulli
blocks are factorised, which matches BES's scaling regime, but the dense
covariance does not. So the transferable content is the **margin**, the
**joint-distribution/natural-gradient view**, the **alternating/bilevel
scheduling**, and the **noise-reduction trick** — not the dense covariance.

---

## BibTeX

```bibtex
@inproceedings{hamano2024catcma,
  title     = {{CatCMA}: Stochastic Optimization for Mixed-Category Problems},
  author    = {Hamano, Ryoki and Saito, Shota and Nomura, Masahiro and Uchida, Kento and Shirakawa, Shinichi},
  booktitle = {Proceedings of the Genetic and Evolutionary Computation Conference (GECCO)},
  year      = {2024},
  eprint    = {2405.09962},
  archivePrefix = {arXiv}
}

@inproceedings{hamano2022margin,
  title     = {{CMA-ES} with Margin: Lower-Bounding Marginal Probability for Mixed-Integer Black-Box Optimization},
  author    = {Hamano, Ryoki and Saito, Shota and Nomura, Masahiro and Shirakawa, Shinichi},
  booktitle = {Proceedings of the Genetic and Evolutionary Computation Conference (GECCO)},
  year      = {2022},
  eprint    = {2205.13482},
  archivePrefix = {arXiv}
}

@article{cavigelli2020rpr,
  title   = {{RPR}: Random Partition Relaxation for Training Binary and Ternary Weight Neural Networks},
  author  = {Cavigelli, Lukas and Benini, Luca},
  journal = {arXiv preprint arXiv:2001.01091},
  year    = {2020}
}

@article{bodner2021gradfreebits,
  title   = {{GradFreeBits}: Gradient Free Bit Allocation for Dynamic Low Precision Neural Networks},
  author  = {Bodner, Benjamin and Ben Shalom, Gil and Treister, Eran},
  journal = {arXiv preprint arXiv:2102.09298},
  year    = {2021}
}

@article{kotzing2026bilevel,
  title   = {Analysis of the {(1+1)-EA-ES-Bilevel} on Mixed Discrete-Continuous Optimization Problems with Interactions},
  author  = {K{\"o}tzing, Timo and Sander, Jurek},
  journal = {arXiv preprint arXiv:2611.24251},
  year    = {2026}
}
```
