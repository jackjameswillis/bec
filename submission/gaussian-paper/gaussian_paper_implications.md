# What the new literature does to the Gaussian paper

Date: 2026-11-18
Context: companion note to `literature.bib` / `literature_notes.md` and to
`bernoulli_paper_implications.md`. This one is about the draft in this folder
(`total.tex`), which is currently structure + TODOs rather than prose.

Everything below is about positioning and framing, not about results — there
are no numbers yet.

---

## 1. Structural relation to the Bernoulli paper

Already covered in `bernoulli_paper_implications.md` §1, but it matters more
here: the Gaussian paper is the follow-up the Bernoulli paper's Discussion
promises ("take the inertial interpretation ... optimize them with a normal
search distribution ... quantization with the sign function"). That paragraph
should be quoted or paraphrased in this paper's introduction, so a reader
holding both papers sees a programme rather than two variations on a theme.

It also resolves a limitation the Bernoulli paper states outright: there are no
continuous parameters in that study, so biases cannot be learned and
mixed-precision optimisation is flagged as future work. The Gaussian
parameterisation makes continuous-plus-binary search natural. Say that.

---

## 2. Where the literature bites

### 2.1 QES is the paper to position against (highest priority)

`xu2026qes` — Xu, Schweighofer, Miikkulainen & Qiu, arXiv 2602.03120, Feb 2026.
Full-parameter fine-tuning *directly in quantised space*, with accumulated
error feedback and stateless seed replay. Section 5 explicitly writes down the
Gaussian-smoothed objective

  J_σ(W) = E_{ε~N(0,I)}[ J(W + σε) ],

notes that a stochastic-perturbation estimator is unbiased for ∇J_σ, and then
argues that unbiasedness is **not sufficient** on a discrete grid. Their
decomposition splits the trajectory into an ideal continuous update plus an
accumulated quantisation loss Σξ_t, giving two failure modes: updates below
grid spacing are cancelled exactly (stagnation), stochastic quantisation
random-walks into a noise floor.

This paper is the complementary answer: keep θ off the grid entirely, quantise
only for the forward pass, and the Σξ_t term does not exist. That should be
stated as a contribution, not left implicit — it is the cleanest available
statement of why the Gaussian latent is worth having.

Caveat: I have read QES §5 and the abstract, not the full method. Confirm their
parameterisation is grid-plus-error-feedback (as it appears) before writing
"they stay discrete, we stay continuous" in the paper.

### 2.2 The name collides with an existing, different algorithm

"Gaussian ES" in this literature usually means NES / Salimans-style ES over
*network weights directly*, with continuous weights — no quantisation anywhere.
This paper's algorithm is a Gaussian search distribution whose samples are
sign-quantised before every evaluation. A reviewer skimming the title will
assume the former.

Either rename (e.g. "sign-quantised Gaussian ES", "latent Gaussian ES") or
define the distinction in the first two sentences of the abstract. Do not rely
on the reader inferring it from §3.

### 2.3 Prior art on discrete/quantised searches

- `okada2021es` and the GA/PSO/DE series — ES on binary parameters directly.
  Belongs in the Bernoulli paper's related work primarily; here it is the
  contrast case (search the bits) against which the latent parameterisation is
  defined.
- `amin2024discrete_nes` — NES derived for discrete parameter spaces (ICLR 2024
  Tiny Paper; lightly reviewed). Unread. Likely "related family, different
  setting", but read it before citing for anything specific.
- `shibuya2025binaryflip`, `he2025probabilistic` — recent discrete-move
  optimisers for BNNs. Same role: the discrete-search baseline family.

### 2.4 The smoothing literature contains a direct objection

`berahas2019linear` argues linear interpolation gives better gradients than
Gaussian smoothing in derivative-free optimisation; `berahas2021comparison`
gives the fuller theoretical/empirical comparison. If a reviewer knows these,
"why Gaussian?" needs an answer.

The good answer is available and specific: the Gaussian is what makes the
*quantised sample distribution* the Bernoulli family, p_j = Φ(θ_j/σ), which is
the object the companion paper searches over. That is a reason Berahas's
setting does not have. State it as a design constraint, not a preference.

### 2.5 Theory anchors that are currently missing from the plan

- `nesterov2015randomgradfree` — the estimator E[f(θ+σε)ε/σ] is exactly the
  random-gradient-free estimate of ∇J_σ. This is the paper's licence to call
  J_σ smooth and the estimator unbiased.
- `mohamed2020mcgrad` — the taxonomy (score function vs pathwise vs
  measure-valued). One sentence places the algorithm correctly.
- `spall1992spsa`, `spall1997onemeasurement` — one-sided simultaneous
  perturbation estimators; the natural home for the variance argument.
- `soudry2014expectation` — mean-field/EP posterior over binary weights gives
  probit activation probabilities Φ(μ/σ), i.e. exactly the induced bit
  distribution here. This is the principled reason the latent is Gaussian
  rather than merely convenient, and it links the paper to a Bayesian lineage
  rather than only to ES.
- `jabri1992weightperturbation`, `werfel2005learningcurves` — the update is a
  weight-perturbation learning rule with a quantised forward pass. Better
  ancestry for a bio-inspired venue than "ES for RL".

---

## 3. New light on the algorithm itself

### 3.1 J_σ is the Gaussian smoothing of a piecewise-constant function

The fitness is evaluated on `g(θ) = f(sign(θ))`, which is piecewise constant
with 2^D flat cells and jumps at every coordinate hyperplane θ_j = 0. So J_σ is
a *mollified* version of a step function: σ is literally the width of the blur
applied to the quantisation boundaries.

Two consequences worth writing down:

- σ plays two roles at once, and they pull against each other. Larger σ smooths
  more (more bits flip per perturbation, so the fitness differences actually
  carry information) but optimises a more heavily blurred objective. Smaller σ
  resolves the fine structure but the perturbation flips fewer bits, so the
  estimate gets noisier and eventually says nothing. The 1/σ in the score makes
  the small-σ regime worse, not better.
- The natural dimensionless control parameter is |θ_j|/σ, not σ alone. The
  paper already says commitment is governed by |θ_j|/σ growth; make that the
  organising variable of the results, not an aside.

### 3.2 The two parameterisations fail differently — this is the paper's best idea

In the Bernoulli ES the score is `x − s`, which vanishes as a coordinate
commits (s → 0 or 1 forces x − s → 0). Committed coordinates stop moving.

Here the score is `ε/σ`, whose magnitude is ~1 regardless of how committed θ_j
is. Committed coordinates keep receiving full-strength updates; what decays is
the probability that the perturbation flips that bit, Φ(−|θ_j|/σ).

So: Bernoulli = frequent perturbations that stop carrying signal. Gaussian =
full-strength signal that fires ever more rarely. Same family of search
distributions (p_j = Φ(θ_j/σ) vs s_j = σ(θ_j) — both monotone reparameterisations
of a Bernoulli), qualitatively different stagnation geometry.

This is testable with the diagnostics already planned (entropy, committed
fraction, per-layer histograms over p_j) and it gives the pair a reason to
exist beyond "same thing, two parameterisations". It also predicts the Gaussian
ES should keep making measurable progress later in training than the Bernoulli
ES, at a cost of rarer perturbations — check that against the Bernoulli paper's
5000-iteration traces.

### 3.3 Two new hyperparameters with no literature guidance

`init_std` and `σ`. The Bernoulli paper initialises to 0 (maximum entropy, no
prior); here θ ~ N(0, init_std²) because exact zeros are measure-zero and
sign(0) is undefined. So initialisation is a genuine design choice with no
precedent in the sweep. Same for whether σ is fixed or annealed — the draft
locks it as shared and fixed, which is defensible, but the choice should be
justified in terms of §3.1 rather than asserted.

---

## 4. Smaller points

**Scope the unbiasedness claim.** The estimator is unbiased for ∇J_σ only in
its raw form. Rank and standardise shaping are nonlinear functions of the
population, so they bias the estimate (the Bernoulli paper has the same
property). Any sentence containing "unbiased" must be scoped to the unshaped
case, or a reviewer will find it.

**Adam's role is an empirical question, not a claim.** The draft's headline
connection is "the update is a plain additive continuous gradient, so Adam
applies unchanged". That is true formally. But Adam normalises per-coordinate
by RMS gradient, and the raw score ε/σ has heavy tails; whether Adam helps,
hurts, or is neutral here is measurable and unknown. The Bernoulli experiments
found Adam ≈ raw (within seed noise). Do not assert the benefit before running
it — assert the *applicability*, which is what is actually new.

**Memory remark may deserve promotion.** The draft calls the seed-replay trick
for never materialising the (P, D) float noise "worth a remark, not a section".
QES independently made stateless seed replay a named contribution. A sentence
citing them costs nothing and stops the technique reading as an afterthought.

**The STE comparison needs the bias/variance frame.** `yang2025fogzo` states it
cleanly: STE gives biased but high-quality gradients for one backward pass; ZO
gives unbiased gradients at much higher cost. That is the honest description of
the comparison this paper is making, and it pre-empts "so it's just slower STE".

**Position against the companion paper, not only against Adam-STE.** The
Bernoulli paper's own comparison is Bernoulli-ES vs Adam-STE at 98-pct-ish
test accuracy. The Gaussian paper's most interesting comparison is against the
Bernoulli ES on the same architecture and budget, with Adam-STE as the ceiling.
Decide early, because it determines how many runs you need.

---

## 5. Open items before writing

1. **Read QES in full** — method and experiments, not just §5. The positioning
   in §2.1 depends on their parameterisation actually being grid-based.
2. **Read Discrete NES** (`amin2024discrete_nes`) and decide the citation's
   weight, given it is a Tiny Paper.
3. **Decide the naming question** (§2.2). It affects the title, abstract and
   every claim about related work.
4. **Decide the headline comparison** (§4, last point): Bernoulli pair or
   Adam-STE only. This is a compute-budget decision as much as a rhetorical one.
5. **Decide whether σ is fixed or swept**, and justify it via §3.1 rather than
   convention — with a note on what a σ sweep would cost.
