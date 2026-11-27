# ESANN 2027 structure — Gaussian ES paper

Deadline: 25 November 2026 (23:59 CET). Six pages maximum, including figures
and references. No supplementary material, no appendices — anything that
supports a claim has to be in the body.

Written 18 Nov 2026. The experiment numbers quoted here come from probe runs
made the same day on the RTX 3060 Ti; see §5.

---

## 0. The constraint that shapes everything

You have no experiments and seven days. The paper therefore has to be built
around results that can be produced and checked in that window, which means:

- one dataset (MNIST), one architecture (h256×2, matching the Bernoulli paper),
- one main sweep plus one diagnostic study,
- reuse of the Bernoulli ES and Adam-STE numbers that already exist at exactly
  this protocol (`results/es_h256x2_*`, `results/ste_h256x2_*`, 5 seeds each).

That reuse is what makes the paper a *pair* paper rather than a second solo
study, and it costs nothing.

---

## 1. Suggested title

Avoid bare "Gaussian ES" — in this literature that already means NES-style ES
over continuous weights, with no quantisation. Options:

- "A Latent Gaussian Evolutionary Strategy for Binary Weight Neural Networks"
- "Sign-Quantised Gaussian Evolution Strategies for Binary Weight Neural Networks"

Either way the abstract's first two sentences must state that samples are
sign-quantised before every evaluation.

---

## 2. Section plan (6 pages, ~2,800 words of body)

| Section | Pages | Content |
|---|---|---|
| Abstract | 0.25 | see below |
| 1 Introduction | 0.75 | problem, two readings of surrogates, our reading, contributions |
| 2 Method | 1.20 | distribution, estimator, induced Bernoulli, optimiser, cost |
| 3 Setup | 0.40 | protocol, baselines, what is reused |
| 4 Results | 1.70 | 2 figures + 1 table (see §4) |
| 5 Discussion | 0.45 | mechanism, Adam, limitations |
| 6 Conclusion | 0.20 | |
| References | 0.60 | ~16 entries |

Do not plan a separate related-work section. At six pages, fold it into the
introduction as one paragraph (three sentences: STE as the standard, the two
interpretations of surrogates, and the 2025–26 zeroth-order/quantised-ES wave).

### Abstract (~110 words)

Binary weight networks are attractive at inference and awkward to train,
usually handled by surrogate parameters and a straight-through estimator.
Those surrogates admit two readings: inertia, or Bernoulli expectations. We
take the inertial reading literally: a continuous latent parameter is perturbed
with isotropic Gaussian noise and sign-quantised before every fitness
evaluation, giving an evolutionary strategy whose search space is continuous.
The score reduces to ε/σ, so the estimator is unbiased for the Gaussian-smoothed
objective and the update is additive in the latent — standard optimisers such as
Adam apply unchanged. The induced bit distribution is Bernoulli(Φ(θ/σ)), the
same family as a logit-parameterised ES under a monotone reparameterisation,
which allows a controlled comparison between the two searches.

### 1 Introduction (~350 words)

- para 1: binary weights cut parameter memory to one bit; training needs
  surrogates; STE + Adam + pre-activation scaling is the recipe.
- para 2: the surrogates have been read as inertia (Helwegen) and as Bernoulli
  expectations (Meng, whose algorithm *is* a natural-gradient update of a
  Bernoulli posterior). Meng note that a REINFORCE estimate could learn those
  expectations and go no further. Since then this route has been taken up for
  *fine-tuning* quantised LLMs (QZO, FOGZO, QES) but not, as far as we can see,
  as a from-scratch trainer for binary weight networks.
- para 3: we take the inertial reading literally. θ ∈ R^D, x = θ + σε,
  w = sign(x). Two consequences: the score is ε/σ, independent of the network;
  and the update is a plain additive vector update, so any optimiser that works
  on STE surrogates works here unchanged.
- para 4: this is the second of a pair. The companion studies the same problem
  with a Bernoulli distribution whose parameters are logits; the induced bit
  distribution here is Bernoulli(Φ(θ/σ)), the same family. We use that to make
  a controlled comparison at fixed architecture, budget and fitness.
- contributions: (i) the estimator, with an explanation of why J_σ is the
  Gaussian smoothing of a piecewise-constant function; (ii) the equivalence and
  a mechanism argument for why the two parameterisations stagnate differently;
  (iii) an empirical study: population scaling, commitment dynamics, and
  comparison to both the logit ES and Adam-STE.

### 2 Method (~700 words)

**2.1 Search distribution and objective.** θ ∈ R^D, init θ ~ N(0, init_std²)
(exact zeros have measure zero; bits are x > 0). x_i = θ + σε_i. Fitness
f on {-1,+1}^D. J(θ) = E[f(sign(θ + σε))]. Note that g(θ) = f(sign θ) is
piecewise constant with jumps at every θ_j = 0, so J_σ is a mollified version
of a step function and σ is the width of the blur on those hyperplanes. This is
worth its own short paragraph: it makes σ interpretable and motivates 2.5.

**2.2 Estimator.** ∇log N(x; θ, σ²I) = ε/σ. Population-summed update
θ ← θ + (η/(Pσ)) Σ u_i ε_i. Unbiased for ∇J_σ when u_i = f_i; nonlinear shaping
(rank, standardise) biases it — state that explicitly, in one sentence, because
it is the usual reviewer trap.

**2.3 Induced bit distribution and the pair.** p_j = P(sign(θ_j + σε_j) = +1) =
Φ(θ_j/σ). The logit ES has s_j = sigmoid(θ_j). Same family, monotone
reparameterisation. But the scores differ qualitatively: x − s *vanishes* as
coordinates commit, while ε/σ keeps unit magnitude and only the flip
probability Φ(−|θ_j|/σ) decays. One paragraph, and it is the conceptual core.

**2.4 Optimiser compatibility.** The update is additive in θ, so momentum and
Adam apply unchanged — precisely the surrogate-parameter stack of the STE
pipeline. This is the paper's headline connection to practice. One sentence on
cost: the (P, D) noise is never materialised, replayed from a per-generation
seeded stream (QES independently name the same trick "stateless seed replay").

**2.5 Architecture.** Pre-activation scale sqrt(2/n_in) after each hidden layer,
as in the companion; no biases (they are the obvious extension, not this paper).

### 3 Setup (~200 words)

MNIST 54k/6k/10k, standardised inputs, fully connected h256×2 ReLU with
he-scale, fitness = negative CE on 4096-sample random batches, mode network =
sign(θ), full validation every 10 iterations, test at the end, 5 seeds.
Population sweep. σ/lr protocol and why (see 4.3). Bernoulli ES numbers quoted
from the companion at identical protocol; Adam-STE baseline from Larq
(input-quantisation off, batch 512, lr 1e-3, 100 epochs).

### 4 Results (~800 words, 2 figures, 1 table)

**Fig 1 — main comparison.** Validation accuracy vs iteration for the Gaussian
ES at the tuned configuration, with the Bernoulli ES (pop-matched) and the final
Adam-STE level as reference lines. One panel; 5 seeds, mean ± band.

**Fig 2 — commitment dynamics.** Two panels sharing an x-axis: (a) flip
probability and entropy vs iteration; (b) the same per layer. This is where the
mechanism claim is tested.

**Table 1.** Final val/test accuracy (mean ± std over 5 seeds) for Gaussian ES,
Bernoulli ES, Adam-STE at a fixed budget.

**4.1 Does it train?** Main table. If it does not reach the Bernoulli numbers,
say so and make the paper about the trade-off — see §6 fallback.

**4.2 Population scaling.** val/test vs P on a log x-axis. The companion finds
accuracy rises with P at a decreasing rate; check whether the same holds under
the probit parameterisation, and whether the commitment rate interacts with P.

**4.3 Commitment and the σ²/η law.** The probe data (§5) gives a clean,
publishable design rule: since per-iteration latent growth scales like η/σ while
the commitment threshold is |θ| ≈ σ, the time to commitment scales like σ²/η.
Show it empirically with two or three (σ, η) points and state it as a rule for
practitioners. This is the sort of small analytic result that makes a six-page
paper feel finished.

**4.4 Layer-wise commitment.** The companion reports the output layer committing
first. Check whether the probit parameterisation reproduces that, and whether
the ordering is the same when normalised by parameter count.

### 5 Discussion (~250 words)

The two stagnation geometries (score vanishes vs flips become rare); why the
Gaussian estimator is far more learning-rate sensitive than the bounded
Bernoulli score, and why per-coordinate optimisers therefore matter more here;
relation to QES — we never quantise the parameter, so the accumulated
quantisation loss they identify does not arise; limitations (MNIST only, MLP
only, no biases, σ not annealed, ES cost).

### 6 Conclusion (~120 words)

---

## 5. What the probes already showed (18 Nov)

Measured on this machine, h256×2, pop 256, 300 iterations (≈80 s per run):

| Setting | val | test | entropy (bits) | flip frac |
|---|---|---|---|---|
| raw, η=0.39, σ=1 | 0.744 | 0.728 | 0.059 | 0.018 |
| raw, η=0.10, σ=1 | 0.867 | — | — | — |
| raw, η=0.02, σ=1 | 0.840 | 0.824 | — | — |
| raw, η=0.005, σ=1 | 0.579 | 0.553 | — | — |
| raw, η=0.1, σ=3 | 0.627 | 0.603 | 0.736 | 0.257 |
| Adam, η=0.01, σ=1 | 0.305 | 0.298 | 0.716 | 0.247 |
| Adam, η=0.1, σ=1 | 0.846 | 0.830 | 0.454 | 0.145 |
| Adam, η=1.0, σ=1 | 0.869 | 0.854 | 0.059 | 0.018 |
| Bernoulli ES, pop 256, η=0.39, same protocol | **0.946** | — | — | — |

All 300-iteration except the last. Raw artifacts and exact commands:
`results/ges_probe_esann/` (README + 11 JSONs). These are single-seed pilots,
not paper results.

### 2000-iteration runs (the decisive ones)

| Setting | val | test | entropy | flip | note |
|---|---|---|---|---|---|
| raw, η=0.1, σ=1 | 0.9298 | 0.9155 | 0.049 | 0.015 | best at 2000 (still climbing) |
| Adam, η=1.0, σ=1 | 0.9188 | 0.9030 | 0.023 | 0.007 | fully committed |
| Bernoulli ES, η=0.39 | 0.9715 | 0.9656 | — | — | existing 5-seed runs |

Two facts to build on:

1. **The straight transfer of the Bernoulli recipe fails.** η = 100/P at σ = 1
   puts θ_std from 1.0 to 4.9 in eight iterations and leaves the bit
   distribution 63% committed by iteration 8. The Bernoulli ES takes thousands
   of iterations to commit at the same budget.
2. **Adam helps early and hurts late.** It led at 300 iterations (0.869 vs
   0.744 for the transferred recipe) and trails at 2000 (0.9188 vs 0.9298),
   having committed roughly twice as far (entropy 0.023 vs 0.049). Adam's
   per-coordinate step is ≈ η regardless of gradient magnitude, so it imposes
   an almost fixed commitment clock — desirable early, limiting late. This is a
   more precise and more interesting claim than "Adam helps", and it is the
   paper's empirical spine.

The gap to the Bernoulli ES does **not** close at 2000 iterations: 0.9298 val /
0.9155 test against 0.9715 / 0.9656, with the Gaussian still climbing. A
performance-parity claim is therefore not available on the current evidence.

---

## 6. Fallback if the gap does not close → **this is now the live framing**

The 2000-iteration probes put the Gaussian ES at 0.9298 val / 0.9155 test
against the Bernoulli ES at 0.9715 / 0.9656. The performance claim is not
available, so do not force a "matches STE" story. Write the characterisation
paper:

  "The two parameterisations of the same Bernoulli search family differ in
   where they spend their exploration: the logit ES keeps perturbing committed
   coordinates but stops informing them, while the latent ES keeps informing
   them but stops perturbing them. We quantify the trade-off and show that the
   latent parameterisation is the one that admits standard optimisers."

That is a weaker performance claim but a cleaner scientific one, and it is
still a paper. The abstract changes; the experiments do not.

---

## 7. Week plan

- **Wed 18 (today):** probes done. Decide σ and η from the 2000-iteration runs
  tonight. Start the population sweep in the background overnight.
- **Thu 19:** finish the population sweep; run the (σ, η) pairs for the σ²/η
  figure. Write §2 Method while they run — it needs no results.
- **Fri 20:** commitment/layer diagnostics figure; main table; draft §4.
- **Sat 21:** §1, §3, §5, §6, abstract; first full compile; check page count.
- **Sun 22:** cut to six pages (this always costs more than expected); polish
  figures (font sizes at final scale).
- **Mon 23:** fresh-eyes read; send to a colleague if possible.
- **Tue 24:** buffer / final proof.
- **Wed 25:** submit.

Critical path is Friday's results, not the writing. If Thursday's runs slip, cut
4.4 (layer-wise commitment) — it is the most expendable experiment.
