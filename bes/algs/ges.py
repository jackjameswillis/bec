"""Gaussian evolutionary strategy for binary individuals, sign quantization.

Search parameters are continuous latents ``theta in R^D`` — the latent-weight /
inertia interpretation of the surrogate parameters of binary networks, as
opposed to the Bernoulli-expectation interpretation optimised by
``bes.algs.es.BES``. Every generation draws isotropic Gaussian perturbations
``eps ~ N(0, sigma^2 I)`` with a shared fixed scale ``sigma``, forms the
perturbed parameters ``x_i = theta + eps_i`` and quantizes them with the sign
map: individual ``i`` is the binary network with weights ``sign(x_i)``. Fitness
is therefore always evaluated on a valid binary network, and the fitness
function is exactly the same black box as for the Bernoulli ES; what changes is
where the search distribution lives (continuous parameter space) and the
gradient estimator.

The initial search parameters are set exactly to zero by default,
``init="zero"`` (maximum-entropy fair-coin bits; exact zeros, where the sign
map is undefined, have measure zero once the perturbation is added). They can
alternatively be drawn per layer from the same Glorot-uniform initializer the
STE baseline uses for its ``QuantDense`` kernels
(``U[-sqrt(6/(fan_in+fan_out)), +sqrt(6/(fan_in+fan_out))]``,
``init="glorot"``) or from a zero-mean Gaussian ``N(0, init_std^2)``
(``init="gaussian"``, the gaussian-paper recipe); bit ``j`` is quantized as
``x_j > 0``.

Two REINFORCE score functions are available (``score``):

- ``score="latent"`` (default): the Gaussian latent score
  ``grad_theta log N(x; theta, sigma^2 I) = (x - theta) / sigma^2 = eps / sigma``,
  so with shaped utilities ``u_i`` the population-mean update is

      theta <- theta + (lr / P) * sum_i u_i * eps_i / sigma

  This is unbiased for the Gaussian-smoothed objective but carries the
  within-orthant variation of ``eps`` as extra variance.

- ``score="bernoulli"``: the exact REINFORCE score of the induced bit policy,
  with ``p_j = Phi(theta_j / sigma)`` and
  ``c_j = phi(theta_j / sigma) / (p_j (1 - p_j))``,

      theta <- theta + (lr / P) * sum_i u_i * (b_ij - p_j) * c_j / sigma

  This has the same expectation as the latent score (the induced bit score is
  its conditional expectation given the bits) but lower variance and needs no
  noise replay at update time. ``c_j`` is evaluated with a stable tail branch
  (``c_j ~ |theta_j| / sigma`` once the tails underflow).

The effective step is independent of the population size. Theta is not
projected by default; pass ``clip_theta=True`` / ``run_ges.py --theta-clip``
to restore the ``[-1, 1]`` STE box. With ``sigma=1`` that box would cap the
induced bit rates at ``p_j <= Phi(1) ~ 0.84`` and forbid commitment, which is
why the default leaves the latent unconstrained. Because the search parameters
are plain continuous coordinates updated by an additive gradient estimate,
optimizer preprocessing (Adam) can be applied exactly like in the
straight-through-estimator pipeline (the ``adam`` option below ports BES's
per-coordinate Adam rule).

The induced distribution over binary vectors is a product of Bernoullis with
rates ``p_j = P(sign(theta_j + eps) = 1) = Phi(theta_j / sigma)`` (erf), i.e.
the same Bernoulli family as BES under a monotone reparameterisation of the
logits; the two algorithms differ in parameterisation, score function, and
convergence dynamics (commitment now appears as ``|theta_j| >> sigma`` growth
instead of logit saturation). With ``score="bernoulli"`` the estimator is the
probit-link analogue of BES's logit REINFORCE score.

Perturbation noise comes either from a pre-generated table of
theta-independent standard normals (``table_rows``; reusable at every theta
since ``eps`` does not depend on ``theta``, circular rows like BES) or from
a streaming sampler (``table_rows=None``). The latent score needs the float
perturbations again at update time, but the ``(P, D)`` noise tensor is never
materialised whole: ``sample()`` and ``update()`` replay the identical
row-chunked noise stream, re-created per generation from a splitmix64-mixed
seed (TF generators cannot snapshot/restore mid-stream, and raw consecutive
seeds produce overlapping philox streams — see ``_noise_seed``). With
``score="bernoulli"`` the update needs only the sampled bits, so no noise
replay occurs. Streaming and table runs are statistically equivalent, not
bit-identical.

With ``antithetic=True`` (default off) each generation consumes
``ceil(P / 2)`` noise rows and pairs each row ``eps`` with ``-eps`` (the pair
mates are ``sign(theta + eps)`` and ``sign(theta - eps)`` — unlike the
Bernoulli case at p = 0.5 these bits are NOT complements in general; the latent
score uses the mirrored score ``-eps``). An odd population appends one
unpaired row; the Bernoulli-score update simply consumes the resulting bits.

Fitness shaping (``shaping``) follows BES: ``"none"`` = raw advantage
(unbiased), ``"standardize"`` = population z-score, ``"rank"`` = centered
ordinal ranks in ``[-0.5, 0.5]``. With ``adam=True`` the population-mean
gradient goes through the same bias-corrected per-coordinate Adam rule as
BES. ``update(lr, grad_chunk=k)`` sub-chunks the population multiply-reduce
so the ``(rows, D)`` float temporaries stay bounded for large populations; it
does NOT change the noise stream when ``score="latent"`` (only the fp
summation order), and the Bernoulli-score path has no noise stream to change.

Diagnostics mirror BES through the induced Bernoulli rates ``p =
Phi(theta / sigma)``: mean per-bit entropy, committed fraction (``p < 0.01``
or ``p > 0.99``), plus a Gaussian-specific ``flip_frac`` — the mean probability
that a perturbation flips the mode bit, ``E[P(sign(theta + eps) != sign(theta))]
= E[Phi(-|theta| / sigma)]``, the sigma-relative commitment measure.

Weights-only: like the locked Bernoulli-paper protocol there are no bias
coordinates; the fitness callable receives ``bias=None``.

Continuous group-scale coordinates (Bonsai g128-style positive weight-block
scales) can ride along: ``num_scale`` extra search coordinates kept in log
space (``s = exp(theta_scale)``, positivity automatic) with their own fixed
perturbation scale ``scale_sigma`` (``None`` falls back to the shared
``sigma``) and learning rate ``scale_lr`` (``None`` falls back to ``lr``).
They are never sign-quantized — each individual carries the continuous
perturbed values — and are always scored with the latent Gaussian score
``eps / sigma`` (even under ``score="bernoulli"``, which only applies to the
quantized bit coordinates). Their noise comes from a dedicated per-generation
generator (stream-split from the bit-noise seed by a domain constant), so the
bit-noise table/stream machinery is untouched; with ``num_scale == 0`` no
scale noise is drawn and legacy runs are unchanged.
"""

import math

import tensorflow as tf

from bes.algs._common import (
    ESCommon, diagnostics_dict, packed_diagnostics, row_chunk_size,
)

_M64 = 0xFFFFFFFFFFFFFFFF
_SQRT2 = 1.4142135623730951
_SQRT2PI = 2.5066282746310002
_SCALE_DOMAIN = 0x2545F4914F6CDD1D


def _noise_seed(base_seed, generation):
    """63-bit splitmix64 mix of (base_seed, generation).

    Streaming mode re-creates the per-generation noise generator from this
    seed in both ``sample()`` and ``update()``. Raw consecutive seeds give
    overlapping philox streams (the seed becomes the counter), so generations
    are decorrelated through this hash before reaching ``from_seed``.
    """
    z = (int(base_seed) + (int(generation) + 1) * 0x9E3779B97F4A7C15) & _M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return ((z ^ (z >> 31)) & _M64) >> 1


def _scale_noise_seed(base_seed, generation):
    """Independent noise seed for the scale coordinates: same splitmix mix on
    a domain-split base seed, so scale and bit streams never overlap."""
    return _noise_seed((int(base_seed) + _SCALE_DOMAIN) & _M64, generation)


class GaussianES(ESCommon):
    """Isotropic Gaussian search distribution over continuous latents with
    sign quantization; REINFORCE (score ``eps / sigma``) population update.
    """

    def __init__(self, num_bits, population_size, sigma=1.0, init_std=1.0,
                 table_rows=1024, antithetic=False, seed=None, shaping="none",
                 adam=False, beta1=0.9, beta2=0.999, eps=1e-8,
                 init="zero", layer_shapes=None, clip_theta=False,
                 score="latent",
                 num_scale=0, scale_init=None, scale_lr=None, scale_sigma=None):
        if sigma <= 0.0:
            raise ValueError("sigma must be positive (shared fixed perturbation scale)")
        if init_std <= 0.0:
            raise ValueError(f"init_std must be positive, got {init_std}")
        if init not in ("glorot", "gaussian", "zero"):
            raise ValueError(f"unknown init: {init}")
        if score not in ("latent", "bernoulli"):
            raise ValueError(f"unknown score: {score}")
        if init == "glorot":
            if layer_shapes is None:
                raise ValueError("layer_shapes is required for init='glorot'")
            shapes = [(int(i), int(o)) for i, o in layer_shapes]
            if any(i <= 0 or o <= 0 for i, o in shapes):
                raise ValueError(f"invalid layer shapes: {shapes}")
            if sum(i * o for i, o in shapes) != int(num_bits):
                raise ValueError(
                    f"layer_shapes {shapes} do not cover num_bits={num_bits}")
        else:
            shapes = None
        if int(num_bits) <= 0:
            raise ValueError(f"num_bits must be positive, got {num_bits}")
        if int(population_size) <= 0:
            raise ValueError(
                f"population_size must be positive, got {population_size}")
        if int(num_scale) < 0:
            raise ValueError(f"num_scale must be non-negative, got {num_scale}")
        if shaping not in ("none", "standardize", "rank"):
            raise ValueError(f"unknown fitness shaping: {shaping}")
        if table_rows is not None and int(table_rows) < 0:
            raise ValueError(f"table_rows must be non-negative, got {table_rows}")
        self.num_bits = int(num_bits)
        self.num_scale = int(num_scale)
        self.population_size = int(population_size)
        self.sigma = float(sigma)
        self.scale_sigma = self.sigma if scale_sigma is None else float(scale_sigma)
        self.init_std = float(init_std)
        self.init = str(init)
        self.layer_shapes = shapes
        self.clip_theta = bool(clip_theta)
        self.score = str(score)
        self.antithetic = bool(antithetic)
        self.shaping = str(shaping)
        self.scale_lr = None if scale_lr is None else float(scale_lr)
        self.adam = bool(adam)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self._adam_t = 0
        self.table_rows = None if not table_rows else int(table_rows)
        self._base_seed = 0 if seed is None else int(seed)
        self._gen = tf.random.Generator.from_seed(self._base_seed)
        theta0 = self._initial_theta()
        if self.clip_theta:
            theta0 = tf.clip_by_value(theta0, -1.0, 1.0)
        self.theta = tf.Variable(theta0, trainable=False)
        if scale_init is None:
            scale_init = tf.zeros([self.num_scale], tf.float32)
        self.theta_scale = tf.Variable(tf.cast(scale_init, tf.float32), trainable=False)
        self._table = (
            None if self.table_rows is None
            else self._gen.normal([self.table_rows, self.num_bits], stddev=1.0)
        )
        self._rows_used = 0
        self._noise_idx = None   # table mode: circular row indices of the current generation
        self._generation = 0
        # adaptive streaming row-chunk: bounds each (rows, D) float noise chunk
        # to ~1 GB/3 for wide nets (same rule as BES)
        self._stream_chunk = row_chunk_size(self.num_bits)
        self._m = tf.Variable(tf.zeros([self.num_bits], tf.float32), trainable=False)
        self._v = tf.Variable(tf.zeros([self.num_bits], tf.float32), trainable=False)
        self._m_scale = tf.Variable(tf.zeros([self.num_scale], tf.float32), trainable=False)
        self._v_scale = tf.Variable(tf.zeros([self.num_scale], tf.float32), trainable=False)
        self.population = None
        self.scale = tf.zeros([self.population_size, self.num_scale], tf.float32)
        self._scale_eps = None
        self.fitness = None

    def _initial_theta(self):
        """Flat latent init: zero, global Gaussian, or per-layer Glorot-uniform."""
        if self.init == "zero":
            return tf.zeros([self.num_bits], tf.float32)
        if self.init == "gaussian":
            return self._gen.normal([self.num_bits], stddev=self.init_std)
        parts = []
        for fan_in, fan_out in self.layer_shapes:
            limit = math.sqrt(6.0 / (fan_in + fan_out))
            parts.append(tf.reshape(
                self._gen.uniform([fan_in, fan_out],
                                  minval=-limit, maxval=limit),
                [-1]))
        return tf.concat(parts, axis=0)

    def probs(self):
        """Induced per-bit Bernoulli rates: P(sign(theta_j + eps) = 1) = Phi(theta_j / sigma)."""
        return 0.5 * (1.0 + tf.math.erf(self.theta / (self.sigma * _SQRT2)))

    def _bernoulli_terms(self):
        """Stable (p1, p0, c) for the induced-bit score.

        ``p1 = P(bit=1)``, ``p0 = P(bit=0)`` and
        ``c = phi(a) / (p1*p0)`` with ``a = theta / sigma``. The tails are
        evaluated with ``erfc`` so the product ``p1*p0`` does not lose the
        small probability to cancellation; once that product underflows,
        ``c ~ |a|`` is the leading asymptotic.
        """
        a = self.theta / self.sigma
        p1 = 0.5 * tf.math.erfc(-a / _SQRT2)
        p0 = 0.5 * tf.math.erfc(a / _SQRT2)
        phi = tf.exp(-0.5 * a * a) / _SQRT2PI
        tail = p1 * p0
        c = tf.where(tail > 1e-12, phi / tf.maximum(tail, 1e-30), tf.abs(a))
        return p1, p0, c

    def _noise_shape(self):
        """(paired_rows, extra_rows) noise rows of the current generation.

        Each paired noise row generates a ``+eps`` / ``-eps`` individual pair,
        so ``P // 2`` rows cover ``2 * (P // 2)`` individuals and the odd
        tail row covers the remaining one (ceil(P/2) rows total, matching
        BES's antithetic consumption).
        """
        if self.antithetic:
            return self.population_size // 2, self.population_size % 2
        return self.population_size, 0

    def rows_per_generation(self):
        """Noise rows consumed per generation (antithetic pairs halve it)."""
        pair_rows, extra = self._noise_shape()
        return pair_rows + extra

    def _eps_chunks(self, pair_rows, extra):
        """Yield (eps_chunk, paired) rows of standard normals for the current
        generation, in the exact order both ``sample()`` and ``update()``
        replay.

        Table mode gathers circular blocks of the pre-generated table (the
        consumed row indices were stored by ``sample()``); streaming mode
        re-creates the per-generation generator from the mixed seed. Paired
        rows only occur under ``antithetic`` (each yields a ``+eps`` and a
        ``-eps`` population half); unpaired rows (non-antithetic, or the odd
        antithetic tail) yield a single ``+eps`` half.
        """
        if self._table is not None:
            idx = self._noise_idx
            pos = 0
            for i in range(0, pair_rows, self._stream_chunk):
                k = min(self._stream_chunk, pair_rows - i)
                yield tf.gather(self._table, idx[pos:pos + k]), self.antithetic
                pos += k
            if extra:
                yield tf.gather(self._table, idx[pos:pos + extra]), False
        else:
            gen = tf.random.Generator.from_seed(
                _noise_seed(self._base_seed, self._generation))
            for i in range(0, pair_rows, self._stream_chunk):
                k = min(self._stream_chunk, pair_rows - i)
                yield gen.normal([k, self.num_bits], stddev=1.0), self.antithetic
            if extra:
                yield gen.normal([extra, self.num_bits], stddev=1.0), False

    def _sample_scale(self):
        """(P, D_s) continuous log-scale values for the current generation.

        Perturbs ``theta_scale`` with ``scale_sigma``-scaled normals from a
        dedicated per-generation generator (independent of the bit-noise
        stream). Antithetic pairs mirror the perturbation around the mean
        (``s <- 2 * theta_scale - s``). Also stores the per-individual
        perturbations on ``self._scale_eps`` for the latent-score update.
        """
        p, d = self.population_size, self.num_scale
        gen = tf.random.Generator.from_seed(
            _scale_noise_seed(self._base_seed, self._generation))
        if self.antithetic:
            k = p // 2
            eps = gen.normal([k, d], stddev=self.scale_sigma)
            parts = [self.theta_scale + eps, self.theta_scale - eps]
            eps_parts = [eps, -eps]
            if p % 2:
                tail = gen.normal([1, d], stddev=self.scale_sigma)
                parts.append(self.theta_scale + tail)
                eps_parts.append(tail)
            self._scale_eps = tf.concat(eps_parts, axis=0)[:p]
            return tf.concat(parts, axis=0)[:p]
        eps = gen.normal([p, d], stddev=self.scale_sigma)
        self._scale_eps = eps
        return self.theta_scale + eps

    def sample(self):
        """Resample the population: (P, D) bool, bit = (theta + sigma*eps) > 0."""
        pair_rows, extra = self._noise_shape()
        self._generation += 1
        theta = self.theta[None, :]
        if self._table is not None:
            start = self._rows_used % self.table_rows
            self._rows_used += pair_rows + extra
            self._noise_idx = tf.range(
                start, start + pair_rows + extra) % self.table_rows
        parts = []
        for eps, paired in self._eps_chunks(pair_rows, extra):
            e = self.sigma * eps
            if paired:
                parts.append((theta + e) > 0.0)
                parts.append((theta - e) > 0.0)
            else:
                parts.append((theta + e) > 0.0)
        self.population = tf.concat(parts, axis=0) if len(parts) > 1 else parts[0]
        if self.num_scale > 0:
            self.scale = self._sample_scale()
        return self.population

    def evaluate(self, fitness_fn):
        self.fitness = fitness_fn(self.population, None, self.scale)

    def _reduce(self, u, mat, grad_chunk):
        """sum_i u_i * mat_i over the rows of one noise chunk."""
        m = int(mat.shape[0])
        if grad_chunk is None or grad_chunk >= m:
            return tf.reduce_sum(u[:, None] * mat, axis=0)
        parts = []
        for i in range(0, m, grad_chunk):
            j = min(i + grad_chunk, m)
            parts.append(tf.reduce_sum(u[i:j, None] * mat[i:j], axis=0))
        return tf.add_n(parts)

    def _reduce_bits(self, u, grad_chunk):
        """sum_i u_i * bits_i over the population, casting chunks only.

        The Bernoulli-score update needs the boolean population as floats;
        casting all ``(P, D)`` bits at once would defeat the memory lever for
        wide nets, so this mirrors ``_reduce``'s row chunking.
        """
        p = int(self.population.shape[0])
        chunk = self._stream_chunk if grad_chunk is None else int(grad_chunk)
        if chunk >= p:
            x = tf.cast(self.population, tf.float32)
            return tf.reduce_sum(u[:, None] * x, axis=0)
        parts = []
        for i in range(0, p, chunk):
            j = min(i + chunk, p)
            x = tf.cast(self.population[i:j], tf.float32)
            parts.append(tf.reduce_sum(u[i:j, None] * x, axis=0))
        return tf.add_n(parts)

    def update(self, lr, grad_chunk=None):
        """REINFORCE step from the configured score, then optional clip.

        ``score="latent"`` replays the current generation's noise stream
        chunk-by-chunk (see ``_eps_chunks``) and applies
        ``theta += (lr / P) sum_i u_i * eps_i / sigma``. ``score="bernoulli"``
        uses the sampled bits only,
        ``theta += (lr / P) sum_i u_i * (b_i - p) * c / sigma``, and never
        touches the noise stream. The ``(P, D)`` float tensors stay bounded in
        both paths. Scale coordinates (``num_scale > 0``) always take the
        latent score from the stored per-individual perturbations and step
        with ``scale_lr`` (default: ``lr``). Must be called after ``sample()``
        and ``evaluate()``.
        """
        u = self._utility()
        if self.score == "bernoulli":
            p1, p0, c = self._bernoulli_terms()
            sum_pos = self._reduce_bits(u, grad_chunk)
            sum_neg = tf.reduce_sum(u) - sum_pos
            grad = c * (p0 * sum_pos - p1 * sum_neg) / (
                self.sigma * self.population_size)
        else:
            pair_rows, extra = self._noise_shape()
            parts = []
            pos = 0
            for eps, paired in self._eps_chunks(pair_rows, extra):
                k = int(eps.shape[0])
                if paired:
                    # population order per chunk: +eps half then -eps half
                    parts.append(self._reduce(u[pos:pos + k], eps, grad_chunk)
                                 + self._reduce(u[pos + k:pos + 2 * k], -eps, grad_chunk))
                    pos += 2 * k
                else:
                    parts.append(self._reduce(u[pos:pos + k], eps, grad_chunk))
                    pos += k
            grad = tf.add_n(parts) / (self.sigma * self.population_size)
        step_scale = lr if self.scale_lr is None else self.scale_lr
        if self.num_scale > 0 and self.scale_sigma > 0.0:
            # scale coordinates always use the latent Gaussian score
            grad_scale = tf.reduce_sum(
                u[:, None] * self._scale_eps, axis=0
            ) / (self.scale_sigma * self.population_size)
        else:
            grad_scale = None
        if self.adam:
            self._adam_t += 1
            self._adam_step(self.theta, grad, self._m, self._v, lr)
            if grad_scale is not None:
                self._adam_step(self.theta_scale, grad_scale,
                                self._m_scale, self._v_scale, step_scale)
        else:
            self.theta.assign_add(tf.cast(lr, tf.float32) * grad)
            if grad_scale is not None:
                self.theta_scale.assign_add(
                    tf.cast(step_scale, tf.float32) * grad_scale)
        if self.clip_theta:
            self.theta.assign(tf.clip_by_value(self.theta, -1.0, 1.0))

    def _flip(self):
        """Mean perturbation flip probability ``E[Phi(-|theta| / sigma)]``."""
        return 0.5 * tf.math.erfc(tf.abs(self.theta) / (self.sigma * _SQRT2))

    def mode_bits(self):
        """Most probable individual under the induced Bernoulli rates: (D,) bool."""
        return self.theta > 0.0

    def mode_scale(self):
        """Current learned group-scale estimate for the mode individual: (D_s,) float32."""
        return tf.exp(self.theta_scale)

    def diagnostics(self, layer_sizes=None):
        """Entropy/commitment/flip stats of the induced Bernoulli rates."""
        return diagnostics_dict(self.probs(), self.theta, extra=self._flip(),
                                layer_sizes=layer_sizes)

    def diagnostics_packed(self, layer_sizes=None):
        """Packed diagnostics tensor (see ``bes.algs._common.packed_diagnostics``)."""
        return packed_diagnostics(self.probs(), self.theta, self.fitness,
                                  extra=self._flip(), layer_sizes=layer_sizes)
