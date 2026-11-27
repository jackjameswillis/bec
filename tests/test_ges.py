"""Unit tests for the Gaussian (sign-quantized) ES.

Checks:

1. determinism: identical configuration yields identical populations, both
   in table and streaming mode;
2. known-noise parity: with an injected standard-normal table the population
   and the REINFORCE update match a hand-rolled numpy reference exactly,
   across several generations with circular table wraparound (antithetic
   pairing, odd-population tail, mirrored score -eps);
3. streaming re-draw consistency: the update replays the same noise stream
   the sample consumed (rebuilt independently in the test from the
   per-generation mixed seed);
4. REINFORCE score unbiasedness for a linear fitness against the closed-form
   gradient of J(theta) = sum_j a_j (2 Phi(theta_j / sigma) - 1);
5. shaping utilities identical to BES on the same fitness vector;
6. grad_chunk parity (fp summation order only, noise stream unchanged);
7. diagnostics at theta = 0: entropy 1 bit, flip probability 0.5, committed
   fraction 0;
8. opt-in theta clipping to [-1, 1] at init and after each update (raw and
   Adam paths), with unclipped behavior as the default;
9. exact Bernoulli-score update parity against a hand-rolled reference,
   including committed tails and no noise replay.
"""

import math
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bes.algs.es import BES
from bes.algs.ges import GaussianES, _noise_seed


def gaussian_es(*args, **kwargs):
    """GaussianES with the gaussian-paper N(0, init_std^2) init."""
    kwargs.setdefault("init", "gaussian")
    return GaussianES(*args, **kwargs)


def inject_table(es, table, theta_vals):
    """Replace the generated noise table / theta with known values."""
    es._table = tf.constant(table)
    es._rows_used = 0
    es.theta.assign(tf.constant(theta_vals, tf.float32))
    return es


def numpy_reference(theta, sigma, table, start, pair_rows, extra,
                    antithetic, fitness, lr):
    """Hand-rolled population + REINFORCE update for one generation.

    Mirrors the chunk layout of GaussianES: paired chunks contribute
    ``u_plus @ eps + u_minus @ (-eps)`` with the ``+eps`` half first.
    """
    t = table.shape[0]
    idx = np.arange(start, start + pair_rows + extra) % t
    rows = table[idx]
    k = pair_rows
    e = sigma * rows[:k]
    parts = [(theta[None] + e) > 0.0, (theta[None] - e) > 0.0]
    u = fitness - fitness.mean()
    grad = u[:k] @ rows[:k]
    if antithetic:
        grad = grad + u[k:2 * k] @ (-rows[:k])
        if extra:
            parts.append((theta[None] + sigma * rows[k:k + extra]) > 0.0)
            grad = grad + u[2 * k:2 * k + extra] @ rows[k:k + extra]
    pop = np.concatenate(parts, axis=0)
    pop_size = (2 * k + extra) if antithetic else k
    updated = theta + np.float32(lr) * grad / (sigma * pop_size)
    return pop, updated


def main():
    d, t = 8, 16

    # 1. determinism (table mode and streaming mode)
    def pops(es, n):
        return [es.sample().numpy() for _ in range(n)]

    table_runs = pops(gaussian_es(d, 4, sigma=0.7, table_rows=t, seed=0), 5)
    again = pops(gaussian_es(d, 4, sigma=0.7, table_rows=t, seed=0), 5)
    assert all(np.array_equal(a, b) for a, b in zip(table_runs, again))
    stream = pops(gaussian_es(d, 4, sigma=0.7, table_rows=None, seed=0), 5)
    stream2 = pops(gaussian_es(d, 4, sigma=0.7, table_rows=None, seed=0), 5)
    assert all(np.array_equal(a, b) for a, b in zip(stream, stream2))

    # 1b. antithetic: population rows are sign(theta +/- sigma*eps) pairs,
    #     odd population adds one unpaired tail row
    es = gaussian_es(d, 5, sigma=0.7, table_rows=t, antithetic=True, seed=0)
    pop = es.sample().numpy()
    assert pop.shape == (5, d)
    theta = es.theta.numpy()
    np.testing.assert_array_equal(pop[:2], (theta + 0.7 * es._table.numpy()[:2]) > 0)
    np.testing.assert_array_equal(pop[2:4], (theta - 0.7 * es._table.numpy()[:2]) > 0)

    # 2. known-noise parity over 4 generations with wraparound
    rng = np.random.default_rng(1)
    table = rng.standard_normal((t, d)).astype(np.float32)
    theta0 = rng.standard_normal(d).astype(np.float32)
    lr, sigma = 0.5, 0.7
    es = inject_table(gaussian_es(d, 10, sigma=sigma, table_rows=t,
                                 antithetic=True, seed=0), table, theta0)
    ref_theta = theta0.copy()
    rows_used = 0
    for gen in range(4):
        es.sample()
        pop = es.population.numpy()
        fitness = pop.astype(np.float32) @ rng.standard_normal(d).astype(np.float32)
        es.fitness = tf.constant(fitness)
        es.update(lr)
        ref_pop, ref_theta = numpy_reference(
            ref_theta, sigma, table, rows_used, 10 // 2, 10 % 2, True,
            fitness, lr)
        rows_used += es.rows_per_generation()
        np.testing.assert_array_equal(pop, ref_pop)
        np.testing.assert_allclose(es.theta.numpy(), ref_theta, rtol=1e-5, atol=1e-6)

    # 2b. non-antithetic single-chunk parity (odd population, no extra row)
    es = inject_table(gaussian_es(d, 7, sigma=sigma, table_rows=t, seed=0),
                      table, theta0)
    es.sample()
    fitness = rng.standard_normal(7).astype(np.float32)
    es.fitness = tf.constant(fitness)
    es.update(2.0 * lr)
    _, ref_theta = numpy_reference(theta0, sigma, table, 0, 7, 0, False,
                                   fitness, 2.0 * lr)
    np.testing.assert_allclose(es.theta.numpy(), ref_theta, rtol=1e-5, atol=1e-6)

    # 3. streaming re-draw consistency: rebuild the noise independently
    d3, p3, sigma3, seed3 = 8, 5, 0.7, 3
    es = gaussian_es(d3, p3, sigma=sigma3, table_rows=None, antithetic=True,
                    seed=seed3)
    theta = es.theta.numpy()
    es.sample()
    gen = tf.random.Generator.from_seed(_noise_seed(seed3, 1))
    eps_pair = gen.normal([p3 // 2, d3], stddev=1.0).numpy()
    eps_extra = gen.normal([1, d3], stddev=1.0).numpy()
    ref_pop = np.concatenate([
        (theta + sigma3 * eps_pair) > 0.0,
        (theta - sigma3 * eps_pair) > 0.0,
        (theta + sigma3 * eps_extra) > 0.0,
    ])
    np.testing.assert_array_equal(es.population.numpy(), ref_pop)
    fitness = ref_pop.astype(np.float32) @ rng.standard_normal(d3).astype(np.float32)
    es.fitness = tf.constant(fitness)
    es.update(0.5)
    u = fitness - fitness.mean()
    grad = (u[:2] @ eps_pair + u[2:4] @ (-eps_pair) + u[4:5] @ eps_extra) / sigma3
    np.testing.assert_allclose(
        es.theta.numpy(), theta + np.float32(0.5) * grad / p3,
        rtol=1e-5, atol=1e-6)

    # 4. score unbiasedness on a linear fitness: E[f * eps_j / sigma]
    #    == d/dtheta_j sum_i a_i (2 Phi(theta_i / sigma) - 1) = a_j 2 phi(theta_j/sigma) / sigma
    d4, p4, sigma4 = 3, 200_000, 1.0
    a = np.array([1.0, -2.0, 0.5], np.float32)
    theta4 = np.array([0.5, -1.0, 2.0], np.float32)
    es = inject_table(gaussian_es(d4, p4, sigma=sigma4, table_rows=p4, seed=0),
                      rng.standard_normal((p4, d4)).astype(np.float32), theta4)
    es.sample()

    def fitness_fn(bits, bias, scales=None):
        z = 2.0 * tf.cast(bits, tf.float32) - 1.0
        return tf.reduce_sum(z * a, axis=1)

    es.evaluate(fitness_fn)
    f = es.fitness.numpy()
    est = (f[:, None] * es._table.numpy()).mean(axis=0) / sigma4
    phi = np.exp(-0.5 * (theta4 / sigma4) ** 2) / np.sqrt(2.0 * np.pi)
    exact = a * 2.0 * phi / sigma4
    np.testing.assert_allclose(est, exact, rtol=0.05, atol=0.02)

    # 5. shaping utilities identical to BES
    f5 = rng.normal(size=17).astype(np.float32)
    for shaping in ("none", "standardize", "rank"):
        ges = gaussian_es(4, 17, shaping=shaping, table_rows=None)
        bes = BES(4, 17, shaping=shaping, table_rows=None)
        ges.fitness = tf.constant(f5)
        bes.fitness = tf.constant(f5)
        np.testing.assert_allclose(
            ges._utility().numpy(), bes._utility().numpy(), rtol=1e-6, atol=1e-6)
    ges = gaussian_es(4, 17, shaping="rank", table_rows=None)
    ges.fitness = tf.ones([17])
    np.testing.assert_allclose(
        ges._utility().numpy(), np.arange(17) / 16.0 - 0.5, atol=1e-6)

    # 6. grad_chunk parity (fp summation order only)
    table6 = rng.standard_normal((64, 32)).astype(np.float32)
    theta6 = rng.standard_normal(32).astype(np.float32)
    es_a = inject_table(gaussian_es(32, 20, sigma=0.7, table_rows=64,
                                   antithetic=True, seed=0), table6, theta6)
    es_b = inject_table(gaussian_es(32, 20, sigma=0.7, table_rows=64,
                                   antithetic=True, seed=0), table6, theta6)
    f6 = rng.standard_normal(20).astype(np.float32)
    es_a.sample()
    es_b.sample()
    es_a.fitness = tf.constant(f6)
    es_b.fitness = tf.constant(f6)
    es_a.update(0.3)
    es_b.update(0.3, grad_chunk=3)
    np.testing.assert_allclose(es_a.theta.numpy(), es_b.theta.numpy(),
                               rtol=1e-5, atol=1e-6)

    # 7. diagnostics at theta = 0
    es = gaussian_es(8, 4, sigma=1.0, table_rows=None, seed=0)
    es.theta.assign(tf.zeros([8]))
    diag = es.diagnostics()
    assert abs(diag["entropy_bits"] - 1.0) < 1e-6
    assert diag["committed_frac"] == 0.0
    assert abs(diag["flip_frac"] - 0.5) < 1e-6

    # 8. table_rows=0 disables the table; invalid inputs are rejected
    es = gaussian_es(8, 4, sigma=1.0, table_rows=0, seed=0)
    assert es.table_rows is None
    assert es.sample().shape == (4, 8)
    for kwargs in (dict(sigma=0.0), dict(init_std=0.0), dict(table_rows=-1),
                   dict(init="bogus"), dict(score="bogus")):
        try:
            gaussian_es(8, 4, **kwargs)
            raise AssertionError(f"accepted {kwargs}")
        except ValueError:
            pass
    for kwargs in (dict(init="glorot"), dict(init="glorot",
                                             layer_shapes=[(4, 4)])):
        try:
            GaussianES(8, 4, **kwargs)
            raise AssertionError(f"accepted {kwargs}")
        except ValueError:
            pass

    # 9. theta clipping is opt-in, and when enabled clamps init and updates
    es = gaussian_es(8, 4, init_std=10.0, table_rows=None, seed=0)
    assert np.abs(es.theta.numpy()).max() > 1.0
    es = gaussian_es(64, 4, init_std=10.0, table_rows=None, seed=0,
                     clip_theta=True)
    theta9 = es.theta.numpy()
    assert np.all(theta9 <= 1.0) and np.all(theta9 >= -1.0)
    assert np.any(np.abs(theta9) == 1.0)

    f9 = np.linspace(-1.0, 1.0, 7).astype(np.float32)
    for adam in (False, True):
        es = inject_table(gaussian_es(d, 7, sigma=sigma, table_rows=t,
                                     adam=adam, seed=0, clip_theta=True),
                          table, np.full(d, 0.5, np.float32))
        es.sample()
        es.fitness = tf.constant(f9)
        es.update(100.0)
        theta9 = es.theta.numpy()
        assert np.all(theta9 <= 1.0) and np.all(theta9 >= -1.0), theta9
        assert np.any(np.abs(theta9) >= 1.0 - 1e-6), theta9

    # 10. glorot init: reproducible per-layer uniform bounds matching the
    #     STE QuantDense kernels (U[-sqrt(6/(fan_in+fan_out)), +limit])
    shapes10 = [(6, 4), (4, 2)]
    d10 = sum(i * o for i, o in shapes10)
    a = GaussianES(d10, 4, table_rows=None, init="glorot",
                   layer_shapes=shapes10, seed=0)
    b = GaussianES(d10, 4, table_rows=None, init="glorot",
                   layer_shapes=shapes10, seed=0)
    np.testing.assert_array_equal(a.theta.numpy(), b.theta.numpy())
    theta10 = a.theta.numpy()
    offset = 0
    for fan_in, fan_out in shapes10:
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        size = fan_in * fan_out
        block = theta10[offset:offset + size]
        assert block.size == size
        assert np.all(np.abs(block) <= limit + 1e-7), (block.max(), limit)
        offset += size
    assert offset == d10

    # 11. zero init: all latents at zero (fair-coin bits once perturbed)
    es = GaussianES(8, 4, sigma=0.7, table_rows=None, init="zero", seed=0)
    np.testing.assert_array_equal(es.theta.numpy(), np.zeros(8))
    assert es.sample().shape == (4, 8)

    # 12. clip_theta=False is the default and leaves latents unprojected
    es = gaussian_es(64, 4, init="gaussian", init_std=10.0, table_rows=None,
                    seed=0)
    assert np.abs(es.theta.numpy()).max() > 1.0
    es = inject_table(GaussianES(d, 7, sigma=sigma, table_rows=t, seed=0,
                                 init="zero", clip_theta=False),
                      table, np.full(d, 0.5, np.float32))
    es.sample()
    es.fitness = tf.constant(f9)
    es.update(100.0)
    assert np.abs(es.theta.numpy()).max() > 1.0

    # 13. bernoulli score: update matches the exact induced-bit score and does
    #     not replay the Gaussian noise stream (incl. committed tails)
    d13, p13, sigma13, lr13 = 6, 10, 0.7, 0.4
    table13 = rng.standard_normal((t, d13)).astype(np.float32)
    theta13 = np.array([-10.0, -2.0, -0.5, 0.0, 0.5, 10.0], np.float32)
    es = inject_table(gaussian_es(d13, p13, sigma=sigma13, table_rows=t,
                                  init="zero", score="bernoulli", seed=0),
                      table13, theta13)
    es.sample()
    bits = es.population.numpy().astype(np.float32)
    fitness13 = rng.standard_normal(p13).astype(np.float32)
    es.fitness = tf.constant(fitness13)
    es._eps_chunks = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("bernoulli score replayed the noise stream"))
    es.update(lr13)

    a = theta13.astype(np.float64) / sigma13
    p1 = np.array([0.5 * math.erfc(-x / math.sqrt(2.0)) for x in a])
    p0 = np.array([0.5 * math.erfc(x / math.sqrt(2.0)) for x in a])
    phi = np.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi)
    c = np.where(p1 * p0 > 1e-12, phi / np.maximum(p1 * p0, 1e-30),
                 np.abs(a))
    u13 = fitness13 - fitness13.mean()
    sum_pos = u13 @ bits
    sum_neg = u13.sum() - sum_pos
    grad13 = c * (p0 * sum_pos - p1 * sum_neg) / (sigma13 * p13)
    np.testing.assert_allclose(es.theta.numpy(), theta13 + lr13 * grad13,
                               rtol=1e-5, atol=1e-6)

    es_chunk = inject_table(gaussian_es(d13, p13, sigma=sigma13, table_rows=t,
                                        init="zero", score="bernoulli", seed=0),
                            table13, theta13)
    es_chunk.sample()
    es_chunk.fitness = tf.constant(fitness13)
    es_chunk.update(lr13, grad_chunk=3)
    np.testing.assert_allclose(es_chunk.theta.numpy(), es.theta.numpy(),
                               rtol=1e-5, atol=1e-6)

    print("test_ges: all checks passed")


if __name__ == "__main__":
    main()
