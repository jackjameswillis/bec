"""Unit tests for the MicrobialGA ring pairing and tournament operators.

Checks:

1. pairing: perfect matching (every index appears exactly once, no self
   pairs), partner containment inside each other's ring deme window, the
   deme=2 adjacent special case, determinism under a fixed seed, and the
   odd-population / tiny-deme value errors;
2. tournament semantics: winners keep their exact rows, losers get the
   winner's genome under crossrate=1, keep their genome under crossrate=0,
   and get every bit flipped under mutation_rate=1; winner rows never change;
3. seeded runs reproduce identical populations (and different seeds differ);
4. toy selection: on deterministic count-of-ones fitness the population best
   never decreases and reaches the optimum within 300 generations;
5. group-scale coordinates: evaluation receives them, losers copy/mutate them
   under the scale crossover/mutation rates, and winners are untouched;
6. frozen bias mode: biases stay exactly fixed under crossover and noise;
7. p_init sets the initial bit frequency and validates to (0, 1);
8. population-mean diagnostics and validation-selected best-so-far tracking;
9. state-dict round-trip restores population, best-so-far, and RNG streams.
"""

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bes import mlp
from bes.algs.mga import MicrobialGA


def check_pairing(pairs, pop, deme):
    assert pairs.shape == (pop // 2, 2)
    assert np.all(pairs[:, 0] < pairs[:, 1])
    seen = set()
    for a, b in pairs:
        assert a != b
        for idx in (a, b):
            assert idx not in seen, f"index {idx} paired twice"
            seen.add(idx)
    assert len(seen) == pop
    if deme == 2:
        for a, b in pairs:
            assert (b - a) % pop == 1 or (a - b) % pop == 1
    else:
        d = deme if deme < pop else pop
        for a, b in pairs:
            assert ((b - a) % pop <= d - 1) or ((a - b) % pop <= d - 1), (a, b)


def main():
    pop, d_bits, d_bias = 8, 16, 2

    # 1. pairing validity across deme sizes
    for deme in (2, 3, 5, pop):
        mga = MicrobialGA(d_bits, pop, deme_size=deme, seed=0)
        check_pairing(mga.pair(), pop, deme)
    # deme=2 partner is an exact ring neighbour for every generation
    mga = MicrobialGA(d_bits, pop, deme_size=2, seed=1)
    for _ in range(5):
        check_pairing(mga.pair(), pop, 2)
    # determinism / seed separation
    ga_a = MicrobialGA(d_bits, pop, deme_size=3, seed=5)
    ga_b = MicrobialGA(d_bits, pop, deme_size=3, seed=5)
    ga_c = MicrobialGA(d_bits, pop, deme_size=3, seed=6)
    pairs_a, pairs_b, pairs_c = [], [], []
    for _ in range(3):
        pairs_a.append(ga_a.pair())
        pairs_b.append(ga_b.pair())
        pairs_c.append(ga_c.pair())
    assert all(np.array_equal(x, y) for x, y in zip(pairs_a, pairs_b))
    assert not all(np.array_equal(x, y) for x, y in zip(pairs_a, pairs_c))
    # value errors
    try:
        MicrobialGA(d_bits, pop + 1, seed=0)
        raise AssertionError("odd population accepted")
    except ValueError:
        pass
    try:
        MicrobialGA(d_bits, pop, deme_size=1, seed=0)
        raise AssertionError("deme_size < 2 accepted")
    except ValueError:
        pass

    # 2. tournament semantics with hand-set fitness
    fitness = tf.constant([1.0, 3.0, 2.0, 0.0])

    def winners_of(mga):
        res = []
        for a, b in mga.pairs:
            res.append(a if mga.fitness.numpy()[a] >= mga.fitness.numpy()[b] else b)
        return np.array(res, dtype=int)

    def run_tournament(crossrate, mutation_rate, bias_std, deme=pop,
                       num_scale=0, scale_init=None, scale_std=0.0,
                       scale_crossrate=None, bias_mode="evolve"):
        mga = MicrobialGA(d_bits, len(fitness), num_bias=d_bias, deme_size=deme,
                          crossrate=crossrate, mutation_rate=mutation_rate,
                          bias_std=bias_std, bias_mode=bias_mode, seed=11,
                          num_scale=num_scale, scale_init=scale_init,
                          scale_std=scale_std,
                          scale_crossrate=scale_crossrate)
        if num_scale > 0:
            distinct = np.arange(len(fitness) * num_scale, dtype=np.float32)
            mga.scale = tf.reshape(distinct * 0.1, (len(fitness), num_scale))
        mga.pair()
        mga.fitness = fitness
        before_bits = mga.population.numpy().copy()
        before_bias = mga.bias.numpy().copy()
        before_scale = mga.scale.numpy().copy()
        mga.tournaments()
        return mga, before_bits, before_bias, before_scale

    # 2a. crossrate=1, no mutation: loser becomes the winner's genome
    mga, before_bits, before_bias, _ = run_tournament(1.0, 0.0, 0.0)
    winners = winners_of(mga)
    losers = np.array(list(set(range(len(fitness))) - set(winners)), dtype=int)
    after_bits = mga.population.numpy()
    after_bias = mga.bias.numpy()
    np.testing.assert_array_equal(after_bits[winners], before_bits[winners])
    np.testing.assert_array_equal(after_bias[winners], before_bias[winners])
    for w, l in zip(winners, losers):
        np.testing.assert_array_equal(after_bits[l], before_bits[w])
        np.testing.assert_array_equal(after_bias[l], before_bias[w])
    assert np.array_equal(mga.best_bits().numpy(), before_bits[winners[1]])

    # 2a2. tied fitness: the first argmax row can be the loser of its pair, so
    # best_* must report the pre-tournament snapshot, not the overwritten row.
    tie = MicrobialGA(d_bits, 4, num_bias=d_bias, num_scale=1,
                      crossrate=1.0, mutation_rate=0.0, seed=11)
    tie.pairs = np.array([[2, 1], [0, 3]], dtype=np.int64)
    tie.fitness = tf.constant([0.0, 2.0, 2.0, 0.0])
    tie.bias = tf.reshape(tf.range(4 * d_bias, dtype=tf.float32),
                          (4, d_bias))
    tie.scale = tf.reshape(tf.range(4, dtype=tf.float32), (4, 1))
    tie_before_bits = tie.population.numpy().copy()
    tie_before_bias = tie.bias.numpy().copy()
    tie_before_scale = tie.scale.numpy().copy()
    assert int(np.argmax(tie.fitness.numpy())) == 1
    tie.tournaments()
    assert not np.array_equal(tie.population.numpy()[1], tie_before_bits[1])
    np.testing.assert_array_equal(tie.best_bits().numpy(), tie_before_bits[1])
    np.testing.assert_array_equal(tie.best_bias().numpy(), tie_before_bias[1])
    np.testing.assert_array_equal(tie.best_scale().numpy(), tie_before_scale[1])
    assert int(tie.best_index()) == 1

    # 2b. crossrate=0, no mutation: genomes unchanged, loser biases get noise
    mga, before_bits, before_bias, _ = run_tournament(0.0, 0.0, 1.0)
    winners = winners_of(mga)
    losers = np.array(list(set(range(len(fitness))) - set(winners)), dtype=int)
    after_bits = mga.population.numpy()
    after_bias = mga.bias.numpy()
    np.testing.assert_array_equal(after_bits[winners], before_bits[winners])
    np.testing.assert_array_equal(after_bits[losers], before_bits[losers])
    np.testing.assert_array_equal(after_bias[winners], before_bias[winners])
    assert np.any(after_bias[losers] != before_bias[losers])
    assert np.all(np.isfinite(after_bias))

    # 2c. mutation_rate=1 flips every loser bit; winners untouched
    mga, before_bits, before_bias, _ = run_tournament(0.0, 1.0, 0.0)
    winners = winners_of(mga)
    losers = np.array(list(set(range(len(fitness))) - set(winners)), dtype=int)
    after_bits = mga.population.numpy()
    np.testing.assert_array_equal(after_bits[winners], before_bits[winners])
    np.testing.assert_array_equal(after_bits[losers], ~before_bits[losers])
    np.testing.assert_array_equal(mga.bias.numpy(), before_bias)

    # 2c2. frozen bias mode: neither crossover nor noise touches biases
    mga = MicrobialGA(d_bits, len(fitness), num_bias=d_bias, deme_size=pop,
                      crossrate=1.0, mutation_rate=0.0, bias_std=1.0,
                      bias_mode="frozen", seed=11)
    distinct_bias = tf.reshape(
        tf.range(len(fitness) * d_bias, dtype=tf.float32), (len(fitness), d_bias))
    mga.bias = distinct_bias
    mga.pair()
    mga.fitness = fitness
    before_bits = mga.population.numpy().copy()
    before_bias = mga.bias.numpy().copy()
    mga.tournaments()
    np.testing.assert_array_equal(mga.bias.numpy(), before_bias)
    winners = winners_of(mga)
    losers = np.array(list(set(range(len(fitness))) - set(winners)), dtype=int)
    for w, l in zip(winners, losers):
        np.testing.assert_array_equal(mga.population.numpy()[l], before_bits[w])

    # 2d. group scales: evaluation sees them; clone copies, noise perturbs
    d_scale = 3
    scale_init = tf.constant([0.1, -0.2, 0.3], tf.float32)
    captured = {}

    def capture(bits, bias, scales=None):
        captured["scales"] = None if scales is None else scales.numpy().copy()
        return tf.zeros([tf.shape(bits)[0]], tf.float32)

    mga = MicrobialGA(d_bits, len(fitness), num_bias=d_bias, num_scale=d_scale,
                      scale_init=scale_init, deme_size=pop, seed=11)
    np.testing.assert_allclose(
        mga.scale.numpy(), np.broadcast_to(scale_init.numpy(), (len(fitness), d_scale)))
    mga.evaluate(capture)
    np.testing.assert_array_equal(captured["scales"], mga.scale.numpy())

    mga, before_bits, before_bias, before_scale = run_tournament(
        1.0, 0.0, 0.0, num_scale=d_scale, scale_init=scale_init,
        scale_std=0.0)
    winners = winners_of(mga)
    losers = np.array(list(set(range(len(fitness))) - set(winners)), dtype=int)
    np.testing.assert_array_equal(mga.scale.numpy()[winners], before_scale[winners])
    for w, l in zip(winners, losers):
        np.testing.assert_array_equal(mga.scale.numpy()[l], before_scale[w])
    assert mga.best_scale().shape == (d_scale,)

    mga, before_bits, before_bias, before_scale = run_tournament(
        0.0, 0.0, 0.0, num_scale=d_scale, scale_init=scale_init,
        scale_std=1.0, scale_crossrate=0.0)
    winners = winners_of(mga)
    losers = np.array(list(set(range(len(fitness))) - set(winners)), dtype=int)
    after_scale = mga.scale.numpy()
    np.testing.assert_array_equal(after_scale[winners], before_scale[winners])
    assert np.any(after_scale[losers] != before_scale[losers])
    assert np.all(np.isfinite(after_scale))

    mga, before_bits, before_bias, before_scale = run_tournament(
        0.0, 0.0, 0.0, num_scale=d_scale, scale_init=scale_init,
        scale_std=0.0, scale_crossrate=0.0)
    np.testing.assert_array_equal(mga.scale.numpy(), before_scale)

    # validation
    try:
        MicrobialGA(d_bits, pop, num_scale=2, scale_init=[0.0], seed=0)
        raise AssertionError("bad scale_init length accepted")
    except ValueError:
        pass
    try:
        MicrobialGA(d_bits, pop, scale_crossrate=1.5, seed=0)
        raise AssertionError("bad scale_crossrate accepted")
    except ValueError:
        pass
    try:
        MicrobialGA(d_bits, pop, bias_mode="off", seed=0)
        raise AssertionError("bad bias_mode accepted")
    except ValueError:
        pass

    # 2e. stage-0 equivalence: group scales initialised at the static value
    # reproduce the static-scale forward when no scale evolution is enabled.
    input_dim, hidden, classes = 7, 5, 3
    shapes = ((input_dim, hidden), (hidden, classes))
    rng = np.random.default_rng(3)
    x = tf.constant(rng.normal(size=(9, input_dim)).astype("float32"))
    y = tf.cast(tf.one_hot([0, 1, 2] * 3, classes), tf.float32)
    n_bits = mlp.num_bits(input_dim, hidden, classes)
    n_bias = mlp.num_bias(input_dim, hidden, classes)
    group = 4
    n_scale = mlp.num_scale(shapes, group)
    init = mlp.init_scales(shapes, group, "he")

    def static_fitness(bits, bias, scales=None):
        loss, acc = mlp.population_metrics(
            bits, x, y, shapes=shapes, loss="ce", bias=bias, scale="he",
            activation="relu")
        return -loss

    def group_fitness(bits, bias, scales=None):
        loss, acc = mlp.population_metrics(
            bits, x, y, shapes=shapes, loss="ce", bias=bias, scale="none",
            activation="relu", scales=scales, group=group)
        return -loss

    ga_static = MicrobialGA(n_bits, 4, num_bias=n_bias, seed=0)
    ga_group = MicrobialGA(n_bits, 4, num_bias=n_bias, seed=0,
                           num_scale=n_scale, scale_init=init,
                           scale_std=0.0, scale_crossrate=0.0)
    np.testing.assert_array_equal(ga_static.population.numpy(),
                                  ga_group.population.numpy())
    ga_static.evaluate(static_fitness)
    ga_group.evaluate(group_fitness)
    np.testing.assert_allclose(ga_static.fitness.numpy(),
                               ga_group.fitness.numpy(), rtol=1e-5, atol=1e-6)
    ga_static.step(static_fitness)
    ga_group.step(group_fitness)
    np.testing.assert_array_equal(ga_static.population.numpy(),
                                  ga_group.population.numpy())
    np.testing.assert_array_equal(ga_static.bias.numpy(), ga_group.bias.numpy())
    np.testing.assert_allclose(ga_static.fitness.numpy(),
                               ga_group.fitness.numpy(), rtol=1e-5, atol=1e-6)

    # 2f. p_init sets the initial Bernoulli bit frequency
    for p_init in (0.1, 0.9):
        mga = MicrobialGA(512, 32, p_init=p_init, seed=7)
        fraction = float(tf.reduce_mean(tf.cast(mga.population, tf.float32)))
        assert abs(fraction - p_init) < 0.05, (p_init, fraction)
    for bad_p in (0.0, 1.0, -0.1, 1.1):
        try:
            MicrobialGA(d_bits, pop, p_init=bad_p, seed=0)
            raise AssertionError(f"bad p_init {bad_p} accepted")
        except ValueError:
            pass

    # 3. seeded runs are reproducible; different seeds diverge
    def count_ones(bits, bias, scales=None):
        return tf.reduce_sum(tf.cast(bits, tf.float32), axis=1)

    def seeded_population(seed):
        mga = MicrobialGA(d_bits, pop, num_bias=d_bias, deme_size=pop,
                          crossrate=0.5, mutation_rate=0.1, bias_std=0.1,
                          seed=seed)
        states = []
        for _ in range(4):
            mga.step(count_ones)
            states.append((mga.population.numpy(), mga.bias.numpy()))
        return states

    assert all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1])
               for x, y in zip(seeded_population(4), seeded_population(4)))
    assert any(not np.array_equal(x[0], y[0])
               for x, y in zip(seeded_population(4), seeded_population(5)))

    # 3b. population-mean diagnostics
    mga = MicrobialGA(8, 4, seed=13)
    mga.population = tf.constant(np.array([
        [1, 0, 1, 0, 0, 0, 1, 1],
        [0, 0, 1, 1, 0, 1, 0, 1],
        [1, 1, 0, 0, 1, 0, 0, 1],
        [0, 1, 1, 0, 0, 0, 1, 0],
    ], dtype=bool))
    mga.fitness = tf.constant([1.0, 2.0, 3.0, 4.0])
    expected = tf.reduce_mean(
        tf.cast(mga.population, tf.float32), axis=0).numpy()
    np.testing.assert_allclose(mga.probs().numpy(), expected,
                               rtol=0, atol=1e-7)
    diag = mga.diagnostics_dict(layer_sizes=[4, 4])
    assert 0.0 <= diag["entropy_bits"] <= 1.0
    assert abs(diag["theta_std"] - float(np.std(expected))) < 1e-6
    assert len(diag["entropy_bits_layer"]) == 2
    assert len(diag["committed_frac_layer"]) == 2
    assert int(mga.diagnostics_packed(layer_sizes=[4, 4]).shape[0]) == 13

    # 3c. validation-selected best-so-far, loss tie-break, stable ties
    mga = MicrobialGA(8, 4, num_bias=2, num_scale=3, seed=17)
    pop_bits = tf.constant(np.array([
        [1, 0, 1, 0, 0, 0, 1, 1],
        [0, 0, 1, 1, 0, 1, 0, 1],
        [1, 1, 0, 0, 1, 0, 0, 1],
        [0, 1, 1, 0, 0, 0, 1, 0],
    ], dtype=bool))
    mga.population = pop_bits
    mga.bias = tf.reshape(tf.range(8, dtype=tf.float32), (4, 2))
    mga.scale = tf.reshape(tf.range(12, dtype=tf.float32) * 0.1, (4, 3))
    assert mga.bestsofar_bits() is None
    assert mga.consider_best(2, 0.8, 1.0, 5)
    np.testing.assert_array_equal(mga.bestsofar_bits().numpy(),
                                  pop_bits.numpy()[2])
    np.testing.assert_array_equal(mga.bestsofar_bias().numpy(),
                                  mga.bias.numpy()[2])
    np.testing.assert_array_equal(mga.bestsofar_scale().numpy(),
                                  mga.scale.numpy()[2])
    assert mga.bestsofar["step"] == 5
    assert not mga.consider_best(1, 0.79, 0.1, 6)
    assert not mga.consider_best(1, 0.8, 1.0, 7)
    assert mga.bestsofar["step"] == 5
    assert mga.consider_best(3, 0.8, 0.9, 8)
    np.testing.assert_array_equal(mga.bestsofar_bits().numpy(),
                                  pop_bits.numpy()[3])
    assert mga.bestsofar["step"] == 8
    try:
        mga.consider_best(4, 0.9, 0.1, 9)
        raise AssertionError("out-of-range best index accepted")
    except ValueError:
        pass

    # 3d. state dict round-trip: arrays, best-so-far, and both RNG streams
    def checkpointable(seed):
        return MicrobialGA(35, 4, num_bias=2, num_scale=3, deme_size=4,
                           crossrate=0.5, mutation_rate=0.1, bias_std=0.1,
                           scale_std=0.05, seed=seed)

    ga = checkpointable(5)
    for _ in range(3):
        ga.step(count_ones)
    ga.consider_best(1, 0.75, 0.5, 3)
    state = ga.state_dict()
    clone = checkpointable(99)
    clone.load_state_dict(state)
    np.testing.assert_array_equal(ga.population.numpy(),
                                  clone.population.numpy())
    np.testing.assert_array_equal(ga.bias.numpy(), clone.bias.numpy())
    np.testing.assert_array_equal(ga.scale.numpy(), clone.scale.numpy())
    np.testing.assert_array_equal(ga.fitness.numpy(), clone.fitness.numpy())
    assert clone.bestsofar["val_acc"] == 0.75
    assert clone.bestsofar["step"] == 3
    np.testing.assert_array_equal(ga.bestsofar_bits().numpy(),
                                  clone.bestsofar_bits().numpy())
    ga.step(count_ones)
    clone.step(count_ones)
    np.testing.assert_array_equal(ga.population.numpy(),
                                  clone.population.numpy())
    np.testing.assert_array_equal(ga.bias.numpy(), clone.bias.numpy())
    np.testing.assert_array_equal(ga.scale.numpy(), clone.scale.numpy())
    assert np.array_equal(ga.fitness.numpy(), clone.fitness.numpy())

    # 4. toy convergence: deterministic fitness, best fitness never decreases
    mga = MicrobialGA(64, 16, deme_size=16, crossrate=0.75, mutation_rate=0.01,
                      seed=7)
    trace = []
    for _ in range(300):
        mga.step(count_ones)
        trace.append(int(mga.fitness_best()))
    assert all(b >= a for a, b in zip(trace, trace[1:])), trace
    assert trace[-1] == 64, trace[-1]
    assert trace[0] < 64, trace[0]

    # bias-free individuals step without error
    mga = MicrobialGA(16, 4, num_bias=0, seed=0)
    mga.step(count_ones)
    assert mga.population.shape == (4, 16)
    assert mga.best_bias().shape == (0,)

    print("test_mga: all checks passed")


if __name__ == "__main__":
    main()
