"""Microbial genetic algorithm (Harvey-style) over persistent binary individuals.

Population-based greedy replacement genetic algorithm, ported from the
PyTorch reference ``/data/mgab`` (``PopMLP.tournaments`` + ``geography.Ring``)
onto the shared TF fitness layer. Unlike ``bes/algs/es.py`` the population is
persistent (Bernoulli ``p_init`` weight-bit init, default 0.5, zero biases) and
no distribution parameters are learned; fitness (maximised, comb-exp
convention) drives pairwise replacement.

Every iteration:

1. **Pairing** — a random perfect matching under ring-deme constraints
   (``geography.Ring.tournament`` port): starting from a random ring position,
   each still-unpaired individual picks a *random unpaired* partner within its
   forward window ``{i+1, ..., i+deme_size-1} (mod P)``. ``deme_size >= P``
   degenerates to a fully random matching; ``deme_size == 2`` is equivalent to
   the adjacent-pair matching that greedy produces (both special-cased,
   vectorised). The population must be even (perfect matching).
2. **Evaluation** — ``fitness_fn(population, bias, scales=None)`` scores the whole
   population (bulk BNN fitness in ``bes/fitness.py``: one shared random batch
   per call, the mgab ``score_mode='batch'`` protocol).
3. **Winner/loser** — per pair the higher fitness wins (``>=``; tie-break: the
   lower pair index wins rather than replicating mgab's random ring-order
   tie-break — an exact-fitness tie is measure-zero for continuous fitness).
4. **Crossover** — per weight bit (and per bias / group-scale coordinate), the
   loser copies the winner's gene independently with probability ``crossrate``
   (uniform crossover); ``crossrate = 1`` clones the winner, ``0`` leaves the
   loser. Group scales use ``scale_crossrate`` (default: ``crossrate``).
5. **Mutation (losers only)** — weight bits flip independently with
   probability ``mutation_rate``; continuous biases get Gaussian noise
   ``N(0, bias_std)`` and log-space group scales get ``N(0, scale_std)`` on
   top of the crossover. Winners are untouched, so the population's best
   individual is never destroyed (only losers are overwritten in place).

``bias_mode="frozen"`` keeps the zero-initialised bias vector fixed: losers
neither copy bias genes nor receive noise, so the search is weights-only (the
MGA analogue of BES ``sigma=0``). ``bias_mode="evolve"`` is the default.
"""

import json

import numpy as np
import tensorflow as tf

from bes.algs._common import diagnostics_dict, packed_diagnostics, row_chunk_size


class MicrobialGA:
    """Persistent population of binary individuals evolved by tournaments.

    Weight bits are flat ``{0,1}^D`` sampled ``Bernoulli(p_init)`` (default
    0.5); continuous layer biases ``(P, D_b)`` and log-space group scales
    ``(P, D_s)`` ride along per individual. Biases are zero-initialised and
    group scales default to zero (log 1.0) unless an explicit ``scale_init`` is
    supplied. The pairing, crossover and mutation operators follow the mgab
    microbial GA. All tensor ops run on a seeded ``tf.random.Generator``; the
    pairing index bookkeeping uses a seeded numpy generator.
    """

    def __init__(self, num_bits, population_size, num_bias=0, deme_size=2,
                 crossrate=0.5, mutation_rate=1e-3, bias_std=0.01, seed=None,
                 num_scale=0, scale_init=None, scale_std=0.01,
                 scale_crossrate=None, bias_mode="evolve", p_init=0.5):
        if int(num_bits) <= 0:
            raise ValueError(f"num_bits must be positive, got {num_bits}")
        p = float(p_init)
        if not 0.0 < p < 1.0:
            raise ValueError(f"p_init must be in (0, 1), got {p_init}")
        if population_size % 2:
            raise ValueError(f"population_size must be even, got {population_size}")
        deme = int(deme_size)
        if deme < 2:
            raise ValueError(f"deme_size must be >= 2, got {deme_size}")
        if not 0.0 <= float(crossrate) <= 1.0:
            raise ValueError(f"crossrate must be in [0, 1], got {crossrate}")
        if float(mutation_rate) < 0.0:
            raise ValueError(f"mutation_rate must be non-negative, got {mutation_rate}")
        if float(bias_std) < 0.0:
            raise ValueError(f"bias_std must be non-negative, got {bias_std}")
        if bias_mode not in ("evolve", "frozen"):
            raise ValueError(
                f"bias_mode must be 'evolve' or 'frozen', got {bias_mode!r}")
        if int(num_scale) < 0:
            raise ValueError(f"num_scale must be non-negative, got {num_scale}")
        if float(scale_std) < 0.0:
            raise ValueError(f"scale_std must be non-negative, got {scale_std}")
        if scale_crossrate is not None and not 0.0 <= float(scale_crossrate) <= 1.0:
            raise ValueError(
                f"scale_crossrate must be in [0, 1], got {scale_crossrate}")
        self.num_bits = int(num_bits)
        self.num_bias = int(num_bias)
        self.num_scale = int(num_scale)
        self.population_size = int(population_size)
        self.p_init = p
        self.deme_size = deme
        self.crossrate = float(crossrate)
        self.mutation_rate = float(mutation_rate)
        self.bias_std = float(bias_std)
        self.bias_mode = bias_mode
        self.scale_std = float(scale_std)
        self.scale_crossrate = (
            None if scale_crossrate is None else float(scale_crossrate))
        seed = 0 if seed is None else seed
        self._gen = tf.random.Generator.from_seed(seed)
        self._pair_rng = np.random.default_rng(seed)
        # adaptive row-chunk: bounds (rows, D) float noise temporaries to
        # ~1 GB for wide nets (same rule as BES streaming sampling)
        self._chunk = row_chunk_size(self.num_bits)
        self.population = tf.concat(
            [self._gen.uniform([min(self._chunk, self.population_size - i), self.num_bits],
                               0.0, 1.0) < self.p_init
             for i in range(0, self.population_size, self._chunk)],
            axis=0,
        )
        self.bias = tf.zeros([self.population_size, self.num_bias], tf.float32)
        if self.num_scale > 0:
            if scale_init is None:
                scale_init = tf.zeros([self.num_scale], tf.float32)
            else:
                scale_init = tf.reshape(
                    tf.cast(scale_init, tf.float32), [-1])
                if int(scale_init.shape[0]) != self.num_scale:
                    raise ValueError(
                        f"scale_init must have {self.num_scale} entries, "
                        f"got {int(scale_init.shape[0])}")
            self.scale = tf.tile(
                scale_init[tf.newaxis, :], [self.population_size, 1])
        else:
            self.scale = tf.zeros([self.population_size, 0], tf.float32)
        self.fitness = None
        self.pairs = None
        self.bestsofar = None
        self._best = None

    def _bool_mask(self, rows, threshold):
        """(rows, D) bool noise mask built in row chunks (RNG order preserved)."""
        return tf.concat(
            [self._gen.uniform([min(self._chunk, rows - i), self.num_bits],
                               0.0, 1.0) < threshold
             for i in range(0, rows, self._chunk)],
            axis=0,
        )

    def pair(self):
        """Random perfect matching under ring-deme constraints: (P//2, 2).

        Unordered pairs as numpy int64, assignments symmetric; stored for
        introspection. Reproduces ``geography.Ring.tournament`` outcomes.
        """
        pop = self.population_size
        selected = np.full(pop, -1, dtype=np.int64)
        if self.deme_size >= pop:
            perm = self._pair_rng.permutation(pop)
            selected[perm[0::2]] = perm[1::2]
            selected[perm[1::2]] = perm[0::2]
        else:
            window = self.deme_size - 1
            start = int(self._pair_rng.integers(pop))
            if window == 1:
                # deme_size == 2: the greedy walk reduces to adjacent pairs
                # rotated by the random start.
                sequence = (start + np.arange(pop)) % pop
                selected[sequence[0::2]] = sequence[1::2]
                selected[sequence[1::2]] = sequence[0::2]
            else:
                for i in range(pop):
                    idx = (start + i) % pop
                    if selected[idx] != -1:
                        continue
                    free = [(idx + w) % pop for w in range(1, window + 1)
                            if selected[(idx + w) % pop] == -1]
                    if free:
                        chosen = free[int(self._pair_rng.integers(len(free)))]
                        selected[idx] = chosen
                        selected[chosen] = idx
        mask = np.arange(pop) < selected
        self.pairs = np.stack(
            [np.arange(pop)[mask], selected[mask]], axis=1
        )
        return self.pairs

    def evaluate(self, fitness_fn):
        scales = self.scale if self.num_scale > 0 else None
        self.fitness = fitness_fn(self.population, self.bias, scales)
        self._best = None

    def _bank_best(self):
        """Snapshot the pre-tournament best rows before losers are overwritten."""
        if self.fitness is None:
            self._best = None
            return
        index = int(tf.argmax(self.fitness))
        self._best = {
            "index": index,
            "bits": tf.identity(self.population[index]),
            "bias": tf.identity(self.bias[index]),
            "scale": tf.identity(self.scale[index]),
        }

    def tournaments(self):
        """Apply winner/loser crossover + mutation for the last ``pair()``/``evaluate()``.

        Losers' weight bits are replaced by winner genes with probability
        ``crossrate``, then flipped with probability ``mutation_rate``; loser
        biases cross over per coordinate then get ``N(0, bias_std)`` noise
        unless ``bias_mode="frozen"``. Winners (and all rows not in a losing
        slot) are left unchanged. The best rows are snapshotted first so the
        ``best_*`` accessors stay valid if the argmax row loses an exact
        fitness tie and is overwritten.
        """
        self._bank_best()
        pairs = tf.constant(self.pairs, tf.int32)
        a, b = pairs[:, 0], pairs[:, 1]
        a_wins = tf.gather(self.fitness, a) >= tf.gather(self.fitness, b)
        winners = tf.where(a_wins, a, b)
        losers = tf.where(a_wins, b, a)
        count = self.population_size // 2
        win_bits = tf.gather(self.population, winners)
        lose_bits = tf.gather(self.population, losers)
        if self.crossrate < 1.0:
            mask = self._bool_mask(count, self.crossrate)
            lose_bits = tf.where(mask, win_bits, lose_bits)
        else:
            lose_bits = win_bits
        if self.mutation_rate > 0.0:
            flips = self._bool_mask(count, self.mutation_rate)
            lose_bits = tf.math.logical_xor(lose_bits, flips)
        self.population = tf.tensor_scatter_nd_update(
            self.population, losers[:, None], lose_bits
        )
        if self.num_bias > 0 and self.bias_mode == "evolve":
            win_bias = tf.gather(self.bias, winners)
            lose_bias = tf.gather(self.bias, losers)
            if self.crossrate < 1.0:
                mask = self._gen.uniform([count, self.num_bias], 0.0, 1.0) < self.crossrate
                lose_bias = tf.where(mask, win_bias, lose_bias)
            else:
                lose_bias = win_bias
            if self.bias_std > 0.0:
                noise = self._gen.normal(
                    [count, self.num_bias], stddev=self.bias_std
                )
                lose_bias = lose_bias + noise
            self.bias = tf.tensor_scatter_nd_update(
                self.bias, losers[:, None], lose_bias
            )
        if self.num_scale > 0:
            win_scale = tf.gather(self.scale, winners)
            lose_scale = tf.gather(self.scale, losers)
            scale_crossrate = (
                self.crossrate if self.scale_crossrate is None
                else self.scale_crossrate
            )
            if scale_crossrate >= 1.0:
                lose_scale = win_scale
            elif scale_crossrate > 0.0:
                mask = self._gen.uniform(
                    [count, self.num_scale], 0.0, 1.0
                ) < scale_crossrate
                lose_scale = tf.where(mask, win_scale, lose_scale)
            if self.scale_std > 0.0:
                noise = self._gen.normal(
                    [count, self.num_scale], stddev=self.scale_std
                )
                lose_scale = lose_scale + noise
            self.scale = tf.tensor_scatter_nd_update(
                self.scale, losers[:, None], lose_scale
            )

    def step(self, fitness_fn):
        self.pair()
        self.evaluate(fitness_fn)
        self.tournaments()

    def fitness_mean(self):
        return tf.reduce_mean(self.fitness)

    def fitness_best(self):
        return tf.reduce_max(self.fitness)

    def best_index(self):
        if self._best is not None:
            return tf.constant(self._best["index"], tf.int64)
        return tf.argmax(self.fitness)

    def best_bits(self):
        """Highest-fitness individual: (D,) bool.

        After ``tournaments()`` this returns the pre-tournament snapshot, so a
        tied argmax row that was overwritten as a loser is not reported.
        """
        if self._best is not None:
            return self._best["bits"]
        return tf.gather(self.population, self.best_index())

    def best_bias(self):
        """Bias vector of the highest-fitness individual: (D_b,) float32."""
        if self._best is not None:
            return self._best["bias"]
        return tf.gather(self.bias, self.best_index())

    def best_scale(self):
        """Log-space group scales of the highest-fitness individual: (D_s,) float32."""
        if self._best is not None:
            return self._best["scale"]
        return tf.gather(self.scale, self.best_index())

    def probs(self):
        """Per-coordinate population bit means: (D,) float32.

        Built in row chunks so the ``(rows, D)`` float temporary stays bounded
        for wide nets; this is the MGA analogue of the ES sampling
        distribution's ``probs``.
        """
        total = tf.zeros([self.num_bits], tf.float32)
        for i in range(0, self.population_size, self._chunk):
            total = total + tf.reduce_sum(
                tf.cast(self.population[i:i + self._chunk], tf.float32), axis=0)
        return total / tf.cast(self.population_size, tf.float32)

    def diagnostics_dict(self, layer_sizes=None):
        """Population-mean entropy/commitment + fitness stats.

        The population bit means stand in for both ``probs`` and ``theta``, so
        ``theta_std`` is the standard deviation of the per-coordinate means.
        """
        p = self.probs()
        return diagnostics_dict(p, p, layer_sizes=layer_sizes)

    def diagnostics_packed(self, layer_sizes=None):
        """Packed diagnostics tensor for the current population/fitness."""
        p = self.probs()
        return packed_diagnostics(p, p, self.fitness, layer_sizes=layer_sizes)

    def consider_best(self, index, val_acc, val_loss, step):
        """Bank a validation-selected best-so-far individual, if improved.

        ``val_acc`` is maximised and ``val_loss`` breaks ties; equal accuracy
        and loss keeps the earlier candidate. Returns whether it was banked.
        """
        index = int(index)
        if not 0 <= index < self.population_size:
            raise ValueError(
                f"index must be in [0, {self.population_size}), got {index}")
        val_acc = float(val_acc)
        val_loss = float(val_loss)
        if self.bestsofar is not None:
            best_acc = self.bestsofar["val_acc"]
            best_loss = self.bestsofar["val_loss"]
            if val_acc < best_acc or (val_acc == best_acc and val_loss >= best_loss):
                return False
        self.bestsofar = {
            "bits": tf.identity(self.population[index]),
            "bias": tf.identity(self.bias[index]),
            "scale": tf.identity(self.scale[index]),
            "val_acc": val_acc,
            "val_loss": val_loss,
            "step": int(step),
        }
        return True

    def bestsofar_bits(self):
        """Validation-best genome, or None before the first full-val eval."""
        return None if self.bestsofar is None else self.bestsofar["bits"]

    def bestsofar_bias(self):
        """Bias vector of the validation-best genome, or None."""
        return None if self.bestsofar is None else self.bestsofar["bias"]

    def bestsofar_scale(self):
        """Group scales of the validation-best genome, or None."""
        return None if self.bestsofar is None else self.bestsofar["scale"]

    def state_dict(self):
        """Checkpointable population, best-so-far, and RNG state (numpy arrays).

        The population is bit-packed along the coordinate axis; restore with
        :meth:`load_state_dict`.
        """
        state = {
            "mga_population": np.packbits(
                self.population.numpy().astype(np.uint8), axis=1),
            "mga_population_shape": np.asarray(self.population.shape, np.int64),
            "mga_bias": self.bias.numpy(),
            "mga_scale": self.scale.numpy(),
            "mga_fitness_present": np.int8(self.fitness is not None),
            "mga_fitness": (np.zeros([0], np.float32) if self.fitness is None
                            else np.asarray(self.fitness, np.float32)),
            "mga_gen_state": self._gen.state.numpy().astype(np.int64),
            "mga_gen_algorithm": np.int64(int(self._gen.algorithm)),
            "mga_pair_rng": np.asarray(
                json.dumps(self._pair_rng.bit_generator.state)),
            "mga_best_present": np.int8(self.bestsofar is not None),
        }
        if self.bestsofar is not None:
            best = self.bestsofar
            state.update({
                "mga_best_bits": np.packbits(
                    best["bits"].numpy().astype(np.uint8)),
                "mga_best_bias": best["bias"].numpy(),
                "mga_best_scale": best["scale"].numpy(),
                "mga_best_val_acc": np.float32(best["val_acc"]),
                "mga_best_val_loss": np.float32(best["val_loss"]),
                "mga_best_step": np.int64(best["step"]),
            })
        return state

    def load_state_dict(self, state):
        """Restore a state produced by :meth:`state_dict` in place."""
        shape = tuple(int(v) for v in np.asarray(state["mga_population_shape"]))
        if len(shape) != 2 or shape[0] != self.population_size:
            raise ValueError(
                f"population shape {shape} does not match "
                f"({self.population_size}, D)")
        packed = np.asarray(state["mga_population"])
        population = np.unpackbits(packed, axis=1)[:, :self.num_bits]
        if population.shape != (self.population_size, self.num_bits):
            raise ValueError(
                f"restored population shape {population.shape} does not match "
                f"({self.population_size}, {self.num_bits})")
        self.population = tf.constant(population.astype(bool))
        bias = np.asarray(state["mga_bias"], np.float32)
        scale = np.asarray(state["mga_scale"], np.float32)
        if bias.shape != (self.population_size, self.num_bias):
            raise ValueError(
                f"restored bias shape {bias.shape} does not match "
                f"({self.population_size}, {self.num_bias})")
        if scale.shape != (self.population_size, self.num_scale):
            raise ValueError(
                f"restored scale shape {scale.shape} does not match "
                f"({self.population_size}, {self.num_scale})")
        self.bias = tf.constant(bias)
        self.scale = tf.constant(scale)
        if int(np.asarray(state["mga_fitness_present"])) != 0:
            fitness = np.asarray(state["mga_fitness"], np.float32)
            if fitness.shape != (self.population_size,):
                raise ValueError(
                    f"restored fitness shape {fitness.shape} does not match "
                    f"({self.population_size},)")
            self.fitness = tf.constant(fitness)
        else:
            self.fitness = None
        self._gen = tf.random.Generator.from_state(
            tf.constant(np.asarray(state["mga_gen_state"], np.int64)),
            int(np.asarray(state["mga_gen_algorithm"])))
        pair_rng = np.random.default_rng()
        pair_rng.bit_generator.state = json.loads(
            str(np.asarray(state["mga_pair_rng"]).item()))
        self._pair_rng = pair_rng
        if int(np.asarray(state["mga_best_present"])) != 0:
            best_bits = np.unpackbits(
                np.asarray(state["mga_best_bits"])
            )[:self.num_bits].astype(bool)
            if best_bits.shape != (self.num_bits,):
                raise ValueError(
                    f"restored best-bits shape {best_bits.shape} does not "
                    f"match ({self.num_bits},)")
            self.bestsofar = {
                "bits": tf.constant(best_bits),
                "bias": tf.constant(np.asarray(state["mga_best_bias"], np.float32)),
                "scale": tf.constant(np.asarray(state["mga_best_scale"], np.float32)),
                "val_acc": float(np.asarray(state["mga_best_val_acc"])),
                "val_loss": float(np.asarray(state["mga_best_val_loss"])),
                "step": int(np.asarray(state["mga_best_step"])),
            }
        else:
            self.bestsofar = None
        self.pairs = None
        self._best = None
