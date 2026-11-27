"""Run the Gaussian (sign-quantized) ES on MNIST via the batched BNN fitness
and write a history JSON to results/.

Usage:
  /path/to/python experiments/run_ges.py [--population 100] [--lr 10]
      [--iterations 300]       [--fitness loss|accuracy] [--loss ce|hinge]
      [--fitness-batch 4096] [--eval-every 10] [--seed 42] [--table-rows 1024]
      [--antithetic] [--sigma 1.0] [--init zero|glorot|gaussian] [--init-std 1.0]
      [--shaping none|standardize|rank] [--score latent|bernoulli]
      [--theta-clip] [--no-theta-clip]
      [--group 128] [--scale-lr LR] [--scale-sigma SIGMA]
      [--adam] [--grad-chunk K] [--pop-chunk K] [--diagnostics] [--save-theta]
      [--out PATH] [--hidden 64] [--layers 1] [--scale fixed|he|none]
      [--activation sign|relu] [--chunk 8192]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tensorflow as tf

from bes import mlp
from bes.algs.ges import GaussianES
from experiments._common import (
    load_splits, make_fitness, make_shapes, run_search, validate_args,
)
from experiments._names import ges_stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--lr", type=float, default=10.0,
                        help="learning rate on the population-mean gradient "
                             "(so it does not need 1/P scaling)")
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--fitness", choices=["loss", "accuracy"], default="loss")
    parser.add_argument("--loss", choices=["ce", "hinge"], default="ce",
                        help="loss minimised by loss-based fitness (squared hinge if 'hinge')")
    parser.add_argument("--fitness-batch", type=int, default=4096)
    parser.add_argument("--eval-every", type=int, default=10,
                        help="full-val eval cadence (0 = only the final iteration)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--table-rows", type=int, default=1024,
                        help="perturbation table rows (standard normals); 0 disables "
                             "the table (per-generation re-drawn RNG stream)")
    parser.add_argument("--antithetic", action="store_true",
                        help="pair each perturbation row eps with -eps for the "
                             "second half of the population; default off")
    parser.add_argument("--sigma", type=float, default=1.0,
                        help="shared fixed Gaussian perturbation scale for the "
                             "weight latents (quantization is sign(theta + sigma*eps))")
    parser.add_argument("--init", choices=["zero", "glorot", "gaussian"],
                        default="zero",
                        help="latent initialisation: 'zero' (default) starts all "
                             "latents at 0 (fair-coin, maximum-entropy bits); "
                             "'glorot' matches the STE QuantDense kernels per layer; "
                             "'gaussian' is the gaussian-paper N(0, init_std^2) recipe")
    parser.add_argument("--init-std", type=float, default=1.0,
                        help="std of the zero-mean Gaussian init when --init gaussian "
                             "(ignored for --init glorot/zero)")
    parser.add_argument("--shaping", choices=["none", "standardize", "rank"],
                        default="none",
                        help="fitness shaping for the REINFORCE advantage: "
                             "'none' = raw f - mean(f) (unbiased), "
                             "'standardize' = population z-score, "
                             "'rank' = centered ordinal ranks in [-0.5, 0.5] "
                             "(Salimans et al. 1703.03864)")
    parser.add_argument("--score", choices=["latent", "bernoulli"],
                        default="latent",
                        help="REINFORCE score: 'latent' (default) uses the "
                             "Gaussian eps/sigma score and needs noise replay; "
                             "'bernoulli' uses the exact induced-bit score "
                             "(b - p) * phi(a) / (sigma * p(1-p)), which has the "
                             "same expectation and lower variance")
    parser.add_argument("--adam", action="store_true",
                        help="preprocess population-mean gradients with a "
                             "per-coordinate Adam rule (default: raw update)")
    parser.add_argument("--group", type=int, default=0,
                        help="Bonsai-style group-scale size: contiguous chunks "
                             "of this many incoming weights per output row each "
                             "get a learned positive scale kept continuous (never "
                             "sign-quantized; 0 = off). When on, the static "
                             "--scale mode is disabled in the forward and every "
                             "group starts at its value instead")
    parser.add_argument("--scale-lr", type=float, default=None,
                        help="separate learning rate for the log-space group-scale "
                             "coordinates (default: same as --lr)")
    parser.add_argument("--scale-sigma", type=float, default=None,
                        help="Gaussian perturbation scale for the log-space group "
                             "scales (default: same as --sigma)")
    parser.add_argument("--theta-clip", action="store_true", default=False,
                        help="project theta onto [-1, 1] at init and after "
                             "updates (opt-in; off by default so sigma=1 can "
                             "commit to a binary network)")
    parser.add_argument("--no-theta-clip", dest="theta_clip",
                        action="store_false",
                        help="deprecated no-op; clipping is off by default")
    parser.add_argument("--grad-chunk", type=int, default=0,
                        help="chunk the population multiply-reduce into this many rows "
                             "in GaussianES.update (0 = per-noise-chunk full shot; "
                             "memory lever for large populations; does not change "
                             "the noise stream, only fp summation order)")
    parser.add_argument("--pop-chunk", type=int, default=0,
                        help="chunk the population axis of fitness evaluation "
                             "into this many rows (0 = full population; memory "
                             "lever for large populations; results unchanged)")
    parser.add_argument("--hidden", type=int, default=64,
                        help="hidden layer width (default 64)")
    parser.add_argument("--layers", type=int, default=1,
                        help="number of hidden layers (default 1)")
    parser.add_argument("--scale", choices=["fixed", "he", "none"], default="fixed",
                        help="pre-activation scaling: 'fixed' = 1/sqrt(in_dim) "
                             "per layer, 'he' = sqrt(2/in_dim) per layer "
                             "(He-style, variance-stable for binary weights "
                             "with relu hidden units), 'none' = unscaled logits")
    parser.add_argument("--activation", choices=["sign", "relu"], default="sign",
                        help="hidden activation: 'sign' (binary) or 'relu'")
    parser.add_argument("--chunk", type=int, default=8192,
                        help="population_metrics sample chunk (GPU memory lever "
                             "for wide nets; does not change results)")
    parser.add_argument("--diagnostics", action="store_true",
                        help="record convergence diagnostics to the JSON: "
                             "per-iteration induced-Bernoulli entropy/committed-"
                             "fraction/flip-fraction/fitness stats, p-histogram "
                             "snapshots, and per-eval full-val accuracy of the "
                             "current population's best/worst individuals plus "
                             "the best-so-far sample (default off)")
    parser.add_argument("--save-theta", action="store_true",
                        help="dump the search parameters to a "
                             "<out-stem>_theta.npz next to the JSON: continuous "
                             "theta (float32) at every snapshot step plus the "
                             "final iteration")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    validate_args(parser, args)

    tf.keras.utils.set_random_seed(args.seed)
    started = time.time()

    (x_fit, y_fit), (x_val, y_val), (x_test, y_test) = load_splits()
    hidden_units, shapes = make_shapes(args.hidden, args.layers)
    num_bits = mlp.num_bits(hidden_units=hidden_units)
    num_scale = mlp.num_scale(shapes, args.group) if args.group > 0 else 0
    fitness_fn = make_fitness(args, x_fit, y_fit, shapes)
    ges = GaussianES(num_bits, args.population, sigma=args.sigma,
                     init_std=args.init_std, init=args.init,
                     layer_shapes=shapes,
                     table_rows=args.table_rows if args.table_rows > 0 else None,
                     antithetic=args.antithetic, seed=args.seed,
                     shaping=args.shaping, adam=args.adam,
                     clip_theta=args.theta_clip, score=args.score,
                     num_scale=num_scale,
                     scale_init=None if num_scale == 0 else mlp.init_scales(shapes, args.group, args.scale),
                     scale_lr=args.scale_lr, scale_sigma=args.scale_sigma)

    layer_sizes = [int(i * o) for i, o in shapes]
    assert sum(layer_sizes) == num_bits
    out_stem = ges_stem(args)
    run_search(ges, args, fitness_fn, x_val, y_val, x_test, y_test,
               shapes, layer_sizes, method="ges", bias=False,
               extra_diag=True, out_stem=out_stem, started=started)

if __name__ == "__main__":
    main()
