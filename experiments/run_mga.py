"""Run the microbial GA on MNIST via the batched BNN fitness and write a
history JSON to results/.

Usage:
  /path/to/python experiments/run_mga.py [--population 100] [--p-init 0.5]
      [--deme 2] [--crossrate 0.5] [--mutation-rate 0.001] [--bias-std 0.01]
      [--bias-mode evolve|frozen]
      [--iterations 300] [--fitness loss|accuracy] [--loss ce|hinge]
      [--fitness-batch 4096] [--eval-every 10] [--seed 42] [--out PATH]
      [--scale fixed|he|none] [--activation sign|relu] [--hidden 64]
      [--layers 1] [--chunk 8192] [--pop-chunk 0]
      [--group 128] [--scale-std 0.01] [--scale-crossrate CR]
      [--diagnostics] [--save-best] [--save-state PATH] [--resume-state PATH]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import tensorflow as tf

from bes import mlp
from bes.algs.mga import MicrobialGA
from experiments._common import (
    default_output_path, final_metrics, load_splits, make_fitness, make_shapes,
    metrics, probability_histogram, snapshot_steps, unpack_diagnostics,
    validate_args,
)

RESUME_KEYS = (
    "population", "hidden", "layers", "activation", "scale", "group",
    "deme", "crossrate", "mutation_rate", "bias_std", "bias_mode",
    "scale_std", "scale_crossrate", "fitness", "loss", "fitness_batch",
)


def output_stem(args):
    return (
        f"mga_{args.fitness}_{args.loss}_h{args.hidden}"
        f"{'x' + str(args.layers) if args.layers != 1 else ''}"
        f"{'_' + args.scale if args.scale != 'fixed' else ''}"
        f"{'_' + args.activation if args.activation != 'sign' else ''}"
        f"{'_g' + str(args.group) + '_ss' + str(args.scale_std) if args.group > 0 else ''}"
        f"_p{args.population}_d{args.deme}_cr{args.crossrate}"
        f"_mr{args.mutation_rate}_bstd{args.bias_std}"
        f"{'_biasfrozen' if args.bias_mode == 'frozen' else ''}"
        f"_seed{args.seed}"
    )


def write_npz_atomic(path, payload):
    """Write an NPZ payload via a temporary file and atomic rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, path)


def checkpoint_payload(mga, fitness_fn, step, meta):
    payload = {}
    payload.update(mga.state_dict())
    payload.update(fitness_fn.state_dict())
    payload["step"] = np.int64(step)
    payload["meta_json"] = np.asarray(json.dumps(meta))
    return payload


def read_checkpoint(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    meta = json.loads(str(np.asarray(arrays.pop("meta_json")).item()))
    return arrays, meta


def check_resume_config(parser, saved, current):
    mismatches = [
        f"{key}: checkpoint={saved.get(key)!r} run={current.get(key)!r}"
        for key in RESUME_KEYS if saved.get(key) != current.get(key)
    ]
    if mismatches:
        parser.error(
            "resume state config does not match the requested run:\n  "
            + "\n  ".join(mismatches))


def best_dump(step, mga):
    best = mga.bestsofar
    if best is None:
        return {}
    key = f"{step:05d}"
    return {
        f"bits_it{key}": np.packbits(best["bits"].numpy().astype(np.uint8)),
        f"bias_it{key}": best["bias"].numpy(),
        f"scale_it{key}": best["scale"].numpy(),
        f"val_acc_it{key}": np.float32(best["val_acc"]),
        f"val_loss_it{key}": np.float32(best["val_loss"]),
        f"best_step_it{key}": np.int64(best["step"]),
    }


def load_npz(path):
    path = Path(path)
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def evaluate_population(mga, x_val, y_val, args, shapes):
    """Full-validation loss/acc for every population row."""
    scales = mga.scale if mga.num_scale > 0 else None
    bias = mga.bias if mga.num_bias > 0 else None
    loss, acc = mlp.population_metrics(
        mga.population, x_val, y_val, chunk_size=args.chunk, shapes=shapes,
        loss=args.loss, bias=bias, scale=args.scale,
        activation=args.activation,
        pop_chunk=args.pop_chunk if args.pop_chunk > 0 else None,
        scales=scales, group=args.group or None,
    )
    return loss.numpy(), acc.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--p-init", type=float, default=0.5,
                        help="initial per-weight-bit probability of being 1 "
                             "(Bernoulli init; default 0.5)")
    parser.add_argument("--deme", type=int, default=2,
                        help="ring deme size; >= population means a fully "
                             "random matching each generation")
    parser.add_argument("--crossrate", type=float, default=0.5,
                        help="per-gene probability that the tournament loser "
                             "copies the winner's gene (1 = full clone)")
    parser.add_argument("--mutation-rate", type=float, default=1e-3,
                        help="per-weight-bit flip probability applied to losers")
    parser.add_argument("--bias-std", type=float, default=0.01,
                        help="std of Gaussian noise added to loser biases "
                             "(ignored when --bias-mode frozen)")
    parser.add_argument("--bias-mode", choices=["evolve", "frozen"],
                        default="evolve",
                        help="'evolve' crosses over and mutates biases; "
                             "'frozen' keeps the zero-initialised biases fixed "
                             "(weights-only search, matching BES sigma=0)")
    parser.add_argument("--group", type=int, default=0,
                        help="group-scale size: contiguous chunks of this many "
                             "incoming weights per output row each get a "
                             "learned positive scale (0 = off). When on, the "
                             "static --scale mode is disabled in the forward "
                             "and every group starts at its value instead")
    parser.add_argument("--scale-std", type=float, default=0.01,
                        help="std of Gaussian noise added to loser log-space "
                             "group scales (only with --group)")
    parser.add_argument("--scale-crossrate", type=float, default=None,
                        help="per-scale probability that a loser copies the "
                             "winner's log-scale (default: same as --crossrate)")
    parser.add_argument("--iterations", type=int, default=300,
                        help="total tournament steps; on resume this is the "
                             "target total, not an increment")
    parser.add_argument("--fitness", choices=["loss", "accuracy"], default="loss")
    parser.add_argument("--loss", choices=["ce", "hinge"], default="ce",
                        help="loss minimised by loss-based fitness (squared hinge if 'hinge')")
    parser.add_argument("--fitness-batch", type=int, default=4096)
    parser.add_argument("--scale", choices=["fixed", "he", "none"], default="fixed",
                        help="pre-activation scaling: 'fixed' = 1/sqrt(in_dim) "
                             "per layer, 'he' = sqrt(2/in_dim) per layer "
                             "(He-style, variance-stable for binary weights "
                             "with relu hidden units), 'none' = unscaled logits")
    parser.add_argument("--eval-every", type=int, default=10,
                        help="full-population validation cadence (0 = only the "
                             "final iteration)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden", type=int, default=64,
                        help="hidden layer width (default 64)")
    parser.add_argument("--layers", type=int, default=1,
                        help="hidden depth (default 1)")
    parser.add_argument("--activation", choices=["sign", "relu"], default="sign",
                        help="hidden activation: 'sign' = binary units, "
                             "'relu' = dense relu (mgab-style)")
    parser.add_argument("--chunk", type=int, default=8192,
                        help="population_metrics sample chunk (GPU memory lever "
                             "for wide nets; does not change results)")
    parser.add_argument("--pop-chunk", type=int, default=0,
                        help="chunk the population axis of fitness/validation "
                             "evaluation into this many rows (0 = full "
                             "population; memory lever; results unchanged)")
    parser.add_argument("--diagnostics", action="store_true",
                        help="record per-iteration population-mean entropy/"
                             "commitment, fitness stats, and p-histogram "
                             "snapshots in the JSON (default off)")
    parser.add_argument("--save-best", action="store_true",
                        help="write packed best-so-far genomes/bias/scales at "
                             "the shared snapshot steps and the final step to "
                             "<out-stem>_best.npz")
    parser.add_argument("--save-state", type=str, default=None,
                        help="write a resumable checkpoint NPZ at the shared "
                             "snapshot steps and the final step (must end in "
                             ".npz)")
    parser.add_argument("--resume-state", type=str, default=None,
                        help="resume from a --save-state checkpoint; "
                             "--iterations is the total target step count")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    validate_args(parser, args, table=False, grad_chunk=False)
    if args.population % 2:
        parser.error("--population must be even for ring pairing")
    if not 0.0 < args.p_init < 1.0:
        parser.error("--p-init must be in (0, 1)")
    if args.scale_std < 0:
        parser.error("--scale-std must be non-negative")
    if args.scale_crossrate is not None and not 0.0 <= args.scale_crossrate <= 1.0:
        parser.error("--scale-crossrate must be in [0, 1]")
    if args.save_state and not args.save_state.endswith(".npz"):
        parser.error("--save-state PATH must end in .npz")
    if args.resume_state and not Path(args.resume_state).is_file():
        parser.error(f"--resume-state file not found: {args.resume_state}")

    resume_arrays, resume_meta = None, None
    if args.resume_state:
        resume_arrays, resume_meta = read_checkpoint(args.resume_state)
        if resume_meta.get("method") != "mga":
            parser.error("--resume-state is not an MGA checkpoint")
        if int(resume_meta.get("schema", 0)) != 1:
            parser.error("unsupported checkpoint schema")
        check_resume_config(parser, resume_meta.get("config", {}), vars(args))
        if resume_meta.get("out_path") and args.out is None:
            args.out = resume_meta["out_path"]
        start_step = int(np.asarray(resume_arrays["step"]))
        if args.iterations < start_step:
            parser.error(
                f"--iterations {args.iterations} is below the checkpoint step "
                f"{start_step}")
        if resume_meta.get("config", {}).get("seed") != args.seed:
            print("note: --seed is ignored on resume; restoring saved RNG state")
    else:
        start_step = 0

    tf.keras.utils.set_random_seed(args.seed)
    started = time.time()

    (x_fit, y_fit), (x_val, y_val), (x_test, y_test) = load_splits()
    hidden_units, shapes = make_shapes(args.hidden, args.layers)
    num_scale = mlp.num_scale(shapes, args.group) if args.group > 0 else 0
    fitness_fn = make_fitness(args, x_fit, y_fit, shapes)
    mga = MicrobialGA(mlp.num_bits(hidden_units=hidden_units), args.population,
                      num_bias=mlp.num_bias(hidden_units=hidden_units), deme_size=args.deme,
                      crossrate=args.crossrate, mutation_rate=args.mutation_rate,
                      bias_std=args.bias_std, bias_mode=args.bias_mode,
                      p_init=args.p_init, seed=args.seed, num_scale=num_scale,
                      scale_init=None if num_scale == 0 else
                      mlp.init_scales(shapes, args.group, args.scale),
                      scale_std=args.scale_std,
                      scale_crossrate=args.scale_crossrate)

    if resume_arrays is not None:
        mga.load_state_dict(resume_arrays)
        fitness_fn.load_state_dict(resume_arrays)
        history = list(resume_meta.get("history", []))
        diag_history = list(resume_meta.get("diagnostics", []))
        p_snapshots = list(resume_meta.get("p_snapshots", []))
    else:
        history, diag_history, p_snapshots = [], [], []
    record_diagnostics = bool(args.diagnostics or diag_history or p_snapshots)

    out = (Path(args.out) if args.out else
           default_output_path(output_stem(args)))
    out.parent.mkdir(parents=True, exist_ok=True)
    best_path = out.with_name(out.stem + "_best.npz")
    best_dumps = load_npz(best_path) if args.save_best else {}
    snapshots = snapshot_steps(args.iterations)
    layer_sizes = [int(i * o) for i, o in shapes]

    def log_eval(step, pop_metrics):
        best = mga.bestsofar
        entry = dict(
            step=step,
            best_val_loss=float(best["val_loss"]),
            best_val_acc=float(best["val_acc"]),
            best_step=int(best["step"]),
            pop_best_val_loss=float(pop_metrics["loss"]),
            pop_best_val_acc=float(pop_metrics["accuracy"]),
            pop_fitness_mean=float(mga.fitness_mean()),
            pop_fitness_best=float(mga.fitness_best()),
        )
        print(f"[{step:4d}] pop fitness mean/best "
              f"{entry['pop_fitness_mean']:+.4f}/{entry['pop_fitness_best']:+.4f}"
              f" | pop-best val loss {entry['pop_best_val_loss']:.4f} "
              f"acc {entry['pop_best_val_acc']:.4f}"
              f" | best-so-far val loss {entry['best_val_loss']:.4f} "
              f"acc {entry['best_val_acc']:.4f}")
        history.append(entry)

    def save_state(step):
        meta = {
            "schema": 1,
            "method": "mga",
            "step": int(step),
            "config": dict(vars(args)),
            "out_path": str(out),
            "history": history,
            "diagnostics": diag_history,
            "p_snapshots": p_snapshots,
        }
        write_npz_atomic(
            args.save_state,
            checkpoint_payload(mga, fitness_fn, step, meta))

    for step in range(start_step + 1, args.iterations + 1):
        mga.step(fitness_fn)
        snapshot_due = step in snapshots
        eval_due = step == args.iterations or (
            args.eval_every > 0 and step % args.eval_every == 0)
        force_eval = snapshot_due and bool(args.save_state or args.save_best)
        if eval_due or force_eval:
            val_loss, val_acc = evaluate_population(
                mga, x_val, y_val, args, shapes)
            best_index = int(np.lexsort((val_loss, -val_acc))[0])
            pop_metrics = metrics(
                mga.population[best_index],
                mga.bias[best_index] if mga.num_bias > 0 else None,
                x_val, y_val, args, shapes,
                scales=mga.scale[best_index] if mga.num_scale > 0 else None)
            mga.consider_best(best_index, pop_metrics["accuracy"],
                              pop_metrics["loss"], step)
        if args.diagnostics:
            diag = unpack_diagnostics(
                mga.diagnostics_packed(layer_sizes).numpy(), layer_sizes)
            diag["it"] = step
            diag_history.append(diag)
            if snapshot_due:
                p_snapshots.append(dict(
                    step=step, hist=probability_histogram(mga.probs())))
        if eval_due:
            log_eval(step, pop_metrics)
        if snapshot_due or step == args.iterations:
            if args.save_best:
                best_dumps.update(best_dump(step, mga))
                best_dumps["meta_json"] = np.asarray(json.dumps({
                    "num_bits": mga.num_bits,
                    "num_bias": mga.num_bias,
                    "num_scale": mga.num_scale,
                    "bitorder": "big",
                }))
                write_npz_atomic(best_path, best_dumps)
            if args.save_state:
                save_state(step)

    final = final_metrics(mga, x_val, y_val, x_test, y_test, args, shapes)
    record = {
        "method": "mga",
        "config": dict(vars(args)),
        "history": history,
        "test": final["test"],
        "val": final["val"],
        "wall_time_s": time.time() - started,
    }
    if record_diagnostics:
        record["diagnostics"] = diag_history
    if p_snapshots:
        record["p_snapshots"] = p_snapshots
    out.write_text(json.dumps(record, indent=2))
    print(f"Best-net test accuracy: {final['test']['accuracy']:.4f} | wrote {out}")
    if args.save_best:
        print(f"saved best-genome snapshots to {best_path}")
    if args.save_state:
        print(f"saved checkpoint to {args.save_state}")


if __name__ == "__main__":
    main()
