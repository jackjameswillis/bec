"""Figures for individual microbial-GA runs.

Reads JSONs written by ``experiments/run_mga.py`` (``--diagnostics`` adds the
entropy/commitment panels) and writes PDF+PNG pairs into the output directory
(default ``figures/mga/``):

- ``*_accuracy``  best-so-far and current-population-best validation accuracy
  and loss vs step;
- ``*_diagnostics`` population-mean entropy/commitment and fitness stats vs
  step;
- ``*_p_hist`` p-histogram snapshots recorded by ``--diagnostics``.

Usage:
  /path/to/python experiments/plot_mga_run.py \
      [--in-dir results] [--pattern 'mga_*.json'] [--out-dir figures/mga]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10,
                     "legend.fontsize": 8, "axes.grid": True,
                     "grid.alpha": 0.3})

ROOT = Path(__file__).resolve().parents[1]


def load_runs(in_dir, pattern):
    runs = []
    for path in sorted(Path(in_dir).glob(pattern)):
        rec = json.loads(path.read_text())
        if rec.get("method") == "mga":
            runs.append((path, rec))
    return runs


def title(rec):
    cfg = rec["config"]
    layers = cfg.get("layers", 1)
    depth = f"x{layers}" if layers != 1 else ""
    return (f"MGA h{cfg.get('hidden', '?')}{depth} "
            f"{cfg.get('activation', '?')} P{cfg.get('population', '?')} "
            f"d{cfg.get('deme', '?')} cr{cfg.get('crossrate', '?')}")


def save(fig, out_dir, name):
    for ext in (".pdf", ".png"):
        fig.savefig(out_dir / (name + ext), bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_dir / (name + ".pdf"))


def plot_accuracy(rec, path, out_dir):
    history = rec.get("history", [])
    if not history:
        return False
    steps = np.array([h["step"] for h in history])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i, (key, ylabel) in enumerate(
            (("acc", "validation accuracy"), ("loss", "validation loss"))):
        ax = axes[i]
        ax.plot(steps, [h[f"best_val_{key}"] for h in history],
                lw=2, label="best-so-far")
        if all(f"pop_best_val_{key}" in h for h in history):
            ax.plot(steps, [h[f"pop_best_val_{key}"] for h in history],
                    lw=1.3, alpha=0.8, label="population best")
        ax.set_xlabel("iteration")
        ax.set_ylabel(ylabel)
        ax.legend()
    if "pop_best_val_loss" in history[0]:
        axes[1].set_yscale("log")
    fig.suptitle(title(rec))
    fig.tight_layout()
    save(fig, out_dir, path.stem + "_accuracy")
    return True


def plot_diagnostics(rec, path, out_dir):
    diag = rec.get("diagnostics", [])
    if not diag:
        return False
    its = np.array([d["it"] for d in diag])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    ax = axes[0]
    ax.plot(its, [d["entropy_bits"] for d in diag], lw=1.5)
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("per-bit entropy (bits)")
    ax.set_title("population-mean entropy")
    ax = axes[1]
    ax.plot(its, [d["committed_frac"] for d in diag], lw=1.5)
    ax.set_xlabel("iteration")
    ax.set_ylabel("committed fraction")
    ax.set_title("committed fraction")
    ax = axes[2]
    ax.plot(its, [d["f_mean"] for d in diag], lw=1.5, label="mean")
    ax.plot(its, [d["f_max"] for d in diag], lw=1.2, alpha=0.8, label="max")
    ax.set_xlabel("iteration")
    ax.set_ylabel("fitness")
    ax.set_title("training-batch fitness")
    ax.legend()
    fig.suptitle(title(rec))
    fig.tight_layout()
    save(fig, out_dir, path.stem + "_diagnostics")
    return True


def plot_p_hist(rec, path, out_dir):
    snaps = rec.get("p_snapshots", [])
    if not snaps:
        return False
    fig, axes = plt.subplots(1, len(snaps), figsize=(2.1 * len(snaps), 2.4),
                             squeeze=False)
    for ax, snap in zip(axes[0], snaps):
        counts = np.asarray(snap["hist"], dtype=float)
        counts /= max(counts.sum(), 1.0)
        ax.bar(np.arange(len(counts)), counts, width=1.0, color="C0")
        ax.set_xlim(-0.5, len(counts) - 0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"it {snap['step']}")
    fig.suptitle(title(rec))
    fig.tight_layout()
    save(fig, out_dir, path.stem + "_p_hist")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", default=None,
                        help="run directory (default: <repo>/results)")
    parser.add_argument("--pattern", default="mga_*.json",
                        help="glob for MGA run JSONs")
    parser.add_argument("--out-dir", default=None,
                        help="figure directory (default: <repo>/figures/mga)")
    args = parser.parse_args()
    in_dir = Path(args.in_dir) if args.in_dir else ROOT / "results"
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "figures" / "mga"
    runs = load_runs(in_dir, args.pattern)
    if not runs:
        raise SystemExit(
            f"no MGA JSONs matching {args.pattern!r} under {in_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    made = {"accuracy": 0, "diagnostics": 0, "p_hist": 0}
    for path, rec in runs:
        made["accuracy"] += plot_accuracy(rec, path, out_dir)
        made["diagnostics"] += plot_diagnostics(rec, path, out_dir)
        made["p_hist"] += plot_p_hist(rec, path, out_dir)
    print(f"{len(runs)} runs: " + ", ".join(f"{k}={v}" for k, v in made.items()))


if __name__ == "__main__":
    main()
