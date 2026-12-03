"""Smoke tests for the experiment command-line entry points.

Every argparse-based runner and plotter must at least import and print its
help. Tiny ES/GES/MGA runs then exercise the shared runner plumbing end to
end, including the history ordering invariant: the last history entry must
describe the same mode net as the final val metrics. A tiny multi-layer
grouped MGA sweep checks the sweep's banked best-so-far reporting.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"

HELP_SCRIPTS = [
    "plot_convergence.py",
    "plot_cr05_collapse.py",
    "plot_long_ste.py",
    "plot_mga_run.py",
    "plot_mga_sweep.py",
    "plot_paper_sweep.py",
    "plot_theta_expectations.py",
    "plot_theta_neurons.py",
    "run_es.py",
    "run_ges.py",
    "run_mga.py",
    "run_mga_sweep.py",
    "run_paper_sweep.py",
    "run_ste.py",
]

SMALL_COMMON = [
    "--hidden", "4",
    "--layers", "1",
    "--population", "4",
    "--iterations", "1",
    "--fitness-batch", "8",
    "--chunk", "8",
    "--eval-every", "0",
    "--seed", "7",
]


def env():
    out = os.environ.copy()
    out["TF_USE_LEGACY_KERAS"] = "1"
    out["PYTHONUNBUFFERED"] = "1"
    return out


def run(args, timeout=300):
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        env=env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def check_help():
    for name in HELP_SCRIPTS:
        path = EXPERIMENTS / name
        assert path.exists(), f"missing entry point: {path}"
        proc = run([str(path), "--help"], timeout=180)
        assert proc.returncode == 0, (
            f"{name} --help failed (rc {proc.returncode}):\n"
            f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
        )
        print(f"help OK: {name}")


def check_search(script, extra, method, tmp):
    out = tmp / f"{method}.json"
    proc = run([str(EXPERIMENTS / script), *SMALL_COMMON, *extra,
                "--out", str(out)], timeout=300)
    assert proc.returncode == 0, (
        f"{script} failed (rc {proc.returncode}):\n"
        f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    )
    rec = json.loads(out.read_text())
    assert rec["method"] == method, rec["method"]
    assert rec["config"]["iterations"] == 1
    assert len(rec["history"]) == 1, len(rec["history"])
    last = rec["history"][-1]
    assert last["step"] == 1
    assert last["mode_val_loss"] == rec["val"]["loss"], (
        "history is not logged after the final update")
    assert last["mode_val_acc"] == rec["val"]["accuracy"], (
        "history is not logged after the final update")
    assert {"loss", "accuracy"} <= set(rec["test"])
    print(f"tiny {method} run OK")


def check_mga(tmp):
    script = EXPERIMENTS / "run_mga.py"
    out = tmp / "mga.json"
    args = [
        str(script),
        "--hidden", "4", "--layers", "1", "--population", "2",
        "--p-init", "0.3", "--deme", "2", "--iterations", "1",
        "--fitness-batch", "8", "--chunk", "8", "--eval-every", "0",
        "--seed", "7", "--group", "8", "--scale-std", "0.01",
        "--bias-mode", "frozen", "--diagnostics", "--save-best",
        "--out", str(out),
    ]
    proc = run(args, timeout=300)
    assert proc.returncode == 0, (
        f"run_mga.py failed (rc {proc.returncode}):\n"
        f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    )
    rec = json.loads(out.read_text())
    assert rec["method"] == "mga"
    assert rec["config"]["bias_mode"] == "frozen"
    assert rec["config"]["p_init"] == 0.3
    assert len(rec["history"]) == 1
    last = rec["history"][-1]
    assert last["step"] == 1
    assert last["best_val_acc"] == rec["val"]["accuracy"]
    assert abs(last["best_val_loss"] - rec["val"]["loss"]) < 1e-5
    assert {"pop_best_val_acc", "pop_best_val_loss"} <= set(last)
    assert len(rec["diagnostics"]) == 1
    assert rec["p_snapshots"] and rec["p_snapshots"][0]["step"] == 1
    best_path = out.with_name(out.stem + "_best.npz")
    assert best_path.exists(), best_path
    with np.load(best_path, allow_pickle=False) as best:
        assert "bits_it00001" in best.files
        assert "val_acc_it00001" in best.files
    assert {"loss", "accuracy"} <= set(rec["test"])
    print("tiny mga run OK")


def check_mga_sweep(tmp):
    script = EXPERIMENTS / "run_mga_sweep.py"
    out_dir = tmp / "mga_sweep"
    tag = "p4_d2_b8_cr0.5_h4x2_g4_ss0.01_scr0.5_frozen_pi0.6"
    proc = run([
        str(script),
        "--demelist", "2", "--crossrates", "0.5", "--seeds", "7",
        "--population", "4", "--hidden", "4", "--layers", "2",
        "--iterations", "3", "--eval-every", "1", "--eval-chunk", "64",
        "--fitness-batch", "8", "--activation", "sign", "--scale", "he",
        "--group", "4", "--scale-std", "0.01", "--scale-crossrate", "0.5",
        "--p-init", "0.6", "--bias-mode", "frozen",
        "--out-dir", str(out_dir),
    ], timeout=300)
    assert proc.returncode == 0, (
        f"run_mga_sweep.py failed (rc {proc.returncode}):\n"
        f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    )
    rec = json.loads((out_dir / tag / f"{tag}_s7.json").read_text())
    assert rec["config"]["layers"] == 2
    assert rec["config"]["group"] == 4
    assert rec["config"]["bias_mode"] == "frozen"
    assert rec["config"]["p_init"] == 0.6
    assert [h["step"] for h in rec["history"]] == [1, 2, 3]
    assert all("bestsofar_val_acc" in h for h in rec["history"])
    peak = max(h["best_val_acc"] for h in rec["history"])
    assert abs(rec["val"]["best_net_acc"] - peak) < 1e-6, (
        "final val metrics do not describe the banked best-so-far")
    assert {"best_net_loss", "best_net_acc"} <= set(rec["test"])
    print("tiny mga sweep OK")


def check_mga_resume(tmp):
    script = EXPERIMENTS / "run_mga.py"
    common = [
        str(script),
        "--hidden", "4", "--layers", "1", "--population", "2",
        "--deme", "2", "--fitness-batch", "8", "--chunk", "8",
        "--eval-every", "2", "--seed", "7", "--group", "4",
        "--scale-std", "0.01",
    ]
    full_json = tmp / "mga_full.json"
    full_state = tmp / "mga_full.npz"
    part_json = tmp / "mga_part.json"
    part_state = tmp / "mga_part.npz"

    proc = run(common + ["--iterations", "4", "--out", str(full_json),
                         "--save-state", str(full_state)], timeout=300)
    assert proc.returncode == 0, (
        f"full MGA run failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    proc = run(common + ["--iterations", "2", "--out", str(part_json),
                         "--save-state", str(part_state)], timeout=300)
    assert proc.returncode == 0, (
        f"partial MGA run failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    proc = run(common + ["--iterations", "4", "--resume-state", str(part_state),
                         "--save-state", str(part_state)], timeout=300)
    assert proc.returncode == 0, (
        f"resumed MGA run failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")

    full = json.loads(full_json.read_text())
    part = json.loads(part_json.read_text())
    assert [h["step"] for h in part["history"]] == [2, 4]
    assert part["test"]["accuracy"] == full["test"]["accuracy"]
    assert part["val"]["accuracy"] == full["val"]["accuracy"]
    assert abs(part["test"]["loss"] - full["test"]["loss"]) < 1e-6
    with np.load(full_state, allow_pickle=False) as a, \
            np.load(part_state, allow_pickle=False) as b:
        for key in ("step", "mga_population", "mga_bias", "mga_scale",
                    "mga_fitness", "mga_gen_state", "mga_gen_algorithm",
                    "mga_pair_rng", "mga_best_bits", "mga_best_bias",
                    "mga_best_scale", "mga_best_val_acc", "mga_best_val_loss",
                    "mga_best_step", "fitness_rng", "fitness_cycle"):
            assert key in a.files and key in b.files, key
            assert np.array_equal(a[key], b[key]), key
    print("tiny mga resume OK")


def main():
    check_help()
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        check_search("run_es.py",
                     ["--table-rows", "0", "--sigma", "0"], "es", tmp)
        check_search("run_ges.py",
                     ["--table-rows", "0", "--sigma", "1"], "ges", tmp)
        check_mga(tmp)
        check_mga_sweep(tmp)
        check_mga_resume(tmp)
    print("entry points OK")


if __name__ == "__main__":
    main()
