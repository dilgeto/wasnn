#!/usr/bin/env python3
"""
weight_sweep_eval.py - Evaluates an ALREADY TRAINED network (best.out of phase3/final)
at each of the 6 weights of the WANN sweep, using N seeds/episodes per
weight, and reports the mean and std per weight.

It is "level 1" recomputed from scratch for a specific model: the training
pipeline (screening_full.py) discards the vector of 6 rewards per weight and
only saves the final average (column original_fitness / peak_fitness). This
script rebuilds that vector by calling the wann_*_eval binary (already compiled)
once per weight, reusing evalEpisodes() instead of retraining anything.

Requires the *_eval binaries compiled in build/ (make/cmake --build already
run) and the saved network file (*_best.out of log/full_p3_.../).

Usage:
  # Phase 3 config (override parameters) + the task's base config
  python wann_snn/scripts/weight_sweep_eval.py --task acrobot \
      --net log/full_p3_acrobot_small_rate_argmax/rank00_seed00_best.out \
      --override screening_full/acrobot_small_rate_argmax/p3_configs/rank00_seed00.json \
      --n 10 --seed 0 \
      --out screening_full/acrobot_small_rate_argmax/weight_sweep_best.csv

  # Without override (uses the task's base config as is)
  python wann_snn/scripts/weight_sweep_eval.py --task mountain_car \
      --net log/snn_mountain_car_best.out --n 10 --seed 0 --out sweep.csv
"""

from __future__ import annotations

from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

# ── Per-task definition (eval executable, base config, sweep weights) ────────
# The weight_vals values must coincide exactly with WEIGHT_VALS in
# the .cpp of each task (Snn*Task.cpp); N_WEIGHTS=6 in the four tasks.
TASK_EVAL: dict[str, dict] = {
    "acrobot": {
        "executable":  "./build/wann_acrobot_eval",
        "base_config": "p/acrobot_snn.json",
        "weight_vals": [0.5, 1.0, 2.0, 3.0, 5.0, 8.0],   # acrobot: was 0.5..3 (step .5) until 2026-11-23
    },
    "car": {
        "executable":  "./build/wann_car_eval",
        "base_config": "p/car_snn.json",
        "weight_vals": [0.5, 1.0, 2.0, 3.0, 5.0, 8.0],
    },
    "mountain_car": {
        "executable":  "./build/wann_mountain_car_eval",
        "base_config": "p/mountain_car_snn.json",
        "weight_vals": [0.5, 1.0, 1.5, 2.0, 5.0, 8.0],
    },
    "disc_mc": {
        "executable":  "./build/wann_disc_mc_eval",
        "base_config": "p/disc_mc_snn.json",
        "weight_vals": [0.5, 1.0, 2.0, 3.0, 5.0, 8.0],
    },
}

_SUMMARY_RE = re.compile(
    r"\[(Shaped|Original)\]\s+Mean=(-?[\d.]+)\s+StdDev=(-?[\d.]+)\s+"
    r"Min=(-?[\d.]+)\s+Max=(-?[\d.]+)"
)


def build_merged_config(base_config: str, override: str | None, tmp_path: Path) -> Path:
    """Combines the task's base config with the phase3 override (if given)
    and writes it to tmp_path. The *_eval binary only accepts ONE file (-d)."""
    merged = json.load(open(base_config))
    if override is not None:
        merged.update(json.load(open(override)))
    tmp_path.write_text(json.dumps(merged, indent=2))
    return tmp_path


def run_one_weight(executable: str, net: str, cfg: Path, weight: float,
                    n_episodes: int, seed: int) -> dict:
    cmd = [executable, "-f", net, "-d", str(cfg),
           "-w", str(weight), "-n", str(n_episodes), "-s", str(seed)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{executable} failed (exit {proc.returncode}) with weight={weight}:\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )

    row: dict = {"weight_val": weight}
    for kind, mean, std, mn, mx in _SUMMARY_RE.findall(proc.stdout):
        prefix = "shaped" if kind == "Shaped" else "orig"
        row[f"{prefix}_mean"] = float(mean)
        row[f"{prefix}_std"]  = float(std)
        row[f"{prefix}_min"]  = float(mn)
        row[f"{prefix}_max"]  = float(mx)

    if "shaped_mean" not in row or "orig_mean" not in row:
        raise RuntimeError(
            f"Could not parse the summary of {executable} for weight={weight}. "
            f"Full output:\n{proc.stdout}"
        )
    return row


def sweep(task: str, net: str, override: str | None, base: str | None,
          exe: str | None, n_episodes: int, seed: int) -> pd.DataFrame:
    td = TASK_EVAL[task]
    executable  = exe or td["executable"]
    base_config = base or td["base_config"]

    if not Path(executable).exists():
        print(f"ERROR: {executable} not found. Build first (build/).", file=sys.stderr)
        sys.exit(1)
    if not Path(net).exists():
        print(f"ERROR: network not found: {net}", file=sys.stderr)
        sys.exit(1)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        cfg_path = build_merged_config(base_config, override, Path(tf.name))

    rows = []
    for wi, weight in enumerate(td["weight_vals"]):
        print(f"  [{wi+1}/{len(td['weight_vals'])}] weight={weight} "
              f"({n_episodes} episodes, base seed={seed})...")
        row = run_one_weight(executable, net, cfg_path, weight, n_episodes, seed)
        row["weight_idx"] = wi
        rows.append(row)

    cfg_path.unlink(missing_ok=True)

    cols = ["weight_idx", "weight_val",
            "shaped_mean", "shaped_std", "shaped_min", "shaped_max",
            "orig_mean", "orig_std", "orig_min", "orig_max"]
    return pd.DataFrame(rows)[cols]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=list(TASK_EVAL))
    ap.add_argument("--net", required=True, help="Trained network (*_best.out)")
    ap.add_argument("--override", default=None,
                     help="JSON of phase3 overrides (screening_full/.../p3_configs/rankXX_seedXX.json). "
                          "It is merged onto the task's base config.")
    ap.add_argument("--base", default=None, help="Override of the task's base config")
    ap.add_argument("--exe", default=None, help="Override of the *_eval executable")
    ap.add_argument("--n", type=int, default=10, help="Episodes (seeds) per weight (default: 10)")
    ap.add_argument("--seed", type=int, default=0, help="Base seed (episodes use seed..seed+n-1)")
    ap.add_argument("--out", required=True, help="Output CSV")
    args = ap.parse_args()

    df = sweep(args.task, args.net, args.override, args.base, args.exe,
               args.n, args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"\n{df.to_string(index=False, float_format=lambda x: f'{x:.2f}')}")
    print(f"\nResults -> {out_path}")


if __name__ == "__main__":
    main()
