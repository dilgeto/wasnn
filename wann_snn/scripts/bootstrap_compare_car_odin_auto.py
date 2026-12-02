#!/usr/bin/env python3
"""
bootstrap_compare_car_odin_auto.py — like bootstrap_compare_car_auto.py
(revalidates the Car run_key, picks the winning (seed, weight), bootstrap against
the ANN), but evaluates the winning model on the real ODIN core (ZCU104/PYNQ) instead
of the software simulator. Runs ON the board (needs /dev/mem with
root permissions to talk to ODIN via OdinDriver, and the overlay already loaded
— see odin_bootstrap.py).

The selection of the winning (seed, weight) is still done in software
(wann_eval_weights_car, as always) — only the final step of evaluating
N episodes changes from "run on the simulator" to "export + run on
ODIN". Nothing is trained here either.

Usage (on the ZCU104, with the overlay already loaded via odin_bootstrap.py):
  sudo python3 wann_snn/scripts/bootstrap_compare_car_odin_auto.py \\
      --run-key car_ttfs_first_spike_pruned --window-ms 20 --n 30
  sudo python3 wann_snn/scripts/bootstrap_compare_car_odin_auto.py \\
      --run-key car_ttfs_first_spike_40ms --skip-revalidation
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = WS
sys.path.insert(0, str(SCRIPTS))

from bootstrap_auto_lib import build_auto_arg_parser, run_auto_comparison
from bootstrap_compare_car_auto import ANN_EVAL_BIN, ANN_MODEL, make_eval_ann
from eval_p3_weights import TASKS

ODIN_EXPORT_BIN = "./build/wann_car_odin_export"
ODIN_EVAL_BIN   = "./build/wann_car_odin_eval"


def run_odin_episodes(model_path: Path, weight_index: int, base_config: str,
                      window_ms: float, n: int, seed0: int,
                      timeout: int | None) -> np.ndarray:
    """Exports an already trained car model (.out) to an ODIN config and runs n
    real episodes on hardware (one process per run, --csv only once
    with -n n) — the block shared by the --run-key mode (revalidation +
    automatic winner, this function) and bootstrap_compare_car_odin_manual.py
    (a specific .out by hand, without revalidation)."""
    for b in (ODIN_EXPORT_BIN, ODIN_EVAL_BIN):
        if not Path(b).exists():
            print(f"ERROR: {b} does not exist. Build with "
                  f"-DWANN_ODIN_HW=ON first.", file=sys.stderr)
            sys.exit(1)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_json = Path(tmpdir) / "odin_config.json"
        export_cmd = [ODIN_EXPORT_BIN, "-f", str(model_path), "-d", base_config,
                     "-w", str(weight_index), "-o", str(cfg_json)]
        proc = subprocess.run(export_cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            raise RuntimeError("wann_car_odin_export failed (mixed-sign node "
                               "without split, or network > 256 neurons?)")

        eval_cmd = [ODIN_EVAL_BIN, "-c", str(cfg_json), "-d", base_config,
                   "-n", str(n), "-s", str(seed0), "-m", str(window_ms), "--csv"]
        proc = subprocess.run(eval_cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            raise RuntimeError("wann_car_odin_eval failed on real hardware "
                               "(did you run as root? has odin_bootstrap.py already loaded "
                               "the overlay? does OdinRegisters.h have the "
                               "real addresses?)")
        df = pd.read_csv(pd.io.common.StringIO(proc.stdout))
        return df["reward"].to_numpy(dtype=float)


def make_eval_odin(window_ms: float):
    def eval_odin(task: str, winner: pd.Series, n: int, seed0: int, omp: int,
                 timeout: int | None) -> np.ndarray:
        """Evaluates the WINNING model of the revalidation (run_key/rank/seed_idx
        chosen automatically) on hardware — see run_odin_episodes()."""
        assert task == "car", "bootstrap_compare_car_odin_auto.py is only for car"
        td = TASKS[task]
        run_key, rank, seed_idx = winner["run_key"], int(winner["rank"]), int(winner["seed_idx"])
        weight_index = int(winner["weight_index"])
        model_path = Path("log") / f"full_p3_{run_key}" / f"rank{rank:02d}_seed{seed_idx:02d}_best.out"
        return run_odin_episodes(model_path, weight_index, td["base_config"],
                                 window_ms, n, seed0, timeout)
    return eval_odin


def main() -> None:
    ap = build_auto_arg_parser(__doc__, "car")
    ap.add_argument("--ann-bin", default=ANN_EVAL_BIN, dest="ann_bin")
    ap.add_argument("--ann-model", default=ANN_MODEL, dest="ann_model")
    ap.add_argument("--window-ms", type=float, default=40.0, dest="window_ms",
                    help="SIM_WINDOW_MS of the exported model — it is not in "
                         "car_snn.json, it is a compile-time #define in "
                         "SnnCarTask.h (default: 40, the repo's base). A "
                         "pruned model may use another window (e.g. 20).")
    args = ap.parse_args()

    run_auto_comparison(
        "car", args, make_eval_ann(args.ann_bin, args.ann_model),
        ann_desc=f"native PPO, {args.ann_model}", ann_label="PPO", task_label="Racing Car",
        eval_target_fn=make_eval_odin(args.window_ms),
        target_label="ODIN", target_desc="ODIN (hardware real)",
        plot_suffix="odin_vs_ann")


if __name__ == "__main__":
    main()
