#!/usr/bin/env python3
"""
bootstrap_compare_car_odin_manual.py — ODIN vs ANN bootstrap for ONE car
model already chosen by hand (a specific .out/.wi, e.g. a network pruned by hand that
does not come from a run_key of screening_full.py --mode phase3). Unlike
bootstrap_compare_car_odin_auto.py, this does NOT revalidate or pick a winner
among several seeds/weights — it assumes you already know which model and which weight you want
to evaluate, and goes straight to the bootstrap. Runs ON the board (root, overlay already
loaded via odin_bootstrap.py) — see bootstrap_compare_car_odin_auto.py for
those requirements.

Nothing is trained here either.

Usage:
  sudo python3 wann_snn/scripts/bootstrap_compare_car_odin_manual.py \\
      --model-file /home/xilinx/.../ttfs_first_spike_pruned.out \\
      --window-ms 20 --n 30
  # explicit --weight-index instead of reading it from the neighbouring .wi:
  sudo python3 wann_snn/scripts/bootstrap_compare_car_odin_manual.py \\
      --model-file net.out --weight-index 5 --window-ms 20 --n 30 \\
      --out-dir bootstrap_results/net_pruned_odin
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import os
import sys
from pathlib import Path

_REPO_ROOT = WS
sys.path.insert(0, str(SCRIPTS))

from bootstrap_compare_car_auto import ANN_EVAL_BIN, ANN_MODEL, make_eval_ann
from bootstrap_compare_car_odin_auto import run_odin_episodes
from bootstrap_compare_lib import build_arg_parser, run_comparison
from eval_p3_weights import TASKS


def main() -> None:
    ap = build_arg_parser(__doc__, default_out_dir=None)
    ap.add_argument("--model-file", required=True, dest="model_file",
                    help="Already trained car network (.out, exportNet/importNet format).")
    ap.add_argument("--weight-index", type=int, default=None, dest="weight_index",
                    help="Index into SnnCarTask::WEIGHT_VALS (0..5) to use. "
                         "Default: read <model_file without extension>.wi (the "
                         "same file written by DataGatherer::save).")
    ap.add_argument("--base-config", default=TASKS["car"]["base_config"], dest="base_config")
    ap.add_argument("--ann-bin", default=ANN_EVAL_BIN, dest="ann_bin")
    ap.add_argument("--ann-model", default=ANN_MODEL, dest="ann_model")
    ap.add_argument("--window-ms", type=float, default=40.0, dest="window_ms",
                    help="SIM_WINDOW_MS/snn_window_ms with which this model was "
                         "trained (default: 40, the repo's base). A pruned "
                         "model may use another window (e.g. 20).")
    args = ap.parse_args()

    model_path = Path(args.model_file)
    if not model_path.exists():
        sys.exit(f"ERROR: {model_path} no existe.")

    weight_index = args.weight_index
    if weight_index is None:
        wi_path = model_path.with_suffix(".wi")
        if not wi_path.exists():
            sys.exit(f"ERROR: --weight-index was not given and {wi_path} does not exist. "
                     f"Provide one of the two.")
        weight_index = int(wi_path.read_text().strip())
        print(f"weight_index read from {wi_path}: {weight_index}")

    if args.out_dir is None:
        args.out_dir = f"bootstrap_results/{model_path.stem}_odin"

    print(f"\n── Evaluating ODIN (real hardware): {model_path}  "
          f"weight_index={weight_index}  window_ms={args.window_ms}  "
          f"{args.n} episodes...")
    rewards_odin = run_odin_episodes(model_path, weight_index, args.base_config,
                                     args.window_ms, args.n, args.seed0, args.timeout)

    eval_ann = make_eval_ann(args.ann_bin, args.ann_model)
    print(f"Evaluating ANN (native PPO, {args.ann_model}): {args.n} episodes...")
    rewards_ann = eval_ann(args.n, args.seed0, args.timeout)

    run_comparison(rewards_odin, rewards_ann, args,
                  suptitle=f"Racing Car ({model_path.name}) — ODIN vs ANN (PPO), "
                           f"unpaired bootstrap",
                  plot_stem=f"{model_path.stem}_odin_vs_ann",
                  ann_label="ANN (PPO)", snn_label="ODIN")


if __name__ == "__main__":
    main()
