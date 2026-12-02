#!/usr/bin/env python3
"""
Orchestrates the memristor-noise sweeps of wann_car_noise (see
apps/README.md) and generates the corresponding figures in one go:

  1. INTENSITY sweep (--noise-scale, fixed t_inference) ->
     plot_car_noise.py -> "<prefix>_noise_robustness.png"
  2. TIME sweep (--t-inference, noise_scale fixed at 1.0, without the
     "simple" model because it does not depend on time) ->
     plot_car_noise_time.py -> "<prefix>_time_robustness.png"
  3. With --grid: a full scale×time grid (pcm/reram/reramcmo, not
     "simple") -> plot_car_noise_heatmap.py -> "<prefix>_heatmap_<model>.png"

It only evaluates episodes with an already trained network (via wann_car_noise) — it never
trains. Requires the compiled binary: cd build && ninja wann_car_noise (or
./build.sh).

--noise-scale is a scalar per binary invocation, so the intensity
sweep makes one call per (model, scale value). --t-inference, on the other hand,
accepts a comma-separated list in a SINGLE invocation, so the
time sweep (and each row of the grid) makes only one call per
(model, scale) with the full list of times.

With --weight-indices (instead of --weight-index) the sweeps above
are repeated for each shared weight of the list, concatenated in the same CSV
(the `weight` column already distinguishes them) — WANN's premise is stable
performance *across* weights, so it is worth seeing whether that also
holds under noise, not only for a fixed weight.

Usage:
  python wann_snn/scripts/run_car_noise_sweeps.py
  python wann_snn/scripts/run_car_noise_sweeps.py --noise-scales 0,1,2,3,4,5 --jobs 8
  python wann_snn/scripts/run_car_noise_sweeps.py --weight-indices 1,3,5
  python wann_snn/scripts/run_car_noise_sweeps.py --grid --noise-scales 0,1,2,3,4,5
  python wann_snn/scripts/run_car_noise_sweeps.py --net log/other_net.out \
      --weight-index 2 --prefix other_net
  python wann_snn/scripts/run_car_noise_sweeps.py --skip-plots   # only generates the CSVs
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import argparse
import builtins
import concurrent.futures
import functools
import io
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

# Without this, the order of the progress messages comes out mixed when capturing the
# stdout of a process that in turn launches subprocesses (Python's block
# buffering when stdout is not a terminal).
print = functools.partial(builtins.print, flush=True)

# CWD = workspace runs/wann_snn/ (see wasnn_paths.py); scripts are imported from this directory.

NOISE_MODELS = ["simple", "pcm", "reram", "reramcmo"]
BINARY = "./build/wann_car_noise"


def base_cmd(args, weight_index: int) -> list[str]:
    cmd = [BINARY, "-f", args.net, "-d", args.config,
           "--weight-index", str(weight_index),
           "--mode", args.mode,
           "--n-chips", str(args.n_chips),
           "--reads-per-chip", str(args.reads_per_chip),
           "--reramcmo-g-max", str(args.reramcmo_g_max),
           "--reramcmo-g-min", str(args.reramcmo_g_min),
           "--seeds", args.seeds]
    if args.override:
        cmd += ["-p", args.override]
    return cmd


def run_one(label: str, cmd: list[str], timeout: int) -> tuple[str, str]:
    """Runs one wann_car_noise and returns (label, raw stdout)."""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        sys.exit(f"[TIMEOUT] {label}: {' '.join(cmd)}")
    if proc.returncode != 0:
        sys.exit(f"[FAIL] {label}\n$ {' '.join(cmd)}\n{proc.stderr}")
    return label, proc.stdout


def combine_csv(outputs: list[tuple[str, str]], out_path: Path) -> None:
    """Concatenates several stdouts of wann_car_noise (each with its own
    header) into a single CSV, printing progress as they arrive."""
    parts = []
    for label, stdout in outputs:
        print(f"  ok: {label} ({len(stdout.splitlines()) - 1} rows)")
        parts.append(stdout)
    df = pd.concat([pd.read_csv(io.StringIO(p)) for p in parts], ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved: {out_path} ({len(df)} rows)")


def run_many(jobs_list: list[tuple[str, list[str]]], jobs: int, timeout: int,
             dry_run: bool) -> list[tuple[str, str]]:
    if dry_run:
        for label, cmd in jobs_list:
            print(f"[dry-run] {label}: {' '.join(cmd)}")
        return []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(lambda lc: run_one(lc[0], lc[1], timeout), jobs_list))


def weight_indices(args) -> list[int]:
    if args.weight_indices:
        return [int(w) for w in args.weight_indices.split(",")]
    return [args.weight_index]


def intensity_sweep(args) -> list[tuple[str, list[str]]]:
    jobs_list = []
    for wi in weight_indices(args):
        for model in NOISE_MODELS:
            for scale in args.noise_scales.split(","):
                cmd = base_cmd(args, wi) + ["--noise-model", model, "--noise-scale", scale]
                if model == "reram":
                    cmd += ["--t-inference", "1"]
                elif model == "reramcmo":
                    # t_inference=0 is a total bypass in this model (see
                    # memristor_noise.hpp) — 1s to exercise drift+read.
                    cmd += ["--t-inference", "1"]
                jobs_list.append((f"intensity wi={wi} model={model} scale={scale}", cmd))
    return jobs_list


# Models with a continuous time axis (any t_inference works) — ReRAM
# Wan2022 is left out of this list because it only accepts its 3 exact keys,
# it is handled separately in time_sweep()/grid_sweep().
CONTINUOUS_TIME_MODELS = ["pcm", "reramcmo"]


def time_sweep(args) -> list[tuple[str, list[str]]]:
    # "simple" does not depend on t_inference (it does not model drift) — it is excluded,
    # just as in plot_car_noise_time.py.
    jobs_list = []
    for wi in weight_indices(args):
        for model in CONTINUOUS_TIME_MODELS:
            times = args.time_points_pcm if model == "pcm" else args.time_points_reramcmo
            jobs_list.append((f"time wi={wi} model={model}", base_cmd(args, wi) +
                               ["--noise-model", model, "--noise-scale", "1.0",
                                "--t-inference", times]))
        jobs_list.append((f"time wi={wi} model=reram", base_cmd(args, wi) +
                           ["--noise-model", "reram", "--noise-scale", "1.0",
                            "--t-inference", args.time_points_reram]))
    return jobs_list


def grid_sweep(args) -> list[tuple[str, list[str]]]:
    # Full scale×time grid: one call per (model, scale), each
    # with the FULL list of times of that model (--t-inference
    # accepts CSV) — not one per (model,scale,time), which would be N times more
    # invocations for the same data.
    jobs_list = []
    for wi in weight_indices(args):
        model_times = [("pcm", args.time_points_pcm), ("reram", args.time_points_reram),
                        ("reramcmo", args.time_points_reramcmo)]
        for model, times in model_times:
            for scale in args.noise_scales.split(","):
                cmd = base_cmd(args, wi) + ["--noise-model", model, "--noise-scale", scale,
                                            "--t-inference", times]
                jobs_list.append((f"grid wi={wi} model={model} scale={scale}", cmd))
    return jobs_list


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", default="log/full_p3_car_ttfs_first_spike/ttfs_first_spike_pruned.out")
    ap.add_argument("--config", default="p/car_snn.json")
    ap.add_argument("--override", "-p", default=None)
    ap.add_argument("--weight-index", type=int, default=5)
    ap.add_argument("--weight-indices", default=None,
                     help="CSV of indices (0..5) — if given, it replaces --weight-index and repeats "
                          "each sweep for each one, concatenated ('weight' column distinguishes them)")
    ap.add_argument("--mode", default="per-synapse", choices=["shared", "per-synapse"])
    ap.add_argument("--n-chips", type=int, default=30)
    ap.add_argument("--reads-per-chip", type=int, default=1)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--noise-scales", default="0,0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0",
                     help="CSV of --noise-scale values (one call to the binary per value)")
    ap.add_argument("--time-points-pcm",
                     default="0,60,300,3600,21600,86400,604800,2592000,31536000",
                     help="CSV of --t-inference for PCM (continuous law: any value works). "
                          "Log grid from 60 s to 1 year, plus 0 as the 'just programmed' reference "
                          "(convention of Le Gallo et al. 2023 for evaluating aihwkit drift)")
    ap.add_argument("--time-points-reram", default="1,86400,172800",
                     help="CSV of --t-inference for ReRAM (must be EXACTLY these 3 keys)")
    ap.add_argument("--time-points-reramcmo",
                     default="0,60,300,3600,21600,86400,604800,2592000,31536000",
                     help="CSV of --t-inference for ReRAM CMO/HfOx (continuous drift, same as PCM; "
                          "t_inference=0 is a total bypass in this model, see memristor_noise.hpp)")
    ap.add_argument("--reramcmo-g-max", type=float, default=25.0,
                     help="g_max (µS) of ReRAM CMO/HfOx — no reliable default in aihwkit, "
                          "pass real measurements if you have them")
    ap.add_argument("--reramcmo-g-min", type=float, default=1.0,
                     help="g_min (µS) of ReRAM CMO/HfOx — no reliable default in aihwkit; "
                          "being > 0, the 'off' branch of each differential pair always "
                          "floats at at least g_min, even without noise")
    ap.add_argument("--prefix", default="car_ttfs_first_spike",
                     help="prefix for the CSVs (log/) and PNGs (graficos/Racing Car/)")
    ap.add_argument("--log-dir", default="log")
    ap.add_argument("--graficos-dir", default="graficos/Racing Car")
    ap.add_argument("--jobs", type=int, default=4, help="parallel wann_car_noise invocations")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per invocation")
    ap.add_argument("--grid", action="store_true",
                     help="in addition, runs the full scale×time grid and generates the heatmaps")
    ap.add_argument("--skip-intensity", action="store_true")
    ap.add_argument("--skip-time", action="store_true")
    ap.add_argument("--skip-plots", action="store_true", help="only generate the CSVs, not the figures")
    ap.add_argument("--dry-run", action="store_true", help="only print the commands, do not run anything")
    args = ap.parse_args()

    if not args.dry_run and not Path(BINARY).is_file():
        sys.exit(f"Error: {BINARY} does not exist. Build first: cd build && ninja wann_car_noise "
                  f"(or ./build.sh).")

    noise_csv = Path(args.log_dir) / f"{args.prefix}_noise_sweep.csv"
    time_csv = Path(args.log_dir) / f"{args.prefix}_time_sweep.csv"
    grid_csv = Path(args.log_dir) / f"{args.prefix}_grid_sweep.csv"
    noise_png = Path(args.graficos_dir) / f"{args.prefix}_noise_robustness.png"
    time_png = Path(args.graficos_dir) / f"{args.prefix}_time_robustness.png"

    if not args.skip_intensity:
        print("== Intensity sweep (--noise-scale) ==")
        outputs = run_many(intensity_sweep(args), args.jobs, args.timeout, args.dry_run)
        if outputs:
            combine_csv(outputs, noise_csv)

    if not args.skip_time:
        print("== Time sweep (--t-inference) ==")
        outputs = run_many(time_sweep(args), args.jobs, args.timeout, args.dry_run)
        if outputs:
            combine_csv(outputs, time_csv)

    if args.grid:
        print("== Scale×time grid ==")
        outputs = run_many(grid_sweep(args), args.jobs, args.timeout, args.dry_run)
        if outputs:
            combine_csv(outputs, grid_csv)

    if args.dry_run or args.skip_plots:
        return

    print("== Figures ==")
    title = f"{args.prefix} ({Path(args.net).stem}, {args.mode})"
    if noise_csv.is_file():
        subprocess.run([sys.executable, str(SCRIPTS / "plot_car_noise.py"),
                         "--csv", str(noise_csv), "--out", str(noise_png),
                         "--title", title], check=True)
    if time_csv.is_file():
        subprocess.run([sys.executable, str(SCRIPTS / "plot_car_noise_time.py"),
                         "--csv", str(time_csv), "--out", str(time_png),
                         "--title", title], check=True)
    if args.grid and grid_csv.is_file():
        for model in ("pcm", "reram", "reramcmo"):
            heatmap_png = Path(args.graficos_dir) / f"{args.prefix}_heatmap_{model}.png"
            subprocess.run([sys.executable, str(SCRIPTS / "plot_car_noise_heatmap.py"),
                             "--csv", str(grid_csv), "--noise-model", model,
                             "--out", str(heatmap_png), "--title", title], check=True)


if __name__ == "__main__":
    main()
