"""Orchestrates the noise sweeps of a checkpoint and generates the figures (port of wann_snn's `run_car_noise_sweeps.py`).

  1. INTENSITY (--noise-scales, fixed t)        -> <prefix>_noise_sweep.csv  -> *_noise_robustness.png
  2. TIME (--time-points-*, scale 1.0)          -> <prefix>_time_sweep.csv   -> *_time_robustness.png
  3. --grid: scale×time grid                    -> <prefix>_grid_sweep.csv   -> *_heatmap_<model>.png
  4. --ablation: one mechanism active at a time  -> <prefix>_ablation.csv     -> *_ablation_<model>.png
     (programming only / read only / drift only, on pcm and reramcmo, which separate them)
  5. whenever there is intensity: *_rmse.png (return vs effective weight error)

Each noise_eval.py invocation loads the checkpoint once and sweeps scales and times inside, so
there is one job per model (per mechanism in the ablation), in parallel with --jobs. The intermediate CSVs go to
<out-dir>/parts/. It always includes a noise-free reference (`--noise-model none`) in the intensity CSV.

    python scripts/run_noise_sweeps.py runs/Pendulum-lif-s0/final.pt --n-chips 20 --jobs 3 --grid --ablation
    python scripts/run_noise_sweeps.py runs/Pendulum-lif-s0/final.pt --dry-run     # only prints the commands
"""
import argparse
import concurrent.futures
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
NOISE_EVAL = str(HERE / "noise_eval.py")
PLOT = str(HERE / "plot_noise.py")
MODELS = ["simple", "pcm", "reram", "reramcmo"]
# Models that separate programming / read / drift (reram uses a single value for the three)
ABLATION_MODELS = ["pcm", "reramcmo"]
MECHANISMS = {"programming": ("--prog-noise-scale", "--read-noise-scale", "--drift-scale"),
              "read": ("--read-noise-scale", "--prog-noise-scale", "--drift-scale"),
              "drift": ("--drift-scale", "--prog-noise-scale", "--read-noise-scale")}


def base_cmd(a):
    return [sys.executable, NOISE_EVAL, str(a.checkpoint), "--seeds", *map(str, a.seeds), "--n-chips", str(a.n_chips),
            "--reads-per-chip", str(a.reads_per_chip), "--episodes", str(a.episodes), "--device", a.device,
            "--reramcmo-g-max", str(a.reramcmo_g_max), "--reramcmo-g-min", str(a.reramcmo_g_min),
            "--n-levels", str(a.n_levels)]


def times_for(a, model):
    return {"pcm": a.time_points_pcm, "reram": a.time_points_reram, "reramcmo": a.time_points_reramcmo}[model]


def intensity_jobs(a, parts):
    jobs = [("intensity none", "", base_cmd(a) + ["--noise-model", "none", "--out", str(parts / "intensity_none.csv")])]
    for m in MODELS:
        # reram only accepts its exact keys; reramcmo with t=0 is a total bypass: 1 s exercises the three mechanisms
        t = ["--t-inference", "1"] if m in ("reram", "reramcmo") else []
        jobs.append((f"intensity {m}", "", base_cmd(a) + ["--noise-model", m, "--noise-scales", a.noise_scales, *t,
                                                           "--out", str(parts / f"intensity_{m}.csv")]))
    return jobs


def time_jobs(a, parts):  # `simple` has no drift: it is excluded, as in plot_noise.py
    return [(f"time {m}", "", base_cmd(a) + ["--noise-model", m, "--noise-scales", "1.0", "--t-inference", times_for(a, m),
                                              "--out", str(parts / f"time_{m}.csv")]) for m in ("pcm", "reram", "reramcmo")]


def grid_jobs(a, parts):
    return [(f"grid {m}", "", base_cmd(a) + ["--noise-model", m, "--noise-scales", a.noise_scales, "--t-inference",
                                              times_for(a, m), "--out", str(parts / f"grid_{m}.csv")])
            for m in ("pcm", "reram", "reramcmo")]


def ablation_jobs(a, parts):
    jobs = []
    for m in ABLATION_MODELS:
        t = ["--t-inference", "1"] if m == "reramcmo" else ["--t-inference", a.ablation_t]
        for tag, (on, off1, off2) in MECHANISMS.items():
            # the active mechanism follows --noise-scales; the other two stay at 0
            jobs.append((f"ablation {m} {tag}", f"{m}:{tag}",
                         base_cmd(a) + ["--noise-model", m, "--noise-scales", a.noise_scales, off1, "0", off2, "0", *t,
                                        "--out", str(parts / f"ablation_{m}_{tag}.csv")]))
    return jobs


def run_one(label, cmd, timeout):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        sys.exit(f"[TIMEOUT] {label}: {' '.join(cmd)}")
    if proc.returncode != 0:
        sys.exit(f"[FAIL] {label}\n$ {' '.join(cmd)}\n{proc.stderr}")
    print(f"  ok: {label}", flush=True)


def run_many(jobs, a):
    """Runs the jobs (in parallel) and returns [(tag, partial_csv)]; with --dry-run it only prints them."""
    if a.dry_run:
        for label, _, cmd in jobs:
            print(f"[dry-run] {label}: {' '.join(cmd)}")
        return []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(lambda j: run_one(j[0], j[2], a.timeout), jobs))
    return [(tag, Path(cmd[cmd.index("--out") + 1])) for _, tag, cmd in jobs]


def combine(parts, out_csv, tagged=False):
    frames = []
    for tag, path in parts:
        df = pd.read_csv(path)
        if tagged:
            df["tag"] = tag
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv} ({len(out)} rows)")


def plot(kind, csv, png, title, *extra):
    subprocess.run([sys.executable, PLOT, "--kind", kind, "--csv", str(csv), "--out", str(png), "--title", title, *extra],
                   check=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--n-chips", type=int, default=20)
    ap.add_argument("--reads-per-chip", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=10, help="episodes per read")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-levels", type=int, default=0, help="conductance quantization (<=1: continuous)")
    ap.add_argument("--noise-scales", default="0,0.5,1,2,3,4", help="scales of the intensity, grid and ablation sweeps")
    ap.add_argument("--time-points-pcm", default="0,60,300,3600,21600,86400,604800,2592000,31536000",
                    help="s since programming; log grid from 60 s to 1 year plus 0 = just programmed")
    ap.add_argument("--time-points-reram", default="1,86400,172800", help="must be EXACTLY these 3 keys")
    ap.add_argument("--time-points-reramcmo", default="0,60,300,3600,21600,86400,604800,2592000,31536000",
                    help="t=0 is a total bypass in this model")
    ap.add_argument("--ablation-t", default="86400",
                    help="t (s) of the ablation on PCM; at t=0 PCM's drift does not act, so do not use 0")
    ap.add_argument("--reramcmo-g-max", type=float, default=25.0)
    ap.add_argument("--reramcmo-g-min", type=float, default=1.0)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: <checkpoint folder>/noise")
    ap.add_argument("--prefix", default=None, help="default: name of the checkpoint's folder")
    ap.add_argument("--title", default=None)
    ap.add_argument("--jobs", type=int, default=3, help="parallel invocations of noise_eval.py")
    ap.add_argument("--timeout", type=int, default=7200, help="seconds per invocation")
    ap.add_argument("--grid", action="store_true", help="in addition, the scale×time grid and its heatmaps")
    ap.add_argument("--ablation", action="store_true", help="in addition, the per-mechanism ablation (pcm and reramcmo)")
    ap.add_argument("--skip-intensity", action="store_true")
    ap.add_argument("--skip-time", action="store_true")
    ap.add_argument("--skip-plots", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="only print the commands")
    a = ap.parse_args(argv)

    out_dir = a.out_dir or a.checkpoint.parent / "noise"
    prefix = a.prefix or a.checkpoint.parent.name
    title = a.title or prefix
    parts = out_dir / "parts"
    if not a.dry_run:
        parts.mkdir(parents=True, exist_ok=True)
    csvs = {k: out_dir / f"{prefix}_{k}.csv" for k in ("noise_sweep", "time_sweep", "grid_sweep", "ablation")}

    for enabled, name, make, key, tagged in [
        (not a.skip_intensity, "Intensity sweep (--noise-scale)", intensity_jobs, "noise_sweep", False),
        (not a.skip_time, "Time sweep (--t-inference)", time_jobs, "time_sweep", False),
        (a.grid, "Scale×time grid", grid_jobs, "grid_sweep", False),
        (a.ablation, "Per-mechanism ablation", ablation_jobs, "ablation", True),
    ]:
        if not enabled:
            continue
        print(f"== {name} ==")
        done = run_many(make(a, parts), a)
        if done:
            combine(done, csvs[key], tagged)

    if a.dry_run or a.skip_plots:
        return
    print("== Figures ==")
    if csvs["noise_sweep"].is_file():
        plot("intensity", csvs["noise_sweep"], out_dir / f"{prefix}_noise_robustness.png", title)
        plot("rmse", csvs["noise_sweep"], out_dir / f"{prefix}_rmse.png", title)
    if csvs["time_sweep"].is_file():
        plot("time", csvs["time_sweep"], out_dir / f"{prefix}_time_robustness.png", title)
    if a.grid and csvs["grid_sweep"].is_file():
        for m in ("pcm", "reram", "reramcmo"):
            plot("heatmap", csvs["grid_sweep"], out_dir / f"{prefix}_heatmap_{m}.png", title, "--noise-model", m)
    if a.ablation and csvs["ablation"].is_file():
        for m in ABLATION_MODELS:
            plot("ablation", csvs["ablation"], out_dir / f"{prefix}_ablation_{m}.png", title, "--noise-model", m)


if __name__ == "__main__":
    main()
