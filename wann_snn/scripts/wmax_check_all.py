#!/usr/bin/env python3
"""
Study of w_max (fraction of g_max occupied by the shared weight) for the 11 WANN networks of each task
(CarTrack, discrete Mountain Car, Acrobot), with a dense time grid. ONLY EVALUATES (does not train): it launches
wann_<task>_noise, one cell per process, and leaves one CSV per cell (resumable).

Question: how much can the conductance with which the weights are programmed be reduced (and with it the theoretical
static consumption, ∝ conductance) before the memristor's synaptic noise degrades performance? It generalises
wmax_check_car.py (one network, one weight, 4 times) to the replica protocol:
  * Networks: the 11 revalidation seeds of the winning configuration, the same as those of eval_results/<task>_replicas/
    (net/override paths from its models.csv / protocol.json).
  * Weight of each network (--weights best, the default): ITS winning shared weight of WEIGHT_VALS, the one from the noise-free
    revalidation (weight_index/weight_value columns of the *_best.csv; same criterion as select_wann_replicas with
    --replica-wann-weights best). With --weights odin: its best integer ODIN level 1..7 chosen with seed 999 of
    <task>_replicas/sweep_all.csv (it does not simulate). It stays in <out>/levels.csv.
  * Occupancy: the weight occupies `occ` of g_max, i.e. w_max = weight / occ (occ in {6.25, 12.5, 25, 50, 100 %}).
    NOTE the direction: `w_max` is the weight that is written as g_max, so LOWERING the occupancy (RAISING w_max) is
    what lowers the conductance and the consumption. Parametrising by occupancy and not by absolute w_max is what allows
    comparing networks with different weights. The simulated network is the same (fixed logical weight); only where the
    weight falls within the chip's range changes. It assumes the neuron compensates the scale (read w = g·w_max/g_max); that
    periphery cost is not counted. With ReRAM-CMO, g_min = 1 µS imposes a floor: at occupancy ≲ 4 % (g < g_min) the weight
    is not representable (the scale 0 cell isolates it).
  * --weights all (for the Pareto front of wann_snn/scripts/pareto_wmax.py): each network is evaluated with ALL 6 shared
    weights of WEIGHT_VALS (not only the winner) × all the occupancies. ~6× more processes. Here only
    networks.csv is written (without summary/tradeoff, which assume one weight per network).
  * ReRAM-CMO is evaluated with TWO parametrisations (--cmo-variants): `reramcmo` = the project's assumptions (g_max 25,
    g_min 1 µS; those of the replicas) and `reramcmo_falcone` = the range of Falcone et al.'s fit that aihwkit assumes
    (g_max 90, g_min 8 µS). PCM is left as is (IBM's g_max 25 µS). With Falcone's floor (8/90 = 8.9 % of
    g_max) occupancies < ~9 % are not representable in CMO. (g_max, g_min) is recorded in run_params.json and
    reusing a directory with other values is rejected. The already done parts of `reramcmo` are reused.
  * Cells (per network and occupancy): PCM and ReRAM-CMO at scale 1 over the whole time grid (--times), plus CMO at
    scale 3 and at scale 0 (g_min floor) with t = 1 s (occupancy figure), and scale 3 at 1 year ("more noise" for the
    Pareto). Plus one `none` cell per network
    (noise-free, retention baseline; it does not depend on w_max).
  * Noise protocol: --n-chips 30 --reads-per-chip 1 (that of the replicas); the replica unit is the NETWORK
    (n = 11), not the chip. Retention = (return - floor) / (noise-free return - floor) × 100, with the task's
    floor (car 0, acrobot -500, Mountain Car -200; read from <task>_replicas/protocol.json).

Output (per task), in eval_results/<task>_wmax_check/:
  parts/s<SS>_L<L>/<cell>.csv    raw output of each process (those already done are skipped when relaunching)
  levels.csv                     network -> chosen weight (`level` column)
  tradeoff.csv                   minimum occupancy that keeps >= 95 / 90 % retention, per cell (saving = 1 - occ)
  networks.csv                   one row per (network, device, scale, t, occupancy): return and retention
  summary.csv                    per (device, scale, t, occupancy): mean over the 11 networks and 95 % bootstrap CI
  failed_jobs.txt                only if some process fails (the rest continues; the script exits with code 1)

Usage (from any directory, with ./build/wann_*_noise compiled):
  python wann_snn/scripts/wmax_check_all.py --dry-run                       # plan, levels and number of processes; does not simulate
  python wann_snn/scripts/wmax_check_all.py --jobs 200                      # the 3 tasks
  python wann_snn/scripts/wmax_check_all.py --task car --jobs 64             # one task
  python wann_snn/scripts/wmax_check_all.py --summary-only                  # only consolidate what is already computed
Then the figures:  python wann_snn/scripts/plot_wmax_check.py --task all

Each process runs with OMP_NUM_THREADS=1; --jobs is the number of simultaneous processes (≈ cores). With the default
values it is ~(11 networks × 5 occupancies × (2×18 + 4) cells + 11) ≈ 2200 processes (×6 with --weights all) per task, of ≲1 min each
(CarTrack, the slowest) and much less in the other two.
"""
from __future__ import annotations

from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import argparse
import concurrent.futures
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = WS

import numpy as np
import pandas as pd

YEAR = 31536000.0
# Time grid since programming (s): 0, 1 s ... 1 year, ~2 points per decade. Any t >= 0 is valid
# for PCM and ReRAM-CMO (ReRAM Wan2022 only admits tabulated t and so it is not used here).
TIMES = [0, 1, 10, 60, 300, 900, 3600, 7200, 21600, 43200, 86400, 172800, 604800, 1209600, 2592000, 7776000,
         15768000, 31536000]
OCCUPANCIES = [0.0625, 0.125, 0.25, 0.5, 1.0]
THRESHOLDS = [95.0, 90.0]     # minimum acceptable retention for the saving analysis (tradeoff.csv)
# Devices. PCM uses its original IBM g_max (25 µS, fixed in memristor_noise.hpp). ReRAM-CMO is evaluated with two
# parametrisations, because aihwkit has no default g_max/g_min: `reramcmo` = the project's assumptions
# (25/1 µS, those of the replicas) and `reramcmo_falcone` = the range of Falcone et al.'s fit (8-90 µS, aihwkit).
# The parts of `reramcmo` keep their usual name, so those already computed are reused.
DEVICES = ["pcm", "reramcmo", "reramcmo_falcone"]
CMO = {"reramcmo": (25.0, 1.0), "reramcmo_falcone": (90.0, 8.0)}      # variant -> (g_max, g_min) in µS
SELECT_SEED = 999     # seed reserved to choose the noise-free level (same as run_noise_compare.py)
RUN_SEED = 0          # chips/episodes seed of the noisy cells (that of the replicas)

TASKS = {
    "car": dict(binary="./build/wann_car_noise", config="p/car_snn.json", graficos="Racing Car",
                eval_csvs=["eval_results/car_ttfs_first_spike_discrete/car_best.csv"]),
    "disc_mc": dict(binary="./build/wann_disc_mc_noise", config="p/disc_mc_snn.json", graficos="Mountain Car",
                    eval_csvs=sorted(glob.glob("eval_results/disc_mc_*_discrete/mountain_car_best.csv"))),
    "acrobot": dict(binary="./build/wann_acrobot_noise", config="p/acrobot_snn.json", graficos="Acrobot",
                    eval_csvs=["eval_results/eval_p3_weights/acrobot_best.csv"]),
}


def fmt(x) -> str:
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def occ_tag(occ: float) -> str:
    return f"o{int(round(occ * 1000))}"          # 0.125 -> o125, 1.0 -> o1000 (no dots in the file name)


def data_dir(task: str) -> Path:
    return Path(f"eval_results/{task}_replicas")


def out_dir(task: str, a) -> Path:
    return Path(a.out_dir) / f"{task}_wmax_check" if a.out_dir else Path(f"eval_results/{task}_wmax_check")


# --------------------------------------------------------------------------------------------
# Networks and levels
# --------------------------------------------------------------------------------------------
def check_files(task: str, best: pd.DataFrame) -> pd.DataFrame:
    for r in best.itertuples():
        for f in (r.net, r.override):
            if not Path(f).is_file():
                sys.exit(f"Error [{task}]: {f} does not exist (do log/ or screening_full/ need to be synced on the cluster?)")
    return best[["seed", "model_id", "net", "override", "level", "sel"]].reset_index(drop=True)


SRC = {"car": "src/SnnCarTask.cpp", "disc_mc": "src/SnnDiscMCTask.cpp", "acrobot": "src/SnnAcrobotTask.cpp"}


def weight_vals(task: str) -> list[float]:
    """The task's WEIGHT_VALS, read from the source (a single truth with what the binary trained/evaluates)."""
    txt = Path(SRC[task]).read_text()
    m = re.search(r"WEIGHT_VALS\[N_WEIGHTS\]\s*=\s*\{([^}]*)\}", txt)
    if not m:
        sys.exit(f"Error [{task}]: could not read WEIGHT_VALS from {SRC[task]}")
    return [float(x) for x in m.group(1).replace("\n", " ").split(",") if x.strip()]


def pick_networks(task: str, weights: str = "best", eval_csvs: list[str] | None = None) -> pd.DataFrame:
    """One row per WANN seed: network, override and weight (`level` column).
    best: winning weight of WEIGHT_VALS from the noise-free revalidation; odin: best integer level 1..7 without noise."""
    d = data_dir(task)
    if weights == "all":                       # the 11 networks × the 6 weights of WEIGHT_VALS
        b = pick_networks(task, "best", eval_csvs)
        wv = weight_vals(task)
        out = pd.concat([b.assign(level=w, sel=np.nan) for w in wv], ignore_index=True)
        return out.sort_values(["seed", "level"]).reset_index(drop=True)
    if weights == "best":
        pj = d / "protocol.json"
        if not pj.is_file():
            sys.exit(f"Error [{task}]: {pj} is missing (the winning configuration comes from it: run_key and rank).")
        w = json.loads(pj.read_text())["wann"]
        csvs = list(eval_csvs) if eval_csvs else TASKS[task]["eval_csvs"]
        found = [c for c in csvs if Path(c).is_file()]
        if not found:
            name = {"car": "car", "disc_mc": "mountain_car", "acrobot": "acrobot"}[task]
            alt = [str(x) for x in sorted(Path("eval_results").rglob(f"{name}_best.csv"))]
            sys.exit(f"Error [{task}]: the revalidation CSVs {csvs} do not exist (the run_key/rank/seed and the winning weight "
                     f"of each network come from them). Is a `git pull` missing in this checkout?\n"
                     f"  Other {name}_best.csv in eval_results/: {alt[:8] if alt else 'none'}\n"
                     f"  If one is the right one: --eval-csv <path> (with --task {task}).")
        df = pd.concat([pd.read_csv(c) for c in found], ignore_index=True)
        if "reward_type" in df.columns and (df.reward_type == "original").any():
            df = df[df.reward_type == "original"]
        df = df[(df.run_key == w["run_key"]) & (df["rank"] == w["rank"])].sort_values("seed_idx")
        if df.empty:
            sys.exit(f"Error [{task}]: there are no rows of {w['run_key']} rank {w['rank']} in {TASKS[task]['eval_csvs']}")
        best = pd.DataFrame({
            "seed": df.seed_idx.astype(int).to_numpy(),
            "model_id": [f"wann_s{int(x):02d}" for x in df.seed_idx],
            "net": [f"log/full_p3_{w['run_key']}/rank{int(w['rank']):02d}_seed{int(x):02d}_best.out" for x in df.seed_idx],
            "override": [f"screening_full/{w['run_key']}/p3_configs/rank{int(w['rank']):02d}_seed{int(x):02d}.json"
                         for x in df.seed_idx],
            "level": df.weight_value.astype(float).to_numpy(), "sel": df.reward.astype(float).to_numpy()})
        return check_files(task, best)
    for f in ("models.csv", "sweep_all.csv"):
        if not (d / f).is_file():
            sys.exit(f"Error [{task}]: {d / f} is missing (output of run_noise_compare.py --replicas). It is needed to "
                     f"know which 11 networks to use and which ODIN level each one has.")
    models = pd.read_csv(d / "models.csv")
    models = models[models.source == "wann"]                       # the ODIN mapping; wann_fs repeats network and level
    sweep = pd.read_csv(d / "sweep_all.csv", usecols=["model_id", "seed", "noise_model", "ret"])
    sel = sweep[(sweep.seed == SELECT_SEED) & (sweep.noise_model == "none")].groupby("model_id")["ret"].mean()
    if sel.empty:
        sys.exit(f"Error [{task}]: {d / 'sweep_all.csv'} has no `none` cells with seed {SELECT_SEED}.")
    m = models.assign(sel=models.model_id.map(sel)).dropna(subset=["sel"])
    best = m.sort_values("sel", ascending=False).drop_duplicates("replica_seed").sort_values("replica_seed")
    best = best.rename(columns={"replica_seed": "seed", "weight_value": "level"})
    best["seed"] = best["seed"].astype(int)
    best["level"] = best["level"].astype(float)
    return check_files(task, best)


def cells(times: list[float]) -> list[tuple]:
    """(device, scale, t) with noise, without repeating."""
    out = [(dev, 1.0, float(t)) for dev in DEVICES for t in times]
    extras = [("pcm", 3.0, YEAR)]                                          # "more noise" at 1 year (Pareto)
    for v in CMO:
        if v in DEVICES:                   # occupancy figure (scale 3 at 1 s, g_min floor) + 1 year at scale 3
            extras += [(v, 3.0, 1.0), (v, 0.0, 1.0), (v, 3.0, YEAR)]
    for extra in extras:
        if extra not in out:
            out.append(extra)
    return out


# --------------------------------------------------------------------------------------------
# Jobs
# --------------------------------------------------------------------------------------------
def stem_of(dev: str, scale: float, t: float, occ: float | None) -> str:
    return f"none_seed{RUN_SEED}" if dev == "none" else f"{dev}_s{fmt(scale)}_t{fmt(t)}_{occ_tag(occ)}_seed{RUN_SEED}"


def jobs_for(task: str, nets: pd.DataFrame, a, root: Path):
    spec = TASKS[task]
    cl = cells(a.times)
    for r in nets.itertuples():
        pdir = root / "parts" / f"s{r.seed:02d}_L{fmt(r.level)}"
        base = [spec["binary"], "-f", r.net, "-d", spec["config"], "-p", r.override, "--weight", fmt(r.level),
                "--mode", "per-synapse", "--n-chips", str(a.n_chips), "--reads-per-chip", str(a.reads_per_chip),
                "--n-levels", "0", "--seeds", str(RUN_SEED)]
        gmm = lambda v: ["--reramcmo-g-max", fmt(CMO[v][0]), "--reramcmo-g-min", fmt(CMO[v][1])]
        yield pdir / f"{stem_of('none', 0, 0, None)}.csv", \
            base + gmm("reramcmo") + ["--w-max", fmt(r.level), "--noise-model", "none", "--t-inference", "0"]
        for occ in a.occupancy:
            wmax = r.level / occ
            for dev, s, t in cl:
                yield pdir / f"{stem_of(dev, s, t, occ)}.csv", \
                    base + (gmm(dev) if dev in CMO else gmm("reramcmo")) \
                    + ["--w-max", repr(round(wmax, 6)), "--noise-model", "reramcmo" if dev in CMO else dev,
                       "--t-inference", fmt(t), "--noise-scale", fmt(s)]


def guard_params(root: Path, write: bool = True):
    """The part names do not include g_max/g_min: if a CMO variant has already been run in this directory with
    other values, reusing its parts would mix different assumptions. It is recorded and compared."""
    f = root / "run_params.json"
    old = json.loads(f.read_text()) if f.is_file() else {}
    new = dict(old)
    for v in CMO:
        if v in DEVICES:
            cur = [CMO[v][0], CMO[v][1]]
            if v in old and old[v] != cur:
                sys.exit(f"Error: in {root} the variant `{v}` was already evaluated with (g_max, g_min) = {old[v]} µS and now "
                         f"you asked for {cur}. Use another --out-dir (or delete its parts and run_params.json).")
            new[v] = cur
    if write:
        f.write_text(json.dumps(new, indent=1))


def run_one(part: Path, cmd: list[str], timeout: int):
    if part.is_file():
        return part, True, ""
    part.parent.mkdir(parents=True, exist_ok=True)
    tmp = part.with_name(part.name + ".tmp")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    try:
        with open(tmp, "w") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE, env=env, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        tmp.unlink(missing_ok=True)
        return part, False, f"timeout {timeout}s"
    if rc.returncode != 0:
        tmp.unlink(missing_ok=True)
        return part, False, rc.stderr[-300:]
    os.replace(tmp, part)
    return part, True, ""


# --------------------------------------------------------------------------------------------
# Consolidation
# --------------------------------------------------------------------------------------------
def boot_ci(x: np.ndarray, rng, n: int = 10000):
    idx = rng.integers(0, len(x), size=(n, len(x)))
    return np.percentile(x[idx].mean(axis=1), [2.5, 97.5])


def summarize(task: str, nets: pd.DataFrame, a, root: Path):
    floor = 0.0
    pj = data_dir(task) / "protocol.json"
    if pj.is_file():
        floor = float(json.loads(pj.read_text()).get("ret_floor", 0.0))
    rows, missing = [], 0
    for r in nets.itertuples():
        pdir = root / "parts" / f"s{r.seed:02d}_L{fmt(r.level)}"
        base_f = pdir / f"{stem_of('none', 0, 0, None)}.csv"
        if not base_f.is_file():
            missing += 1
            continue
        base = pd.read_csv(base_f)["reward_original"].mean()
        for occ in a.occupancy:
            for dev, s, t in cells(a.times):
                p = pdir / f"{stem_of(dev, s, t, occ)}.csv"
                if not p.is_file():
                    missing += 1
                    continue
                df = pd.read_csv(p)
                ret = df.groupby(["seed", "chip"])["reward_original"].mean().mean()     # mean per chip and then overall
                pct = (ret - floor) / (base - floor) * 100.0 if base > floor else np.nan
                rows.append(dict(task=task, seed=r.seed, level=r.level, model=dev, scale=s, t=t, occ=occ,
                                 wmax=r.level / occ, ret_abs=ret, base=base, floor=floor, ret=pct,
                                 weight_rmse=df["weight_rmse"].mean()))
    if not rows:
        print(f"[{task}] there are no results to consolidate in {root / 'parts'}")
        return None
    net = pd.DataFrame(rows)
    net.to_csv(root / "networks.csv", index=False)
    print(f"[{task}] {len(net)} network×weight×cell rows → {root / 'networks.csv'}")
    if a.weights == "all":
        print(f"    (--weights all: no summary/tradeoff; use wann_snn/scripts/pareto_wmax.py --task {task})")
        return None
    rng = np.random.default_rng(0)
    out = []
    for (m, s, t, o), g in net.groupby(["model", "scale", "t", "occ"]):
        x = g.ret.dropna().to_numpy()
        if len(x) == 0:
            continue
        lo, hi = boot_ci(x, rng)
        out.append(dict(model=m, scale=s, t=t, occ=o, n=len(x), ret=x.mean(), sd=x.std(ddof=1) if len(x) > 1 else np.nan,
                        lo=lo, hi=hi, median=float(np.median(x)), ret_abs=g.ret_abs.mean()))
    res = pd.DataFrame(out)
    res.to_csv(root / "summary.csv", index=False)
    # Saving: MINIMUM occupancy (the programmed conductance is ∝ occupancy, and the static consumption ∝ conductance) with which
    # each network keeps >= thr % retention; the median over networks counts the ones that never reach it as "not reached".
    tr = []
    for (m, s_, t), g in net.groupby(["model", "scale", "t"]):
        for thr in THRESHOLDS:
            mins = []
            for _, gg in g.groupby("seed"):
                ok = gg[gg.ret >= thr].occ
                mins.append(ok.min() if len(ok) else np.inf)
            mins = np.array(mins)
            fin = mins[np.isfinite(mins)]
            # method="nearest": the percentiles do not interpolate, so the networks that never reach it (inf) do not produce NaN
            q25, med, q75 = (float(np.percentile(mins, q, method="nearest")) for q in (25, 50, 75))
            tr.append(dict(model=m, scale=s_, t=t, thr=thr, n=len(mins), n_ok=len(fin), min_occ_median=med,
                           min_occ_q25=q25, min_occ_q75=q75, saving_median=(1 - med) if np.isfinite(med) else np.nan))
    pd.DataFrame(tr).to_csv(root / "tradeoff.csv", index=False)
    exp = len(nets) * (1 + len(a.occupancy) * len(cells(a.times)))
    print(f"[{task}] {len(net)} network×cell rows of {exp - len(nets)} expected"
          f"{f' ({missing} parts missing)' if missing else ''}; written {root / 'summary.csv'}")
    # short console summary: CMO and PCM at 1 year, per occupancy
    for m in DEVICES:
        sub = res[(res.model == m) & (res.scale == 1.0) & np.isclose(res.t, YEAR)].sort_values("occ")
        if len(sub):
            print(f"    {m:9s} scale 1, 1 year: " + "  ".join(f"{r.occ * 100:g}% → {r.ret:5.1f} [{r.lo:5.1f},{r.hi:5.1f}]"
                                                              for r in sub.itertuples()))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", nargs="+", choices=list(TASKS) + ["all"], default=["all"])
    ap.add_argument("--eval-csv", nargs="+", default=None, metavar="CSV",
                    help="revalidation CSV(s) (*_best.csv) from which the winning weight of each network comes; by default those "
                         "of TASKS. Use it with a single --task.")
    ap.add_argument("--weights", choices=["best", "odin", "all"], default="best",
                    help="best: winning shared weight of each network (WEIGHT_VALS); odin: best integer level 1..7; "
                         "all: the 6 weights of WEIGHT_VALS per network (for the Pareto)")
    ap.add_argument("--occupancy", type=float, nargs="+", default=OCCUPANCIES,
                    help="fraction of g_max occupied by the weight (w_max = level / occupancy); default: 0.0625 0.125 0.25 0.5 1.0")
    ap.add_argument("--times", type=float, nargs="+", default=TIMES, help="times (s) since programming")
    ap.add_argument("--n-times", type=int, default=0, metavar="N",
                    help="dense grid: adds N log-spaced times between 1 s and 1 year (integers) to --times. The "
                         "times already computed are reused; only the new ones are simulated (e.g. --n-times 50).")
    ap.add_argument("--n-chips", type=int, default=30)
    ap.add_argument("--reads-per-chip", type=int, default=1)
    ap.add_argument("--cmo-variants", nargs="+", choices=["assumed", "falcone"], default=["assumed", "falcone"],
                    help="ReRAM-CMO parametrisations: assumed (25/1 µS, the project's assumption) and/or falcone "
                         "(8-90 µS, Falcone et al.'s fit / aihwkit). PCM does not depend on this.")
    ap.add_argument("--reramcmo-g-max", type=float, default=25.0, help="g_max (µS) of the `assumed` variant")
    ap.add_argument("--reramcmo-g-min", type=float, default=1.0, help="g_min (µS) of the `assumed` variant")
    ap.add_argument("--falcone-g-max", type=float, default=90.0, help="g_max (µS) of the `falcone` variant")
    ap.add_argument("--falcone-g-min", type=float, default=8.0, help="g_min (µS) of the `falcone` variant")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 8, help="simultaneous processes (1 OpenMP thread each)")
    ap.add_argument("--timeout", type=int, default=3600, help="maximum seconds per process")
    ap.add_argument("--out-dir", default="", help="output root (default: eval_results/); creates <task>_wmax_check/")
    ap.add_argument("--dry-run", action="store_true", help="shows the plan and levels, does not simulate")
    ap.add_argument("--summary-only", action="store_true", help="only consolidate what is already computed")
    a = ap.parse_args()
    tasks = list(TASKS) if "all" in a.task else a.task
    if a.eval_csv and len(tasks) != 1:
        sys.exit("Error: --eval-csv only with a single --task.")
    if a.n_times > 0:
        a.times = list(a.times) + [float(round(x)) for x in np.logspace(0, np.log10(YEAR), a.n_times)]
    a.times = sorted(set(a.times))
    a.occupancy = sorted(set(a.occupancy))
    if any(o <= 0 or o > 1 for o in a.occupancy):
        sys.exit("Error: --occupancy must be in (0, 1].")

    CMO["reramcmo"] = (a.reramcmo_g_max, a.reramcmo_g_min)
    CMO["reramcmo_falcone"] = (a.falcone_g_max, a.falcone_g_min)
    DEVICES[:] = ["pcm"] + [{"assumed": "reramcmo", "falcone": "reramcmo_falcone"}[v] for v in a.cmo_variants]

    plan = {}
    for task in tasks:
        nets = pick_networks(task, a.weights, a.eval_csv)
        root = out_dir(task, a)
        root.mkdir(parents=True, exist_ok=True)
        guard_params(root, write=not a.dry_run)
        nets.to_csv(root / ("levels_all.csv" if a.weights == "all" else "levels.csv"), index=False)
        jobs = list(jobs_for(task, nets, a, root))
        todo = [j for j in jobs if not j[0].is_file()]
        plan[task] = (nets, root, jobs, todo)
        lv = (f"{nets.seed.nunique()} networks × weights {[float(x) for x in sorted(nets.level.unique())]}" if a.weights == "all" else
              f"{len(nets)} networks; chosen weights (noise-free): "
              + " ".join(f"s{r.seed:02d}:w{fmt(r.level)}" for r in nets.itertuples()))
        print(f"[{task}] {lv}"
              + f"\n        {len(jobs)} processes ({len(jobs) - len(todo)} already done, {len(todo)} to do) "
              f"→ {root}", flush=True)
    if a.dry_run:
        print(f"\n(dry-run) occupancies {[f'{o * 100:g}%' for o in a.occupancy]}, {len(a.times)} times, "
              f"devices {DEVICES}; example command:")
        task = tasks[0]
        print("  " + " ".join(plan[task][2][1][1]))
        return

    failed = []
    if not a.summary_only:
        for task in tasks:
            nets, root, jobs, todo = plan[task]
            if not todo:
                continue
            t0 = time.time()
            print(f"\n[{task}] launching {len(todo)} processes (up to {a.jobs} at a time) …", flush=True)
            done = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as ex:
                futs = [ex.submit(run_one, p, c, a.timeout) for p, c in todo]
                for f in concurrent.futures.as_completed(futs):
                    part, ok, err = f.result()
                    done += 1
                    if not ok:
                        failed.append((task, part, err))
                        print(f"[FAILED] {part}: {err}", flush=True)
                    if done % 200 == 0 or done == len(todo):
                        print(f"  [{task}] {done}/{len(todo)}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    for task in tasks:
        nets, root, _, _ = plan[task]
        summarize(task, nets, a, root)
    if failed:
        for task in {f[0] for f in failed}:
            with open(out_dir(task, a) / "failed_jobs.txt", "w") as fh:
                fh.writelines(f"{p}\t{e.strip()}\n" for t, p, e in failed if t == task)
        sys.exit(f"{len(failed)} processes failed (see failed_jobs.txt); relaunch the same command to complete them.")


if __name__ == "__main__":
    main()
