#!/usr/bin/env python3
"""
Compares the memristor-noise robustness of the best WANN model of each task
(wann_{car,acrobot,disc_mc}_noise) against surrogate-gradient checkpoints
from runs/sg (scripts/noise_eval.py), with the SAME protocol on
both sides, and does it all in parallel (a single scheduler for the tasks).

It only evaluates, never trains. It orchestrates (1) the sweeps, (2) the consolidation into
a normalised CSV per task and (3) the figures of plot_noise_compare.py.

Methods compared (all trained WITHOUT noise)
----------------------------------------------------
  wann      the task's best WANN network (with its 6 shared weights)
  sgrl      64×64 SGRL from the original Optuna search (runs_default/, 5 best seeds)
  sgrl_con  SGRL with as many CONNECTIONS as the WANN network (runs/ + screening/), only the best model
  sgrl_neu  SGRL with as many NEURONS as the WANN network (runs_neuronas/ + screening_neuronas/), only the best
With --sg-quant-bits B the QUANTIZED versions are added (PTQ by rounding the weights, `odin` scheme:
B magnitude bits + sign, see sgrl/quantize.py) of those three main models: sgrlq, sgrlq_con, sgrlq_neu.
The quantized checkpoints are those written by runs/sg/scripts/quantize_eval.py in
runs_quant/<scheme>/<runs folder>/<run>/w<B>/ (first it quantizes, THEN the noise is injected; the
biases stay in float, as in the noise model). WANN is not quantized: all its synapses are worth ±w (a
single magnitude), so it is already representable with one level. The figures of this group are written separately
(<task>_wann_vs_sgrlq<B>_*.png) with the unquantized version as a dotted reference.
For both variants, "the best" = the phase 3 rank with the highest validation mean
(screening*/<task>/p3_summary.json) and, within it, the seed with the highest final_eval
(--sgv-top). --sg-variants controls which ones are included (default: with neu; no values = none).
The already existing wann/sgrl results in --out-dir are reused (resumable parts): relaunching
only computes the new models. If those parts are missing on the cluster, --dry-run shows it
(column "done") before spending compute.

--replicas mode: ALL the revalidation seeds (11) of each method's chosen configuration
---------------------------------------------------------------------------------------------------
The normal mode evaluates one "main" model per method (the best, with the selection bias that brings).
With --replicas the 11 trained networks of each method are evaluated —WANN (each seed with ITS best shared
weight, the one from the revalidation), 64×64 SGRL, SGRL per connections and per neurons— and, with --sg-quant-bits,
also all their quantized versions. With 11 networks per method there is real replication: METHODS can be contrasted
(unit = network) and not only specific models. A reduced protocol makes the cost feasible: by default
30 chips × 1 read × 1 seed per cell and 27 cells (intensity 1/2/3/5, drift at 1 h/1 day/1 year,
ablation at scale 3; --replica-cells full uses the usual 191 cells). Of WANN the 6 shared weights
of each network are evaluated. By default (--replica-wann-weights odin) they are the INTEGER levels 1..7, the only weights
that ODIN can store (the sign comes from the excitatory/inhibitory synapse; simulated weight = level, w_max = 7, same
as wann_car_odin_finetune), and NOT those of WEIGHT_VALS (0.5, 1.5, 2.5 and 8 are not representable). The main
analysis uses, per seed, the level of best noise-free performance measured with independent episodes (`none`
cell with seed 999, which is not used in any other cell); the average of the levels can also be seen
(--wann-view mean). Separate output in
eval_results/<task>_replicas/ (another protocol: it is not mixed with the above) and its own figures and
contrasts (plot_noise_replicas.py, stats_noise_replicas.py). Usage:
  python wann_snn/scripts/run_noise_compare.py --replicas --sg-quant-bits 3 --jobs 300

Two mapping assumptions for WANN (--wann-mappings; --replicas mode with ODIN levels)
------------------------------------------------------------------------------------
The noise is physical (µS) and almost independent of the weight value, so what matters is WHAT FRACTION of g_max
the weight occupies: WANN's robustness depends on that hardware assumption (see wmax_check_car.py).
  odin       (source `wann`)     weight = level L (1..7), w_max = 7: level L occupies L/7 of g_max, compensating nothing.
  fullscale  (source `wann_fs`)  the same network and the same weight L, but stored at full scale (w_max = L): it assumes
                                 that the neuron's gain/threshold compensates the scale (not verified on the chip).
SGRL does not change (its mapping calibrates itself: w_max = max|W| of each layer). Already computed results are reused:
adding `fullscale` only computes the new networks. --only-methods wann wann_fs limits what is SIMULATED to those sources
(the consolidation uses everything in parts/).

Tasks and models (chosen automatically; see --dry-run)
-------------------------------------------------
  car      WANN: best model of car_ttfs_first_spike_discrete      SGRL: carrace-f2
  disc_mc  WANN: best of the disc_mc_*_discrete searches          SGRL: mountaincar-f2
           ("Mountain Car" = the discrete one)
  acrobot  WANN: best of the acrobot_* searches (the original)    SGRL: acrobot-f2
"Best" = highest revalidated reward (the `reward` column of the *_best.csv of
eval_p3_weights.py), the same rule used by the bootstrap (pick_winner). For
SGRL: the trial with the highest validation mean and its --sg-top best seeds.

What is evaluated (all in a single pass, per task)
--------------------------------------------------
  intensity   --noise-scales at fixed t (pcm 0 s, reram 1 s, reramcmo 1 s)
  time        t since programming, at scale 1.0
  grid        scale × time (heatmaps)
  ablation    one mechanism active at a time (programming / read / drift)
               on pcm and reramcmo; omitted with --no-ablation
  base        --noise-model none (noise-free reference for the retention)
Cells repeated between these sweeps are computed only once.

Common protocol (what makes both sides comparable)
-----------------------------------------------------
  - same environment and same noise models (SGRL's port is validated
    against memristor_noise.hpp); the three SGRL tasks are those of wann_snn;
  - same generator per (seed, chip): program a chip, then
    --reads-per-chip reads with fresh noise;
  - each row averages --episodes episodes (by default the config's alg_nReps);
  - the environment's ORIGINAL reward (SGRL never uses shaping when evaluating).
  Intrinsic differences that cannot be equalised: in WANN each synapse is worth
  ±(shared weight) and w_max is the largest weight of the task (max WEIGHT_VALS),
  whereas SGRL has trained weights with w_max = max|W| per layer; the relative
  noise falls differently on each network.

Parallelism
-----------
Each job is ONE cell (model, scale, t, mechanism) for ONE seed of
ONE model, of about 90 rows with the default values (≲1 min WANN, ≲5 min
SGRL): fine enough to fill --jobs threads and coarse enough
for the Python/torch startup (~3 s) to be <2 %. The most expensive jobs
(SGRL) go first. --jobs-sgrl limits how many Python processes run at
once: each one loads torch (on the order of 0.5 GB of RAM; see --dry-run). The
time estimates are upper bounds (measured on car, the task with the
longest episodes).

Resumable: each job writes <out-dir>/parts/<model>/<cell>.csv atomically;
when relaunched, those that already exist are skipped (--rerun redoes them). A job
that fails does not abort the rest: it is recorded in failed_jobs.txt and, after
consolidating what was done, the script exits with code 1 without plotting (--plot-anyway).

Usage:
  python wann_snn/scripts/run_noise_compare.py --dry-run
  python wann_snn/scripts/run_noise_compare.py --jobs 300                      # the 3 tasks, 4 methods
  python wann_snn/scripts/run_noise_compare.py --task acrobot --sg-top 1 --wann-weights 1
  python wann_snn/scripts/run_noise_compare.py --skip-run                      # only consolidate and plot
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

# CWD = workspace runs/wann_snn/ (see wasnn_paths.py); scripts are imported from this directory.
REPO = WS

REAL_MODELS = ["pcm", "reram", "reramcmo"]
# default t of each model (matches wann_*_noise and SGRL's NoiseConfig.t)
INTENSITY_T = {"simple": 0.0, "pcm": 0.0, "reram": 1.0, "reramcmo": 1.0}
ABLATION_MECHS = ("prog", "read", "drift")
MECH_FLAG = {"prog": "--prog-noise-scale", "read": "--read-noise-scale", "drift": "--drift-scale"}
# Approximate cost per row (CPU s, one thread); only to order and estimate. Measured: WANN on car;
# 64x64 SGRL on car (16 simulation steps per environment step); the car variants are ~8x more expensive
# for having 43 simulation steps; on acrobot and Mountain Car the cost per row is minimal (~0.2-0.3 s).
COST_PER_ROW = {"wann": 0.8, "sgrl": 3.2}


def row_cost(kind: str, source: str, task: str) -> float:
    if kind == "wann":
        return COST_PER_ROW["wann"]
    if task == "car":
        return COST_PER_ROW["sgrl"] if source in ("sgrl", "sgrlq") else 7.5
    return 0.3

# ret_floor: reward of the worst outcome (total failure); the "retention" is measured between this
# floor and the model's own noise-free return. car: no negative floor (0 ⇒ return/base);
# acrobot: -1 per step up to 500; discrete Mountain Car: -1 per step up to 200.
TASKS = {
    "car": dict(
        label="CarTrack", binary="./build/wann_car_noise", base_config="p/car_snn.json",
        sg_study="carrace-f2", sg_task="car", ret_floor=0.0, graficos="Racing Car", prefix="car_wann_vs_sgrl",
        eval_csvs=["eval_results/car_ttfs_first_spike_discrete/car_best.csv"]),
    "disc_mc": dict(
        label="Mountain Car (discrete)", binary="./build/wann_disc_mc_noise", base_config="p/disc_mc_snn.json",
        sg_study="mountaincar-f2", sg_task="disc_mc", ret_floor=-200.0, graficos="Mountain Car", prefix="disc_mc_wann_vs_sgrl",
        eval_csvs=sorted(glob.glob("eval_results/disc_mc_*_discrete/mountain_car_best.csv"))),
    "acrobot": dict(
        label="Acrobot", binary="./build/wann_acrobot_noise", base_config="p/acrobot_snn.json",
        sg_study="acrobot-f2", sg_task="acrobot", ret_floor=-500.0, graficos="Acrobot", prefix="acrobot_wann_vs_sgrl",
        # `_w8` search (shared weights {0.5,1,2,3,5,8} since 2026-11-23); the old-table nets are in
        # eval_results/eval_p3_weights/acrobot_best.csv (their weight_index points into {0.5..3})
        eval_csvs=["eval_results/acrobot_w8/acrobot_best.csv"]),
}

# SGRL variants with a network the size of WANN's: runs and screening folder (relative to --sg-repo).
VARIANTS = {
    "con": dict(runs="runs", screening="screening", what="same connections"),
    "neu": dict(runs="runs_neuronas", screening="screening_neuronas", what="same neurons"),
    # 64x64 SGRL with the same screening methodology (phase 2/3) as the other two; source `sgrl_64`. NOT included by
    # default in --sg-variants (the 64x64 of runs_default/ used another hyperparameter methodology: it is not used).
    "64": dict(runs="runs_64x64", screening="screening_64x64", what="64x64"),
}


def kind_of(source: str) -> str:
    """'wann' or 'sgrl' (any SGRL variant): determines cost, executable and the --jobs-sgrl cap."""
    return "sgrl" if source.startswith("sgrl") else "wann"


NORMALIZED_COLS = ["source", "model_id", "noise_model", "mechanism", "scale", "t_inference", "seed",
                   "chip", "read", "weight_rmse", "ret", "prog_noise_scale", "read_noise_scale",
                   "drift_scale"]


def fmt(x: float) -> str:
    """Number for the command line and file names (without scientific notation)."""
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def csv_floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


# --------------------------------------------------------------------------------------------
# Experiment cells
# --------------------------------------------------------------------------------------------
def replica_cells(a) -> list[tuple]:
    """Cells of the reduced --replicas protocol (27): no noise; intensity at scales 1/2/3/5 per device
    (default t); drift at scale 1 (PCM and CMO at 1 h/1 day/1 year, ReRAM at 1 day); ablation at scale 3
    (PCM at ablation_t, CMO at 1 s) and CMO's scale 0 (effect of the g_min floor)."""
    cells = {("none", 0.0, 0.0, "all"), ("reramcmo", 0.0, 1.0, "all")}
    for m in REAL_MODELS:
        for sc in (1.0, 2.0, 3.0, 5.0):
            cells.add((m, sc, INTENSITY_T[m], "all"))
    for m in ("pcm", "reramcmo"):
        for t in (3600.0, 86400.0, 31536000.0):
            cells.add((m, 1.0, t, "all"))
    cells.add(("reram", 1.0, 86400.0, "all"))
    for m, t in (("pcm", a.ablation_t), ("reramcmo", 1.0)):
        for mech in ABLATION_MECHS:
            cells.add((m, 3.0, t, mech))
    return sorted(cells)


def build_cells(a) -> list[tuple]:
    """Cells of the experiment; --devices restricts the simulated devices (the `none` cell is always kept)."""
    cells = _all_cells(a)
    devs = getattr(a, "devices", None)
    return cells if not devs else [c for c in cells if c[0] == "none" or c[0] in devs]


def _all_cells(a) -> list[tuple]:
    if a.replicas and a.replica_cells == "reduced":
        return replica_cells(a)
    """Unique cells (noise_model, scale, t, mechanism). mechanism='all' = the three mechanisms
    follow `scale`; 'prog'/'read'/'drift' = only that one is worth `scale` and the other two 0."""
    cells = {("none", 0.0, 0.0, "all")}
    models = REAL_MODELS + (["simple"] if a.with_simple else [])
    times = {"pcm": a.time_points_pcm, "reram": a.time_points_reram, "reramcmo": a.time_points_reramcmo}
    for m in models:
        for s in a.noise_scales:
            cells.add((m, s, INTENSITY_T[m], "all"))           # intensity
    for m in REAL_MODELS:
        for s in a.noise_scales:
            for t in times[m]:
                cells.add((m, s, t, "all"))                    # scale×time grid
        for t in times[m]:
            cells.add((m, 1.0, t, "all"))                      # time at scale 1.0
    if not a.no_ablation:
        for m, t in (("pcm", a.ablation_t), ("reramcmo", 1.0)):
            cells.add((m, 0.0, t, "all"))                      # s=0 point of the three curves
            for mech in ABLATION_MECHS:
                for s in a.noise_scales:
                    if s > 0:
                        cells.add((m, s, t, mech))
    return sorted(cells)


def scale_flags(cell, noise_scale_flag: str) -> list[str]:
    """Scale flags; they are the same names and semantics in wann_*_noise and noise_eval.py."""
    model, s, _t, mech = cell
    if model == "none":
        return []
    if mech == "all":
        return [noise_scale_flag, fmt(s)]
    flags = []
    for k, flag in MECH_FLAG.items():
        flags += [flag, fmt(s if k == mech else 0.0)]
    return flags


# --------------------------------------------------------------------------------------------
# Model selection
# --------------------------------------------------------------------------------------------
def read_alg_nreps(base_cfg: Path, override: str | None) -> int | None:
    n = None
    for p in (base_cfg, Path(override) if override else None):
        if p and p.is_file():
            try:
                n = json.loads(p.read_text()).get("alg_nReps", n)
            except json.JSONDecodeError:
                pass
    return int(n) if n else None


def pick_wann_best(task: str, spec: dict, a) -> dict:
    """Best (run_key, rank, seed) by revalidated reward, among the *_best.csv of the task."""
    if a.wann_net:    # manual selection (only with one task)
        return dict(net=a.wann_net, override=a.wann_override, run_key="(manual)", rank=-1, seed_idx=-1,
                    weight_index=a.wann_winner_weight, reward=float("nan"), reward_std=float("nan"))
    csvs = [c for c in spec["eval_csvs"] if Path(c).is_file()]
    if not csvs:
        sys.exit(f"Error [{task}]: there is no revalidation CSV ({spec['eval_csvs']}). "
                 f"Run bootstrap_results/*_auto.py or eval_p3_weights.py, or pass --wann-net.")
    df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    if "reward_type" in df.columns and (df.reward_type == "original").any():
        df = df[df.reward_type == "original"]          # the reward comparable with SGRL
    if a.wann_run_key:
        df = df[df.run_key.str.contains(a.wann_run_key)]
        if df.empty:
            sys.exit(f"Error [{task}]: no run_key matches {a.wann_run_key!r}.")
    best = df.sort_values("reward", ascending=False).iloc[0]
    rk, r, s = best.run_key, int(best["rank"]), int(best.seed_idx)
    net = f"log/full_p3_{rk}/rank{r:02d}_seed{s:02d}_best.out"
    override = f"screening_full/{rk}/p3_configs/rank{r:02d}_seed{s:02d}.json"
    for p in (net, override):
        if not Path(p).is_file():
            sys.exit(f"Error [{task}]: {p} does not exist")
    return dict(net=net, override=override, run_key=rk, rank=r, seed_idx=s,
                weight_index=int(best.weight_index), reward=float(best.reward),
                reward_std=float(best.reward_std))


def hidden_of(run_dir: Path) -> str:
    """Hidden layers of the actor (e.g. '64x64') read from the run's config.json."""
    try:
        return "x".join(str(h) for h in json.loads((run_dir / "config.json").read_text())["args"]["hidden"])
    except (OSError, KeyError, json.JSONDecodeError):
        return "?"


def select_sgrl(task: str, spec: dict, a) -> list[dict]:
    repo = Path(a.sg_repo).resolve()
    default_dir = a.sg_default_dir or ("runs_default" if (repo / "runs_default").is_dir() else "runs")
    runs_dir = repo / default_dir
    ckpt_name = f"{a.sg_ckpt}.pt"
    study = a.sg_study or spec["sg_study"]
    if a.sg_runs:
        dirs = [Path(d).resolve() for d in a.sg_runs]
    else:
        val_path = runs_dir / f"{study}-validation.json"
        if not val_path.is_file():
            sys.exit(f"Error [{task}]: {val_path} does not exist. Pass --sg-study or --sg-runs.")
        val = json.loads(val_path.read_text())
        trial = a.sg_trial if a.sg_trial != "auto" else max(val, key=lambda k: val[k]["mean"])
        if trial not in val:
            sys.exit(f"Error [{task}]: trial {trial} is not in {val_path.name} (there are: {sorted(val, key=int)}).")
        scored = []
        for d in sorted(runs_dir.glob(f"{study}-t{trial}-s*")):
            fe = d / "final_eval.json"
            if fe.is_file():
                scored.append((json.loads(fe.read_text())["return_mean"], d))
        if not scored:
            sys.exit(f"Error [{task}]: no runs with final_eval.json for {study}-t{trial} in {runs_dir}.")
        scored.sort(key=lambda x: -x[0])
        dirs = [d for _, d in scored[:a.sg_top]]
    out = []
    for d in dirs:
        ck = d / ckpt_name
        if not ck.is_file():
            sys.exit(f"Error [{task}]: {ck} does not exist")
        fe = d / "final_eval.json"
        ret = json.loads(fe.read_text())["return_mean"] if fe.is_file() else float("nan")
        out.append(dict(model_id=f"sgrl_{d.name}", source="sgrl", label=f"SGRL {d.name}", path=str(ck),
                        train_return=ret, weight_index="", hidden=hidden_of(d)))
    return out


def select_sgrl_variant(task: str, spec: dict, a, variant: str) -> list[dict]:
    """Best model(s) of an SGRL variant with a network the size of WANN's: the phase 3
    rank with the highest validation mean and, within it, the seeds with the highest final_eval."""
    v = VARIANTS[variant]
    repo = Path(a.sg_repo).resolve()
    sg_task = spec["sg_task"]
    summ = repo / getattr(a, f"sg_{variant}_screening") / sg_task / "p3_summary.json"
    runs = repo / getattr(a, f"sg_{variant}_runs")
    if not summ.is_file():
        sys.exit(f"Error [{task}]: {summ} does not exist (variant {variant}: {v['what']}). Check --sg-{variant}-screening.")
    val = json.loads(summ.read_text())
    rank = max(val, key=lambda k: val[k]["mean"])
    scored = []
    for d in sorted(runs.glob(f"{sg_task}-p3-rank{rank}-s*")):
        fe = d / "final_eval.json"
        if fe.is_file() and (d / f"{a.sg_ckpt}.pt").is_file():
            scored.append((json.loads(fe.read_text())["return_mean"], d))
    if not scored:
        sys.exit(f"Error [{task}]: no runs {sg_task}-p3-rank{rank}-s* with {a.sg_ckpt}.pt in {runs}.")
    scored.sort(key=lambda x: -x[0])
    out = []
    for ret, d in scored[:a.sgv_top]:
        out.append(dict(model_id=f"sgrl_{variant}_{d.name}", source=f"sgrl_{variant}",
                        label=f"SGRL {v['what']} {d.name}", path=str(d / f"{a.sg_ckpt}.pt"),
                        train_return=ret, weight_index="", hidden=hidden_of(d),
                        rank=int(rank), val_mean=float(val[rank]["mean"]), val_std=float(val[rank].get("std", float("nan")))))
    return out


QUANT_OF = {"sgrl": "sgrlq", "sgrl_con": "sgrlq_con", "sgrl_neu": "sgrlq_neu"}


def replica_seed_of(name: str) -> int | None:
    import re
    m = re.search(r"-s(\d+)$", name)
    return int(m.group(1)) if m else None


def select_wann_replicas(task: str, spec: dict, a, best: dict) -> list[dict]:
    """The 11 revalidation seeds of the winning (run_key, rank) configuration; each network with ITS best weight."""
    if best["rank"] < 0:
        sys.exit("Error: --replicas needs the WANN network to be chosen automatically (without --wann-net).")
    df = pd.concat([pd.read_csv(c) for c in spec["eval_csvs"] if Path(c).is_file()], ignore_index=True)
    if "reward_type" in df.columns and (df.reward_type == "original").any():
        df = df[df.reward_type == "original"]
    df = df[(df.run_key == best["run_key"]) & (df["rank"] == best["rank"])].sort_values("seed_idx")
    n_w = int(json.loads(Path(spec["base_config"]).read_text()).get("alg_nVals", 6))
    levels = [int(x) for x in a.odin_levels.split(",") if x.strip()]
    out = []
    for r in df.itertuples():
        net = f"log/full_p3_{r.run_key}/rank{int(r.rank):02d}_seed{int(r.seed_idx):02d}_best.out"
        ov = f"screening_full/{r.run_key}/p3_configs/rank{int(r.rank):02d}_seed{int(r.seed_idx):02d}.json"
        for f in (net, ov):
            if not Path(f).is_file():
                sys.exit(f"Error [{task}]: {f} does not exist")
        # the "best" weight is the one from the NOISE-FREE revalidation (fixed before seeing the noise); with
        # --replica-wann-weights all the other shared weights of each network are also evaluated
        if a.replica_wann_weights == "odin":
            for L in levels:
                if "odin" in a.wann_mappings:
                    out.append(dict(model_id=f"wann_s{int(r.seed_idx):02d}_L{L}", source="wann",
                                    label=f"WANN {r.run_key} rank{int(r.rank):02d}-seed{int(r.seed_idx):02d} (ODIN level {L})",
                                    path=net, net=net, override=ov, weight_value=float(L), w_max=a.wann_wmax,
                                    train_return=float(r.reward), replica_seed=int(r.seed_idx)))
                if "fullscale" in a.wann_mappings:     # same network and weight, stored at full scale (w_max = L)
                    out.append(dict(model_id=f"wann_fs_s{int(r.seed_idx):02d}_L{L}", source="wann_fs",
                                    label=f"WANN {r.run_key} rank{int(r.rank):02d}-seed{int(r.seed_idx):02d} (level {L}, full-scale)",
                                    path=net, net=net, override=ov, weight_value=float(L), w_max=float(L),
                                    train_return=float(r.reward), replica_seed=int(r.seed_idx)))
            continue
        for wi in (range(n_w) if a.replica_wann_weights == "original" else [int(r.weight_index)]):
            out.append(dict(model_id=f"wann_s{int(r.seed_idx):02d}_w{wi}", source="wann",
                            label=f"WANN {r.run_key} rank{int(r.rank):02d}-seed{int(r.seed_idx):02d} (w idx {wi})",
                            path=net, net=net, override=ov, weight_index=wi,
                            is_best_weight=int(wi == int(r.weight_index)),
                            train_return=float(r.reward), replica_seed=int(r.seed_idx)))
    return out


def occ_tag(occ: float) -> str:
    """Label of an occupancy for the model_id/files: 0.0625 -> 6p25."""
    return f"{occ * 100:g}".replace(".", "p")


def chosen_odin_levels(task: str, a) -> dict[int, float]:
    """ODIN level (1..7) of each WANN network (replica_seed -> level), chosen WITHOUT noise with the reserved seed 999
    in the `none` cell of <--levels-from>/<task>_replicas (the same criterion as stats_noise_replicas.network_table).
    Since occupancy only rescales the conductance, the noise-free performance (and hence the chosen level) does not change."""
    d = Path(a.levels_from) / f"{task}_replicas{a.rep_suffix}"
    sw, mo = d / "sweep_all.csv", d / "models.csv"
    if not (sw.is_file() and mo.is_file()):
        sys.exit(f"Error [{task}]: --occupancies needs {sw} and {mo} (ODIN replicas already computed) to choose the level of "
                 f"each network without noise; adjust --levels-from.")
    df = pd.read_csv(sw, usecols=["model_id", "seed", "ret"])
    sel = df[df.seed == SELECT_SEED].groupby("model_id")["ret"].mean()
    mo = pd.read_csv(mo)
    mo = mo[(mo.source == "wann") & mo.model_id.isin(sel.index)].copy()
    mo["sel"] = mo.model_id.map(sel)
    best = mo.sort_values("sel", ascending=False).drop_duplicates("replica_seed")
    return {int(r.replica_seed): float(r.weight_value) for r in best.itertuples()}


def occupancy_models(task: str, spec: dict, a, best: dict) -> list[dict]:
    """--occupancies: for each WANN network, ITS ODIN level chosen without noise stored at each occupancy of g_max
    (w_max = level / occupancy; source `wann_occ`), and for each SGRL network of the con/neu variants, the same network with
    the largest |w| of each layer at that fraction of g_max (source `sgrl_<variant>_occ`; requires
    apply_sgrl_cmo_mapping.py to have been applied in runs/sg). For SGRL occupancy 1.0 is the default
    behaviour (already computed in the sgrl_con/sgrl_neu sources): it is omitted except with --sgrl-full-occupancy."""
    levels = chosen_odin_levels(task, a)
    saved = (a.wann_mappings, a.replica_wann_weights)
    a.wann_mappings, a.replica_wann_weights = ["odin"], "odin"
    base = select_wann_replicas(task, spec, a, best)
    a.wann_mappings, a.replica_wann_weights = saved
    out = []
    for m in base:
        if levels.get(m["replica_seed"]) != m["weight_value"]:
            continue
        for occ in a.occupancies:
            L = m["weight_value"]
            out.append({**m, "model_id": f"wann_occ{occ_tag(occ)}_s{m['replica_seed']:02d}_L{int(L)}", "source": "wann_occ",
                        "label": f"{m['label']}, occupancy {occ * 100:g}%", "w_max": L / occ, "occupancy": occ})
    if len({m["replica_seed"] for m in out}) != len({m["replica_seed"] for m in base}):
        sys.exit(f"Error [{task}]: no ODIN level chosen for all the WANN networks was found in --levels-from.")
    for variant in a.sg_variants:
        for m in select_sgrl_variant(task, spec, a, variant):
            run = Path(m["path"]).parent.name
            for occ in a.occupancies:
                if occ == 1.0 and variant not in a.sgrl_full_occupancy:
                    continue
                out.append({**m, "model_id": f"sgrl_{variant}_occ{occ_tag(occ)}_{run}", "source": f"sgrl_{variant}_occ",
                            "label": f"{m['label']}, occupancy {occ * 100:g}%", "occupancy": occ,
                            "replica_seed": replica_seed_of(run)})
    return out


def select_sgrl_quant(task: str, a, models: list[dict], all_models: bool = False) -> list[dict]:
    """Quantized version of the main model (the first) of each already chosen SGRL source; with all_models, of ALL."""
    repo = Path(a.sg_repo).resolve()
    out = []
    bases = [(src, qsrc, base) for src, qsrc in QUANT_OF.items()
             for base in ([b for b in models if b["source"] == src] if all_models
                          else [next((b for b in models if b["source"] == src), None)]) if base is not None]
    for src, qsrc, base in bases:
        ck = Path(base["path"])
        run, runs_dir = ck.parent.name, ck.parent.parent.name        # <runs folder>/<run>/final.pt
        qdir = repo / a.sg_quant_dir / a.sg_quant_scheme / runs_dir / run / f"w{a.sg_quant_bits}"
        for f in (f"{a.sg_ckpt}.pt", "config.json"):
            if not (qdir / f).is_file():
                sys.exit(f"Error [{task}]: {qdir / f} is missing. Generate it with scripts/quantize_eval.py of {repo.name} "
                         f"(--scheme {a.sg_quant_scheme} --bits {a.sg_quant_bits}) or check --sg-quant-dir.")
        out.append(dict(model_id=f"{qsrc}_w{a.sg_quant_bits}_{run}", source=qsrc,
                        label=f"{base['label']} ({a.sg_quant_bits}-bit {a.sg_quant_scheme})",
                        path=str(qdir / f"{a.sg_ckpt}.pt"), train_return=float("nan"), weight_index="",
                        hidden=base.get("hidden", ""), quant_bits=a.sg_quant_bits, quant_scheme=a.sg_quant_scheme,
                        ref_model_id=base["model_id"], replica_seed=base.get("replica_seed")))
    return out


class TaskCtx:
    """Everything that depends on the task: chosen models, output paths, binary, episodes."""

    def __init__(self, task: str, a):
        self.name, self.spec = task, dict(TASKS[task])
        if a.wann_eval_csv:              # e.g. the `_w3` networks (weights 0.5..3): another revalidation, another folder
            self.spec["eval_csvs"] = list(a.wann_eval_csv)
        spec = self.spec
        self.wann = pick_wann_best(task, spec, a)
        self.binary = spec["binary"]
        self.base_config = spec["base_config"]
        if not Path(self.binary).is_file() and not a.skip_run:
            sys.exit(f"Error [{task}]: {self.binary} does not exist. Build first: ./build.sh")
        self.episodes = a.episodes or read_alg_nreps(Path(self.base_config), self.wann["override"]) or 6
        suffix = ("replicas" + a.rep_suffix) if a.replicas else "wann_vs_sgrl"
        self.out_dir = Path(a.out_dir) / f"{task}_{suffix}" if a.out_dir else Path("eval_results") / f"{task}_{suffix}"
        self.graficos = a.graficos_dir or f"graficos/{spec['graficos']}"
        self.prefix = spec["prefix"]
        w = self.wann
        wlabel = f"WANN {w['run_key']} rank{w['rank']:02d}-seed{w['seed_idx']:02d}" if w["rank"] >= 0 else "WANN (manual)"
        if a.replicas:
            a.sg_top = a.sgv_top = 999            # all the seeds of the chosen trial/rank
        if a.occupancies:
            if not a.replicas:
                sys.exit("Error: --occupancies only with --replicas.")
            self.models = occupancy_models(task, spec, a, w)
        elif a.replicas:
            self.models = select_wann_replicas(task, spec, a, w) + ([] if a.no_sg else select_sgrl(task, spec, a))
        else:
            self.models = [dict(model_id=f"wann_w{wi}", source="wann", label=f"{wlabel} (w idx {wi})",
                                path=w["net"], train_return=w["reward"], weight_index=wi)
                           for wi in a.wann_weights] + ([] if a.no_sg else select_sgrl(task, spec, a))
        for variant in ([] if a.occupancies else a.sg_variants):
            self.models += select_sgrl_variant(task, spec, a, variant)
        if a.replicas and not a.occupancies:   # replica = the training seed number of each SGRL network
            for m in self.models:
                if m["source"].startswith("sgrl"):
                    m["replica_seed"] = replica_seed_of(Path(m["path"]).parent.name)
        if a.sg_quant_bits:
            self.models += select_sgrl_quant(task, a, self.models, all_models=a.replicas)

    def describe(self):
        w = self.wann
        print(f"[{self.name}] WANN: {w['run_key']} rank{w['rank']:02d} seed{w['seed_idx']:02d}, weight idx "
              f"{w['weight_index']} (revalidated reward {w['reward']:.1f} ± {w['reward_std']:.1f}); "
              f"{self.episodes} episodes per row.")
        for src in sorted({m["source"] for m in self.models if m["source"] != "wann"}):
            sg = [m for m in self.models if m["source"] == src]
            if src == "wann_fs":
                print(f"    wann_fs   {len(sg)} networks×WANN level at full scale (w_max = level)")
                continue
            if src == "wann_occ" or src.endswith("_occ"):
                occs = sorted({m["occupancy"] for m in sg})
                print(f"    {src:14s} {len(sg)} models = {len(sg) // len(occs)} networks × occupancies "
                      f"{', '.join(f'{o * 100:g}%' for o in occs)}")
                continue
            extra = (f", rank {sg[0]['rank']} (validation {sg[0]['val_mean']:.1f})" if "rank" in sg[0]
                     else f", {sg[0]['quant_bits']}-bit {sg[0]['quant_scheme']}" if "quant_bits" in sg[0] else "")
            names = [Path(m["path"]).parent.name for m in sg]
            shown = ", ".join(names) if len(names) <= 5 else f"{names[0]} … {names[-1]}"
            print(f"    {src:9s} {len(sg)} checkpoint(s), oculta {sg[0]['hidden']}{extra}: {shown}")


# --------------------------------------------------------------------------------------------
# Jobs
# --------------------------------------------------------------------------------------------
class Job:
    def __init__(self, ctx, model, cell, seed, cmd, part, rows):
        self.ctx, self.source, self.model, self.cell, self.seed = ctx, model["source"], model, cell, seed
        self.kind = kind_of(self.source)
        self.cmd, self.part, self.rows = cmd, part, rows
        self.tmp = part.with_suffix(".csv.tmp")
        self.err = part.with_suffix(".err")
        self.cost = rows * row_cost(self.kind, self.source, ctx.name) + (3.0 if self.kind == "sgrl" else 0.2)  # + startup

    @property
    def label(self):
        m, s, t, mech = self.cell
        return f"[{self.ctx.name}] {self.model['model_id']} {m}/{mech} scale={fmt(s)} t={fmt(t)} seed={self.seed}"


SELECT_SEED = 999      # chips/episodes seed ONLY to choose the best WANN level without noise (`none` cell)


def seeds_for(a, model, cell) -> list[int]:
    if a.replicas and a.replica_wann_weights == "odin" and model["source"] == "wann" and cell[0] == "none":
        return list(a.seeds) + [SELECT_SEED]
    return list(a.seeds)


def cell_stem(cell, seed) -> str:
    m, s, t, mech = cell
    return f"{m}_{mech}_s{fmt(s)}_t{fmt(t)}_seed{seed}"


def wann_cmd(a, ctx, model, cell, seed) -> list[str]:
    m, s, t, _ = cell
    w = ctx.wann
    net, override = model.get("net", w["net"]), model.get("override", w["override"])
    cmd = [ctx.binary, "-f", net, "-d", ctx.base_config]
    if override:
        cmd += ["-p", override]
    weight = ["--weight", fmt(model["weight_value"]), "--w-max", fmt(model["w_max"])] if "weight_value" in model \
        and pd.notna(model.get("weight_value")) else ["--weight-index", str(model["weight_index"])]
    cmd += weight + ["--mode", "per-synapse", "--noise-model", m,
            "--n-chips", str(a.n_chips), "--reads-per-chip", str(a.reads_per_chip),
            "--t-inference", fmt(t), "--n-levels", str(a.n_levels),
            "--reramcmo-g-max", fmt(a.reramcmo_g_max), "--reramcmo-g-min", fmt(a.reramcmo_g_min),
            "--seeds", str(seed)]
    if a.reramcmo_mapping != "legacy":
        cmd += ["--reramcmo-mapping", a.reramcmo_mapping]
    return cmd + scale_flags(cell, "--noise-scale")


def sgrl_cmd(a, ctx, model, cell, seed, out_path: Path) -> list[str]:
    m, s, t, _ = cell
    cmd = [a.sg_python, str(Path(a.sg_repo).resolve() / "scripts" / "noise_eval.py"), model["path"],
           "--seeds", str(seed), "--n-chips", str(a.n_chips), "--reads-per-chip", str(a.reads_per_chip),
           "--episodes", str(ctx.episodes), "--device", a.sg_device, "--noise-model", m,
           "--t-inference", fmt(t), "--n-levels", str(a.n_levels),
           "--reramcmo-g-max", fmt(a.reramcmo_g_max), "--reramcmo-g-min", fmt(a.reramcmo_g_min),
           "--out", str(out_path)]
    if a.reramcmo_mapping != "legacy":
        cmd += ["--reramcmo-mapping", a.reramcmo_mapping]
    if "occupancy" in model:
        cmd += ["--occupancy", fmt(model["occupancy"])]
    return cmd + scale_flags(cell, "--noise-scales")


def build_jobs(a, ctx: TaskCtx, cells: list[tuple]) -> list[Job]:
    jobs = []
    rows = a.n_chips * a.reads_per_chip
    for model in ctx.models:
        mdir = ctx.out_dir / "parts" / model["model_id"]
        for cell in cells:
            for seed in seeds_for(a, model, cell):
                part = mdir / f"{cell_stem(cell, seed)}.csv"
                if kind_of(model["source"]) == "wann":
                    cmd = wann_cmd(a, ctx, model, cell, seed)
                else:
                    cmd = sgrl_cmd(a, ctx, model, cell, seed, part.with_suffix(".csv.tmp"))
                jobs.append(Job(ctx, model, cell, seed, cmd, part, rows))
    return jobs


# --------------------------------------------------------------------------------------------
# Scheduler: up to --jobs processes at a time, at most --jobs-sgrl of them SGRL
# --------------------------------------------------------------------------------------------
def child_env() -> dict:
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"   # one thread per process: parallelism is across processes
    return env


def launch(job: Job, env) -> subprocess.Popen:
    job.part.parent.mkdir(parents=True, exist_ok=True)
    err = open(job.err, "w")
    if job.kind == "wann":
        out = open(job.tmp, "w")           # wann_*_noise writes the CSV to stdout
    else:
        out = subprocess.DEVNULL           # noise_eval.py writes its --out (job.tmp)
    try:
        p = subprocess.Popen(job.cmd, stdout=out, stderr=err, env=env)
    finally:
        err.close()                        # the child keeps its copy: this way descriptors do not accumulate
        if out is not subprocess.DEVNULL:
            out.close()
    return p


def finish_ok(job: Job) -> str | None:
    """Validates and publishes the part. Returns None if fine or the reason for the failure."""
    if not job.tmp.is_file():
        return "produced no CSV"
    n = sum(1 for _ in open(job.tmp)) - 1
    if n != job.rows:
        return f"unexpected rows: {n} (expected {job.rows})"
    os.replace(job.tmp, job.part)
    job.err.unlink(missing_ok=True)
    return None


def run_jobs(jobs: list[Job], a) -> list[tuple[Job, str]]:
    todo = [j for j in jobs if (a.rerun or not j.part.is_file()) and (not a.only_methods or j.source in a.only_methods)]
    skipped = len(jobs) - len(todo)
    for j in todo:
        j.tmp.unlink(missing_ok=True)
    todo.sort(key=lambda j: -j.cost)       # the most expensive first: reduces the final queue
    print(f"Jobs: {len(jobs)} in total, {skipped} already done, {len(todo)} to run "
          f"(up to {a.jobs} at a time, {a.jobs_sgrl} of SGRL).")
    env, running, failures = child_env(), {}, []
    n_sgrl, done, t0, last_print = 0, 0, time.time(), 0.0

    def stop_all(*_):
        for p in running:
            p.terminate()
        sys.exit("\nInterrupted: the child processes were terminated; what was already finished stays in parts/ "
                 "(relaunch the same command to resume).")
    signal.signal(signal.SIGTERM, stop_all)

    try:
        while todo or running:
            while todo and len(running) < a.jobs:
                idx = next((i for i, j in enumerate(todo) if j.kind != "sgrl" or n_sgrl < a.jobs_sgrl), None)
                if idx is None:
                    break
                job = todo.pop(idx)
                running[launch(job, env)] = (job, time.time())
                n_sgrl += job.kind == "sgrl"
            time.sleep(0.25)
            for p in list(running):
                job, start = running[p]
                rc = p.poll()
                if rc is None and time.time() - start > a.timeout:
                    p.kill()
                    p.wait()
                    rc, why = -9, f"timeout ({a.timeout} s)"
                elif rc is None:
                    continue
                else:
                    why = None
                del running[p]
                n_sgrl -= job.kind == "sgrl"
                done += 1
                if why is None and rc == 0:
                    why = finish_ok(job)
                elif why is None:
                    tail = job.err.read_text()[-400:].strip() if job.err.is_file() else ""
                    why = f"code {rc}: {tail}"
                if why:
                    failures.append((job, why))
                    print(f"  [FAILED] {job.label}: {why}", flush=True)
            if time.time() - last_print > 30:
                last_print = time.time()
                print(f"  {done}/{done + len(todo) + len(running)} done, {len(running)} running, "
                      f"{len(failures)} failed, {(last_print - t0) / 60:.1f} min", flush=True)
    except KeyboardInterrupt:
        for p in running:
            p.terminate()
        sys.exit("\nInterrupted (Ctrl-C): what was already finished stays in parts/; relaunch to resume.")
    print(f"Done in {(time.time() - t0) / 60:.1f} min; {len(failures)} failed.")
    return failures


# --------------------------------------------------------------------------------------------
# Consolidation
# --------------------------------------------------------------------------------------------
def load_part(job: Job) -> pd.DataFrame:
    df = pd.read_csv(job.part)
    ret = df["reward_original"] if job.kind == "wann" else df["return_mean"]
    m, s, t, mech = job.cell
    out = pd.DataFrame({
        "source": job.source, "model_id": job.model["model_id"], "noise_model": m, "mechanism": mech,
        "scale": s, "t_inference": df["t_inference"], "seed": df["seed"], "chip": df["chip"],
        "read": df["read"], "weight_rmse": df["weight_rmse"], "ret": ret,
        "prog_noise_scale": df["prog_noise_scale"], "read_noise_scale": df["read_noise_scale"],
        "drift_scale": df["drift_scale"]})
    return out[NORMALIZED_COLS]


def consolidate(ctx: TaskCtx, jobs: list[Job], a) -> int:
    mine = [j for j in jobs if j.ctx is ctx]
    frames = [load_part(j) for j in mine if j.part.is_file()]
    missing = sum(1 for j in mine if not j.part.is_file())
    if not frames:
        print(f"[{ctx.name}] nothing to consolidate.")
        return missing
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(ctx.out_dir / "sweep_all.csv", index=False)
    mf = pd.DataFrame(ctx.models)
    # main: WANN = the winning weight; SGRL = the best seed (the first one selected)
    mf["main"] = 0
    wm = mf[mf.source == "wann"]
    # without a weight_index column (ODIN replicas with --no-sg: only the SGRL rows had it) there is no winning weight to mark
    pick = wm[wm.weight_index == ctx.wann["weight_index"]] if "weight_index" in wm.columns else wm.iloc[0:0]
    if len(wm):
        mf.loc[(pick.index[0] if len(pick) else wm.index[0]), "main"] = 1
    if a.replicas:
        mf["main"] = 1                  # replicas: there is no main model, all the networks count
    for src in ([] if a.replicas else mf.source.unique()):   # each SGRL variant: its first model is the main one
        if src != "wann":
            mf.loc[mf[mf.source == src].index[0], "main"] = 1
    mf.to_csv(ctx.out_dir / "models.csv", index=False)
    print(f"[{ctx.name}] consolidated: {ctx.out_dir / 'sweep_all.csv'} ({len(df)} rows, {len(frames)} parts, "
          f"{missing} missing) and models.csv")
    return missing


def input_files(ctx: TaskCtx, a) -> list[tuple[str, Path]]:
    """All the files that decide WHAT is evaluated, as (label, path). The SGRL paths are labelled
    'sgrl:<path relative to --sg-repo>' so that the label is the same on any machine."""
    sg_repo = Path(a.sg_repo).resolve()
    files = [("wann:" + str(ctx.wann["net"]), Path(ctx.wann["net"])), ("wann:" + ctx.base_config, Path(ctx.base_config))]
    if ctx.wann["override"]:
        files.append(("wann:" + str(ctx.wann["override"]), Path(ctx.wann["override"])))
    for m in ctx.models:                      # --replicas: each WANN seed brings its own network and override
        if m["source"] in ("wann", "wann_fs", "wann_occ") and "net" in m:
            files += [("wann:" + m["net"], Path(m["net"])), ("wann:" + m["override"], Path(m["override"]))]
    files += [("wann:" + c, Path(c)) for c in ctx.spec["eval_csvs"]]       # they decide which one is "the best"
    default_dir = a.sg_default_dir or ("runs_default" if (sg_repo / "runs_default").is_dir() else "runs")
    study = a.sg_study or ctx.spec["sg_study"]
    sel = [sg_repo / default_dir / f"{study}-validation.json"]                   # decides the 64x64 trial
    for v in a.sg_variants:                                                      # they decide the rank of each variant
        sel.append(sg_repo / getattr(a, f"sg_{v}_screening") / ctx.spec["sg_task"] / "p3_summary.json")
    for m in ctx.models:
        if m["source"].startswith("sgrl"):
            d = Path(m["path"]).parent
            sel += [Path(m["path"]), d / "config.json"]
            sel += [d / f for f in ("final_eval.json", "quant.json") if (d / f).is_file()]
    for f in sel:
        try:
            rel = f.resolve().relative_to(sg_repo)
        except ValueError:
            rel = f
        files.append((f"sgrl:{rel}", f))
    return files


def write_manifest(ctxs, a, out: Path):
    """sha256sum style: '<sha256>  <bytes>  <label>'. Run the same on the PC and on the cluster and compare with diff."""
    import hashlib
    lines = []
    for ctx in ctxs:
        lines.append(f"# task {ctx.name}")
        for label, f in input_files(ctx, a):
            if f.is_file():
                lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.stat().st_size:>9d}  {label}")
            else:
                lines.append(f"{'MISSING':64s}  {'-':>9s}  {label}")
    out.write_text("\n".join(lines) + "\n")
    miss = sum(l.startswith("MISSING") for l in lines)
    print(f"Manifest: {out} ({len(lines) - len(ctxs)} files, {miss} missing)")


def check_protocol(ctx: TaskCtx, a):
    """The parts are named by (model, cell, seed), NOT by n_chips/reads/episodes nor by the
    network: relaunching with another protocol on the same folder would mix incompatible results."""
    p = ctx.out_dir / "protocol.json"
    if not p.is_file() or a.rerun:
        return
    old = json.loads(p.read_text())
    diffs = []
    for k in ("n_chips", "reads_per_chip", "n_levels", "reramcmo_g_max", "reramcmo_g_min", "reramcmo_mapping"):
        # protocol.json files prior to the flag do not store it: they are equivalent to "legacy" (historical behaviour)
        if str(getattr(a, k)) != old.get("args", {}).get(k, "legacy" if k == "reramcmo_mapping" else None):
            diffs.append(f"{k}: {old.get('args', {}).get(k)} -> {getattr(a, k)}")
    if old.get("episodes") != ctx.episodes:
        diffs.append(f"episodes: {old.get('episodes')} -> {ctx.episodes}")
    if old.get("wann", {}).get("net") != ctx.wann["net"]:
        diffs.append(f"red WANN: {old.get('wann', {}).get('net')} -> {ctx.wann['net']}")
    # "<run>/<file>" is compared and not the full path: moving runs/ to runs_default/ does not change the model.
    tail = lambda path: "/".join(Path(path).parts[-2:])
    old_paths = {m["model_id"]: m["path"] for m in old.get("models", [])}
    for m in ctx.models:
        if m["model_id"] in old_paths and tail(old_paths[m["model_id"]]) != tail(m["path"]):
            diffs.append(f"{m['model_id']}: {old_paths[m['model_id']]} -> {m['path']}")
    if diffs:
        sys.exit(f"[{ctx.name}] {ctx.out_dir} already has results with another protocol:\n  " + "\n  ".join(diffs) +
                 "\nUse another --out-dir (recommended) or --rerun to redo everything; otherwise incompatible parts would be mixed.")


# --------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", nargs="+", choices=list(TASKS), default=list(TASKS),
                    help="tasks to compare (default: all three)")
    g = ap.add_argument_group("WANN")
    g.add_argument("--wann-run-key", default=None, help="restricts the search for the best model to run_keys containing this text")
    g.add_argument("--wann-weights", default="0,1,2,3,4,5",
                   help="shared-weight indices to evaluate (WANN is weight-agnostic: all are shown)")
    g.add_argument("--wann-eval-csv", nargs="+", default=None,
                   help="revalidation CSV(s) (eval_p3_weights.py) from which to choose the WANN network/replicas, instead of those of "
                        "TASKS[task] (only with one task; e.g. the `_w3` networks, trained with weights 0.5..3)")
    g.add_argument("--wann-net", default=None, help="manual .out network (only with one task; otherwise the best is chosen)")
    g.add_argument("--wann-override", default=None, help="JSON override of that network (with --wann-net)")
    g.add_argument("--wann-winner-weight", type=int, default=1, help="index of the winning weight (with --wann-net)")
    g = ap.add_argument_group("Surrogate gradients")
    g.add_argument("--sg-repo", default=str(WASNN_REPO / "runs" / "sg"))
    g.add_argument("--sg-python", default=None, help="def.: <sg-repo>/.venv/bin/python")
    g.add_argument("--sg-study", default=None, help="default: carrace-f2 / mountaincar-f2 / acrobot-f2 depending on the task")
    g.add_argument("--sg-trial", default="auto", help="Optuna trial; auto = the one with the highest validation mean")
    g.add_argument("--sg-top", type=int, default=5, help="best seeds (by final_eval) of the trial")
    g.add_argument("--sg-ckpt", choices=["final", "best"], default="final")
    g.add_argument("--sg-runs", nargs="+", default=None, help="explicit run folders (only with one task)")
    g.add_argument("--sg-device", default="cpu")
    g.add_argument("--sg-default-dir", default=None,
                   help="folder (inside --sg-repo) of the original 64×64 runs; default: runs_default if it exists, otherwise runs")
    g.add_argument("--sg-variants", nargs="*", choices=list(VARIANTS), default=["con", "neu"],
                   help="variants with a network the size of WANN's: con (same connections), neu (same neurons); "
                        "no values = none (default: both)")
    g.add_argument("--sgv-top", type=int, default=1, help="seeds per variant (default: 1 = only the best model)")
    g.add_argument("--sg-quant-bits", type=int, default=0,
                   help="if > 0, adds the quantized versions (B bits) of the main SGRL models; 0 = no (default)")
    g.add_argument("--sg-quant-scheme", default="odin", choices=["odin", "symmetric"])
    g.add_argument("--sg-quant-dir", default="runs_quant", help="folder (in --sg-repo) with the checkpoints of quantize_eval.py")
    g.add_argument("--sg-64-runs", default="runs_64x64", help="runs of the 64x64 variant (new methodology)")
    g.add_argument("--sg-64-screening", default="screening_64x64")
    g.add_argument("--sg-con-runs", default="runs", help="runs of the per-connections variant")
    g.add_argument("--sg-con-screening", default="screening")
    g.add_argument("--sg-neu-runs", default="runs_neuronas", help="runs of the per-neurons variant")
    g.add_argument("--sg-neu-screening", default="screening_neuronas")
    g = ap.add_argument_group("Noise protocol (the same on both sides)")
    g.add_argument("--rep-suffix", default="",
                   help="--replicas: suffix of the folder (<task>_replicas<suffix>, also in --levels-from). Mandatory "
                        "to evaluate OTHER WANN networks of the same task in an already used --out-dir: the model_ids do not carry "
                        "the run_key and the existing parts are skipped (those of other networks would be silently reused)")
    g.add_argument("--no-sg", action="store_true",
                   help="WANN only: no SGRL networks are chosen or evaluated (neither variants nor quantized)")
    g.add_argument("--replicas", action="store_true",
                   help="evaluate the 11 seeds of each method (see the docstring); output in <task>_replicas/")
    g.add_argument("--replica-wann-weights", choices=["odin", "original", "best"], default="odin",
                   help="--replicas: shared weights of WANN per network. odin (default) = INTEGER levels 1..7, the only ones "
                        "ODIN can store (simulated weight = level, w_max = 7); original = the 6 of WEIGHT_VALS (0.5..8, "
                        "some not representable on ODIN); best = only the best one of the original revalidation")
    g.add_argument("--odin-levels", default="1,2,3,4,5,6,7", help="WANN magnitude levels with --replica-wann-weights odin")
    g.add_argument("--wann-wmax", type=float, default=7.0, help="WANN's w_max with odin weights (level 7 = g_max)")
    g.add_argument("--wann-mappings", nargs="+", choices=["odin", "fullscale"], default=["odin", "fullscale"],
                   help="--replicas with odin levels: WANN mapping assumptions to evaluate (see the docstring); default: both")
    g.add_argument("--devices", nargs="+", choices=REAL_MODELS + ["simple"], default=None,
                   help="simulate only these device models (default: all); the noise-free cell (`none`) is always kept")
    g.add_argument("--occupancies", type=float, nargs="+", default=None,
                   help="--replicas: fractions of g_max (e.g. 0.0625 0.125 0.25 0.5 1) at which each network's weight is stored "
                        "(separate protocol: only each WANN's chosen ODIN level and the SGRL con/neu variants; "
                        "use --devices pcm reramcmo and your own --out-dir). SGRL requires apply_sgrl_cmo_mapping.py (occupancy included)")
    g.add_argument("--levels-from", default="eval_results",
                   help="--occupancies: folder with already computed <task>_replicas/{sweep_all,models}.csv, from which comes the "
                        "noise-free chosen ODIN level of each network (default: eval_results)")
    g.add_argument("--sgrl-full-occupancy", nargs="*", choices=list(VARIANTS), default=[],
                   help="--occupancies: SGRL variants that are also simulated at occupancy 1.0 (by default the already computed "
                        "sgrl_con/sgrl_neu are reused; 64 is new and must be simulated at 1.0)")
    g.add_argument("--only-methods", nargs="+", default=None,
                   help="simulate only the given sources (e.g. wann_fs); the consolidation uses everything in parts/")
    g.add_argument("--replica-cells", choices=["reduced", "full"], default="reduced",
                   help="cells of the --replicas mode: reduced = 27 (default), full = the usual 191")
    g.add_argument("--seeds", type=int, nargs="+", default=None, help="default: 0 1 (0 with --replicas)")
    g.add_argument("--n-chips", type=int, default=None, help="def.: 30")
    g.add_argument("--reads-per-chip", type=int, default=None, help="default: 3 (1 with --replicas)")
    g.add_argument("--episodes", type=int, default=None, help="default: alg_nReps of the WANN config")
    g.add_argument("--n-levels", type=int, default=0)
    g.add_argument("--noise-scales", default="0,0.5,1,2,3,4,5")
    g.add_argument("--time-points-pcm", default="0,60,300,3600,21600,86400,604800,2592000,31536000")
    g.add_argument("--time-points-reram", default="1,86400,172800", help="must be EXACTLY these 3 keys")
    g.add_argument("--time-points-reramcmo", default="0,60,300,3600,21600,86400,604800,2592000,31536000")
    g.add_argument("--ablation-t", type=float, default=86400.0, help="t (s) of the ablation on PCM")
    g.add_argument("--no-ablation", action="store_true")
    g.add_argument("--with-simple", action="store_true", help="include the 'simple' model (placeholder) in intensity")
    g.add_argument("--reramcmo-g-max", type=float, default=25.0)
    g.add_argument("--reramcmo-g-min", type=float, default=1.0)
    g.add_argument("--reramcmo-mapping", choices=("legacy", "pair", "single"), default="legacy",
                   help="ReRAM-CMO weight->conductance. legacy (default): historical, the clipping to g_min distorts the weights even at "
                        "scale 0; pair: differential pair with g_min on both branches (floor cancelled); single: one affine "
                        "device, like aihwkit's SingleDeviceConductanceConverter. SGRL needs apply_sgrl_cmo_mapping.py. "
                        "Use your own --out-dir per mapping: mixing them is incompatible")
    g = ap.add_argument_group("Execution")
    g.add_argument("--jobs", type=int, default=500, help="total simultaneous processes")
    g.add_argument("--jobs-sgrl", type=int, default=None,
                   help="cap on simultaneous Python/torch processes (default: --jobs); ~0.5 GB of RAM each")
    g.add_argument("--timeout", type=int, default=3600, help="seconds per job")
    g.add_argument("--out-dir", default=None, help="base folder (default: eval_results); each task goes to <base>/<task>_wann_vs_sgrl")
    g.add_argument("--graficos-dir", default=None, help="def.: graficos/<Tarea> (Racing Car / Mountain Car / Acrobot)")
    g.add_argument("--rerun", action="store_true", help="also redo the already existing parts")
    g.add_argument("--plot-tag", default="", help="--replicas: suffix of the figure prefix (e.g. _fs → <task>_replicas_fs_*.png) "
                   "so as not to overwrite those you already have")
    g.add_argument("--skip-run", action="store_true", help="run nothing: only consolidate and plot")
    g.add_argument("--skip-plots", action="store_true")
    g.add_argument("--plot-anyway", action="store_true", help="plot even if there are failed jobs")
    g.add_argument("--dry-run", action="store_true", help="only print the plan and the estimate")
    g.add_argument("--manifest", type=Path, default=None,
                   help="writes the list (with sha256) of the files that decide which models are evaluated, and exits; "
                        "run it on the PC and on the cluster and compare with diff")
    a = ap.parse_args()

    if len(a.task) > 1 and (a.wann_net or a.wann_eval_csv or a.sg_runs or a.sg_study or a.graficos_dir):
        sys.exit("Error: --wann-net/--wann-eval-csv/--sg-runs/--sg-study/--graficos-dir are valid for ONE task (--task X).")
    if a.no_sg:
        a.sg_variants, a.sgrl_full_occupancy, a.sg_quant_bits = [], [], 0
    a.wann_weights = [int(x) for x in a.wann_weights.split(",") if x.strip()]
    a.n_chips = a.n_chips or 30
    a.reads_per_chip = a.reads_per_chip or (1 if a.replicas else 3)
    a.seeds = a.seeds or ([0] if a.replicas else [0, 1])
    a.noise_scales = csv_floats(a.noise_scales)
    for k in ("time_points_pcm", "time_points_reram", "time_points_reramcmo"):
        setattr(a, k, csv_floats(getattr(a, k)))
    a.jobs_sgrl = a.jobs if a.jobs_sgrl is None else a.jobs_sgrl
    if a.sg_python is None:
        # SG venv: runs/sg/.venv, or the repository's .venv; if there is none, the current interpreter.
        # absolute() and NOT resolve(): the venv's python is a symlink to the base interpreter, and
        # resolving it loses the pyvenv.cfg and, with it, the venv's packages (torch, snntorch).
        venvs = [Path(a.sg_repo) / ".venv" / "bin" / "python", WASNN_REPO / ".venv" / "bin" / "python"]
        venv = next((v for v in venvs if v.is_file()), None)
        a.sg_python = str(venv.absolute()) if venv else sys.executable

    ctxs = [TaskCtx(t, a) for t in a.task]
    cells = build_cells(a)
    jobs = []
    for ctx in ctxs:
        ctx.describe()
        jobs += build_jobs(a, ctx, cells)

    if a.manifest:
        write_manifest(ctxs, a, a.manifest)
        return

    rows = a.n_chips * a.reads_per_chip
    todo = [j for j in jobs if (a.rerun or not j.part.is_file()) and (not a.only_methods or j.source in a.only_methods)]
    cpu = {k: sum(j.cost for j in todo if j.kind == k) for k in COST_PER_ROW}
    print(f"\nPlan: {len(ctxs)} tasks × {len(ctxs[0].models)} models × {len(cells)} cells × {len(a.seeds)} seeds "
          f"= {len(jobs)} jobs of {rows} rows; {len(jobs) - len(todo)} already done, {len(todo)} to run.")
    print("Per model (parts done / total):")
    for ctx in ctxs:
        for m in ctx.models:
            mine = [j for j in jobs if j.ctx is ctx and j.model is m]
            print(f"  [{ctx.name}] {m['model_id']:42s} {sum(j.part.is_file() for j in mine):4d}/{len(mine)}")
    # wall ≥ max(total/jobs, SGRL/jobs_sgrl, longest job): the SGRL cap leaves threads idle
    # when WANN (the cheap part) has already finished, so it counts as its own lower bound.
    longest = max((j.cost for j in todo), default=0.0)
    wall = max(sum(cpu.values()) / a.jobs, cpu["sgrl"] / min(a.jobs, a.jobs_sgrl), longest)
    print(f"Estimated pending CPU (upper bound): WANN {cpu['wann'] / 3600:.1f} h + SGRL {cpu['sgrl'] / 3600:.1f} h; with "
          f"{a.jobs} processes ({min(a.jobs, a.jobs_sgrl)} of SGRL) ≈ {wall / 60:.0f} min wall-clock (the longest "
          f"job ≈ {longest / 60:.1f} min).")
    print(f"Approximate maximum SGRL memory: {min(a.jobs, a.jobs_sgrl)} processes × ~0.5 GB "
          f"= {min(a.jobs, a.jobs_sgrl) * 0.5:.0f} GB.")
    if a.dry_run:
        for ctx in ctxs:
            for j in [j for j in jobs if j.ctx is ctx][:1] + [j for j in jobs if j.ctx is ctx and j.source.startswith("sgrl_con")][:1]:
                print(f"[dry-run] {j.label}\n   $ {' '.join(j.cmd)}")
        return

    if a.occupancies and any(m["source"].startswith("sgrl") for c in ctxs for m in c.models):
        h = subprocess.run([a.sg_python, str(Path(a.sg_repo).resolve() / "scripts" / "noise_eval.py"), "--help"],
                           capture_output=True, text=True)
        if "--occupancy" not in h.stdout:
            sys.exit(f"Error: {a.sg_repo}/scripts/noise_eval.py does not have --occupancy. Apply the patch:\n"
                     f"  python {SCRIPTS / 'apply_sgrl_cmo_mapping.py'} {a.sg_repo}   (applies occupancy and "
                     f"the CMO mapping)")
    if a.reramcmo_mapping != "legacy" and any(m["source"].startswith("sgrl") for c in ctxs for m in c.models):
        h = subprocess.run([a.sg_python, str(Path(a.sg_repo).resolve() / "scripts" / "noise_eval.py"), "--help"],
                           capture_output=True, text=True)
        if "--reramcmo-mapping" not in h.stdout:
            sys.exit(f"Error: {a.sg_repo}/scripts/noise_eval.py does not have --reramcmo-mapping. Apply the change:\n"
                     f"  python {SCRIPTS / 'apply_sgrl_cmo_mapping.py'} {a.sg_repo}")
    for ctx in ctxs:
        check_protocol(ctx, a)
    for ctx in ctxs:
        ctx.out_dir.mkdir(parents=True, exist_ok=True)
        (ctx.out_dir / "protocol.json").write_text(json.dumps(
            dict(created=datetime.now().isoformat(timespec="seconds"), task=ctx.name, task_label=ctx.spec["label"],
                 ret_floor=ctx.spec["ret_floor"], wann=ctx.wann, episodes=ctx.episodes,
                 args={k: str(v) for k, v in vars(a).items()}, models=ctx.models, n_cells=len(cells)),
            indent=1, ensure_ascii=False))

    failures = [] if a.skip_run else run_jobs(jobs, a)
    if failures:
        by_ctx = {}
        for j, why in failures:
            by_ctx.setdefault(j.ctx, []).append((j, why))
        for ctx, fl in by_ctx.items():
            with open(ctx.out_dir / "failed_jobs.txt", "w") as f:
                for j, why in fl:
                    f.write(f"{j.label}: {why}\n   $ {' '.join(j.cmd)}\n")
            print(f"[{ctx.name}] failures in {ctx.out_dir / 'failed_jobs.txt'}; relaunch the same command to retry them.")
    bad = False
    for ctx in ctxs:
        missing = consolidate(ctx, jobs, a)
        if a.skip_plots:
            continue
        if missing and not a.plot_anyway:
            print(f"[{ctx.name}] {missing} jobs without a result: not plotting (use --plot-anyway to force).")
            bad = True
            continue
        if a.replicas:
            for view in ("best", "mean"):
                subprocess.run([sys.executable, str(SCRIPTS / "stats_noise_replicas.py"), "--data-dir", str(ctx.out_dir),
                                "--wann-view", view], check=True)
            for grp in ("float",) + (("quant",) if a.sg_quant_bits else ()):
                subprocess.run([sys.executable, str(SCRIPTS / "plot_noise_replicas.py"), "--data-dir", str(ctx.out_dir),
                                "--out-dir", ctx.graficos, "--prefix", f"{ctx.name}_replicas{a.plot_tag}", "--group", grp], check=True)
            continue
        subprocess.run([sys.executable, str(SCRIPTS / "stats_noise_compare.py"), "--task", ctx.name,
                        "--base-dir", str(ctx.out_dir.parent)], check=True)
        subprocess.run([sys.executable, str(SCRIPTS / "plot_noise_compare.py"), "--data-dir", str(ctx.out_dir),
                        "--out-dir", ctx.graficos, "--prefix", ctx.prefix], check=True)
        if a.sg_quant_bits:
            subprocess.run([sys.executable, str(SCRIPTS / "plot_noise_compare.py"), "--data-dir", str(ctx.out_dir),
                            "--out-dir", ctx.graficos, "--prefix", f"{ctx.prefix}q{a.sg_quant_bits}",
                            "--sources", "wann", "sgrlq", "sgrlq_con", "sgrlq_neu"], check=True)
    if failures or bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
