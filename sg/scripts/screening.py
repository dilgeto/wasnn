"""Hyperparameter search with the same procedure as wann_snn (screening_reduce.py + screening_full.py).

  Phase 1 (reduce)  Rounds of N trials with TPE at LOW fidelity (a fraction of the steps). After each round each
                   parameter is divided into K bins and the significantly worse ones are removed (one-sided Mann-Whitney U,
                   p < alpha and bin median < global median, with the results ACCUMULATED from all
                   rounds); the range shrinks to the bounding box of the surviving bins. It repeats until
                   no bin is dropped or the rounds run out.
  Phase 2 (phase2)  TPE at FULL budget in the already reduced space, without pruning.
  Phase 3 (phase3)  The best K of phase 2, each with several new seeds: mean ± standard deviation.

All 13 hyperparameters (PPO + SNN) are searched at once, with wide starting ranges that the reduction narrows; in Acrobot
and MountainCar there are 12, because sim_steps is fixed at 20 (in wann_snn the window of those two tasks is a constant of 20 ms).
Each trial is ONE run (as in wann_snn). The trials of a round are split among `--jobs` processes that
share the study (SQLite); TPE uses constant_liar to take the trials in progress into account.

    python scripts/screening.py --task acrobot --mode all                  # phases 1, 2 and 3
    python scripts/screening.py --task car --mode reduce --rounds 4 --n 30 --jobs 8
    python scripts/screening.py --task car --mode all --hidden 3 2 --n2 40       # small network (equivalent to a wann_snn one)
    python scripts/screening.py --task disc_mc --mode both --n2 40 --top 3 --seeds 11 --jobs2 10 --jobs3 11
    python scripts/screening.py --task acrobot --mode analyse
    python scripts/screening.py --task acrobot --mode all -- --steps 2000000      # what follows -- are sgrl.train flags

Tasks: acrobot (Acrobot, shaping 10), disc_mc (MountainCarDiscrete, shaping 10, 500k steps), car (CarTrack).
Results (in results.csv and p2_results.csv, the minibatch column is stored as exponent k: value = 2**k):
screening/<task>/{results.csv, space_log.jsonl, p2_results.csv, p3_summary.json, studies.db} and
runs/<task>-p3-rank<R>-s<seed>/ (the validation runs).
"""
from __future__ import annotations

import os

# One thread per process in all libraries (before importing numpy/torch): parallelisation is by processes.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import contextlib
import csv
import fcntl
import json
import math
import multiprocessing as mp
import shlex
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import optuna

# task -> environment, wann_snn shaping (p/*.json), default steps (None = the preset's) and FIXED parameters that are not
# searched. In wann_snn the simulation window of Acrobot and MountainCar is a constant of 20 ms (SIM_WINDOW_MS in
# SnnAcrobotTask.h and SnnDiscMCTask.h; the snn_window_ms that was "searched" in those tasks was not read), and only CarTrack searches it.
TASKS = {
    "acrobot": dict(env="Acrobot", shaping=10, steps=None, fixed=dict(sim_steps=20)),
    "disc_mc": dict(env="MountainCarDiscrete", shaping=10, steps=500_000, fixed=dict(sim_steps=20)),
    "car": dict(env="CarTrack", shaping=None, steps=None, fidelity=0.5),  # its curves take off late: 25 % falls short
}

# name -> (type, minimum, maximum, step). Types: log (log-uniform), float (grid of `step`), int, pow2 (integer k,
# the real value is 2**k). Wide ranges on purpose: in the previous search the best values stuck to the
# edges. The cost of a trial is bounded: minibatch >= 128 and epochs <= 15 (the maximum would be 16 x 15 = 240 gradient
# steps per iteration, about 3 times more than 256 x 10).
INITIAL_SPACE: dict[str, tuple] = {
    "actor_lr":       ("log", 1e-4, 1e-2, None),
    "critic_lr":      ("log", 1e-4, 1e-2, None),
    "ent_coef":       ("log", 1e-5, 0.2, None),
    "minibatch":      ("pow2", 7, 12, None),           # 128 .. 4096
    "epochs":         ("int", 2, 15, None),
    "beta":           ("float", 0.50, 0.99, 0.01),
    "alpha":          ("log", 5.0, 100.0, None),
    "sim_steps":      ("int", 20, 80, None),           # integer, as snn_window_ms in wann_snn (dt = 1 ms)
    "in_gain_scale":  ("log", 0.25, 4.0, None),
    "hid_gain_scale": ("log", 0.25, 4.0, None),
    "gae_lambda":     ("float", 0.90, 0.99, 0.01),
    "init_std":       ("float", 0.20, 1.00, 0.01),
    "gamma":          ("float", 0.900, 0.999, 0.001),
}


def real_value(name: str, kind: str, v):
    if kind == "pow2":
        return 2 ** int(round(v))
    return int(round(v)) if kind == "int" else v  # integers may come back from a CSV as 14.0


def shown(params: dict, space: dict) -> dict:
    """REAL values of the parameters to print them (minibatch is sampled as exponent k: 2**k)."""
    return {n: real_value(n, space[n][0], v) for n, v in params.items()}


def to_flags(params: dict, space: dict) -> list[str]:
    from sgrl.snn import DEFAULT_GAIN
    p = {n: real_value(n, space[n][0], v) for n, v in params.items()}
    g = lambda x: f"{x:.6g}"
    flags = []
    if "actor_lr" in p: flags += ["--actor-lr", g(p["actor_lr"])]
    if "critic_lr" in p: flags += ["--critic-lr", g(p["critic_lr"])]
    if "ent_coef" in p: flags += ["--ent-coef", g(p["ent_coef"])]
    if "minibatch" in p: flags += ["--minibatch", str(p["minibatch"])]
    if "epochs" in p: flags += ["--epochs", str(p["epochs"])]
    if "beta" in p: flags += ["--beta", g(p["beta"])]
    if "alpha" in p: flags += ["--alpha", g(p["alpha"])]
    if "sim_steps" in p: flags += ["--sim-steps", str(p["sim_steps"])]
    if "in_gain_scale" in p: flags += ["--in-gain", g(DEFAULT_GAIN[0] * p["in_gain_scale"])]
    if "hid_gain_scale" in p: flags += ["--hid-gain", g(DEFAULT_GAIN[1] * p["hid_gain_scale"])]
    if "gae_lambda" in p: flags += ["--gae-lambda", g(p["gae_lambda"])]
    if "init_std" in p: flags += ["--init-std", g(p["init_std"])]
    if "gamma" in p: flags += ["--gamma", g(p["gamma"])]
    return flags


def suggest(trial: optuna.Trial, space: dict) -> dict:
    out = {}
    for name, (kind, lo, hi, step) in space.items():
        if kind == "log":
            out[name] = trial.suggest_float(name, lo, hi, log=True)
        elif kind == "float":
            out[name] = round(trial.suggest_float(name, lo, hi, step=step), 6)
        else:
            out[name] = trial.suggest_int(name, int(lo), int(hi))
    return out


# --- space reduction (port of screening_reduce.reduce_space) ---------------------------------------------
def _edges(kind: str, lo: float, hi: float, K: int) -> np.ndarray:
    return np.exp(np.linspace(np.log(lo), np.log(hi), K + 1)) if kind == "log" else np.linspace(lo, hi, K + 1)


def _round_out(v: float, step: float, up: bool) -> float:
    q = v / step
    return round((math.ceil(q - 1e-9) if up else math.floor(q + 1e-9)) * step, 6)


def reduce_space(rows: list[dict], space: dict, K: int = 5, alpha: float = 0.05, min_per_bin: int = 3):
    from scipy.stats import mannwhitneyu
    ok = [r for r in rows if r.get("score") is not None and not (isinstance(r["score"], float) and math.isnan(r["score"]))]
    y = np.array([r["score"] for r in ok], dtype=float)
    gmed = float(np.median(y))
    new_space, report = {}, {}
    for name, (kind, lo, hi, step) in space.items():
        if name not in ok[0]:
            new_space[name] = (kind, lo, hi, step)
            continue
        x = np.array([r[name] for r in ok], dtype=float)
        edges = _edges(kind, lo, hi, K)
        bin_of = np.clip(np.digitize(x, edges[1:-1]), 0, K - 1)
        eliminated = set()
        for b in range(K):
            m = bin_of == b
            if m.sum() < min_per_bin or (~m).sum() < 2:
                continue  # few data points: it is kept
            _, p = mannwhitneyu(y[m], y[~m], alternative="less")
            if p < alpha and float(np.median(y[m])) < gmed:
                eliminated.add(b)
        surviving = [b for b in range(K) if b not in eliminated]
        if not surviving:  # safety: at least the bin with the best median
            meds = [float(np.median(y[bin_of == b])) if (bin_of == b).any() else -np.inf for b in range(K)]
            surviving = [int(np.argmax(meds))]
        nlo = lo if min(surviving) == 0 else float(edges[min(surviving)])  # edge without clipping: exact (no log/exp noise)
        nhi = hi if max(surviving) == K - 1 else float(edges[max(surviving) + 1])
        if kind in ("int", "pow2"):
            nlo, nhi = max(lo, float(math.ceil(nlo))), min(hi, float(math.floor(nhi)))
            if nlo > nhi:
                nlo, nhi = lo, hi
        elif kind == "float":  # conservative: outwards to the grid, without leaving the current range
            nlo, nhi = max(lo, _round_out(nlo, step, False)), min(hi, _round_out(nhi, step, True))
        else:
            nlo, nhi = max(lo, nlo), min(hi, nhi)
        new_space[name] = (kind, nlo, nhi, step)
        report[name] = dict(old=(lo, hi), new=(nlo, nhi), eliminated=sorted(eliminated),
                            counts=[int((bin_of == b).sum()) for b in range(K)])
    return new_space, report


# --- trial execution -------------------------------------------------------------------------------------
class _Lock:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.f = open(self.path, "w")
        fcntl.flock(self.f, fcntl.LOCK_EX)

    def __exit__(self, *a):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def worker(cfg: dict) -> int:
    """One process: asks the shared study for trials until there are `n`, and runs them (ask/tell with a lock: exact)."""
    import optuna_search as osr
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    space = {k: tuple(v) for k, v in cfg["space"].items()}
    storage = optuna.storages.RDBStorage(cfg["storage"], engine_kwargs={"connect_args": {"timeout": 60}})
    pruner = (optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1) if cfg["prune"]
              else optuna.pruners.NopPruner())
    sampler = optuna.samplers.TPESampler(seed=cfg["sampler_seed"], constant_liar=True, multivariate=True,
                                         n_startup_trials=max(5, cfg["n"] // 4))
    study = optuna.load_study(study_name=cfg["study"], storage=storage, sampler=sampler, pruner=pruner)
    ns = SimpleNamespace(score="last-k", last_k=3, dead_check=True, dead_check_iter=3)
    log = open(cfg["log"], "a")
    done = 0
    while True:
        with _Lock(cfg["lock"]):
            if len(study.get_trials(deepcopy=False)) >= cfg["n"]:
                break
            trial = study.ask()
        t0 = time.time()
        try:
            params = suggest(trial, space)
            flags = to_flags(params, space)
            argv = [*cfg["base_argv"], *flags, "--steps", str(cfg["steps"]), "--eval-every", str(cfg["eval_every"])]
            with contextlib.redirect_stdout(log):
                score, curve = osr.run_seed(trial, argv, cfg["seed"] + cfg["round"] * 100_000 + trial.number, ns,
                                            report=cfg["prune"])
            trial.set_user_attr("flags", shlex.join(flags))
            trial.set_user_attr("elapsed_s", round(time.time() - t0, 1))
            study.tell(trial, score)
            best = study.best_value
            print(f"{datetime.now():%Y-%m-%d %H:%M:%S} · {cfg['tag']} · trial {trial.number} · value {score:.4g} · "
                  f"best {best:.4g} · {{{', '.join(f'{k}: {v:.4g}' for k, v in shown(params, space).items())}}}", flush=True)
            done += 1
        except optuna.TrialPruned:
            study.tell(trial, state=optuna.trial.TrialState.PRUNED)
        except Exception as e:  # noqa: BLE001
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            print(f"!! {cfg['tag']} trial {trial.number} failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    return done


def run_trials(a, tag: str, study_name: str, space: dict, n: int, round_idx: int, steps: int, prune: bool,
               base_argv: list[str], out: Path, jobs: int):
    """Launches `jobs` processes on a new study and returns the (completed) rows of this study."""
    from sgrl.train import parse_args
    base = parse_args(base_argv)
    n_iter = max(1, math.ceil(steps / (base.num_envs * base.rollout_steps)))
    every = max(1, n_iter // 8)  # ~8 evaluations per trial (wann_snn: one checkpoint every maxGen/8)
    url = f"sqlite:///{(out / 'studies.db').resolve()}"
    storage = optuna.storages.RDBStorage(url, engine_kwargs={"connect_args": {"timeout": 60}})
    optuna.create_study(study_name=study_name, storage=storage, direction="maximize", load_if_exists=True)
    (out / "logs").mkdir(exist_ok=True)
    jobs = max(1, min(jobs, n))
    cfgs = [dict(storage=url, study=study_name, space={k: list(v) for k, v in space.items()}, n=n, round=round_idx,
                 prune=prune, sampler_seed=a.seed + round_idx + 1000 * w, base_argv=base_argv, steps=steps,
                 eval_every=every, seed=a.seed, tag=tag, lock=str(out / f".lock-{study_name}"),
                 log=str(out / "logs" / f"{study_name}-w{w}.log")) for w in range(jobs)]
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as ex:
        for f in [ex.submit(worker, c) for c in cfgs]:
            f.result()
    study = optuna.load_study(study_name=study_name, storage=storage)
    rows = []
    for t in study.trials:
        if t.state == optuna.trial.TrialState.COMPLETE:
            rows.append(dict(round=round_idx, trial=t.number, score=t.value, elapsed_s=t.user_attrs.get("elapsed_s"),
                             **t.params))
    states = [t.state.name for t in study.trials]
    print(f"  {tag}: {states.count('COMPLETE')} completed, {states.count('PRUNED')} pruned, "
          f"{states.count('FAIL')} failed" + (f" · best {max(r['score'] for r in rows):.4g}" if rows else ""),
          flush=True)
    return rows


# --- I/O utilities -----------------------------------------------------------------------------------------
def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [{k: (float(v) if v not in ("", None) and k != "tag" else None) for k, v in r.items()} for r in csv.DictReader(f)]


def write_csv(path: Path, rows: list[dict]):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def fmt_space(space: dict) -> str:
    return "\n".join(f"    {n:<15s} [{lo:.4g}, {hi:.4g}]  ({kind}{', 2**k' if kind == 'pow2' else ''})"
                     for n, (kind, lo, hi, _s) in space.items())


def last_space(out: Path):
    log = out / "space_log.jsonl"
    last = None
    if log.exists():
        for line in log.read_text().splitlines():
            if line.strip():
                last = json.loads(line)
    return last


# --- phases -----------------------------------------------------------------------------------------------------
def check_deps():
    """Fails at startup (not after an hour of trials) if scipy is missing in THIS interpreter."""
    try:
        from scipy.stats import mannwhitneyu  # noqa: F401
    except ImportError:
        raise SystemExit(f"scipy is missing in the Python that runs the script ({sys.executable}).\n"
                         f"Install it with that same interpreter:  {sys.executable} -m pip install scipy")


def merge_round(rows: list[dict], r: int, new: list[dict]) -> list[dict]:
    """Accumulated results with those of round r replaced by `new`. If an earlier run was cut off after
    saving results.csv and before reducing the space, that round is already in `rows`: adding it again would duplicate data."""
    return [x for x in rows if int(x["round"]) != r] + new


def reconcile(last: dict, initial: dict, out: Path) -> dict:
    """Space saved in space_log.jsonl, if it is for the SAME set of parameters as this task's; otherwise it stops
    (resuming would mix studies from two different spaces)."""
    saved = {k: tuple(v) for k, v in last["space"].items()}
    if set(saved) != set(initial):
        raise SystemExit(f"{out} was created with another set of parameters (extra {sorted(set(saved) - set(initial))}, "
                         f"missing {sorted(set(initial) - set(saved))}). Use another folder (--dir) or delete it: resuming would mix results.")
    return saved


def phase_reduce(a, base_argv, full_steps, out):
    check_deps()
    steps = max(1, int(round(a.fidelity * full_steps)))
    rows = read_csv(out / "results.csv")
    space = dict(a.space0)
    start = 0
    last = last_space(out)
    if last:
        space = reconcile(last, a.space0, out)
        start = last["round"] + 1
        print(f"Resuming: space restored from round {last['round']}, {len(rows)} previous results.")
        if not any(last["eliminated"].values() if last["eliminated"] else []) and last["round"] >= 0:
            print("The reduction had already converged.")
            return
    print(f"\n== {a.task} · phase 1 (reduction) · {a.rounds} rounds x {a.n} trials · fidelity {a.fidelity:.0%} "
          f"({steps:,} of {full_steps:,} steps) · {a.jobs} processes ==", flush=True)
    for r in range(start, a.rounds):
        print(f"\nRound {r} · space:\n{fmt_space(space)}", flush=True)
        new = run_trials(a, f"r{r}", f"{a.task}-r{r:02d}", space, a.n, r, steps, True, base_argv, out, a.jobs)
        rows = merge_round(rows, r, new)
        write_csv(out / "results.csv", rows)
        if len(rows) < 3:
            print("  Too few trials completed to reduce the space.")
            continue
        space_before = dict(space)
        space, report = reduce_space(rows, space, K=a.K, alpha=a.alpha)
        with open(out / "space_log.jsonl", "a") as f:
            f.write(json.dumps(dict(round=r, n_trials=len(new), space={k: list(v) for k, v in space.items()},
                                    eliminated={k: v["eliminated"] for k, v in report.items() if v["eliminated"]})) + "\n")
        print(f"\n── Space after round {r} (K={a.K} bins, α={a.alpha}) ──")
        changed = False
        for n_, info in report.items():
            if info["eliminated"]:
                changed = True
                (lo0, hi0), (lo1, hi1) = info["old"], info["new"]
                pct = 100 * (1 - (hi1 - lo1) / (hi0 - lo0 + 1e-12))
                print(f"  {n_:<15s} [{lo0:.4g}, {hi0:.4g}] → [{lo1:.4g}, {hi1:.4g}]  (-{pct:.0f}%)  eliminated bins: {info['eliminated']}")
        if not changed:
            print(f"  No bin removed: converges in round {r}.")
            break


def phase2(a, base_argv, full_steps, out):
    last = last_space(out)
    space = reconcile(last, a.space0, out) if last else dict(a.space0)
    src = f"round {last['round']} of space_log.jsonl" if last else "initial space (no reduction)"
    n = a.n2
    print(f"\n== {a.task} · phase 2 · {n} trials at full budget ({full_steps:,} steps) · {min(a.jobs2, n)} processes ==\n"
          f"  space: {src}\n{fmt_space(space)}", flush=True)
    study_name = f"{a.task}-p2"
    rows = run_trials(a, "p2", study_name, space, n, 0, full_steps, False, base_argv, out, a.jobs2)
    rows = sorted(rows, key=lambda r: -r["score"])
    write_csv(out / "p2_results.csv", rows)
    (out / "p2_space.json").write_text(json.dumps({k: list(v) for k, v in space.items()}))
    print("  best:")
    for r in rows[:5]:
        print(f"    trial {int(r['trial']):3d}  value {r['score']:9.4g}  " + " ".join(f"{k}={v:.4g}" for k, v in shown({k: r[k] for k in space}, space).items()))


def phase3(a, base_argv, full_steps, out):
    import optuna_report as rep
    from sgrl.train import parse_args
    from concurrent.futures import ThreadPoolExecutor, as_completed
    rows = read_csv(out / "p2_results.csv")
    if len(rows) < a.top:
        raise SystemExit(f"{a.top} results are needed in {out}/p2_results.csv (there are {len(rows)}); run phase 2")
    space = {k: tuple(v) for k, v in json.loads((out / "p2_space.json").read_text()).items()}
    top = sorted(rows, key=lambda r: -r["score"])[:a.top]
    base = parse_args(base_argv)
    every = max(1, math.ceil(full_steps / (base.num_envs * base.rollout_steps)) // 8)
    work = []
    for rank, r in enumerate(top):
        flags = to_flags({k: r[k] for k in space}, space)
        for si in range(a.seeds):
            seed = 100 + si
            argv = [*base_argv, *flags, "--steps", str(full_steps), "--eval-every", str(every), "--seed", str(seed)]
            work.append((rank, seed, f"{a.task}-p3-rank{rank}-s{seed}", argv))
    jobs = a.jobs3 if a.jobs3 > 0 else rep.auto_jobs(len(work), "cpu")
    jobs = max(1, min(jobs, len(work)))
    print(f"\n== {a.task} · phase 3 · top {a.top} x {a.seeds} seeds = {len(work)} runs, {jobs} at a time ==", flush=True)
    finals = {rk: {} for rk in range(len(top))}
    failed = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = {pool.submit(rep.run_one, argv, name, a.runs_dir): (rk, sd, name) for rk, sd, name, argv in work}
        for i, fut in enumerate(as_completed(futs), 1):
            rk, sd, name = futs[fut]
            try:
                finals[rk][sd] = fut.result()["return_mean"]
                print(f"  [{i}/{len(work)}] {name}: {finals[rk][sd]:.1f}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed.append(name)
                print(f"  [{i}/{len(work)}] {name}: FAILED ({e})", file=sys.stderr, flush=True)
    summary = {}
    for rk, r in enumerate(top):
        v = [finals[rk][sd] for sd in sorted(finals[rk])]
        if v:
            summary[rk] = dict(search_value=r["score"], finals=v, mean=float(np.mean(v)), std=float(np.std(v)),
                               trial=int(r["trial"]), flags=shlex.join(to_flags({k: r[k] for k in space}, space)))
            print(f"rank {rk} (trial {int(r['trial'])}): phase 2 {r['score']:.1f} -> validation {np.mean(v):.1f} ± {np.std(v):.1f} "
                  f"({len(v)}/{a.seeds} seeds)")
    (out / "p3_summary.json").write_text(json.dumps(summary, indent=2))
    if summary:
        rep.plot_validation(f"{a.task}-p3", {str(v["trial"]): v for v in summary.values()}, f"{a.runs_dir}/{a.task}-p3-validation.png")
    if failed:
        raise SystemExit(f"{len(failed)} runs failed: {', '.join(failed)}")


def analyse(a, out):
    log = out / "space_log.jsonl"
    if log.exists():
        print("Evolution of the space:")
        for line in log.read_text().splitlines():
            e = json.loads(line)
            print(f"  round {e['round']}: {e['n_trials']} trials, bins removed: {e['eliminated'] or 'none'}")
        print("Final space:\n" + fmt_space({k: tuple(v) for k, v in json.loads(log.read_text().splitlines()[-1])["space"].items()}))
    p2 = read_csv(out / "p2_results.csv")
    if p2:
        print(f"\nPhase 2: {len(p2)} trials, best {max(r['score'] for r in p2):.4g}")
    s3 = out / "p3_summary.json"
    if s3.exists():
        print("\nFase 3:")
        for k, v in json.loads(s3.read_text()).items():
            print(f"  rank {k} (trial {v['trial']}): phase 2 {v['search_value']:.1f} -> validation {v['mean']:.1f} ± {v['std']:.1f}")
            print(f"     {v['flags']}")


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--mode", default="all", choices=("reduce", "phase2", "phase3", "both", "all", "analyse"),
                    help="both = phases 2 and 3; all = 1, 2 and 3")
    ap.add_argument("--rounds", type=int, default=4, help="maximum reduction rounds (default 4, as wann_snn)")
    ap.add_argument("--n", type=int, default=30, help="trials per round in phase 1 (default 30, as wann_snn)")
    ap.add_argument("--n2", type=int, default=20, help="trials of phase 2 (default 20, as wann_snn)")
    ap.add_argument("--hidden", type=int, nargs="+", default=None,
                    help="hidden neurons of the actor, e.g. --hidden 3 2 (default: the preset's: 64 64). Fixed, not searched")
    ap.add_argument("--jobs", type=int, default=8, help="parallel processes in phase 1 (default 8)")
    ap.add_argument("--jobs2", type=int, default=4,
                    help="parallel processes in phase 2 (default 4): with only 20 trials, more processes leave almost half "
                         "of the trials without TPE guidance (wann_snn uses 3 in that phase)")
    ap.add_argument("--jobs3", type=int, default=0, help="simultaneous runs in phase 3 (0 = as many as fit)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--K", type=int, default=5, help="bins per parameter in the reduction")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--fidelity", type=float, default=None, help="fraction of the steps in phase 1 (default 0.25; 0.5 in car)")
    ap.add_argument("--top", type=int, default=3, help="trials of phase 2 that are validated in phase 3")
    ap.add_argument("--seeds", type=int, default=11, help="seeds per trial in phase 3")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dir", default="screening", help="results folder")
    ap.add_argument("--runs-dir", default="runs", dest="runs_dir", help="folder of the phase 3 runs")
    a, extra = ap.parse_known_args()
    if "--" in extra:
        extra.remove("--")
    t = TASKS[a.task]
    if a.fidelity is None:
        a.fidelity = t.get("fidelity", 0.25)
    base_argv = ["--device", a.device, "--threads", "1", "--env", t["env"]]
    if t["shaping"]:
        base_argv += ["--reward-shaping", str(t["shaping"])]
    if t["steps"]:
        base_argv += ["--steps", str(t["steps"])]
    fixed = t.get("fixed", {})
    a.space0 = {k: v for k, v in INITIAL_SPACE.items() if k not in fixed}   # what is fixed is not searched
    for k, v in fixed.items():
        base_argv += [f"--{k.replace('_', '-')}", str(v)]
    if a.hidden:
        base_argv += ["--hidden", *map(str, a.hidden)]
    base_argv += extra
    from sgrl.train import parse_args
    full_steps = parse_args(base_argv).steps
    if a.mode != "analyse":  # fail now, and not after hours of trials, if something is missing
        import check_env
        if not check_env.run(quiet=True):
            raise SystemExit(1)
    out = Path(a.dir) / a.task
    out.mkdir(parents=True, exist_ok=True)
    Path(a.runs_dir).mkdir(parents=True, exist_ok=True)
    (out / "base_argv.txt").write_text(shlex.join(base_argv) + "\n")
    print(f"task {a.task} · base: {shlex.join(base_argv)}", flush=True)
    print(f"  searching {len(a.space0)} parameters" + (f"; fixed (not searched): {fixed}" if fixed else ""), flush=True)
    if a.mode == "analyse":
        return analyse(a, out)
    if a.mode in ("reduce", "all"):
        phase_reduce(a, base_argv, full_steps, out)
    if a.mode in ("phase2", "both", "all"):
        phase2(a, base_argv, full_steps, out)
    if a.mode in ("phase3", "both", "all"):
        phase3(a, base_argv, full_steps, out)


if __name__ == "__main__":
    sys.exit(main())
