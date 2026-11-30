#!/usr/bin/env python3
"""
Revalidación de los modelos de Fase 3 (adaptado de wann-cpp/eval_results/eval_p3_weights.py).

Para cada run_key de una tarea (screening_full/<task> y screening_full/<task>_<tag>) toma su
mejor configuración de hiperparámetros — el rank con mayor fitPeak de ENTRENAMIENTO promedio
entre sus seeds (última fila de log/full_p3_<run_key>/rank<NN>_seed<NN>_stats.out, no una
re-evaluación) — y revalida sus modelos (uno por seed de entrenamiento), cada uno con el peso
compartido que el entrenamiento registró como mejor (su _best.wi). Cada (modelo, peso) se
reevalúa con N seeds nuevas (--seeds, default 11) promediando --nreps episodios por seed
(default 11; sobreescribe alg_nReps solo en esta evaluación).

Salida (una fila por modelo), en <out-dir>/{task}_best.csv:
  weight_index/weight_value      peso compartido ganador (_best.wi)
  training_fitPeak/fitTop        telemetría de entrenamiento (última generación)
  reward / reward_std            media ± std entre seeds de revalidación (cada una ya promediada
                                 sobre sus episodios), con SOLO el peso ganador
  peak_reward / peak_reward_std  media ± std sobre todos los episodios juntos
  mean_across_weights(_std)      mismo modelo/seeds promediando los alg_nVals pesos compartidos
  n_neurons / n_connections      tamaño de la red
y en <out-dir>/{task}_best_episodes.csv los episodios individuales del peso ganador.

Reward: car y disc_mc usan la recompensa "original" del entorno (sin shaping); en car no hay
shaping así que da lo mismo. acrobot también "original": sus configs usan reward_shaping_scale=10
para entrenar, pero aquí se mide el retorno real. Forzar con --reward shaped|original.

Requiere los binarios ann_<task>_eval_weights compilados:
  cmake --build build --target ann_car_eval_weights ann_acrobot_eval_weights ann_disc_mc_eval_weights

Tareas (--task): car | acrobot | disc_mc   (alias: mountain_car = disc_mc)

Uso:
  python wann_ann/scripts/eval_p3_weights.py                       # las 3 tareas
  python wann_ann/scripts/eval_p3_weights.py --task car --seeds 11 --nreps 11
  python wann_ann/scripts/eval_p3_weights.py --task car --run-key car_v2 --out-dir eval_results/car_v2
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_ann/
import argparse
import concurrent.futures
import io
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import pandas as pd

# Las rutas relativas del proyecto (build/, p/*.json, screening_full/, log/) se resuelven desde
# el workspace runs/wann_ann/ (ver wasnn_paths.py), sin importar desde dónde se invoque el script.

TASKS: dict[str, dict] = {
    "car": {
        "executable":       "./build/ann_car_eval_weights",
        "base_config":      "p/car_ann.json",
        "screening_prefix": "car",
        "reward":           "original",
    },
    "acrobot": {
        "executable":       "./build/ann_acrobot_eval_weights",
        "base_config":      "p/acrobot_ann.json",
        "screening_prefix": "acrobot",
        "reward":           "original",
    },
    "disc_mc": {
        "executable":       "./build/ann_disc_mc_eval_weights",
        "base_config":      "p/disc_mc_ann.json",
        "screening_prefix": "disc_mc",
        "reward":           "original",
    },
}
TASK_ALIASES = {"mountain_car": "disc_mc"}


def resolve_task(name: str) -> str:
    return TASK_ALIASES.get(name, name)


def weight_vals(base_config: str) -> list[float]:
    """Pesos compartidos, igual que AnnTask.cpp: {-2,-1,-0.5,0.5,1,2} si alg_wDist=standard y
    alg_nVals=6; si no, linspace(-ann_absWCap, ann_absWCap, alg_nVals)."""
    cfg = json.loads(Path(base_config).read_text())
    n = int(cfg.get("alg_nVals", 6))
    if cfg.get("alg_wDist", "standard") == "standard" and n == 6:
        return [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0]
    cap = float(cfg.get("ann_absWCap", 2.0))
    return [0.0] if n == 1 else [-cap + 2 * cap * i / (n - 1) for i in range(n)]


# Columnas de DataGatherer::save(): evals, fitMed, fitMax(elite), fitTop(récord), fitPeak (mejor
# peso del récord), nodeMed, connMed, fitTopOrig. OJO: fitTopOrig == fitTop (el entrenamiento no
# calcula el retorno del entorno por separado); el retorno sin shaping sale de esta revalidación.
STATS_COLS = ["evals", "fitMed", "fitMax", "fitTop", "fitPeak", "nodeMed", "connMed", "fitTopOrig"]

MODEL_RE = re.compile(r"^rank(\d+)_seed(\d+)$")


def model_files(run_key: str, rank: int, seed_idx: int) -> tuple[Path, Path]:
    stem = f"rank{rank:02d}_seed{seed_idx:02d}"
    return (Path("log") / f"full_p3_{run_key}" / f"{stem}_best.out",
            Path("screening_full") / run_key / "p3_configs" / f"{stem}.json")


def find_models(prefix: str, run_keys: set[str] | None = None) -> list[dict]:
    """Todos los modelos de Fase 3 bajo screening_full/<prefix> y screening_full/<prefix>_*.
    Con run_keys, solo esos directorios exactos."""
    if run_keys:
        cfg_dirs = sorted(Path("screening_full") / rk / "p3_configs" for rk in run_keys)
        cfg_dirs = [d for d in cfg_dirs if d.is_dir()]
    else:
        cfg_dirs = sorted(Path("screening_full").glob(f"{prefix}/p3_configs"))
        cfg_dirs += sorted(Path("screening_full").glob(f"{prefix}_*/p3_configs"))

    models = []
    for cfg_dir in cfg_dirs:
        run_key = cfg_dir.parent.name
        for cfg_path in sorted(cfg_dir.glob("rank*_seed*.json")):
            m = MODEL_RE.match(cfg_path.stem)
            if not m:
                continue
            model_path, _ = model_files(run_key, int(m.group(1)), int(m.group(2)))
            if not model_path.exists():
                print(f"  [SKIP] modelo no encontrado: {model_path}", file=sys.stderr)
                continue
            models.append({"run_key": run_key, "rank": int(m.group(1)),
                           "seed_idx": int(m.group(2)),
                           "model_path": model_path, "cfg_path": cfg_path})
    return models


def model_size(model_path: Path) -> tuple[int, int]:
    """(nodos, conexiones) de una red exportada por Ind::exportNet: N filas de N pesos + la
    activación; 'nan' o 0.0 = sin conexión."""
    with open(model_path) as f:
        rows = [line.rstrip("\n").split(",") for line in f if line.strip()]
    n = len(rows)
    conns = sum(1 for row in rows for tok in row[:n] if tok != "nan" and float(tok) != 0.0)
    return n, conns


def read_last_stats(log_prefix: Path) -> dict | None:
    path = Path(f"{log_prefix}_stats.out")
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, header=None)
    except Exception:
        return None
    if df.empty:
        return None
    df.columns = STATS_COLS[:df.shape[1]]
    return {c: float(df.iloc[-1][c]) for c in df.columns}


def read_best_wi(log_prefix: Path) -> int | None:
    path = Path(f"{log_prefix}_best.wi")
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def best_config_per_run_key(prefix: str, run_keys: set[str] | None = None) -> dict[str, list[dict]]:
    """Por run_key, el rank con mayor fitPeak de entrenamiento promedio entre sus seeds.
    Devuelve {run_key: [modelos de ese rank]}, cada uno con su propio _best.wi y stats."""
    by_group: dict[tuple[str, int], list[dict]] = {}
    for m in find_models(prefix, run_keys):
        lp = Path("log") / f"full_p3_{m['run_key']}" / f"rank{m['rank']:02d}_seed{m['seed_idx']:02d}"
        stats, wi = read_last_stats(lp), read_best_wi(lp)
        if stats is None or wi is None:
            continue
        by_group.setdefault((m["run_key"], m["rank"]), []).append({**m, "weight_index": wi, **stats})

    result: dict[str, list[dict]] = {}
    for run_key in sorted({rk for rk, _ in by_group}):
        cand = {k: v for k, v in by_group.items() if k[0] == run_key}
        best = max(cand, key=lambda k: sum(c["fitPeak"] for c in cand[k]) / len(cand[k]))
        result[run_key] = cand[best]
    return result


def _run_eval(td: dict, model: dict, seeds: list[int], nreps: int, omp: int,
              timeout: int | None, extra: list[str], tag: str) -> pd.DataFrame | None:
    model_path, cfg_path = model["model_path"], model["cfg_path"]
    cmd = [td["executable"], "-f", str(model_path), "-d", td["base_config"], "-p", str(cfg_path),
           "--seeds", ",".join(map(str, seeds)), "--reward", td["reward"],
           "--nreps", str(nreps), *extra]
    env = {**os.environ, "OMP_NUM_THREADS": str(omp)}
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"  [TIMEOUT] {tag} {model['run_key']}", file=sys.stderr)
        return None
    if proc.returncode != 0:
        print(f"  [FAIL] {tag} {model['run_key']}\n{proc.stderr}", file=sys.stderr)
        return None
    return pd.read_csv(io.StringIO(proc.stdout))


def fetch_episode_detail(td, model, seeds, nreps, omp, timeout) -> pd.DataFrame | None:
    """Episodios individuales (seed, episode, reward) del peso ganador del modelo."""
    df = _run_eval(td, model, seeds, nreps, omp, timeout,
                   ["--episode-detail", "--weight-index", str(model["weight_index"])],
                   "episode-detail")
    if df is not None:
        df.insert(0, "train_seed_idx", model["seed_idx"])
        df.insert(0, "run_key", model["run_key"])
    return df


def fetch_weights_sweep(td, model, seeds, nreps, omp, timeout) -> pd.DataFrame | None:
    """Barrido de todos los pesos compartidos: columnas seed, w0..w{n-1}."""
    return _run_eval(td, model, seeds, nreps, omp, timeout, [], "weights-sweep")


def run_task(task: str, seeds: list[int], nreps: int, jobs: int, omp: int,
             timeout: int | None, out_dir: Path, reward_override: str | None = None,
             run_keys: set[str] | None = None) -> pd.DataFrame:
    td = dict(TASKS[task])
    if reward_override:
        td["reward"] = reward_override
    if not Path(td["executable"]).exists():
        print(f"ERROR: {td['executable']} no existe. Compilar primero "
              f"(cmake --build build --target {Path(td['executable']).name}).", file=sys.stderr)
        return pd.DataFrame()

    wvals = weight_vals(td["base_config"])
    groups = best_config_per_run_key(td["screening_prefix"], run_keys)
    if not groups:
        where = f"run_key(s) {sorted(run_keys)}" if run_keys else f"screening_full/{td['screening_prefix']}[_*]/"
        print(f"[{task}] no se encontraron modelos/stats de fase 3 en {where} "
              f"(ni su carpeta log/full_p3_*).")
        return pd.DataFrame()

    models: list[dict] = []
    for run_key, group in groups.items():
        mean_peak = sum(m["fitPeak"] for m in group) / len(group)
        print(f"[{task}] {run_key}: rank={group[0]['rank']}  "
              f"(fitPeak de entrenamiento medio entre sus {len(group)} seeds = {mean_peak:.4f})")
        models.extend(group)
    print(f"[{task}] revalidando {len(models)} modelos con {len(seeds)} seeds × {nreps} episodios "
          f"(reward={td['reward']})...")

    rows, episode_dfs = [], []
    lock, done = threading.Lock(), [0]

    def worker(w: dict):
        ep_df = fetch_episode_detail(td, w, seeds, nreps, omp, timeout)
        if ep_df is None:
            return None, None
        seed_means = ep_df.groupby("seed")["reward"].mean()
        n_neurons, n_conns = model_size(w["model_path"])

        sweep = fetch_weights_sweep(td, w, seeds, nreps, omp, timeout)
        if sweep is not None:
            wcols = [c for c in sweep.columns if c != "seed"]
            mean_w = float(sweep[wcols].to_numpy().mean())
            std_w = float(sweep[wcols].to_numpy().std())
            per_w = sweep[wcols].mean().tolist()
        else:
            mean_w = std_w = None
            per_w = [None] * len(wvals)

        row = {
            "task": task, "run_key": w["run_key"], "rank": w["rank"], "seed_idx": w["seed_idx"],
            "weight_index": w["weight_index"], "weight_value": wvals[w["weight_index"]],
            "reward_type": td["reward"],
            "training_fitPeak": w["fitPeak"], "training_fitTop": w["fitTop"],
            "reward": float(seed_means.mean()), "reward_std": float(seed_means.std()),
            "peak_reward": float(ep_df["reward"].mean()), "peak_reward_std": float(ep_df["reward"].std()),
            "mean_across_weights": mean_w, "mean_across_weights_std": std_w,
            "n_neurons": n_neurons, "n_connections": n_conns,
            **{f"reward_w{i}": v for i, v in enumerate(per_w)},
        }
        with lock:
            done[0] += 1
            sw = f"{mean_w:.2f}" if mean_w is not None else "FAIL"
            print(f"  [{done[0]:3d}/{len(models)}] {w['run_key']} seed_idx={w['seed_idx']}  "
                  f"w={row['weight_value']:g}  fitPeak(entren.)={w['fitPeak']:.1f}  "
                  f"reward(mejor peso)={row['reward']:.1f}±{row['reward_std']:.1f}  "
                  f"reward(todos los pesos)={sw}")
        return row, ep_df

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for row, ep_df in pool.map(worker, models):
            if row is not None:
                rows.append(row)
                episode_dfs.append(ep_df)

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{task}_best.csv", index=False)
    print(f"[{task}] → {out_dir / f'{task}_best.csv'}  ({len(df)}/{len(models)} exitosos)")
    if episode_dfs:
        pd.concat(episode_dfs, ignore_index=True).to_csv(out_dir / f"{task}_best_episodes.csv", index=False)
        print(f"[{task}] episodios individuales → {out_dir / f'{task}_best_episodes.csv'}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(TASKS) + list(TASK_ALIASES), default=None,
                    help="Solo esta tarea (default: las 3)")
    ap.add_argument("--seeds", type=int, default=11, help="Seeds de revalidación (default: 11)")
    ap.add_argument("--seed0", type=int, default=0, help="Primera seed de evaluación (default: 0)")
    ap.add_argument("--nreps", type=int, default=11,
                    help="Episodios promediados por seed (default: 11); solo para esta evaluación")
    ap.add_argument("--jobs", type=int, default=4, help="Modelos evaluados en paralelo (default: 4)")
    ap.add_argument("--omp", type=int, default=None, help="OMP_NUM_THREADS por corrida (default: cpu_count // jobs)")
    ap.add_argument("--timeout", type=int, default=None, help="Timeout por evaluación en segundos")
    ap.add_argument("--out-dir", default="eval_results", dest="out_dir", help="Directorio de salida (default: eval_results/)")
    ap.add_argument("--reward", choices=["shaped", "original"], default=None,
                    help="Forzar shaped u original (default: original en las 3 tareas)")
    ap.add_argument("--run-key", action="append", default=None, dest="run_keys",
                    help="Restringe a este run_key exacto (p. ej. car_v2); repetible. Requiere --task.")
    args = ap.parse_args()
    if args.run_keys and not args.task:
        ap.error("--run-key requiere --task")

    omp = args.omp or max(1, (os.cpu_count() or 4) // args.jobs)
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    tasks = [resolve_task(args.task)] if args.task else list(TASKS)
    run_keys = set(args.run_keys) if args.run_keys else None

    dfs = [run_task(t, seeds, args.nreps, args.jobs, omp, args.timeout, Path(args.out_dir),
                    args.reward, run_keys) for t in tasks]
    all_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    print(f"\n{'=' * 66}\n  Modelos revalidados (mejor rank de cada run_key)\n{'=' * 66}")
    if all_df.empty:
        print("  (sin resultados)")
    for (task, run_key), g in all_df.groupby(["task", "run_key"]):
        b = g.sort_values("reward", ascending=False).iloc[0]
        print(f"  [{task}] {run_key}  rank={b['rank']}  {len(g)} modelos  "
              f"media={g['reward'].mean():.2f}  mejor: seed_idx={b['seed_idx']} "
              f"w={b['weight_value']:g} reward={b['reward']:.2f} ± {b['reward_std']:.2f}")
    print("=" * 66)


if __name__ == "__main__":
    main()
