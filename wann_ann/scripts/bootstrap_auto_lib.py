#!/usr/bin/env python3
"""
bootstrap_auto_lib.py — lógica compartida por bootstrap_compare_{car,acrobot,disc_mc}_auto.py
(adaptado de wann-cpp). Dado el run_key de una corrida de Fase 3 ya entrenada:

  Paso 1  revalida sus modelos (eval_p3_weights.run_task) y elige el (seed, peso) ganador
  Paso 2  evalúa N episodios de ese modelo y los compara por bootstrap contra el baseline
          (PPO/DQN); sin baseline disponible da solo el IC bootstrap de la media del WANN
  Paso 3  (opcional, --graphs) genera con graph.py los gráficos del modelo ganador en
          graficos/<tarea>/

No se entrena nada: solo se evalúan modelos ya entrenados. Cada script de tarea aporta su
propio eval_baseline() (el baseline difiere por tarea).
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_ann/
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from bootstrap_compare_lib import build_arg_parser, run_comparison, run_single
from eval_p3_weights import TASKS, model_files, run_task, weight_vals

REPO_ROOT = WS
BaselineFn = Callable[[int, int, "int | None"], np.ndarray]


class BaselineUnavailable(RuntimeError):
    """El baseline no se puede evaluar (falta el binario/modelo/venv): se sigue sin él."""


def build_auto_arg_parser(doc: str, task: str) -> argparse.ArgumentParser:
    ap = build_arg_parser(doc, None)
    ap.add_argument("--run-key", default=None, dest="run_key",
                    help=f"run_key de la corrida de Fase 3 (por defecto '{task}'; con --tag en "
                         f"screening_full.py, '{task}_<tag>')")
    ap.add_argument("--model", default=None, dest="model_path",
                    help="Un *_best.out suelto (entrenado con wann_<task> -o ...): salta la "
                         "revalidación y bootstrapea ese modelo con el peso de su .wi")
    ap.add_argument("--config", default=None, dest="config_path",
                    help="Config base para --model (default: p/<task>_ann.json)")
    ap.add_argument("--override", default=None, dest="override_path",
                    help="Override JSON para --model")
    ap.add_argument("--seeds", type=int, default=11, help="Seeds de revalidación en el paso 1 (default: 11)")
    ap.add_argument("--nreps", type=int, default=11, help="Episodios por seed en el paso 1 (default: 11)")
    ap.add_argument("--eval-jobs", type=int, default=4, dest="eval_jobs",
                    help="Modelos evaluados en paralelo en el paso 1 (default: 4)")
    ap.add_argument("--eval-omp", type=int, default=None, dest="eval_omp",
                    help="OMP_NUM_THREADS por corrida en el paso 1 (default: cpu_count // eval_jobs)")
    ap.add_argument("--eval-timeout", type=int, default=None, dest="eval_timeout")
    ap.add_argument("--eval-out-dir", default=None, dest="eval_out_dir",
                    help="Salida del paso 1 (default: eval_results/<run_key>/)")
    ap.add_argument("--skip-revalidation", action="store_true", dest="skip_revalidation",
                    help=f"Reusar <eval-out-dir>/{task}_best.csv si existe y saltar al bootstrap")
    ap.add_argument("--seed-idx", type=int, default=None, dest="seed_idx",
                    help="Fijar el bootstrap a este modelo (seed de entrenamiento del rank ganador) "
                         "en vez de elegir el de mayor reward")
    ap.add_argument("--weight-index", type=int, default=None, dest="weight_index_override",
                    help="Con --seed-idx o --model: índice de peso compartido a evaluar")
    ap.add_argument("--graphs", action=argparse.BooleanOptionalAction, default=True,
                    help="Generar los gráficos del modelo ganador con graph.py (default: sí)")
    ap.add_argument("--graphs-dir", default=None, dest="graphs_dir",
                    help="Destino de los gráficos (default: graficos/<tarea>/<run_key>/)")
    return ap


def pick_winner(df: pd.DataFrame) -> pd.Series:
    """Fila (modelo/peso) con mayor reward revalidado; avisa si el segundo queda dentro de 1 std."""
    ranked = df.sort_values("reward", ascending=False).reset_index(drop=True)
    w = ranked.iloc[0]
    print(f"\nGanador: run_key={w['run_key']}  rank={w['rank']}  seed_idx={w['seed_idx']}  "
          f"peso={w['weight_value']:g}  reward={w['reward']:.4f} ± {w['reward_std']:.4f}")
    if len(ranked) > 1:
        r2 = ranked.iloc[1]
        gap = w["reward"] - r2["reward"]
        if gap < w["reward_std"]:
            print(f"[AVISO] Empate técnico: seed_idx={r2['seed_idx']} (peso={r2['weight_value']:g}) "
                  f"quedó a {gap:.4f} del ganador (reward={r2['reward']:.4f} ± {r2['reward_std']:.4f}), "
                  f"dentro de 1 std. Con más --seeds/--nreps la decisión sería menos sensible.")
    return w


def select_model(df: pd.DataFrame, task: str, seed_idx: int, weight_index: int | None) -> pd.Series:
    matches = df[df["seed_idx"] == seed_idx]
    if matches.empty:
        raise SystemExit(f"seed_idx={seed_idx} no está entre los revalidados ({sorted(df['seed_idx'].unique())}).")
    m = matches.iloc[0].copy()
    print(f"\nModelo fijado: run_key={m['run_key']}  rank={m['rank']}  seed_idx={m['seed_idx']}  "
          f"peso={m['weight_value']:g}  reward={m['reward']:.4f} ± {m['reward_std']:.4f}")
    if weight_index is not None and weight_index != m["weight_index"]:
        wv = weight_vals(TASKS[task]["base_config"])[weight_index]
        print(f"  peso sobreescrito: índice {m['weight_index']} (w={m['weight_value']:g}) → "
              f"índice {weight_index} (w={wv:g})")
        m["weight_index"], m["weight_value"] = weight_index, wv
    return m


def eval_wann(task: str, model_path: Path, config_path: str, override_path: str | None,
              weight_index: int, n: int, seed0: int, omp: int, timeout: int | None,
              reward: str | None = None) -> np.ndarray:
    """n episodios del modelo (un episodio por seed, --nreps 1) con el peso dado."""
    td = TASKS[task]
    cmd = [td["executable"], "-f", str(model_path), "-d", str(config_path)]
    if override_path:
        cmd += ["-p", str(override_path)]
    cmd += ["--seeds", ",".join(str(seed0 + i) for i in range(n)),
            "--reward", reward or td["reward"], "--nreps", "1",
            "--episode-detail", "--weight-index", str(weight_index)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                          env={**os.environ, "OMP_NUM_THREADS": str(omp)})
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError("Falló la evaluación del WANN")
    from io import StringIO
    return pd.read_csv(StringIO(proc.stdout))["reward"].to_numpy(dtype=float)


def make_graphs(task: str, run_key: str, rank: int, seed_idx: int, out_dir: Path) -> None:
    """graph.py sobre el modelo ganador (log/full_p3_<run_key>/rank<NN>_seed<NN>)."""
    prefix = Path("log") / f"full_p3_{run_key}" / f"rank{rank:02d}_seed{seed_idx:02d}"
    cmd = [sys.executable, str(SCRIPTS / "graph.py"), "--prefix", str(prefix), "--task", task,
           "--out-dir", str(out_dir)]
    print(f"\n── Gráficos del modelo ganador → {out_dir}/ ──")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[AVISO] graph.py falló (¿matplotlib/graphviz instalados?):\n{proc.stderr}", file=sys.stderr)
    else:
        print(proc.stdout.strip())


def compare(rewards_wann: np.ndarray, eval_baseline: BaselineFn | None, args: argparse.Namespace,
            base_desc: str, base_label: str, title: str, plot_stem: str) -> None:
    rewards_base = None
    if eval_baseline is not None:
        print(f"Evaluando baseline ({base_desc}): {args.n} episodios...")
        try:
            rewards_base = eval_baseline(args.n, args.seed0, args.timeout)
        except BaselineUnavailable as e:
            print(f"[AVISO] baseline no disponible ({e}); se calcula solo el IC bootstrap del WANN.",
                  file=sys.stderr)
    if rewards_base is None:
        run_single(rewards_wann, args, suptitle=f"{title} — WANN (sin baseline)", plot_stem=plot_stem)
    else:
        run_comparison(rewards_wann, rewards_base, args,
                       suptitle=f"{title} — WANN vs {base_label}, bootstrap no pareado",
                       plot_stem=f"{plot_stem}_vs_{base_label.lower()}", ann_label=base_label,
                       wann_label="WANN")


def run_auto_comparison(task: str, args: argparse.Namespace, eval_baseline: BaselineFn | None,
                        base_desc: str, base_label: str, task_label: str) -> None:
    td = TASKS[task]
    if args.model_path is not None and args.run_key is not None:
        raise SystemExit("--run-key y --model son mutuamente excluyentes.")
    if args.weight_index_override is not None and args.seed_idx is None and args.model_path is None:
        raise SystemExit("--weight-index requiere --seed-idx (o --model).")
    omp = args.omp or (os.cpu_count() or 4)

    # ── Modelo suelto ────────────────────────────────────────────────────
    if args.model_path is not None:
        model_path = Path(args.model_path)
        if not model_path.exists():
            raise SystemExit(f"--model no existe: {model_path}")
        config = args.config_path or td["base_config"]
        wi = args.weight_index_override
        if wi is None:
            wi_path = model_path.with_suffix(".wi")
            if not wi_path.exists():
                raise SystemExit(f"--weight-index requerido: no se encontró {wi_path}")
            wi = int(wi_path.read_text().strip())
        wvalue = weight_vals(config)[wi]
        args.out_dir = args.out_dir or f"bootstrap_results/{model_path.stem}"
        print(f"\nModelo suelto: {model_path}  peso=índice {wi} (w={wvalue:g})")
        rewards = eval_wann(task, model_path, config, args.override_path, wi, args.n, args.seed0, omp, args.timeout)
        compare(rewards, eval_baseline, args, base_desc, base_label,
                f"{task_label} ({model_path.stem})", model_path.stem)
        return

    # ── Corrida de Fase 3 (run_key) ──────────────────────────────────────
    run_key = args.run_key or td["screening_prefix"]
    eval_out_dir = Path(args.eval_out_dir or f"eval_results/{run_key}")
    best_csv = eval_out_dir / f"{task}_best.csv"

    if args.skip_revalidation and best_csv.exists():
        print(f"── Paso 1/2: --skip-revalidation, reusando {best_csv} ──")
        df = pd.read_csv(best_csv)
    else:
        if not Path(td["executable"]).exists():
            sys.exit(f"ERROR: {td['executable']} no existe. Compilar primero "
                     f"(cmake --build build --target {Path(td['executable']).name}).")
        eval_omp = args.eval_omp or max(1, (os.cpu_count() or 4) // args.eval_jobs)
        seeds = list(range(args.seed0, args.seed0 + args.seeds))
        print(f"── Paso 1/2: revalidando modelos de {run_key} ({len(seeds)} seeds × {args.nreps} nreps) ──")
        df = run_task(task, seeds, args.nreps, args.eval_jobs, eval_omp, args.eval_timeout,
                      eval_out_dir, None, {run_key})
        if df.empty:
            sys.exit(f"ERROR: no se encontraron modelos de Fase 3 para run_key={run_key}.")

    winner = (select_model(df, task, args.seed_idx, args.weight_index_override)
              if args.seed_idx is not None else pick_winner(df))
    rank, seed_idx, wi = int(winner["rank"]), int(winner["seed_idx"]), int(winner["weight_index"])
    model_path, cfg_path = model_files(run_key, rank, seed_idx)

    # El ganador queda registrado para reutilizarlo (generate_graphs.py, informes, ...)
    eval_out_dir.mkdir(parents=True, exist_ok=True)
    (eval_out_dir / f"{task}_winner.json").write_text(json.dumps({
        "task": task, "run_key": run_key, "rank": rank, "seed_idx": seed_idx, "weight_index": wi,
        "weight_value": float(winner["weight_value"]), "reward": float(winner["reward"]),
        "reward_std": float(winner["reward_std"]), "model": str(model_path), "config": str(cfg_path),
    }, indent=2))

    args.out_dir = args.out_dir or f"bootstrap_results/{run_key}"
    print(f"\n── Paso 2/2: bootstrap ({args.n} episodios, {args.resamples} resamples) ──")
    print(f"Evaluando WANN ({run_key} rank={rank} seed_idx={seed_idx} w={winner['weight_value']:g} "
          f"[índice {wi}]): {args.n} episodios...")
    rewards = eval_wann(task, model_path, td["base_config"], str(cfg_path), wi,
                        args.n, args.seed0, omp, args.timeout)
    compare(rewards, eval_baseline, args, base_desc, base_label,
            f"{task_label} ({run_key})", run_key)

    if args.graphs:
        make_graphs(task, run_key, rank, seed_idx,
                    Path(args.graphs_dir or f"graficos/{task_label.replace(' ', '_')}/{run_key}"))
