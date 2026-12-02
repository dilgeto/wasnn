"""Checks, BEFORE launching a long search, that this Python has everything the pipeline needs.

    python scripts/check_env.py            # full table (OK / MISSING) and exits with code 1 if anything fails
    python scripts/check_env.py --quiet    # only prints if there are problems

It is not enough for a package to be "installed": it is imported with the SAME interpreter that will run the script and what
the pipeline uses from it is tested (SQLite through Optuna, the Mann-Whitney test, matplotlib without a display) and that the compiled
environments module is the current one (not an old one: compared against reference values from wann_snn).
Called by scripts/screening.py and the screening_all*.sh launchers right at the start.
"""
from __future__ import annotations

import argparse
import importlib
import math
import os
import sys

REQUIRED = [  # (module, pip package)
    ("numpy", "numpy"), ("torch", "torch"), ("snntorch", "snntorch"), ("matplotlib", "matplotlib"),
    ("optuna", "optuna"), ("scipy", "scipy"), ("sqlalchemy", "sqlalchemy"),
]
OPTIONAL = [("pytest", "pytest"), ("aim", "aim (only with --aim-repo in the old scripts)")]


def _version(mod, pkg: str | None = None) -> str:
    try:
        from importlib.metadata import version
        return version((pkg or mod.__name__).split()[0])
    except Exception:  # noqa: BLE001
        v = getattr(mod, "__version__", "?")
        return v if isinstance(v, str) else "?"


def run(quiet: bool = False) -> bool:
    rows, problems, pip_missing = [], [], []

    def ok(name, detail=""):
        rows.append(("OK   ", name, detail))

    def bad(name, detail, fix=None):
        rows.append(("MISSING", name, detail))
        problems.append(f"{name}: {detail}" + (f"\n      fix: {fix}" if fix else ""))

    ok("python", f"{sys.version.split()[0]}  ({sys.executable})")
    if sys.version_info < (3, 10):
        bad("python", "Python >= 3.10 is needed")

    mods = {}
    for mod, pkg in REQUIRED:
        try:
            mods[mod] = importlib.import_module(mod)
            ok(mod, _version(mods[mod], pkg))
        except Exception as e:  # noqa: BLE001
            pip_missing.append(pkg)
            bad(mod, f"cannot be imported ({type(e).__name__}: {e})")
    for mod, pkg in OPTIONAL:
        try:
            m = importlib.import_module(mod)
            rows.append(("opc. ", mod, _version(m, pkg)))
        except Exception:  # noqa: BLE001
            rows.append(("opt. ", mod, "not installed (not needed)"))

    try:
        import sqlite3
        sqlite3.connect(":memory:").execute("select 1")
        ok("sqlite3", sqlite3.sqlite_version)
    except Exception as e:  # noqa: BLE001
        bad("sqlite3", f"{type(e).__name__}: {e}",
            "Python compiled without SQLite: install the headers (e.g. sqlite-devel) and rebuild it (pyenv install -f <version>)")

    if "optuna" in mods:  # Optuna + real SQLite (the pipeline stores all its studies that way)
        try:
            optuna = mods["optuna"]
            optuna.logging.set_verbosity(optuna.logging.ERROR)
            st = optuna.create_study(storage="sqlite:///:memory:", sampler=optuna.samplers.TPESampler(
                constant_liar=True, multivariate=True))
            t = st.ask()
            t.suggest_float("x", 0, 1)
            st.tell(t, 1.0)
            ok("optuna+sqlite", "ask/tell study with TPE (constant_liar, multivariate)")
        except Exception as e:  # noqa: BLE001
            bad("optuna+sqlite", f"{type(e).__name__}: {e}")

    if "scipy" in mods:
        try:
            from scipy.stats import mannwhitneyu
            mannwhitneyu([1, 2, 3, 4], [5, 6, 7, 8], alternative="less")
            ok("scipy.mannwhitneyu", "works")
        except Exception as e:  # noqa: BLE001
            bad("scipy.mannwhitneyu", f"{type(e).__name__}: {e}")

    if "matplotlib" in mods:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.figure().savefig(os.devnull, format="png")
            plt.close("all")
            ok("matplotlib (headless)", "Agg backend")
        except Exception as e:  # noqa: BLE001
            bad("matplotlib (headless)", f"{type(e).__name__}: {e}")

    if "torch" in mods and "snntorch" in mods:
        try:
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
            from sgrl.snn import SNNActor  # noqa: F401
            ok("sgrl (SNN actor)", "imports")
        except Exception as e:  # noqa: BLE001
            bad("sgrl (SNN actor)", f"{type(e).__name__}: {e}", "pip install -e . --no-deps   (from the repository root)")

    # compiled environments module: it must exist and be the CURRENT one (wann_snn reference values, see tests/test_wann_envs.py)
    if "numpy" in mods:
        try:
            import numpy as np
            from sgrl.envs import VecEnv
            stale = []
            mc = VecEnv("MountainCarDiscrete", 1)
            if mc.episode_step_limit != 200:
                stale.append(f"MountainCarDiscrete lasts {mc.episode_step_limit} steps (should be 200)")
            car = VecEnv("CarTrack", 1, seed=0)
            o = car.reset(12345)[0][0]
            if not math.isclose(o, 0.6002231392859763, rel_tol=1e-6):
                stale.append(f"CarTrack: obs[0]={o:.4f} (should be 0.6002; with 0.2401 the track is 20 mm, the old one)")
            ac = VecEnv("Acrobot", 1, seed=0)
            ac.reset(12345)
            fo = ac.step(np.array([[math.sin(0.5)]]))[4][0]
            if not math.isclose(fo[4], -0.01736849781899555, rel_tol=1e-4):
                stale.append(f"Acrobot: dθ1={fo[4]:.4f} after one step (should be -0.0174; with torque ±5 another value comes out)")
            if stale:
                bad("compiled environments", "; ".join(stale), "scripts/build_envs.sh   (with the venv active; if it does not change, rm -rf build first)")
            else:
                ok("compiled environments", "Acrobot, MountainCarDiscrete and CarTrack = those of wann_snn")
        except ImportError as e:
            bad("compiled environments", f"cannot import the module ({e})", "scripts/build_envs.sh (needs pybind11, cmake and g++ >= 10)")
        except Exception as e:  # noqa: BLE001
            bad("compiled environments", f"{type(e).__name__}: {e}", "scripts/build_envs.sh")

    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        kb = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
        mem = f"{kb / 1024 / 1024:.1f} GB free"
    except (OSError, StopIteration, ValueError):
        mem = "unknown RAM"
    ok("resources", f"{cpus} threads, {mem}")

    if not quiet or problems:
        w = max(len(r[1]) for r in rows)
        for flag, name, detail in rows:
            print(f"  [{flag}] {name:<{w}s}  {detail}", flush=True)
    if problems:
        print("\nTHERE ARE PROBLEMS:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        if pip_missing:
            print(f"\n  Install what is missing with THIS interpreter:\n      {sys.executable} -m pip install {' '.join(sorted(set(pip_missing)))}",
                  file=sys.stderr)
        return False
    if not quiet:
        print("\nTodo en orden.")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quiet", action="store_true", help="only prints if there are problems")
    a = ap.parse_args()
    return 0 if run(a.quiet) else 1


if __name__ == "__main__":
    sys.exit(main())
