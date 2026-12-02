"""Status of the Optuna studies while they run (only reads the databases; does not interfere with the search).

    python scripts/optuna_status.py                       # all the optuna/*.db
    python scripts/optuna_status.py acrobot-f1 acrobot-f2
    python scripts/optuna_status.py --watch 30            # refreshes every 30 s
    python scripts/optuna_status.py acrobot-f1 --total 160  # adds % done and estimated time remaining

Per study: trials by state, best value, mean duration of a completed trial, rate and how long ago the last one finished.
`--total` is the planned number of trials of the study (TRIALS1/TRIALS2); if there are several studies, it uses the same for all.
A RUNNING trial that has not changed for hours is usually from a dead process (Optuna does not mark it as failed by itself).
"""
import argparse
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import optuna

optuna.logging.set_verbosity(optuna.logging.ERROR)
S = optuna.trial.TrialState


def fmt(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def status(name: str, storage_dir: Path, total: int | None) -> str:
    try:
        study = optuna.load_study(study_name=name, storage=f"sqlite:///{storage_dir / (name + '.db')}")
    except Exception as e:  # noqa: BLE001
        return f"{name}: cannot be read ({type(e).__name__}: {e})"
    trials = study.trials
    c = Counter(t.state for t in trials)
    done = [t for t in trials if t.state == S.COMPLETE]
    finished = [t for t in trials if t.state in (S.COMPLETE, S.PRUNED, S.FAIL)]
    line = (f"{name:22s} completed {c[S.COMPLETE]:4d} · pruned {c[S.PRUNED]:4d} · running {c[S.RUNNING]:3d}"
            f" · failed {c[S.FAIL]:3d}")
    if done:
        line += f" · best {study.best_value:9.1f} (trial {study.best_trial.number})"
    now = datetime.now()
    if finished:
        durs = [(t.datetime_complete - t.datetime_start).total_seconds() for t in finished if t.datetime_complete]
        started = min(t.datetime_start for t in trials)
        last = max(t.datetime_complete for t in finished if t.datetime_complete)
        elapsed = (now - started).total_seconds()
        rate = len(finished) / max(elapsed, 1)
        line += f"\n{'':22s} mean trial {fmt(sum(durs) / len(durs))} · {rate * 3600:.1f} trials/h · last finished {fmt((now - last).total_seconds())} ago"
        if total:
            left = max(total - len(finished), 0)
            line += f" · {100 * len(finished) / total:.0f}% of {total}" + (f" · ~{fmt(left / rate)} left" if left else " · COMPLETE")
    return line


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("studies", nargs="*", help="study names (default: all those in the folder)")
    ap.add_argument("--dir", default="optuna", help="folder of the databases")
    ap.add_argument("--total", type=int, default=None, help="planned trials per study (for % and remaining time)")
    ap.add_argument("--watch", type=float, default=0, metavar="SEC", help="repeat every SEC seconds")
    a = ap.parse_args()
    d = Path(a.dir)
    while True:
        names = a.studies or sorted(p.stem for p in d.glob("*.db"))
        if not names:
            raise SystemExit(f"no databases in {d}/")
        if a.watch:
            print("\033[2J\033[H", end="", flush=True)  # clears the screen
        print(datetime.now().strftime("%Y-%m-%d %H:%M:%S"), flush=True)
        for n in names:
            print(status(n, d, a.total), flush=True)
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
