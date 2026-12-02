"""When does training stabilise? Reads `eval_return` from several runs (seeds) of the same task.

    python scripts/plateau.py 'runs/est-acrobot-s*'
    python scripts/plateau.py 'runs/est-carrace-s*' --last 8 --fracs 0.9 0.95 0.99

With the mean curve across seeds it computes the final level (mean of the last `--last` evaluations) and the
first step from which the curve stays above `start + f·(final - start)` for each f in
`--fracs`. It warns if the curve is still rising at the end (the budget fell short). The returns are the
environment's original ones, also if it was trained with --reward-shaping.
"""
import argparse
import csv
import glob
from pathlib import Path

import numpy as np


def read_eval(path: Path):
    steps, vals = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            if row.get("eval_return") not in (None, ""):
                steps.append(int(float(row["steps"])))
                vals.append(float(row["eval_return"]))
    return np.array(steps), np.array(vals)


def first_stable(steps, curve, level, rising: bool):
    """First step from which the curve never goes back below (or above) `level`."""
    ok = curve >= level if rising else curve <= level
    bad = np.flatnonzero(~ok)
    i = 0 if bad.size == 0 else bad[-1] + 1
    return int(steps[i]) if i < len(steps) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pattern", help="glob of run directories, e.g. 'runs/est-acrobot-s*'")
    ap.add_argument("--last", type=int, default=5, help="number of final evaluations that define the final level")
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.9, 0.95, 0.99])
    a = ap.parse_args()

    runs = sorted(Path(p) for p in glob.glob(a.pattern))
    data = {r.name: read_eval(r / "log.csv") for r in runs if (r / "log.csv").exists()}
    data = {k: v for k, v in data.items() if len(v[0])}
    if not data:
        raise SystemExit(f"no evaluations in {a.pattern!r} (--eval-every > 0?)")
    n = min(len(v[0]) for v in data.values())  # runs still in progress: the common stretch is compared
    steps = next(iter(data.values()))[0][:n]
    M = np.stack([v[1][:n] for v in data.values()])
    mean = M.mean(0)
    k = min(a.last, n)
    start, final = float(mean[0]), float(mean[-k:].mean())
    rising = final >= start
    print(f"{len(data)} runs, {n} evaluations up to step {steps[-1]:,}")
    for name, (s, v) in data.items():
        print(f"  {name:28s} start {v[0]:9.1f}  final {v[:n][-k:].mean():9.1f}  (max {v[:n].max():9.1f})")
    print(f"media: inicio {start:.1f} -> final {final:.1f}")
    for f in a.fracs:
        st = first_stable(steps, mean, start + f * (final - start), rising)
        print(f"  {int(f * 100):3d}% of the improvement from step {st:,}" if st else f"  {int(f * 100):3d}%: not reached")
    # is it still improving? compare the last fifth of the curve with the previous fifth
    w = max(2, n // 5)
    if n >= 2 * w:
        gain = float(mean[-w:].mean() - mean[-2 * w:-w].mean()) * (1 if rising else -1)
        total = abs(final - start) or 1.0
        print(f"last fifth vs previous: {gain:+.1f} ({100 * gain / total:+.1f}% of the total improvement)  ->  "
              + ("KEEPS RISING: the budget falls short" if gain > 0.05 * total else "stable"))
    spread = float(np.std(M[:, -k:].mean(1)))
    print(f"spread of the final level across seeds: {spread:.1f}")


if __name__ == "__main__":
    main()
