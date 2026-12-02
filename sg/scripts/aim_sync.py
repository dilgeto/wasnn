"""Sends `runs/<name>/log.csv` to an Aim server (almost in real time with --follow).

Runs separately from training and only reads the run's files, so `aim` can live in another
venv (e.g. Python 3.12: `aim` does not install on 3.14 yet, `aimrocks` has no distribution). It does not import
sgrl or torch; only the standard library and `aim`.

  python scripts/aim_sync.py runs/Pendulum-lif-s0 --repo aim://192.168.1.50:53800 --follow
  python scripts/aim_sync.py runs/a runs/b --repo aim://host:53800 --experiment pendulum --follow 5
  python scripts/aim_sync.py runs/a --dry-run          # without `aim` or a server: shows what it would send

Each run is uploaded as an Aim run named after the directory; the x axis (`step`) is the environment
steps. The per-layer metrics (`rates`) carry the context {layer: j}. `config.json` goes as hparams and
`final_eval.json` as `final_eval`. The state (hash of the Aim run and last iteration sent) is saved
in `runs/<name>/.aim_sync.json`: relaunching the script resumes the same run without duplicating points.
With --follow SEC it keeps polling every SEC s (default 10) and ends when final_eval.json exists.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

SKIP = {"iteration", "steps", "rates"}


def read_rows(path: Path):
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def metrics_of(row: dict):
    """(name, value, context) of each point of a log row; skips empty values and nan."""
    for k, v in row.items():
        if k in SKIP or v in (None, ""):
            continue
        x = float(v)
        if not math.isnan(x):
            yield k, x, {}
    for j, r in enumerate((row.get("rates") or "").split()):
        yield "rate", float(r), {"layer": j}


class Sync:
    def __init__(self, path: Path, args):
        self.dir = path if path.is_dir() else path.parent
        self.state_file = self.dir / ".aim_sync.json"
        self.state = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}
        self.args = args
        self.run = None
        self.done = False

    def _open(self):
        import aim  # late import: --dry-run works without aim installed

        h = self.state.get("run_hash")
        kw = dict(repo=self.args.repo, experiment=self.args.experiment, system_tracking_interval=None,
                  log_system_params=False)
        self.run = aim.Run(run_hash=h, **kw) if h else aim.Run(**kw)
        self.state["run_hash"] = self.run.hash
        if not h:
            self.run.name = self.dir.name
            cfg = self.dir / "config.json"
            if cfg.exists():
                self.run["hparams"] = json.loads(cfg.read_text())

    def step(self) -> int:
        """Sends the new rows; returns how many. Marks `done` if the run has already finished."""
        rows = read_rows(self.dir / "log.csv")
        last = self.state.get("last_iteration", 0)
        new = [r for r in rows if int(r["iteration"]) > last]
        final = self.dir / "final_eval.json"
        if new and not self.args.dry_run and self.run is None:
            self._open()
        for r in new:
            pts = list(metrics_of(r))
            if self.args.dry_run:
                if int(r["iteration"]) <= self.args.dry_run_rows:
                    print(f"{self.dir.name} step={r['steps']}: " + ", ".join(
                        f"{n}{c or ''}={v:.4g}" for n, v, c in pts))
            else:
                for name, v, ctx in pts:
                    self.run.track(v, name=name, step=int(r["steps"]), context=ctx)
            self.state["last_iteration"] = int(r["iteration"])
        if final.exists() and not new:
            if not self.args.dry_run:
                if self.run is None:
                    self._open()
                self.run["final_eval"] = json.loads(final.read_text())
                self.run.close()
            self.done = True
        if not self.args.dry_run:
            self.state_file.write_text(json.dumps(self.state))
        return len(new)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run directories (runs/<name>)")
    p.add_argument("--repo", help="Aim repository: local path or aim://host:53800")
    p.add_argument("--experiment", default=None, help="Aim experiment (default: Aim's own)")
    p.add_argument("--follow", nargs="?", const=10.0, type=float, default=0, metavar="SEG",
                   help="keep polling every SEC s (10 if omitted) until the run ends")
    p.add_argument("--dry-run", action="store_true", help="does not connect to Aim; prints what it would send")
    p.add_argument("--dry-run-rows", type=int, default=3, help="rows to show in --dry-run")
    args = p.parse_args(argv)
    if not args.repo and not args.dry_run:
        p.error("--repo is missing (e.g. aim://192.168.1.50:53800)")
    syncs = [Sync(Path(r), args) for r in args.runs]
    try:
        while True:
            for s in syncs:
                if not s.done:
                    n = s.step()
                    print(f"{s.dir.name}: +{n} iterations (up to {s.state.get('last_iteration', 0)})"
                          + (" — finished" if s.done else ""), flush=True)
            if not args.follow or all(s.done for s in syncs) or args.dry_run:
                break
            time.sleep(args.follow)
    except KeyboardInterrupt:
        pass
    finally:
        for s in syncs:
            if s.run is not None and not s.done:
                s.run.close()


if __name__ == "__main__":
    main()
