#!/usr/bin/env python3
"""Copy the published networks and screenings from data/ into the workspaces under runs/.

data/ holds the evolved networks and their screenings in a compact, versioned layout. The scripts
work on workspaces (runs/<component>/), which mirror the layout the pipeline has always used
(log/full_p3_<run_key>/, screening_full/<run_key>/, ...; see <component>/scripts/wasnn_paths.py).
This script builds the workspaces from data/ so that the evaluation, bootstrap, ablation and noise
scripts can be run on the shipped networks without retraining.

    python stage_data.py                    # all components, copying files
    python stage_data.py --only wann_snn    # one of: wann_snn, wann_ann, sg
    python stage_data.py --symlink          # link instead of copy (read-only use; new runs would write into data/)
    python stage_data.py --force            # overwrite what already exists in the workspace

Existing files are never overwritten unless --force is given.
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
DATA, RUNS = REPO / "data", REPO / "runs"
STATS = {"copied": 0, "skipped": 0, "linked": 0}


def put(src: Path, dst: Path, symlink: bool, force: bool):
    """Copy (or link) one file or directory tree."""
    if src.is_dir():
        for child in sorted(src.iterdir()):
            put(child, dst / child.name, symlink, force)
        return
    if dst.exists() or dst.is_symlink():
        if not force:
            STATS["skipped"] += 1
            return
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if symlink:
        dst.symlink_to(os.path.relpath(src, dst.parent))
        STATS["linked"] += 1
    else:
        shutil.copy2(src, dst)
        STATS["copied"] += 1


def ensure_workspace(component: str):
    ws = RUNS / component
    for d in ("log", "screening_reduce", "screening_full", "eval_results", "bootstrap_results", "graficos"):
        (ws / d).mkdir(parents=True, exist_ok=True)
    for name in ("build", "p"):
        link = ws / name
        if not (link.exists() or link.is_symlink()):
            link.symlink_to(os.path.relpath(REPO / name, ws))
    return ws


def stage_wann(component: str, symlink: bool, force: bool):
    """data/<component>/{networks,training,screening}/<run_key>  ->  runs/<component>/{log,screening_full,screening_reduce}"""
    base = DATA / component
    if not base.is_dir():
        print(f"[{component}] no data/{component}: skipped")
        return
    ws = ensure_workspace(component)
    for net in sorted((base / "networks").glob("*")):
        rk = net.name
        for f in sorted(net.iterdir()):
            if f.name == "p3_configs":
                put(f, ws / "screening_full" / rk / "p3_configs", symlink, force)
            else:
                put(f, ws / "log" / f"full_p3_{rk}" / f.name, symlink, force)
    for tr in sorted((base / "training").glob("*")):
        put(tr, ws / "log" / f"full_p3_{tr.name}", symlink, force)
    for sc in sorted((base / "screening").glob("*")):
        if (sc / "full").is_dir():
            put(sc / "full", ws / "screening_full" / sc.name, symlink, force)
        if (sc / "reduce").is_dir():
            put(sc / "reduce", ws / "screening_reduce" / sc.name, symlink, force)
    if component == "wann_snn":
        stage_noise(ws, force)
    print(f"[{component}] workspace: {ws.relative_to(REPO)}")


def stage_noise(ws: Path, force: bool):
    """data/noise/<sweep>/<replica>/*.csv.gz -> <ws>/eval_results/<sweep>/<replica>/*.csv (decompressed).

    These are the raw noise sweeps (WANN and SG, 11 networks per method and task) read by the Fig. 4/5 plotting
    scripts. They are shipped so those figures can be redrawn without re-running the noise sweeps."""
    import gzip
    base = DATA / "noise"
    if not base.is_dir():
        return
    for src in sorted(base.rglob("*")):
        if src.is_dir():
            continue
        rel = src.relative_to(base)
        dst = ws / "eval_results" / (Path(*rel.parts[1:]) if rel.parts[0] == "old" else rel)   # old/ = eval_results/ top level
        if src.suffix == ".gz":
            dst = dst.with_suffix("")
        if dst.exists() and not force:
            STATS["skipped"] += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix == ".gz":
            with gzip.open(src, "rb") as fi, open(dst, "wb") as fo:
                shutil.copyfileobj(fi, fo)
        else:
            shutil.copy2(src, dst)
        STATS["copied"] += 1


def stage_sg(symlink: bool, force: bool):
    """data/sg/{networks,quant,screening}  ->  runs/sg/ (same layout as the original surrogate-gradient repo)."""
    base = DATA / "sg"
    if not base.is_dir():
        print("[sg] no data/sg: skipped")
        return
    ws = RUNS / "sg"
    ws.mkdir(parents=True, exist_ok=True)
    # code, linked so that `--sg-repo runs/sg` finds sgrl/ and scripts/ exactly as in the original repo
    for name in ("sgrl", "scripts", "csrc", "tests", "pyproject.toml"):
        link = ws / name
        if not (link.exists() or link.is_symlink()):
            link.symlink_to(os.path.relpath(REPO / "sg" / name, ws))
    for d in sorted((base / "networks").glob("*")):
        put(d, ws / d.name, symlink, force)
    if (base / "quant").is_dir():
        put(base / "quant", ws / "runs_quant", symlink, force)
    for d in sorted((base / "screening").glob("*")):
        put(d, ws / d.name, symlink, force)
    print(f"[sg] workspace: {ws.relative_to(REPO)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["wann_snn", "wann_ann", "sg"], action="append",
                    help="stage only this component (repeatable); default: all")
    ap.add_argument("--symlink", action="store_true", help="link files instead of copying them")
    ap.add_argument("--force", action="store_true", help="overwrite existing files in the workspace")
    a = ap.parse_args()
    todo = a.only or ["wann_snn", "wann_ann", "sg"]
    for c in todo:
        if c == "sg":
            stage_sg(a.symlink, a.force)
        else:
            stage_wann(c, a.symlink, a.force)
    print(f"files: {STATS['copied']} copied, {STATS['linked']} linked, {STATS['skipped']} already present")


if __name__ == "__main__":
    sys.exit(main())
