"""Workspace handling shared by the scripts of wann_ann/scripts.

The scripts of this component work on a *workspace*: the directory runs/wann_ann/ at the repository
root. It mirrors the layout the pipeline has always used, so every relative path inside the scripts
keeps its meaning:

    runs/wann_ann/
        log/                      training logs, one dir per run (full_p2_<run_key>/, full_p3_<run_key>/, ...)
        screening_reduce/         phase 1 results per run_key
        screening_full/           phase 2/3 results per run_key (p3_configs/ ...)
        eval_results/             revalidation, noise, ablation ... outputs
        bootstrap_results/        bootstrap comparisons
        graficos/                 figures
        build  -> ../../build     compiled binaries
        p      -> ../../p         base configuration files

The workspace is created on demand and is not versioned (runs/ is git-ignored). To evaluate the
networks that ship with the repository, copy them into it first:  python stage_data.py
"""
import os
from pathlib import Path

COMPONENT = "wann_ann"
SCRIPTS = Path(__file__).resolve().parent          # <repo>/wann_ann/scripts
REPO = SCRIPTS.parents[1]                          # <repo>
RUNS = REPO / "runs"
WS = RUNS / COMPONENT                              # workspace of this component
EVAL = WS / "eval_results"

_DIRS = ("log", "screening_reduce", "screening_full", "eval_results", "bootstrap_results", "graficos")
_LINKS = {"build": REPO / "build", "p": REPO / "p"}


def ensure_workspace(chdir: bool = True) -> Path:
    """Create the workspace (directories + build/ and p/ links) and, by default, make it the CWD."""
    WS.mkdir(parents=True, exist_ok=True)
    for d in _DIRS:
        (WS / d).mkdir(exist_ok=True)
    for name, target in _LINKS.items():
        link = WS / name
        if not (link.exists() or link.is_symlink()):
            link.symlink_to(os.path.relpath(target, WS))
    if chdir:
        os.chdir(WS)
    return WS


def sibling_workspace(component: str) -> Path:
    """Workspace of another component (e.g. 'wann_snn' from the ANN scripts)."""
    return RUNS / component
