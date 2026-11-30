#!/usr/bin/env python3
"""
Supplementary figure S5: retained performance under memristor noise as a function of the conductance occupancy
(6.25 / 12.5 / 25 / 50 / 100 % of g_max). Columns = tasks; rows = device x condition:
  PCM,       noise scale 3, right after programming (t = 0)     (a point of Fig. 4's x axis)
  PCM,       noise scale 1, 1 year after programming            (the last point of Fig. 5)
  ReRAM-CMO, noise scale 3, right after programming (t = 1 s)
  ReRAM-CMO, noise scale 1, 1 year after programming
Same data, network selection, retention and bootstrap as figura_04C/05C (plot_paper_noise_occ_macro.py with
--cmo-aihwkit-dir eval_results/paper_noise_occ_single_aihwkit --cmo-mapping single): the PCM data come from
eval_results/paper_noise_occ (+ the 100 % SG replicas it falls back to), ReRAM-CMO from the aihwkit single-mapping sweep.
Main WANN networks only (no 0.5-3 / _w3 line). Reads CSVs only: nothing is simulated or trained.

Output: graficos/paper/send_to_journal/suppl_figure_S5_noise_occupancy.{pdf,png} (journal style, 190 mm wide, caption
        drawn inside like S1-S4) + suppl_figure_S5_caption.md; eval_results/suppl_noise_occupancy_summary.csv

Usage:  python wann_snn/scripts/plot_supp_noise_occupancy.py      (from anywhere)
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import argparse
import os
import sys
from argparse import Namespace
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_ROOT = WS
sys.path.insert(0, str(_SCRIPT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import plot_paper_noise as P
import plot_paper_noise_occ_macro as M
import plot_paper_noise_occupancy as O
from plot_style import JOURNAL_FULL_W, setup_journal_style
from supp_caption import caption_height, draw_caption

OUT = _ROOT / "graficos" / "paper" / "send_to_journal"
YEAR = 31536000.0
SCALE_T0 = 3.0
# (device, noise scale, time since programming in s, condition label)
ROWS = [("pcm", SCALE_T0, P.T0["pcm"], f"scale {SCALE_T0:g}, t = 0"),
        ("pcm", 1.0, YEAR, "scale 1, 1 year"),
        ("reramcmo", SCALE_T0, P.T0["reramcmo"], f"scale {SCALE_T0:g}, t = 1 s"),
        ("reramcmo", 1.0, YEAR, "scale 1, 1 year")]

CAP_TITLE = "Fig. S5. Effect of the conductance occupancy on noise robustness."
CAP_TEXT = (
    "Retained performance of the networks of Figs. 4 and 5 as a function of the occupancy, the fraction of the device "
    "conductance range used by the weights (6.25–100 %; lower occupancy = lower conductances, i.e. lower static power, but "
    "weights closer to the noise floor). Columns: tasks. Rows: device and condition. First and third rows: all noise "
    f"mechanisms at {SCALE_T0:g}× the literature default, right after programming (PCM: t = 0; ReRAM-CMO: t = 1 s); second "
    "and fourth rows: default noise (scale 1) one year after programming. Thin lines: individual networks (n = 11 per method "
    "and task); thick line and band: mean and 95 % bootstrap CI over networks; dotted line: 100 % (noise-free). Retention = "
    "(return − floor)/(noise-free return − floor) × 100 per network (floors −500 / −200 / 0 for Acrobot / Mountain Car / Racing "
    "Car), each network averaged over 30 chips. WANN: every weight at the network's ODIN level, written at the given fraction of "
    "g_max (w_max = level / occupancy); SG: float32 networks with the largest |w| of each layer at that fraction. PCM: "
    "g_max = 25 µS. ReRAM-CMO: g_min–g_max = 9.0–88.2 µS, single-device mapping (aihwkit ReRamCMONoiseModel), occupancy = "
    "centred fraction of the conductance range spanned by the weights. Occupancy is on a log2 scale (equally spaced points). "
    "Individual networks outside the axis limits are not drawn.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--occ-dir", type=Path, default=EVAL / "paper_noise_occ")
    ap.add_argument("--cmo-aihwkit-dir", type=Path, default=EVAL / "paper_noise_occ_single_aihwkit")
    ap.add_argument("--old-dir", type=Path, default=EVAL)
    ap.add_argument("--cmo-dir", type=Path, default=EVAL / "paper_noise")
    a = ap.parse_args()

    setup_journal_style()
    M.JOURNAL = True
    O.set_cmo_mapping("single")
    P.SG_NAME = "SG"
    P.COMMON_ORIG = P.COMMON
    P.SRC = ["wann", "sgrl_con", "sgrl_neu", "sgrl_64"]
    P.LABEL = {k: v.replace("SGRL", "SG") for k, v in P.LABEL.items()}
    ns = Namespace(old_dir=a.old_dir, cmo_dir=a.cmo_dir, occ_dir=a.occ_dir, cmo_aihwkit_dir=a.cmo_aihwkit_dir,
                   cache_dir=a.cmo_aihwkit_dir / "merged")
    occs = O.OCCS_ALL
    ds = {o: O.load(o, ns) for o in occs}

    fw = JOURNAL_FULL_W
    cap_h = caption_height(CAP_TITLE, CAP_TEXT, fw)
    plot_h = 1.75 * len(ROWS) + 0.75
    fig_h = plot_h + cap_h
    fig, axs = plt.subplots(len(ROWS), len(P.TASKS), figsize=(fw, fig_h), squeeze=False, sharex=True)
    rng = np.random.default_rng(5)
    rows = []
    for r, (dev, sc, t, cond) in enumerate(ROWS):
        for j, (task, label) in enumerate(P.TASKS):
            ax = axs[r][j]
            getter = lambda tk, s, dv, o, sc=sc, t=t: ds[o].vec(tk, s, dv, "all", sc, t)
            M.draw_lines(ax, None, task, dev, occs, getter, rng)
            for s in P.SRC:
                for o in occs:
                    v = getter(task, s, dev, o)
                    rows.append(dict(device=dev, scale=sc, t=t, task=task, method=s, occupancy=o, n=len(v), mean=v.mean(),
                                     median=v.median()))
            if r == 0:
                ax.set_title(label)
    # one y range for all panels, fitted to the mean curves and CI bands (thin per-network lines may be clipped)
    lo = min(getattr(ax, "_stat", (0, 100))[0] for ax in axs.ravel())
    hi = max(getattr(ax, "_stat", (0, 100))[1] for ax in axs.ravel())
    for ax in axs.ravel():
        ax.set_ylim(min(0.0, np.floor(lo / 10) * 10) - 3, max(100.0, hi) + 5)
        ax.set_xticks(range(len(occs)))
        ax.set_xticklabels([f"{o * 100:g}" for o in occs])
    for ax in axs[:, 0]:
        ax.set_ylabel("Retained perf. (%)")
    for ax in axs[-1]:
        ax.set_xlabel("Occupancy of $g_{max}$ (%)")
    fig.align_ylabels(axs[:, 0])
    h = [Line2D([], [], color=P.STYLE[s]["color"], marker=P.STYLE[s]["marker"], lw=1.4, ms=3.5, label=P.LABEL[s])
         for s in P.SRC]
    fig.legend(handles=h, loc="lower center", ncol=len(P.SRC), frameon=False, bbox_to_anchor=(0.5, (cap_h + 0.02) / fig_h),
               columnspacing=1.2, handlelength=1.8)
    fig.tight_layout(rect=(0.045, (cap_h + 0.22) / fig_h, 1, 1), h_pad=0.6, w_pad=0.6)
    for r, (dev, sc, t, cond) in enumerate(ROWS):
        pos = axs[r][0].get_position()
        y = (pos.y0 + pos.y1) / 2
        fig.text(0.012, y, P.DEV_LABEL[dev], rotation=90, va="center", ha="center", color=P.DEV_COLOR[dev],
                 fontweight="bold", fontsize=7.5)
        fig.text(0.032, y, cond, rotation=90, va="center", ha="center", fontsize=7)
    draw_caption(fig, CAP_TITLE, CAP_TEXT)

    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / "suppl_figure_S5_noise_occupancy"
    for ext in (".pdf", ".png"):
        fig.savefig(stem.with_suffix(ext))
    plt.close(fig)
    pd.DataFrame(rows).to_csv(EVAL / "suppl_noise_occupancy_summary.csv", index=False)
    (OUT / "suppl_figure_S5_caption.md").write_text(f"**{CAP_TITLE}** {CAP_TEXT}\n", encoding="utf-8")
    print("->", stem)


if __name__ == "__main__":
    main()
