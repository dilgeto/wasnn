#!/usr/bin/env python3
"""
Publication-quality figures for WANN + classic ANN results (adapted from wann-cpp/graph.py).

Reads what a training run writes (`wann_<task> -o <name>`):
    log/<name>_stats.out      training curves
    log/<name>_pareto/*.out   population saved at each stored generation
    log/<name>_best.out       best network (weight matrix + activations)
    log/<name>_best.wi        shared-weight index of the best individual

nInput / nOutput / shared weights are read from p/<task>_ann.json. The task is inferred
from the prefix (any path component containing car, acrobot, disc_mc, bipedal or
bottleneck, e.g. log/full_p3_car/rank01_seed00); otherwise use --task or --config
(or --nInput / --nOutput by hand).

Each figure is written as PNG (300 dpi) and as vector PDF. Figures carry no overall
title by default (journal figures are captioned in the manuscript); pass --title to add one.

Usage:
    python wann_ann/scripts/graph.py --prefix log/full_p3_car/rank01_seed00 --save
    python wann_ann/scripts/graph.py --prefix log/acro --task acrobot
    python wann_ann/scripts/graph.py --prefix log/x --config p/car_ann.json --n-snap 8

Without --save and without a display (server) the files are saved automatically.
"""

from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_ann/
import argparse
import collections
import glob
import json
import os
import re
import sys

import numpy as np

HERE = str(WS)

# ─────────────────────────────────────────────────────────────────────────────
# Argumentos
# ─────────────────────────────────────────────────────────────────────────────
TASKS = ["car", "acrobot", "disc_mc", "bipedal", "bottleneck"]

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--prefix", default="log/ann_car",
                    help="Log file prefix (without _stats.out, _best.out, ...)")
parser.add_argument("--task", choices=TASKS, default=None,
                    help="Task (inferred from the prefix by default)")
parser.add_argument("--config", default=None,
                    help="Hyperparameter JSON to read ann_nInput/ann_nOutput/weights from "
                         "(default p/<task>_ann.json)")
parser.add_argument("--nInput", type=int, default=None,
                    help="Network inputs excluding bias (default: from the JSON)")
parser.add_argument("--nOutput", type=int, default=None,
                    help="Network outputs (default: from the JSON)")
parser.add_argument("--save", action="store_true",
                    help="Save files instead of showing them (automatic without a display)")
parser.add_argument("--n-snap", type=int, default=5, dest="n_snap",
                    help="Generations to draw in the Pareto-front evolution")
parser.add_argument("--out-dir", default=None, dest="out_dir",
                    help="Directory for the output files (default: next to the logs); implies --save")
parser.add_argument("--title", default=None,
                    help="Optional overall figure title (none by default)")
args = parser.parse_args()

import matplotlib
HAS_DISPLAY = bool(os.environ.get("DISPLAY")) or sys.platform in ("darwin", "win32")
SAVE = args.save or args.out_dir is not None or not HAS_DISPLAY
if SAVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

try:
    import graphviz
    graphviz.Digraph(engine="dot").pipe(format="plain")      # comprueba que `dot` existe
    HAS_GRAPHVIZ = True
except Exception:
    HAS_GRAPHVIZ = False

PREFIX = args.prefix

# ── Publication style ────────────────────────────────────────────────────────
from matplotlib import font_manager
_serif = next((f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif")
               if any(f == x.name for x in font_manager.fontManager.ttflist)), "serif")
plt.rcParams.update({
    "font.family": "serif", "font.serif": [_serif], "mathtext.fontset": "stix",
    "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10, "axes.titleweight": "normal",
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "figure.titlesize": 11,
    "axes.linewidth": 0.8, "lines.linewidth": 1.3, "grid.linewidth": 0.5,
    "legend.frameon": True, "legend.framealpha": 0.9, "legend.edgecolor": "0.8",
    "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
AXIS_LABEL_FONTSIZE = plt.rcParams["axes.labelsize"]

# Okabe-Ito colour-blind-safe palette
C_BLUE, C_ORANGE, C_GREEN, C_RED = "#0072B2", "#E69F00", "#009E73", "#D55E00"
C_PURPLE, C_SKY, C_YELLOW, C_BLACK = "#CC79A7", "#56B4E9", "#F0E442", "#000000"
C_POS, C_NEG = C_RED, C_BLUE            # sign colours of the connections


def panel_label(ax, tag):
    """Bold (a), (b), ... label at the top-left corner of a panel."""
    ax.text(-0.02, 1.04, tag, transform=ax.transAxes, fontsize=11, fontweight="bold",
            ha="right", va="bottom")


def finish(suffix, panels=None):
    """Save (or show) the current figure as PNG and PDF."""
    if args.title:
        plt.gcf().suptitle(args.title)
    if panels:
        for ax, tag in zip(panels, "abcdefgh"):
            panel_label(ax, f"({tag})")
    plt.tight_layout()
    if SAVE:
        out = PREFIX + suffix
        if args.out_dir:
            os.makedirs(args.out_dir, exist_ok=True)
            out = os.path.join(args.out_dir, os.path.basename(PREFIX) + suffix)
        plt.savefig(out)
        plt.savefig(os.path.splitext(out)[0] + ".pdf")
        print(f"Saved: {out} (+ .pdf)")
        plt.close()
    else:
        plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Tarea y configuración
# ─────────────────────────────────────────────────────────────────────────────
def detect_task(prefix):
    low = prefix.lower()
    # `acro` es un nombre habitual de -o para acrobot; los demás vienen del nombre de la tarea.
    for t in TASKS + ["acro"]:
        if re.search(rf"(?<![a-z]){t}(?![a-z])", low):
            return "acrobot" if t == "acro" else t
    return None


TASK_KEY = args.task or detect_task(PREFIX)
cfg_path = args.config or (os.path.join(HERE, "p", f"{TASK_KEY}_ann.json") if TASK_KEY else None)
cfg = {}
if cfg_path and os.path.exists(cfg_path):
    with open(cfg_path) as f:
        cfg = json.load(f)
elif args.config:
    sys.exit(f"Not found: {args.config}")

N_INPUT = args.nInput if args.nInput is not None else cfg.get("ann_nInput")
N_OUTPUT = args.nOutput if args.nOutput is not None else cfg.get("ann_nOutput")
if N_INPUT is None or N_OUTPUT is None:
    sys.exit(f"Could not infer nInput/nOutput from prefix '{PREFIX}'. "
             f"Use --task {{{','.join(TASKS)}}}, --config <json> or --nInput/--nOutput.")

# Output labels (only when the output dimension matches the task)
OUTPUT_LABELS = {
    ("car", 2): ["throttle", "steer"],
    ("acrobot", 3): ["τ -1", "τ 0", "τ +1"],
    ("acrobot", 1): ["torque"],
    ("disc_mc", 3): ["left", "none", "right"],
    ("bipedal", 4): ["hip1", "knee1", "hip2", "knee2"],
    ("bottleneck", 2): ["a lin", "a ang"],
}

# Activation functions of the WANN with classic ANN (ids 1-11 of applyAct)
ACT_NAMES = {1: "lin", 2: "step", 3: "sin", 4: "gauss", 5: "tanh", 6: "sigm",
             7: "inv", 8: "abs", 9: "relu", 10: "cos", 11: "sq"}


def shared_weights():
    """Shared-weight values, as in AnnTask.cpp."""
    n = int(cfg.get("alg_nVals", 6))
    if cfg.get("alg_wDist", "standard") == "standard" and n == 6:
        return [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0]
    cap = float(cfg.get("ann_absWCap", 2.0))
    return [0.0] if n == 1 else [-cap + 2 * cap * i / (n - 1) for i in range(n)]


def read_int(path):
    try:
        with open(path) as f:
            return int(f.read().split()[0])
    except (OSError, ValueError, IndexError):
        return None




# ─────────────────────────────────────────────────────────────────────────────
# 1. Training curves
# ─────────────────────────────────────────────────────────────────────────────
stats_file = PREFIX + "_stats.out"
if not os.path.exists(stats_file):
    sys.exit(f"Not found: {stats_file}")

stats = np.atleast_2d(np.loadtxt(stats_file, delimiter=","))
# columns: evals, fitMed, fitMax(elite), fitTop(best), fitPeak, nodeMed, connMed[, fitTopOrig]
gens      = np.arange(len(stats))
fit_med   = stats[:, 1]
fit_elite = stats[:, 2]
fit_best  = stats[:, 3]
fit_peak  = stats[:, 4]
node_med  = stats[:, 5]
conn_med  = stats[:, 6]
fit_orig  = stats[:, 7] if stats.shape[1] > 7 else None
# With reward shaping the evolved fitness and the environment return differ
has_orig = fit_orig is not None and not np.allclose(fit_orig, fit_best, rtol=1e-6, atol=1e-6)

# Zoom on the initial region where the improvement happens: the rest of the
# training is usually flat and compresses the relevant part of the curve.
init_val, final_val = fit_best[0], fit_best[-1]
imp_rng = final_val - init_val
zoom_end = None
if abs(imp_rng) > 1e-9 and len(gens) > 2:
    threshold = init_val + 0.95 * imp_rng
    idx95 = int(np.argmax(fit_best >= threshold)) if imp_rng > 0 else int(np.argmax(fit_best <= threshold))
    candidate_end = min(len(gens) - 1, max(idx95 + 5, int(idx95 * 1.3)))
    if candidate_end > 2:
        zoom_end = candidate_end


def plot_fitness(ax, sl=slice(None)):
    g = gens[sl]
    ax.plot(g, fit_med[sl],   label="Population median",  color=C_SKY,    alpha=0.8, linewidth=1)
    ax.plot(g, fit_elite[sl], label="Generation elite",   color=C_ORANGE, linewidth=1.1)
    ax.plot(g, fit_best[sl],  label="Best so far",        color=C_GREEN,  linewidth=1.5)
    ax.plot(g, fit_peak[sl],  label="Peak (best shared weight)", color=C_RED, linewidth=1.4, linestyle="--")
    if has_orig:
        ax.plot(g, fit_orig[sl], label="Environment return (no shaping)",
                color=C_BLACK, linewidth=1.1, linestyle=":")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Fitness (reward)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)


if zoom_end is not None:
    fig = plt.figure(figsize=(7.2, 6.0))
    gs  = fig.add_gridspec(2, 2, height_ratios=[1, 1])
else:
    fig = plt.figure(figsize=(7.2, 2.8))
    gs  = fig.add_gridspec(1, 2)
panels = []

ax = fig.add_subplot(gs[0, 0]); panels.append(ax)
plot_fitness(ax)
ax.set_title("Fitness over evolution")

ax  = fig.add_subplot(gs[0, 1]); panels.append(ax)
ax2 = ax.twinx()
ln1 = ax.plot( gens, node_med, label="Nodes (median)", color=C_PURPLE, linewidth=1.5)
ln2 = ax2.plot(gens, conn_med, label="Connections (median)", color=C_BLUE, linewidth=1.5, linestyle="--")
ax.set_xlabel("Generation")
ax.set_ylabel("Nodes", color=C_PURPLE)
ax2.set_ylabel("Connections", color=C_BLUE)
ax.set_title("Network complexity (population median)")
lns = ln1 + ln2
ax.legend(lns, [l.get_label() for l in lns], loc="upper left")
ax.grid(True, alpha=0.3)

if zoom_end is not None:
    ax_z = fig.add_subplot(gs[1, :]); panels.append(ax_z)
    plot_fitness(ax_z, slice(0, zoom_end + 1))
    ax_z.set_xlim(0, zoom_end)
    ax_z.set_title(f"Zoom on the first {zoom_end} generations")

finish("_training.png", panels)

# ─────────────────────────────────────────────────────────────────────────────
# 2. Pareto-front evolution
# ─────────────────────────────────────────────────────────────────────────────
pareto_dir   = PREFIX + "_pareto"
pareto_files = sorted(glob.glob(os.path.join(pareto_dir, "*.out"))) \
               if os.path.isdir(pareto_dir) else []


def load_pop(fpath):
    d = np.loadtxt(fpath, delimiter=",")
    return d.reshape(1, -1) if d.ndim == 1 else d


def gen_of(fpath):
    return int(re.search(r"(\d+)\.out$", fpath).group(1))


def front_idx(x, y, min_x):
    """Indices (into x, y) of the non-dominated points; maximises y (and x, or minimises x if min_x)."""
    px = -x if min_x else x
    order = np.lexsort((-y, -px))              # px desc, y desc
    idx, best_y = [], -np.inf
    for i in order:
        if y[i] > best_y:
            idx.append(i); best_y = y[i]
    idx = np.array(idx)
    return idx[np.argsort(x[idx])]


PARETO_PANELS = [
    # (x column, x label, minimise x, title)
    (2, "Number of connections",             True,  "Mean fitness vs. connections"),
    (1, "Peak fitness (best shared weight)", False, "Mean fitness vs. peak fitness"),
]

if pareto_files:
    n_snap    = max(1, min(args.n_snap, len(pareto_files)))
    indices   = np.unique(np.round(np.linspace(0, len(pareto_files) - 1, n_snap)).astype(int))
    snapshots = [pareto_files[i] for i in indices]
    colors    = plt.cm.viridis(np.linspace(0.1, 0.9, len(snapshots)))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for col, fpath in zip(colors, snapshots):
        d = load_pop(fpath)
        for ax, (xcol, _, min_x, _) in zip(axes, PARETO_PANELS):
            ax.scatter(d[:, xcol], d[:, 0], color=col, alpha=0.15, s=6, rasterized=True)
            fi = front_idx(d[:, xcol], d[:, 0], min_x)
            ax.plot(d[fi, xcol], d[fi, 0], "-o", color=col, markersize=3, linewidth=1.2,
                    drawstyle="steps-post" if min_x else "steps-pre",
                    label=f"Gen. {gen_of(fpath)}")
    for ax, (_, xlabel, _, title) in zip(axes, PARETO_PANELS):
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean fitness")
        ax.set_title(title)
        ax.legend(fontsize=8 if len(snapshots) <= 6 else 6)
        ax.grid(True, alpha=0.3)
    finish("_pareto_evolution.png", list(axes))

    # ── Cumulative front: every individual of every stored snapshot ──
    all_d = np.vstack([np.column_stack([load_pop(f), np.full(len(load_pop(f)), gen_of(f))])
                       for f in pareto_files])          # fit, fitMax, nConn, nNodes, gen

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    gmin, gmax = all_d[:, 4].min(), all_d[:, 4].max()
    for ax, (xcol, xlabel, min_x, title) in zip(axes, PARETO_PANELS):
        x, y, g = all_d[:, xcol], all_d[:, 0], all_d[:, 4]
        ax.scatter(x, y, c=g, cmap="viridis", vmin=gmin, vmax=gmax,
                   s=4, alpha=0.12, rasterized=True)
        fi = front_idx(x, y, min_x)
        ax.plot(x[fi], y[fi], "-", color="k", linewidth=1.0,
                drawstyle="steps-post" if min_x else "steps-pre", zorder=3)
        sc = ax.scatter(x[fi], y[fi], c=g[fi], cmap="viridis", vmin=gmin, vmax=gmax,
                        s=22, edgecolors="k", linewidths=0.6, zorder=4)
        b = fi[np.argmax(y[fi])]
        ax.text(0.97, 0.04, f"best mean fitness: {y[b]:.4g} (gen. {int(g[b])})",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.8", alpha=0.9), zorder=5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean fitness")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        plt.colorbar(sc, ax=ax, label="Generation of the individual")
    finish("_pareto_cumulative.png", list(axes))

    # ── Complexity of the best individual (fitMax) of each snapshot ──
    # Per stored generation: the one with highest fitMax (peak); ties broken by mean fitness.
    best_rows = []
    for g in np.unique(all_d[:, 4]):
        pop_g = all_d[all_d[:, 4] == g]
        i = np.lexsort((-pop_g[:, 0], -pop_g[:, 1]))[0]
        best_rows.append(pop_g[i])
    best_rows = np.array(best_rows)
    g_b = best_rows[:, 4]

    # Historical best: fitMax record up to each snapshot (strict improvement).
    hist_rows, cur = [], best_rows[0]
    for r in best_rows:
        if r[1] > cur[1]:
            cur = r
        hist_rows.append(cur)
    hist_rows = np.array(hist_rows)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharex=True)
    for ax, rows, title in [(axes[0], best_rows, "Best of each generation"),
                            (axes[1], hist_rows, "Best up to each generation")]:
        ax2 = ax.twinx()
        ln1 = ax.plot( g_b, rows[:, 3], label="Nodes", color=C_PURPLE, linewidth=1.4)
        ln2 = ax2.plot(g_b, rows[:, 2], label="Connections", color=C_BLUE,
                       linewidth=1.4, linestyle="--")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Nodes", color=C_PURPLE)
        ax2.set_ylabel("Connections", color=C_BLUE)
        ax.set_title(title)
        lns = ln1 + ln2
        ax.legend(lns, [l.get_label() for l in lns], loc="upper left")
        ax.grid(True, alpha=0.3)
    finish("_best_complexity.png", list(axes))

# ─────────────────────────────────────────────────────────────────────────────
# 3. Best individual
# ─────────────────────────────────────────────────────────────────────────────
best_file = PREFIX + "_best.out"
if os.path.exists(best_file):
    rows = []
    with open(best_file) as f:
        for line in f:
            vals = [float("nan") if t.strip().lower() == "nan" else float(t)
                    for t in line.strip().split(",") if t.strip()]
            if vals:
                rows.append(vals)

    N   = len(rows)
    W   = np.array([r[:N] for r in rows])
    act = [int(r[N]) for r in rows]

    n_hid = max(N - 1 - N_INPUT - N_OUTPUT, 0)
    if N != 1 + N_INPUT + n_hid + N_OUTPUT or N < 1 + N_INPUT + N_OUTPUT:
        print(f"WARNING: the network has {N} nodes but nInput={N_INPUT}, nOutput={N_OUTPUT} "
              f"(wrong config?)", file=sys.stderr)
    out_names = OUTPUT_LABELS.get((TASK_KEY, N_OUTPUT), [f"out{i}" for i in range(1, N_OUTPUT + 1)])
    node_labels = (["bias"]
                   + [f"in{i}" for i in range(1, N_INPUT + 1)]
                   + [f"h{i}" for i in range(1, n_hid + 1)]
                   + out_names)

    node_type = {0: "bias"}
    for i in range(1, 1 + N_INPUT):
        node_type[i] = "input"
    for i in range(1 + N_INPUT, 1 + N_INPUT + n_hid):
        node_type[i] = "hidden"
    for i in range(1 + N_INPUT + n_hid, N):
        node_type[i] = "output"
    output_set = {i for i, t in node_type.items() if t == "output"}
    layer_fill = {"bias": C_YELLOW, "input": C_SKY, "hidden": C_GREEN, "output": C_ORANGE}

    def node_act(i):
        # The activation only matters in hidden and output nodes (bias/inputs do not apply it)
        return ACT_NAMES.get(act[i], "?") if node_type.get(i) in ("hidden", "output") else ""

    # Shared weight of the best individual (every active connection uses it)
    wi = read_int(PREFIX + "_best.wi")
    sw = shared_weights()
    shared_w = sw[wi] if wi is not None and 0 <= wi < len(sw) and cfg else None

    connected = ~np.isnan(W) & (W != 0.0)
    n_conn = int(connected.sum())
    binary = np.all(np.isin(np.abs(W[connected]), [1.0])) if n_conn else True

    # Sign/colour of each edge: in a WANN the matrix is binary and the sign comes from the
    # shared weight; if the matrix carries real weights they are used directly.
    def edge_weight(w):
        return w * shared_w if (binary and shared_w is not None) else w

    max_w = max((abs(edge_weight(W[s, d])) for s in range(N) for d in range(N) if connected[s, d]),
                default=1.0) or 1.0

    def edge_style(w, scale):
        ew = edge_weight(w)
        return (C_POS if ew > 0 else C_NEG), max(0.4, scale * abs(ew) / max_w)

    # Nodes that influence some output: reachable from bias/inputs and reaching an output.
    # The rest (dead hidden nodes) are not drawn in the topology.
    def reach(starts, neighbours):
        seen, stack = set(starts), list(starts)
        while stack:
            u = stack.pop()
            for v in neighbours(u):
                if v not in seen:
                    seen.add(v); stack.append(int(v))
        return seen

    fwd = reach(range(1 + N_INPUT), lambda u: np.flatnonzero(connected[u]))
    bwd = reach(output_set, lambda u: np.flatnonzero(connected[:, u]))
    active = sorted((fwd & bwd) | output_set)
    n_active = len(active)
    big = n_active > 24          # large network: matrix and topology in separate figures

    if big:
        fig, ax_heat = plt.subplots(figsize=(5.0, 4.5))
    else:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
        ax_heat = axes[0]

    # Heatmap
    ax = ax_heat
    vmax = float(np.nanmax(np.abs(W))) if n_conn else 1.0
    vmax = vmax or 1.0
    im = ax.imshow(np.where(np.isnan(W), 0.0, W), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for r in range(N):
        for c in range(N):
            if np.isnan(W[r, c]):
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor="lightgrey", edgecolor="none"))
    plt.colorbar(im, ax=ax, label="Weight (grey = disabled)")
    fs_tick = 6 if N <= 40 else 4
    ax.set_xticks(range(N)); ax.set_xticklabels(node_labels[:N], rotation=90, fontsize=fs_tick)
    ax.set_yticks(range(N)); ax.set_yticklabels(node_labels[:N], fontsize=fs_tick)
    ax.set_xlabel("Target node")
    ax.set_ylabel("Source node")
    ax.set_title("Connection matrix")
    if big:
        finish("_connmatrix.png")
        fig, ax_topo = plt.subplots(figsize=(7.2, 9.0))
    else:
        ax_topo = axes[1]

    # Topological depth (longest path, Kahn)
    succs, in_deg = [[] for _ in range(N)], [0] * N
    for s in range(N):
        for d in range(N):
            if connected[s, d]:
                succs[s].append(d)
                in_deg[d] += 1
    queue = collections.deque(n for n in range(N) if in_deg[n] == 0)
    depth = [0] * N
    while queue:
        u = queue.popleft()
        for v in succs[u]:
            depth[v] = max(depth[v], depth[u] + 1)
            in_deg[v] -= 1
            if in_deg[v] == 0:
                queue.append(v)
    # Inputs and bias in the first column; outputs in front
    for n in range(1 + N_INPUT):
        depth[n] = 0
    max_pre = max((depth[n] for n in range(N) if n not in output_set), default=0)
    for n in output_set:
        depth[n] = max_pre + 1

    # Positions
    node_pos, node_size = {}, {}
    if HAS_GRAPHVIZ:
        layer_groups = collections.defaultdict(list)
        for node in active:
            layer_groups[depth[node]].append(node)
        dot = graphviz.Digraph(engine="dot")
        dot.attr(rankdir="LR", bgcolor="white")
        dot.attr("node", shape="circle", style="filled", fontsize="9", width="0.5", fixedsize="true")
        for layer_idx in sorted(layer_groups):
            with dot.subgraph() as sg:
                sg.attr(rank="same")
                for idx in layer_groups[layer_idx]:
                    sg.node(str(idx), label=node_labels[idx] if idx < len(node_labels) else str(idx))
        for s in active:
            for d in active:
                if connected[s, d]:
                    dot.edge(str(s), str(d))
        for line in dot.pipe(format="plain").decode().split("\n"):
            parts = line.split()
            if len(parts) >= 5 and parts[0] == "node":
                try:
                    n = int(parts[1])
                    node_pos[n]  = (float(parts[2]), float(parts[3]))
                    node_size[n] = float(parts[4]) / 2.0     # radius = width / 2 (inches)
                except ValueError:
                    pass
    if len(node_pos) != n_active:        # without graphviz: columns by depth, evenly spaced rows
        node_pos = {}
        cols = collections.defaultdict(list)
        for node in active:
            cols[depth[node]].append(node)
        for dpt, members in cols.items():
            for k, node in enumerate(members):
                node_pos[node] = (dpt * 1.6, (len(members) - 1) / 2 - k)
        node_size = {n: 0.3 for n in active}

    ax = ax_topo
    ax.axis("off")
    ax.set_title("Network topology (nodes influencing an output only)")

    # With many inputs (e.g. 24 in BipedalWalker) the graph becomes unreadable: fade the edges
    dense = n_conn > 120
    for s in active:
        for d in active:
            if not connected[s, d] or s not in node_pos or d not in node_pos:
                continue
            x0, y0 = node_pos[s]; x1, y1 = node_pos[d]
            r_s, r_d = node_size.get(s, 0.25), node_size.get(d, 0.25)
            dx, dy = x1 - x0, y1 - y0
            dist = np.hypot(dx, dy)
            color, lw = edge_style(W[s, d], 0.9 if dense else 1.5)
            if dist < 1e-6:
                ax.add_patch(plt.Circle((x0 + r_s * 1.2, y0), r_s * 0.6, fill=False, lw=lw, color=color, zorder=1))
                continue
            ax.annotate("", xy=(x1 - dx / dist * r_d, y1 - dy / dist * r_d),
                        xytext=(x0 + dx / dist * r_s, y0 + dy / dist * r_s),
                        arrowprops=dict(arrowstyle="->", color=color, lw=lw,
                                        mutation_scale=6 if dense else 8, alpha=0.45 if dense else 1.0))

    for idx, (x, y) in sorted(node_pos.items()):
        r = node_size.get(idx, 0.25)
        ax.add_patch(plt.Circle((x, y), r, facecolor=layer_fill[node_type.get(idx, "hidden")], zorder=3,
                                linewidth=0.6, edgecolor="0.3"))
        lbl = node_labels[idx] if idx < len(node_labels) else str(idx)
        a = node_act(idx)
        fs = 5 if len(lbl) <= 3 else 4
        if len(lbl) > 3 and node_type.get(idx) in ("bias", "output"):
            # long labels (bias, throttle, ...) do not fit inside the node: put them beside it
            right = node_type[idx] == "output"
            ax.text(x + (r + 0.06 if right else -(r + 0.06)), y, lbl, ha="left" if right else "right",
                    va="center", fontsize=6, zorder=4, fontweight="bold")
            if a:
                ax.text(x, y - r - 0.03, a, ha="center", va="top", fontsize=4, zorder=4, color="0.25")
        elif a:
            ax.text(x, y + 0.04, lbl, ha="center", va="center", fontsize=fs, zorder=4, fontweight="bold")
            ax.text(x, y - 0.12, a, ha="center", va="top", fontsize=4, zorder=4, color="0.25")
        else:
            ax.text(x, y, lbl, ha="center", va="center", fontsize=fs, zorder=4, fontweight="bold")

    xs_all = [p[0] for p in node_pos.values()]
    ys_all = [p[1] for p in node_pos.values()]
    pad = max(node_size.values(), default=0.25) + 0.3
    ax.set_xlim(min(xs_all) - pad - 0.5, max(xs_all) + pad + 0.8)
    ax.set_ylim(min(ys_all) - pad, max(ys_all) + pad)
    ax.set_aspect("equal")
    handles = [mpatches.Patch(facecolor=layer_fill[k], edgecolor="0.3", linewidth=0.6, label=l)
               for k, l in [("bias", "Bias"), ("input", "Input"), ("hidden", "Hidden"), ("output", "Output")]]
    if binary and shared_w is not None:
        handles.append(mpatches.Patch(color=C_POS if shared_w > 0 else C_NEG,
                                      label=f"Connection ($w$ = {shared_w:g})"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=8, frameon=False)
    finish("_network.png", None if big else [ax_heat, ax_topo])

    # Activation functions used in hidden + output nodes
    used = [act[i] for i in range(N) if node_type.get(i) in ("hidden", "output")]
    if used:
        cnt = collections.Counter(used)
        ids = sorted(cnt)
        fig, ax = plt.subplots(figsize=(3.5, 2.6))
        ax.bar([ACT_NAMES.get(i, str(i)) for i in ids], [cnt[i] for i in ids], color=C_GREEN,
               edgecolor="black", linewidth=0.6)
        ax.set_xlabel("Activation function")
        ax.set_ylabel("Number of nodes")
        ax.set_title("Activations of the best individual")
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        finish("_activations.png")

# ─────────────────────────────────────────────────────────────────────────────
# 4. Final population distribution
# ─────────────────────────────────────────────────────────────────────────────
if pareto_files:
    last_file = pareto_files[-1]
    d = load_pop(last_file)
    fitness, fitmax, nconn = d[:, 0], d[:, 1], d[:, 2]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))

    h = axes[0].hist2d(nconn, fitness, bins=20, cmap="YlOrRd")
    plt.colorbar(h[3], ax=axes[0], label="Individuals")
    axes[0].set_xlabel("Number of connections")
    axes[0].set_ylabel("Mean fitness")
    axes[0].set_title("Density: fitness vs. connectivity")

    sc = axes[1].scatter(fitness, fitmax, s=6, alpha=0.4, c=nconn, cmap="viridis", rasterized=True)
    plt.colorbar(sc, ax=axes[1], label="Number of connections")
    axes[1].set_xlabel("Mean fitness (all shared weights)")
    axes[1].set_ylabel("Peak fitness (best shared weight)")
    axes[1].set_title(f"Mean vs. peak fitness (gen. {gen_of(last_file)})")
    axes[1].grid(True, alpha=0.3)
    diag = np.linspace(min(fitness.min(), fitmax.min()), max(fitness.max(), fitmax.max()), 50)
    axes[1].plot(diag, diag, "k--", alpha=0.4, linewidth=0.8, label="mean = peak")
    axes[1].legend(loc="upper left")
    finish("_final_pop.png", list(axes))
