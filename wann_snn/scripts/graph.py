#!/usr/bin/env python3
"""
Visualisation of WANN+SNN results.

Usage:
    python wann_snn/scripts/graph.py
    python wann_snn/scripts/graph.py --prefix log/snn_mountain_car --nInput 2 --nOutput 1
    python wann_snn/scripts/graph.py --prefix log/snn_car --nInput 9 --nOutput 2 --save
"""

from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import argparse
import glob
import os
import re
import numpy as np
import matplotlib
matplotlib.use("TkAgg")          # change to "Agg" if there is no display (server)
import matplotlib.pyplot as plt
import collections
import graphviz
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

# ─────────────────────────────────────────────────────────────────────────────
# Arguments
# ─────────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--prefix",  default="log/snn_mountain_car",
                    help="Prefix of the log files")
parser.add_argument("--nInput",  type=int, default=2,
                    help="Number of WANN inputs (without bias)")
parser.add_argument("--nOutput", type=int, default=1,
                    help="Number of WANN outputs")
parser.add_argument("--save",    action="store_true",
                    help="Save figures as PNG instead of showing them")
parser.add_argument("--n-snap", type=int, default=5, dest="n_snap",
                    help="Number of snapshots (generations) to draw in the evolution of the Pareto front")
parser.add_argument("--title",   default=None,
                    help="Prefix to show in the plot titles (by default, derived from --prefix)")
args = parser.parse_args()

PREFIX   = args.prefix
N_INPUT  = args.nInput
N_OUTPUT = args.nOutput
TASK     = args.title if args.title is not None else os.path.basename(PREFIX)

AXIS_LABEL_FONTSIZE = 13

# ─────────────────────────────────────────────────────────────────────────────
# 1. Training curves
# ─────────────────────────────────────────────────────────────────────────────
stats_file = PREFIX + "_stats.out"
if not os.path.exists(stats_file):
    print(f"Not found: {stats_file}")
    exit(1)

stats = np.loadtxt(stats_file, delimiter=",")
# columns: evals, fitMed, fitMax(elite), fitTop(best), fitPeak, nodeMed, connMed
gens      = np.arange(len(stats))
fit_med   = stats[:, 1]
fit_elite = stats[:, 2]
fit_best  = stats[:, 3]
fit_peak  = stats[:, 4]
node_med  = stats[:, 5]
conn_med  = stats[:, 6]

# Zoom into the initial region where the improvement happens: the rest of
# training is usually flat and adds no visual information,
# compressing the relevant part of the fitness curve. It is evaluated before
# building the figure to know whether the bottom row with the zoom is needed.
init_val, final_val = fit_best[0], fit_best[-1]
imp_rng = final_val - init_val
zoom_end = None
if abs(imp_rng) > 1e-9 and len(gens) > 2:
    threshold = init_val + 0.95 * imp_rng
    idx95 = int(np.argmax(fit_best >= threshold)) if imp_rng > 0 else int(np.argmax(fit_best <= threshold))
    candidate_end = min(len(gens) - 1, max(idx95 + 5, int(idx95 * 1.3)))
    if candidate_end > 2:
        zoom_end = candidate_end

if zoom_end is not None:
    fig = plt.figure(figsize=(13, 9))
    gs  = fig.add_gridspec(2, 2, height_ratios=[1, 1])
else:
    fig = plt.figure(figsize=(13, 4))
    gs  = fig.add_gridspec(1, 2)
fig.suptitle(f"{TASK} — Training curves", fontsize=12)

ax = fig.add_subplot(gs[0, 0])
ax.plot(gens, fit_med,   label="Population median", color="steelblue",  alpha=0.5, linewidth=1)
ax.plot(gens, fit_elite, label="Elite (best of gen.)", color="darkorange", linewidth=1.2)
ax.plot(gens, fit_best,  label="Best (record)",      color="green",      linewidth=1.5)
ax.plot(gens, fit_peak,  label="Peak (best weight)", color="red",        linewidth=1.5, linestyle="--")
ax.set_xlabel("Generation", fontsize=AXIS_LABEL_FONTSIZE)
ax.set_ylabel("Fitness (reward)", fontsize=AXIS_LABEL_FONTSIZE)
ax.set_title("Fitness over the evolution")
ax.legend(fontsize=13)
ax.grid(True, alpha=0.3)

ax  = fig.add_subplot(gs[0, 1])
ax2 = ax.twinx()
ln1 = ax.plot( gens, node_med, label="Nodes (median)", color="purple", linewidth=1.5)
ln2 = ax2.plot(gens, conn_med, label="Conns (median)", color="teal",   linewidth=1.5, linestyle="--")
ax.set_xlabel("Generation", fontsize=AXIS_LABEL_FONTSIZE)
ax.set_ylabel("Nodes", color="purple", fontsize=AXIS_LABEL_FONTSIZE)
ax2.set_ylabel("Conexiones", color="teal", fontsize=AXIS_LABEL_FONTSIZE)
ax.set_title("Network complexity (population median)")
lns = ln1 + ln2
ax.legend(lns, [l.get_label() for l in lns], fontsize=13)
ax.grid(True, alpha=0.3)

if zoom_end is not None:
    sl   = slice(0, zoom_end + 1)
    ax_z = fig.add_subplot(gs[1, :])
    ax_z.plot(gens[sl], fit_med[sl],   label="Population median", color="steelblue",  alpha=0.5, linewidth=1)
    ax_z.plot(gens[sl], fit_elite[sl], label="Elite (best of gen.)", color="darkorange", linewidth=1.2)
    ax_z.plot(gens[sl], fit_best[sl],  label="Best (record)",      color="green",      linewidth=1.5)
    ax_z.plot(gens[sl], fit_peak[sl],  label="Peak (best weight)", color="red",        linewidth=1.5, linestyle="--")
    ax_z.set_xlim(0, zoom_end)
    ax_z.set_xlabel("Generation", fontsize=AXIS_LABEL_FONTSIZE)
    ax_z.set_ylabel("Fitness (reward)", fontsize=AXIS_LABEL_FONTSIZE)
    ax_z.set_title(f"Zoom on the first {zoom_end} generations", fontsize=11)
    ax_z.legend(fontsize=11)
    ax_z.grid(True, alpha=0.3)

plt.tight_layout()
if args.save:
    out = PREFIX + "_training.png"
    plt.savefig(out, dpi=150); print(f"Saved: {out}")
else:
    plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# 2. Evolution of the Pareto front
# ─────────────────────────────────────────────────────────────────────────────
pareto_dir   = PREFIX + "_pareto"
pareto_files = sorted(glob.glob(os.path.join(pareto_dir, "*.out"))) \
               if os.path.isdir(pareto_dir) else []

if pareto_files:
    n_snap    = max(1, min(args.n_snap, len(pareto_files)))
    indices   = np.round(np.linspace(0, len(pareto_files) - 1, n_snap)).astype(int)
    snapshots = [pareto_files[i] for i in indices]
    colors    = plt.cm.viridis(np.linspace(0.1, 0.9, n_snap))

    def pareto_front(x, y, min_x=False):
        """Non-dominated points maximising y (and x, or minimising x if min_x).
        Returns (x, y) of the front sorted by x."""
        pts = np.column_stack([-x if min_x else x, y])
        order = np.lexsort((-pts[:, 1], -pts[:, 0]))   # x desc, y desc
        front, best_y = [], -np.inf
        for i in order:
            if pts[i, 1] > best_y:
                front.append(i)
                best_y = pts[i, 1]
        front = np.array(front)
        fx, fy = x[front], y[front]
        s = np.argsort(fx)
        return fx[s], fy[s]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    panels = [
        (axes[0], 2, "nConn",                        True,  "Mean fitness vs nConn (min nConn)"),
        (axes[1], 1, "Peak fitness (best weight)",   False, "Mean fitness vs peak (max both)"),
    ]
    for col, fpath in zip(colors, snapshots):
        gen_num = int(re.search(r"(\d+)\.out$", fpath).group(1))
        d = np.loadtxt(fpath, delimiter=",")
        if d.ndim == 1: d = d.reshape(1, -1)
        for ax, xcol, _, min_x, _ in panels:
            ax.scatter(d[:, xcol], d[:, 0], color=col, alpha=0.15, s=10)
            fx, fy = pareto_front(d[:, xcol], d[:, 0], min_x=min_x)
            ax.plot(fx, fy, "-o", color=col, markersize=4, linewidth=1.5,
                    drawstyle="steps-post" if min_x else "steps-pre",
                    label=f"Gen {gen_num}")

    for ax, _, xlabel, _, title in panels:
        ax.set_xlabel(xlabel, fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_ylabel("Mean fitness", fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_title(title)
        ax.legend(fontsize=13 if n_snap <= 6 else 9)
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"{TASK} — Evolution of the Pareto front")
    plt.tight_layout()
    if args.save:
        out = PREFIX + "_pareto_evolution.png"
        plt.savefig(out, dpi=150); print(f"Saved: {out}")
    else:
        plt.show()

    # ── Cumulative front: all individuals of all the saved snapshots ──
    all_d = []
    for fpath in pareto_files:
        d = np.loadtxt(fpath, delimiter=",")
        if d.ndim == 1: d = d.reshape(1, -1)
        g = int(re.search(r"(\d+)\.out$", fpath).group(1))
        all_d.append(np.column_stack([d, np.full(len(d), g)]))
    all_d = np.vstack(all_d)                       # fit, fitMax, nConn, nNodes, gen

    def front_idx(x, y, min_x):
        """Indices (in x, y) of the non-dominated points; maximises y."""
        px = -x if min_x else x
        order = np.lexsort((-y, -px))              # px desc, y desc
        idx, best_y = [], -np.inf
        for i in order:
            if y[i] > best_y:
                idx.append(i); best_y = y[i]
        idx = np.array(idx)
        return idx[np.argsort(x[idx])]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{TASK} — Cumulative Pareto front "
                 f"({len(pareto_files)} snapshots, {len(all_d)} individuals)")
    gmin, gmax = all_d[:, 4].min(), all_d[:, 4].max()
    for ax, xcol, xlabel, min_x, title in [
            (axes[0], 2, "nConn",                     True,  "Mean fitness vs nConn (min nConn)"),
            (axes[1], 1, "Peak fitness (best weight)", False, "Mean fitness vs peak (max both)")]:
        x, y, g = all_d[:, xcol], all_d[:, 0], all_d[:, 4]
        ax.scatter(x, y, c=g, cmap="viridis", vmin=gmin, vmax=gmax,
                   s=6, alpha=0.12, rasterized=True)
        fi = front_idx(x, y, min_x)
        ax.plot(x[fi], y[fi], "-", color="k", linewidth=1.2,
                drawstyle="steps-post" if min_x else "steps-pre", zorder=3)
        sc = ax.scatter(x[fi], y[fi], c=g[fi], cmap="viridis", vmin=gmin, vmax=gmax,
                        s=45, edgecolors="k", linewidths=0.8, zorder=4)
        b = fi[np.argmax(y[fi])]
        ax.annotate(f"best mean fit.: {y[b]:.0f} (gen {int(g[b])})",
                    (x[b], y[b]), textcoords="offset points", xytext=(-8, -14),
                    ha="right", fontsize=10)
        ax.set_xlabel(xlabel, fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_ylabel("Mean fitness", fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        plt.colorbar(sc, ax=ax, label="Generation of the individual")
    plt.tight_layout()
    if args.save:
        out = PREFIX + "_pareto_cumulative.png"
        plt.savefig(out, dpi=150); print(f"Saved: {out}")
    else:
        plt.show()

    # ── Complexity of the best individual (fitMax) of each snapshot ──
    # For each saved generation: the individual with the highest fitMax (peak, best weight);
    # if there is a tie in fitMax the one with the highest mean fitness is taken.
    best_rows = []
    for g in np.unique(all_d[:, 4]):
        pop_g = all_d[all_d[:, 4] == g]
        i = np.lexsort((-pop_g[:, 0], -pop_g[:, 1]))[0]   # fitMax desc, mean fit desc
        best_rows.append(pop_g[i])
    best_rows = np.array(best_rows)                # fit, fitMax, nConn, nNodes, gen
    g_b = best_rows[:, 4]

    # Historical best: record of fitMax up to each snapshot (strict improvement;
    # on a tie the oldest individual is kept).
    hist_rows, cur = [], best_rows[0]
    for r in best_rows:
        if r[1] > cur[1]:
            cur = r
        hist_rows.append(cur)
    hist_rows = np.array(hist_rows)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharex=True)
    fig.suptitle(f"{TASK} — Complexity of the best individual (fitMax)")
    for ax, rows, title in [
            (axes[0], best_rows, "Best of each generation"),
            (axes[1], hist_rows, "Historical best up to that generation")]:
        ax2 = ax.twinx()
        ln1 = ax.plot( g_b, rows[:, 3], label="Nodes", color="purple", linewidth=1.5)
        ln2 = ax2.plot(g_b, rows[:, 2], label="Connections", color="teal",
                       linewidth=1.5, linestyle="--")
        ax.set_xlabel("Generation", fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_ylabel("Nodes", color="purple", fontsize=AXIS_LABEL_FONTSIZE)
        ax2.set_ylabel("Conexiones", color="teal", fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_title(title)
        lns = ln1 + ln2
        ax.legend(lns, [l.get_label() for l in lns], fontsize=13)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if args.save:
        out = PREFIX + "_best_complexity.png"
        plt.savefig(out, dpi=150); print(f"Saved: {out}")
    else:
        plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# 3. Visualisation of the best individual
# ─────────────────────────────────────────────────────────────────────────────
best_file = PREFIX + "_best.out"
if os.path.exists(best_file):
    rows = []
    with open(best_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            vals = []
            for tok in line.split(","):
                tok = tok.strip()
                if tok:
                    vals.append(float("nan") if tok.lower() == "nan" else float(tok))
            if vals:
                rows.append(vals)

    N   = len(rows)
    W   = np.full((N, N), np.nan)
    act = []
    for r, row in enumerate(rows):
        for c in range(N):
            W[r, c] = row[c]
        act.append(int(row[N]))

    act_names = {1: "RS", 2: "FS", 3: "CH", 4: "LTS",
                 5: "IB", 6: "RES", 7: "FS", 8: "RS", 9: "RS", 10: "CH"}
    n_hid = max(N - 1 - N_INPUT - N_OUTPUT, 0)
    node_labels = (
        ["bias"]
        + [f"in{i}" for i in range(1, N_INPUT + 1)]
        + [f"h{i}"  for i in range(1, n_hid + 1)]
        + [f"out{i}" for i in range(1, N_OUTPUT + 1)]
    )

    n_conn = int(np.sum(~np.isnan(W) & (W != 0.0)))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"{TASK} — Best individual (N={N} nodes, {n_conn} connections)", fontsize=12)

    # Heatmap
    ax = axes[0]
    display = np.where(np.isnan(W), 0.0, W)
    im = ax.imshow(display, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for r in range(N):
        for c in range(N):
            if np.isnan(W[r, c]):
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1,
                             facecolor="lightgrey", edgecolor="none"))
    plt.colorbar(im, ax=ax, label="Weight (grey = no connection)")
    ax.set_xticks(range(N)); ax.set_xticklabels(node_labels[:N], rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(N)); ax.set_yticklabels(node_labels[:N], fontsize=7)
    ax.set_xlabel("Target node", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel("Source node", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_title("Connection matrix")

    # Layered graph — Graphviz with real topological depth
    node_type = {0: "bias"}
    for i in range(1, 1 + N_INPUT):
        node_type[i] = "input"
    for i in range(1 + N_INPUT, 1 + N_INPUT + n_hid):
        node_type[i] = "hidden"
    for i in range(1 + N_INPUT + n_hid, N):
        node_type[i] = "output"

    output_set = {i for i, t in node_type.items() if t == "output"}
    layer_fill = {"bias": "gold", "input": "cornflowerblue",
                  "hidden": "mediumseagreen", "output": "tomato"}

    # Longest-path depth by topological order (Kahn)
    succs_map = [[] for _ in range(N)]
    in_deg    = [0] * N
    for src in range(N):
        for dst in range(N):
            if not np.isnan(W[src, dst]) and W[src, dst] != 0.0:
                succs_map[src].append(dst)
                in_deg[dst] += 1

    queue = collections.deque(n for n in range(N) if in_deg[n] == 0)
    depth = [0] * N
    while queue:
        u = queue.popleft()
        for v in succs_map[u]:
            depth[v] = max(depth[v], depth[u] + 1)
            in_deg[v] -= 1
            if in_deg[v] == 0:
                queue.append(v)

    # The outputs always go to the front, beyond any non-output node
    max_pre = max((depth[n] for n in range(N) if n not in output_set), default=0)
    for n in output_set:
        depth[n] = max_pre + 1

    # Group nodes by their depth
    layer_groups: dict[int, list] = collections.defaultdict(list)
    for node in range(N):
        layer_groups[depth[node]].append(node)

    dot = graphviz.Digraph(engine="dot")
    dot.attr(rankdir="LR", bgcolor="white", size="8,6!")
    dot.attr("node", shape="circle", style="filled", fontsize="9",
             width="0.5", fixedsize="true")

    for layer_idx in sorted(layer_groups):
        with dot.subgraph() as sg:
            sg.attr(rank="same")
            for idx in layer_groups[layer_idx]:
                lbl   = node_labels[idx] if idx < len(node_labels) else str(idx)
                aname = act_names.get(act[idx], "?")
                sg.node(str(idx), label=f"{lbl}\n{aname}",
                        fillcolor=layer_fill[node_type[idx]])

    max_w = float(np.nanmax(np.abs(W))) or 1.0
    for src in range(N):
        for dst in range(N):
            w = W[src, dst]
            if np.isnan(w) or w == 0.0:
                continue
            color = "crimson" if w > 0 else "navy"
            pw    = f"{max(0.5, 3.0 * abs(w) / max_w):.2f}"
            dot.edge(str(src), str(dst), color=color, penwidth=pw)

    # Ask the Graphviz engine for positions without rasterising (plain format)
    plain = dot.pipe(format="plain").decode()
    node_pos  = {}
    node_size = {}
    for line in plain.split("\n"):
        parts = line.split()
        if len(parts) >= 5 and parts[0] == "node":
            try:
                n = int(parts[1])
                node_pos[n]  = (float(parts[2]), float(parts[3]))
                node_size[n] = float(parts[4]) / 2.0   # radius = width / 2 (inches)
            except ValueError:
                pass

    ax = axes[1]
    ax.axis("off")
    ax.set_title("Network topology")

    # Edges (below the nodes)
    for src in range(N):
        for dst in range(N):
            w = W[src, dst]
            if np.isnan(w) or w == 0.0:
                continue
            if src not in node_pos or dst not in node_pos:
                continue
            x0, y0 = node_pos[src]
            x1, y1 = node_pos[dst]
            r_src  = node_size.get(src, 0.25)
            r_dst  = node_size.get(dst, 0.25)
            dx, dy = x1 - x0, y1 - y0
            dist   = np.hypot(dx, dy)
            color  = "crimson" if w > 0 else "navy"
            lw     = max(0.4, 2.0 * abs(w) / max_w)
            if dist < 1e-6:
                ax.add_patch(plt.Circle((x0 + r_src * 1.2, y0), r_src * 0.6,
                                        fill=False, lw=lw, color=color, zorder=1))
                continue
            xs = x0 + dx / dist * r_src
            ys = y0 + dy / dist * r_src
            xe = x1 - dx / dist * r_dst
            ye = y1 - dy / dist * r_dst
            ax.annotate("", xy=(xe, ye), xytext=(xs, ys),
                        arrowprops=dict(arrowstyle="->", color=color, lw=lw,
                                        mutation_scale=8))

    # Nodes (above the edges)
    for idx, (x, y) in sorted(node_pos.items()):
        r      = node_size.get(idx, 0.25)
        fcolor = layer_fill[node_type.get(idx, "hidden")]
        ax.add_patch(plt.Circle((x, y), r, color=fcolor, zorder=3,
                                linewidth=0.6, edgecolor="grey"))
        lbl   = node_labels[idx] if idx < len(node_labels) else str(idx)
        aname = act_names.get(act[idx], "?")
        ax.text(x, y + 0.04, lbl,   ha="center", va="center",
                fontsize=6, zorder=4, fontweight="bold")
        ax.text(x, y - 0.12, aname, ha="center", va="top",
                fontsize=5, zorder=4, color="dimgrey")

    if node_pos:
        xs_all = [p[0] for p in node_pos.values()]
        ys_all = [p[1] for p in node_pos.values()]
        pad    = max(node_size.values(), default=0.25) + 0.3
        ax.set_xlim(min(xs_all) - pad, max(xs_all) + pad)
        ax.set_ylim(min(ys_all) - pad, max(ys_all) + pad)
    ax.set_aspect("equal")
    ax.legend(handles=[
        mpatches.Patch(color="gold",           label="Bias"),
        mpatches.Patch(color="cornflowerblue", label="Input"),
        mpatches.Patch(color="mediumseagreen", label="Hidden"),
        mpatches.Patch(color="tomato",         label="Output"),
    ], loc="lower right", fontsize=12)

    plt.tight_layout()
    if args.save:
        out = PREFIX + "_network.png"
        plt.savefig(out, dpi=150); print(f"Saved: {out}")
    else:
        plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# 4. Final distribution of the population
# ─────────────────────────────────────────────────────────────────────────────
if pareto_files:
    last_file = pareto_files[-1]
    gen_last  = int(re.search(r"(\d+)\.out$", last_file).group(1))
    d = np.loadtxt(last_file, delimiter=",")
    if d.ndim == 1: d = d.reshape(1, -1)
    fitness = d[:, 0]; fitmax = d[:, 1]; nconn = d[:, 2]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.suptitle(f"{TASK} — Final population (gen {gen_last})", fontsize=12)

    h = axes[0].hist2d(nconn, fitness, bins=20, cmap="YlOrRd")
    plt.colorbar(h[3], ax=axes[0], label="Individuals")
    axes[0].set_xlabel("nConn", fontsize=AXIS_LABEL_FONTSIZE)
    axes[0].set_ylabel("Mean fitness", fontsize=AXIS_LABEL_FONTSIZE)
    axes[0].set_title("Density: fitness vs connectivity")

    sc = axes[1].scatter(fitness, fitmax, s=8, alpha=0.4, c=nconn, cmap="viridis")
    plt.colorbar(sc, ax=axes[1], label="nConn")
    axes[1].set_xlabel("Mean fitness (all weights)", fontsize=AXIS_LABEL_FONTSIZE)
    axes[1].set_ylabel("Peak fitness (best weight)", fontsize=AXIS_LABEL_FONTSIZE)
    axes[1].set_title("Mean fitness vs peak (colour = nConn)")
    axes[1].grid(True, alpha=0.3)
    diag = np.linspace(min(fitness.min(), fitmax.min()),
                       max(fitness.max(), fitmax.max()), 50)
    axes[1].plot(diag, diag, "k--", alpha=0.3, linewidth=0.8, label="mean = peak")
    axes[1].legend(fontsize=12)

    plt.tight_layout()
    if args.save:
        out = PREFIX + "_final_pop.png"
        plt.savefig(out, dpi=150); print(f"Saved: {out}")
    else:
        plt.show()
