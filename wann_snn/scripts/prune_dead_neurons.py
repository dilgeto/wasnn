#!/usr/bin/env python3
"""
Prunes "useless" hidden neurons of an exported WANN+SNN model (_best.out)
and saves the result as a second version of the file.

Two independent pruning criteria are used, evaluated together at the same
fixed point because they feed back into each other:

  1. No excitatory input ("no_exc_in"): none of its active incoming
     connections is excitatory (weight > 0), that is, it can never
     cross the firing threshold of the Izhikevich model starting from
     rest (this project creates neurons with i_offset=0, noise=0, see
     neuron.cpp) and therefore never emits spikes. This DOES depend on the
     firing dynamics, so it is subject to the rebound-prone exception
     below.

  2. No output ("no_out"): it has no active outgoing connection to
     a live node. It makes no difference whether the neuron fires or not (even by rebound):
     if nobody listens to it, its spike has no effect on the network. This
     criterion is purely topological and does NOT depend on the neuron type,
     so it is never filtered by rebound-prone — an LTS/RESONATOR with no output is
     pruned all the same.

Detection is iterative (fixed point): when removing a neuron by either
of the two criteria, another neighbouring neuron may come to meet the other
criterion (e.g. a neuron loses its only excitatory source because that
source was pruned for having no output; or a neuron is left with no output because
its only target was pruned for having no excitatory input).

Important warning about criterion 1: it is ONLY structural (it looks at the
sign of the weights) and does not simulate the dynamics. For
LOW_THRESHOLD_SPIKING neurons (act=4) "rebound spiking" exists: the
Izhikevich model with b=0.25 can fire on release from a strong
hyperpolarisation, so a purely inhibitory input does not guarantee it is
dead. RESONATOR (act=6) also has non-trivial subthreshold dynamics. For
that reason, by default, this script does NOT prune those neuron types by criterion 1
even if they meet it: it reports them as "candidates, not pruned" so that
they can be verified empirically (for example by comparing the fitness of the
original model vs. the pruned one with the corresponding evaluation binary,
e.g. wann_eval_car). Use --include-rebound-prone to force their pruning by
that criterion if that risk is accepted. Criterion 2 (no output) is
always applied to them, without exception.

Usage:
    python wann_snn/scripts/prune_dead_neurons.py --prefix log/snn_car --nInput 9 --nOutput 2
    python wann_snn/scripts/prune_dead_neurons.py --in log/snn_car_best.out --nInput 9 --nOutput 2
    python wann_snn/scripts/prune_dead_neurons.py --prefix log/snn_car --config p/car_snn.json
    python wann_snn/scripts/prune_dead_neurons.py --prefix log/snn_car --config p/car_snn.json --dry-run
"""

from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import argparse
import json
import math
import os
import sys

ACT_NAMES = {
    1: "REGULAR_SPIKING", 2: "FAST_SPIKING", 3: "CHATTERING",
    4: "LOW_THRESHOLD_SPIKING", 5: "INTRINSICALLY_BURSTING", 6: "RESONATOR",
    7: "FAST_SPIKING", 8: "REGULAR_SPIKING", 9: "REGULAR_SPIKING",
    10: "CHATTERING",
}
ACT_SHORT = {1: "RS", 2: "FS", 3: "CH", 4: "LTS", 5: "IB", 6: "RES",
             7: "FS", 8: "RS", 9: "RS", 10: "CH"}

# Types with dynamics that can fire without net excitatory input
# (post-inhibitory rebound / subthreshold). See the module docstring.
REBOUND_PRONE_IDS = {4, 6}


def parse_net(path):
    """Reads a _best.out file (N rows x (N+1) columns).

    Returns:
      tokens: list of N rows, each with N+1 raw strings (exactly as they
              were in the file, so it can be rewritten without loss
              of precision or reformatting).
      W:      N x N matrix of floats (nan where the connection is disabled
              or does not apply).
      act:    list of N activation ids (int).
    """
    tokens = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = [t.strip() for t in line.split(",")]
            tokens.append(row)

    N = len(tokens)
    for r, row in enumerate(tokens):
        if len(row) != N + 1:
            raise ValueError(
                f"{path}: row {r} has {len(row)} columns, expected "
                f"{N + 1} (N={N} weights + 1 activation)")

    def to_float(tok):
        return float("nan") if tok.lower() == "nan" else float(tok)

    W = [[to_float(tokens[r][c]) for c in range(N)] for r in range(N)]
    act = [int(round(to_float(tokens[r][N]))) for r in range(N)]
    return tokens, W, act


def network_stats(indices, W, act):
    """Counts active connections (excitatory/inhibitory) and neuron
    types within the subset `indices` (only the weights
    between nodes of that subset are evaluated, as the expressed network would be)."""
    idx = list(indices)
    n_exc = n_inh = 0
    for i in idx:
        for j in idx:
            w = W[i][j]
            if math.isnan(w) or w == 0.0:
                continue
            if w > 0.0:
                n_exc += 1
            else:
                n_inh += 1

    type_counts = {}
    for i in idx:
        name = ACT_SHORT.get(act[i], f"?({act[i]})")
        type_counts[name] = type_counts.get(name, 0) + 1

    return n_exc, n_inh, type_counts


def format_type_counts(type_counts):
    if not type_counts:
        return "(none)"
    return ", ".join(f"{name}={n}" for name, n in sorted(type_counts.items()))


def find_prunable_hidden(alive, hidden_idx, W, act, include_rebound_prone, max_iter):
    """Fixed point with the two criteria described in the module
    docstring. Returns (removed, flagged, rounds).

    removed: list of (idx, round, reason) — reason is "no_exc_in" or
             "no_out".
    flagged: list of idx of rebound-prone neurons that met
             criterion 1 (no excitatory input) but were left because
             include_rebound_prone=False. (Criterion 2 never generates
             flagged: it is always pruned.)
    """
    removed = []
    flagged = set()

    for rnd in range(1, max_iter + 1):
        cand_no_exc_in = []
        cand_no_out = []
        for h in hidden_idx:
            if h not in alive:
                continue

            has_excitatory_in = any(
                not math.isnan(W[i][h]) and W[i][h] > 0.0
                for i in alive if i != h)
            if not has_excitatory_in:
                cand_no_exc_in.append(h)

            has_out = any(
                not math.isnan(W[h][j]) and W[h][j] != 0.0
                for j in alive if j != h)
            if not has_out:
                cand_no_out.append(h)

        if not cand_no_exc_in and not cand_no_out:
            return removed, sorted(flagged), rnd - 1

        # "no_out" is always pruned, without exception. "no_exc_in" is filtered by
        # rebound-prone unless it is already being pruned by "no_out".
        round_removed = {}
        for h in cand_no_out:
            round_removed[h] = "no_out"
        for h in cand_no_exc_in:
            if h in round_removed:
                continue
            if act[h] in REBOUND_PRONE_IDS and not include_rebound_prone:
                flagged.add(h)
                continue
            round_removed[h] = "no_exc_in"

        if not round_removed:
            # The only thing pending are rebound-prone candidates by
            # "no_exc_in" that are not included: there is nothing more to do.
            return removed, sorted(flagged), rnd

        for h, reason in round_removed.items():
            alive.discard(h)
            removed.append((h, rnd, reason))
            flagged.discard(h)

    return removed, sorted(flagged), max_iter


def main():
    ap = argparse.ArgumentParser(
        description="Prunes dead (inhibitory-only) hidden neurons of an "
                    "exported WANN+SNN model, and saves a 2nd version.")
    ap.add_argument("--in", dest="in_path", default=None,
                    help="Path to the source .out file")
    ap.add_argument("--prefix", default=None,
                    help="Alternative to --in: uses <prefix>_best.out (same "
                         "convention as graph_network.py)")
    ap.add_argument("--out", dest="out_path", default=None,
                    help="Output path (default: <input>_pruned.out)")
    ap.add_argument("--nInput", type=int, default=None,
                    help="Number of WANN inputs (without bias)")
    ap.add_argument("--nOutput", type=int, default=None,
                    help="Number of WANN outputs")
    ap.add_argument("--config", default=None,
                    help="Hyperparameter JSON (e.g. p/car_snn.json) from "
                         "which to read ann_nInput / ann_nOutput if they are not passed "
                         "explicitly")
    ap.add_argument("--include-rebound-prone", action="store_true",
                    help="Also prune LOW_THRESHOLD_SPIKING/"
                         "RESONATOR neurons that meet the static rule (risk: "
                         "they may fire by rebound even if they only receive "
                         "inhibition). By default they are left and only "
                         "reported as candidates.")
    ap.add_argument("--max-iter", type=int, default=50,
                    help="Maximum rounds of the fixed point (default: 50)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Only reports, does not write the output file")
    args = ap.parse_args()

    if not args.in_path and not args.prefix:
        ap.error("pass --in <file.out> or --prefix <prefix>")
    in_path = args.in_path or (args.prefix + "_best.out")

    n_input, n_output = args.nInput, args.nOutput
    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)
        n_input = n_input if n_input is not None else cfg.get("ann_nInput")
        n_output = n_output if n_output is not None else cfg.get("ann_nOutput")
    if n_input is None or n_output is None:
        ap.error("--nInput/--nOutput are missing (pass them directly or via --config)")

    if not os.path.exists(in_path):
        print(f"Not found: {in_path}", file=sys.stderr)
        sys.exit(1)

    tokens, W, act = parse_net(in_path)
    N = len(tokens)

    if n_input + 1 + n_output > N:
        print(f"nInput/nOutput inconsistent with N={N} rows of the file "
              f"(bias+inputs={n_input + 1} + outputs={n_output} > N={N})",
              file=sys.stderr)
        sys.exit(1)
    input_idx = set(range(0, n_input + 1))       # bias (0) + inputs
    output_idx = set(range(N - n_output, N))
    hidden_idx = set(range(n_input + 1, N - n_output))

    alive = set(range(N))
    removed, flagged, rounds = find_prunable_hidden(
        alive, hidden_idx, W, act, args.include_rebound_prone, args.max_iter)

    kept = sorted(alive)
    n_hidden_before = len(hidden_idx)
    n_hidden_after = len(hidden_idx) - len(removed)

    print(f"Input:  {in_path}  (N={N}, hidden={n_hidden_before})")
    print(f"Fixed point: {rounds} round(s)")
    REASON_LABEL = {"no_exc_in": "no excitatory input",
                     "no_out":    "no outgoing connection (reaches nobody)"}
    if removed:
        print(f"\nHidden neurons removed ({len(removed)}):")
        for idx, rnd, reason in removed:
            print(f"  idx={idx:4d}  act={act[idx]:2d} ({ACT_SHORT.get(act[idx],'?')})"
                  f"  round={rnd}  reason={REASON_LABEL[reason]}")
    else:
        print("\nNo prunable hidden neurons were found.")

    if flagged:
        print(f"\nCandidates NOT pruned for being rebound-prone ({len(flagged)}):")
        for idx in flagged:
            print(f"  idx={idx:4d}  act={act[idx]:2d} ({ACT_SHORT.get(act[idx],'?')})"
                  f"  -> verify empirically (rebound spiking) or run "
                  f"with --include-rebound-prone if the risk is accepted")

    print(f"\nHidden: {n_hidden_before} -> {n_hidden_after}   "
          f"Total nodes: {N} -> {len(kept)}")

    exc_before, inh_before, types_before = network_stats(range(N), W, act)
    exc_after,  inh_after,  types_after  = network_stats(kept, W, act)
    hid_types_before = network_stats(hidden_idx, W, act)[2]
    hid_types_after  = network_stats(hidden_idx & alive, W, act)[2]

    print(f"\nActive connections — before: {exc_before + inh_before} "
          f"({exc_before} exc / {inh_before} inh)   "
          f"after: {exc_after + inh_after} ({exc_after} exc / {inh_after} inh)")
    print(f"Neuron types (whole network) — before: {format_type_counts(types_before)}")
    print(f"Neuron types (whole network) — after: {format_type_counts(types_after)}")
    print(f"Neuron types (hidden only) — before: {format_type_counts(hid_types_before)}")
    print(f"Neuron types (hidden only) — after: {format_type_counts(hid_types_after)}")

    if args.dry_run:
        print("\n(--dry-run) no file was written.")
        return

    out_path = args.out_path
    if not out_path:
        base, ext = os.path.splitext(in_path)
        out_path = f"{base}_pruned{ext}"

    with open(out_path, "w") as f:
        for r in kept:
            row = [tokens[r][c] for c in kept] + [tokens[r][N]]
            f.write(",".join(row) + "\n")

    print(f"\nSaved: {out_path}")
    print("Remember to verify the result (e.g. by comparing the fitness "
          "reported by the task's evaluation binary with the original .out "
          "vs. the pruned one) before discarding the original.")


if __name__ == "__main__":
    main()
