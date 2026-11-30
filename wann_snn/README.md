# wann_snn — Weight Agnostic Neural Networks with spiking controllers

C++17 implementation of WANN (NEAT-style topology evolution in which every connection shares one scalar weight)
whose individuals are run as networks of Izhikevich neurons on the [`snn/`](../snn/README.md) simulator, driving
classic-control tasks. Python scripts around the binaries do the hyperparameter screening, the statistical
comparisons, the memristor-noise studies and the figures.

```
wann_snn/
  include/wann/    algorithm (Wann, Ind, NsgaSort, DataGatherer, GenomeIO, Hyperparams), Task interface, Snn<Task>Task,
                   memristor_noise.hpp, hw/ (ODIN driver headers)
  src/             implementation of the above
  apps/            executables: train/, eval/, noise/, odin/        → apps/README.md
  hw/              ODIN export and driver (FPGA neuromorphic core)  → hw/README.md
  scripts/         screening, revalidation, bootstrap, ablation, noise sweeps, figures → scripts/README.md
```

## How it works

**Evolution** (`src/Wann.cpp`) is an ask/tell loop over a population of genomes. `ask()` returns the population,
the caller evaluates it, `tell(reward)` takes a `reward[individual][shared weight]` matrix and produces the next
generation by tournament selection, mutation and (optionally) crossover. There is a single species. Selection is
multi-objective (NSGA-II, `src/NsgaSort.cpp`): with probability `alg_probMoo` the objectives are (mean fitness,
1 / number of connections), otherwise (mean fitness, max fitness).

**Genome** (`include/wann/Ind.h`): nodes (input, output, hidden, bias; each with an activation index that selects
a neuron type) and connections (source, destination, enabled flag, excitatory/inhibitory flag). The mutation
operators add a connection, add a node (splitting a connection), re-enable a connection, change a node's neuron
type and toggle a connection's polarity. Identical structural mutations share an innovation number (NEAT).

**Weight agnosticism** (`include/wann/Task.h`): the one method a task implements is
`getDistFitness(wVec, aVec, seed) → vector<double>`. Instead of training weights, each topology is evaluated with
`alg_nVals` (6) different *shared* scalar weights — the same value on every enabled connection, with the sign given
by its polarity flag — averaged over `alg_nReps` episodes. The fitness is returned **per weight value**, so evolution
favours topologies that work across the whole set. The weight table of the tasks is `{0.5, 1, 2, 3, 5, 8}`; it can be
replaced at run time with `alg_weight_vals` (see [`../p/README.md`](../p/README.md)).

**Spiking controller** (`src/Snn<Task>Task.cpp`): a task turns a genome into a spiking network, encodes each
observation into input spikes (`snn_encoder`), simulates the network for `snn_window_ms` milliseconds per environment
step, and decodes the output spikes into an action (`snn_decoder`). `snn_reset_between_steps` chooses whether the
membrane state persists across environment steps.

| Task | Class | Environment | Inputs → outputs | Action |
|---|---|---|---|---|
| Racing Car | `SnnCarTask` | rl-tools `car` track | 9 → 2 (more with population coding) | throttle, steering |
| Acrobot | `SnnAcrobotTask` | rl-tools `acrobot`, torque ±1 | 6 → 3 | torque −1 / 0 / +1 |
| Mountain Car | `SnnDiscMCTask` | `MountainCar-v0` dynamics (overlay) | 2 → 3 | push left / none / right |

One executable per task: each `Snn<Task>Task.cpp` instantiates non-inline rl-tools symbols, so two tasks cannot
be linked into the same binary. Tools that serve several tasks are compiled once per task with a macro
(`EVAL_TASK_*`, `NOISE_TASK_*`).

Population decoding (`snn_decoder: population_vector`, Racing Car only) is a classical population-vector decode: each
action is decoded from `snn_neurons_per_var` output neurons with fixed preferred values spread over [−1, 1], and the
action is the spike-count-weighted average (no spikes → 0). `ann_nOutput` must then be `2 * snn_neurons_per_var`.

## Optional features of the algorithm

All are off by default and, when off, do not change a run: for a fixed seed the output is byte-identical to a
build without them.

| Setting | Effect |
|---|---|
| `early_stop_patience` | stop after that many generations without a new best (`wann_car` only) |
| `snapshot_interval` | write `log/<prefix>_lineage.csv` and full-population snapshots `log/<prefix>_snap/` (`wann_car` only; no RNG use) |
| `immigrant_fraction`, `immigrant_min_founders` | while the population descends from fewer than `immigrant_min_founders` generation-0 founders, replace `immigrant_fraction` of the non-elite offspring with fresh random individuals (all trainers) |

## Things to know

* **Simulation parameters per task.** `snn_window_ms`, `snn_tau_exc`, `snn_tau_inh` and `snn_ttfs_threshold` are honoured
  by Racing Car. Mountain Car honours them only with `snn_micro_active: true` (default: fixed 20 ms, τ 5 and 10, threshold
  1e-9; the screening sets the flag). Acrobot ignores them (fixed 20 ms). Evaluate a network with the same
  configuration it was trained with.
* **Acrobot weight table.** It is `{0.5, 1, 2, 3, 5, 8}` since 2026-11-23 (before: `{0.5, 1, 1.5, 2, 2.5, 3}`). Networks
  trained with the old table have a `.wi` index into *that* table: evaluate them with `alg_weight_vals` set
  accordingly, or with `wann_replay_weights_acrobot_legacy`.
* **Genome re-expression.** A disabled hidden→hidden connection used to come back enabled in the expressed network
  (`Ind::express`, the matrix written to `*_best.out`, used by evaluation, replay and ODIN export), while training
  evaluated the genes. That is fixed for the expressed matrix, but `*_best.out` files written before the fix cannot be
  repaired. `Ind::nConn`, which drives the `1/nConn` objective, still counts the pre-fix matrix on purpose, so
  selection is unchanged; `Ind::nConnExpressed` is the true number of synapses.
* **Known quirk, left as is.** `mutAddConn` never connects the deepest hidden layer to an output (outputs get the same
  layer as the deepest hidden layer and destinations must be in a strictly higher one; probably an off-by-one of the
  original port). Only `addNode` can wire such a node to an output. Changing it would alter the algorithm and make
  earlier runs a different experimental condition.
* **Evolution state.** `Wann.cpp` is shared by every trainer; the classical-ANN version in [`../wann_ann`](../wann_ann/README.md)
  has its own copy of the core, which has diverged (it is a plain port of the original Python WANN).

## Build

Built by the top-level CMake: `make build` (or `./build.sh`). Executables land in `build/`. The library is compiled with
plain `-O3` (see [`../REPRODUCING.md`](../REPRODUCING.md#notes-on-numerics)). `-DWASNN_ODIN_HW=ON` adds the ODIN
hardware backend (only meaningful on the FPGA board).
