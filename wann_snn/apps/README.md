# apps — the executables of `wann_snn`

All binaries are written to `build/` by `make build`. They read and write paths **relative to the current
directory** (`p/<task>_snn.json`, `log/<prefix>_*`), so run them inside the workspace:

```bash
./run_in.sh wann_snn ./build/wann_car_eval -f log/<...>_best.out -d p/car_snn.json -n 10
```

Conventions shared by all of them:

* `-d` is the base configuration (`p/<task>_snn.json`), `-p` an override on top of it: a file or an inline JSON string
  (`-p '{"maxGen":1}'`). Always evaluate a network with the configuration it was trained with.
* A *shared weight* is one of the 6 values of the task's weight table (`{0.5, 1, 2, 3, 5, 8}`, or `alg_weight_vals`);
  the `.wi` file next to a network stores the index of the best one.
* Evolution parallelises over individuals with OpenMP: `OMP_NUM_THREADS=N ./build/wann_car …`.
* "Mountain Car" is always the **discrete** task (`disc_mc`).

| Directory | Binaries |
|---|---|
| `train/` | `wann_car`, `wann_acrobot`, `wann_disc_mc`, `wann_train` |
| `eval/` | `wann_<task>_eval`, `wann_eval_weights_<task>`, `wann_replay_weights_<task>`, `wann_car_replay` |
| `noise/` | `wann_<task>_noise`, `memnoise_stats` → [`noise/README.md`](noise/README.md) |
| `odin/` | `wann_car_odin_export`, `wann_car_odin_eval` → [`odin/README.md`](odin/README.md) |

`<task>` is `car`, `acrobot` or `disc_mc`.

---

## 1. Training — `wann_<task>`

```bash
./build/wann_<task> [-d base.json] [-p overrides.json|'{"k":v}'] [-o prefix] [-s seed] [-v]
```

| Flag | Meaning | Default |
|---|---|---|
| `-d` | base configuration | `p/<task>_snn.json` (`wann_train`: `p/default_wan.json`) |
| `-p` | overrides (file or inline JSON) | none |
| `-o` | output prefix → `log/<prefix>_*` | `snn_<task>` (`wann_train`: `test`) |
| `-s` | seed | `42` |
| `-v` | also write `log/<prefix>_debug.log` (SNN state of the best individual every `save_mod`); not in `wann_train` | off |

`wann_train` is the task-agnostic entry point of the plain algorithm (no SNN). `early_stop_patience` and
`snapshot_interval` (see [`../README.md`](../README.md)) work in `wann_car` only.

Files written to `log/`:

| File | Content |
|---|---|
| `<prefix>_stats.out` | per generation: cumulative evaluations, fitMed, fitMax, fitTop, fitPeak, nodeMed, connMed, fitTopOrig |
| `<prefix>_best.out` / `.wi` / `.gen` | best network, index of its winning shared weight, generation at which it was saved |
| `<prefix>_best/NNNN.out` | snapshot of the best at every saved generation |
| `<prefix>_pareto/NNNN.out` | population (fitness, fitMax, nConn) for the Pareto-front plots |
| `<prefix>_replay/gen_NNNN.csv`, `<prefix>_time.log` | elite trajectory per saved generation, timing (the three task trainers) |
| `<prefix>_mutstats.csv`, `<prefix>_mutstats_summary.csv` | which mutation was chosen/applied per generation, and totals |

Reproduce a run of the screening (Racing Car, `ttfs` → `first_spike`): the winning hyperparameters are in
`screening_full/<run_key>/p3_configs/rank<RR>_seed<SS>.json`, applied on top of `p/car_snn.json`, with seed
`RR*10000 + SS*100`:

```bash
OMP_NUM_THREADS=64 ./run_in.sh wann_snn ./build/wann_car -d p/car_snn.json \
    -p screening_full/car_ttfs_first_spike_discrete/p3_configs/rank00_seed00.json -o mi_corrida -s 0
```

`screening_full.py` additionally passes `early_stop_patience 100`, which those JSON files do not carry.

## 2. Evaluate the best network — `wann_<task>_eval`

```bash
./build/wann_car_eval [-f net.out] [-d config.json] [-w weight|best] [-n episodes] [-s seed] [-t steps] [-S best|N] [-o out.csv] [-i nInput]
```

| Flag | Meaning | Default |
|---|---|---|
| `-f` | saved network (the `.wi` is looked up next to it) | `log/snn_<task>_best.out` |
| `-d` | configuration | `p/<task>_snn.json` |
| `-w` | `best` = use the `.wi` (or try every weight if missing); a number = fixed weight (nearest table entry) | `best` |
| `-n`, `-s` | episodes, base seed | `10`, `0` |
| `-t` | maximum steps per episode (Racing Car only) | the task's default |
| `-S` | save the trajectory of one episode: `best` (best shaped reward) or an index | off |
| `-o` | CSV of the `-S` trajectory | `<net>_ep<N>_replay.csv` |
| `-i` | override `ann_nInput` (Racing Car, Acrobot, Mountain Car) | from the configuration |

It prints every episode (shaped and original reward) and a mean/sd/min/max summary.

## 3. Replay one episode

```bash
./build/wann_car_replay [-f best.out] [-d config.json] [-w weight|best] [-s seed] [-o out.csv]      # Racing Car
./build/wann_replay_weights_<task> -f net.out -d config.json [-p overrides.json] --weight-index N \
                                   [--seed S] [--rep K] [--nreps N] -o traj.csv                       # any task, any weight
```

Both export the trajectory of **one** episode to CSV, for plotting
(`wann_snn/scripts/replay.py`, `plot_supp_agent_trajectories.py`).
`wann_replay_weights_acrobot_legacy` is the same tool with the pre-2026-11-23 Acrobot weight table.

## 4. Sweep of the shared weights — `wann_eval_weights_<task>`

The task is fixed at compile time. Prints a CSV to stdout, one row per seed with the reward of each of the six
shared weights. `wann_snn/scripts/eval_p3_weights.py` orchestrates it over all networks of a run key.

```bash
./build/wann_eval_weights_car -f net.out -d p/car_snn.json --seeds 0,1,2,3 \
    [-p overrides.json] [--reward shaped|original] [--nreps N] [--weights v0,…,v5] \
    [--episode-detail --weight-index N]
```

| Flag | Meaning | Default |
|---|---|---|
| `-f`, `-d`, `--seeds` | network, configuration, comma-separated seeds (**required**) | — |
| `-p` | overrides of the configuration (file) | none |
| `--reward` | `shaped` (as in training) or `original` | `shaped` |
| `--nreps` | override `alg_nReps`, in memory only | from the configuration |
| `--weights` | evaluate these shared-weight values instead of the table | the table |
| `--episode-detail`, `--weight-index` | print every individual episode (`seed,episode,reward`) for one weight | off |

Post-hoc ablations act on the loaded network only (the file and the training are untouched) and print a summary to
stderr; `wann_snn/scripts/ablation_study.py` orchestrates them:

| Flag | Ablation |
|---|---|
| `--ablate-inhibitory` | remove inhibitory synapses (`w < 0 → 0`) |
| `--flip-inhibitory` | make inhibitory synapses excitatory (same topology) |
| `--drop-random-exc K` | remove K random excitatory synapses (control for the previous two, with K = number of inhibitory) |
| `--force-neuron-type N` | set every neuron to type N (1..6) |
| `--shuffle-types` | permute the neuron types among neurons (same histogram) |
| `--ablate-seed S` | seed of the two random controls |

## 5. Screening pipeline

The Python scripts in `../scripts` drive these binaries; see [`../scripts/README.md`](../scripts/README.md).
`--jobs` × `--omp` is the total thread count of a screening run: tune both to the machine.
