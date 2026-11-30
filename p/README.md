# p — hyperparameter files

One JSON file per task and controller. A trainer or evaluator takes a **base** file with `-d` and optional
**overrides** with `-p` (a file path or an inline JSON string, e.g. `-p '{"maxGen":10}'`); overrides win:

```bash
./run_in.sh wann_snn ./build/wann_car -d p/car_snn.json -p screening_full/<run_key>/p3_configs/rank00_seed00.json -s 0
```

The screening scripts generate override files on the fly; the ones of every shipped network are
`data/*/networks/<run_key>/p3_configs/rank<RR>_seed<SS>.json` (they only list the tuned hyperparameters plus
`snn_encoder`, `snn_decoder` and `save_mod`). **Evaluate a network with the same `-d`/`-p` it was trained with**:
the configuration defines the task geometry, the encoder/decoder and, for some tasks, the simulation window.

| File | Used by | Notes |
|---|---|---|
| `car_snn.json`, `acrobot_snn.json`, `disc_mc_snn.json` | `wann_snn` (SNN controllers) | base configuration of each task |
| `car_ann.json`, `acrobot_ann.json`, `disc_mc_ann.json` | `wann_ann` (classical ANNs) | base configuration of each task |
| `default_wan.json` | `wann_train` | generic stub of the plain algorithm (no task) |

## Fields

The full set is the `Hyperparams` struct (`wann_snn/include/wann/Hyperparams.h`; `wann_ann/` has its own version).
Unknown keys are ignored.

**Algorithm**

| Field | Meaning |
|---|---|
| `maxGen`, `popSize` | generations and population size |
| `alg_nVals` | number of shared-weight values each topology is tested with (6) |
| `alg_nReps` | episodes averaged per shared-weight value |
| `alg_weight_vals` | the 6 shared-weight values; empty = the task's compiled table `{0.5, 1, 2, 3, 5, 8}` (Racing Car, Mountain Car, Acrobot). Honoured by training and by `wann_eval_weights_*`, `wann_replay_weights_*`, `wann_<task>_eval` and `wann_car_replay`; **not** by the noise and ODIN tools |
| `alg_probMoo` | probability that the Pareto (NSGA-II) ranking of a generation uses the objectives (mean fitness, 1/number of connections) instead of (mean fitness, max fitness) |
| `select_cullRatio`, `select_eliteRatio`, `select_tournSize` | truncation, elitism and tournament size |
| `prob_addConn`, `prob_addNode`, `prob_mutAct`, `prob_enable`, `prob_toggleExcitatory`, `prob_crossover` | mutation operators |
| `prob_initEnable` | probability that an initial connection is enabled |
| `save_mod`, `bestReps` | logging period and re-evaluation episodes of the elite |
| `early_stop_patience` | stop after that many generations without a new best (0 = off; honoured by `wann_car` only) |
| `snapshot_interval` | full-population snapshots and lineage log every N generations (0 = off; `wann_car` only) |
| `immigrant_fraction`, `immigrant_min_founders` | random immigrants while the population has few distinct founders (0 = off; all `wann_*` trainers) |

**Network**

| Field | Meaning |
|---|---|
| `ann_nInput`, `ann_nOutput` | number of inputs / outputs (the names come from the original ANN code; the SNN uses them too). With population encoders/decoders they depend on `snn_neurons_per_var` |
| `ann_actRange` | activation indices a node may take. In the SNN code each index selects a neuron type among the six classical Izhikevich classes (regular spiking, fast spiking, chattering, low-threshold spiking, intrinsically bursting, resonator) |
| `ann_absWCap` | bound of the shared-weight grid of the ANN code (the SNN tasks use the table above) |
| `reward_shaping_scale` | potential-based shaping used during training (Acrobot, Mountain Car); evaluation tools print the original reward as well |

**Spiking controller** (`wann_snn` only)

| Field | Meaning |
|---|---|
| `snn_encoder` | `current`, `poisson`, `rate`, `ttfs`, `ttfs_log`, `small`, `large` |
| `snn_decoder` | `spike_count`, `rate`, `first_spike`, `voting`, `rate_argmax`, `population_vector` (Racing Car only) |
| `snn_neurons_per_var` | neurons per variable of the population encoders/decoders |
| `snn_reset_between_steps` | reset the membrane state at every environment step (`true`) or let it persist |
| `snn_window_ms`, `snn_tau_exc`, `snn_tau_inh`, `snn_ttfs_threshold` | simulation window per environment step, synaptic decay constants, TTFS no-spike cutoff. Honoured by Racing Car; honoured by Mountain Car only with `snn_micro_active: true` (otherwise a fixed 20 ms / τ 5, 10 / 1e-9 is used); Acrobot ignores them |
| `snn_micro_active` | switches the four values above on for Mountain Car (the screening sets it automatically) |

The weight-agnostic part: every enabled connection takes the *same* scalar, one of the `alg_weight_vals`; its
sign comes from the connection's excitatory/inhibitory flag. The index of the value that scored best for a
saved network is stored next to it in the `.wi` file.
