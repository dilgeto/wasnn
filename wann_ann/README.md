# wann_ann — Weight Agnostic Neural Networks with classical ANNs

The baseline of the paper: the same NEAT-style topology search with a single shared weight, but the individuals are
plain feed-forward ANNs instead of spiking networks. C++17 + OpenMP, on the same
[rl-tools](../third_party/README.md) environments as [`wann_snn`](../wann_snn/README.md).

It derives from `wann_snn`: the evolutionary core (`Wann`, `Ind`, `NsgaSort`, `DataGatherer`) was copied from there,
everything SNN-specific was removed, and the fitness function runs a plain ANN forward pass. The core has since
diverged (it is a plain port of the original Python WANN) and is **not** shared with `wann_snn`.

```
wann_ann/
  include/wann/, src/   core, AnnTask / CompiledNet (the forward pass), Ann<Task>Task
  apps/train/, eval/    executables
  tests/                unit tests of the forward pass and operators; environment-equivalence tools (tests/env/)
  scripts/              screening, revalidation, bootstrap, plots   → scripts/README.md
```

## Tasks and binaries

One executable per environment (rl-tools has non-inline symbols, so two environments cannot share a binary). Binaries
carry an `ann_` prefix so they do not collide with the SNN ones; hyperparameters are in `p/<task>_ann.json`.

| Task | Trainer / evaluator / weight sweep | Inputs → outputs | Action | Fitness |
|---|---|---|---|---|
| Racing Car (`CarTrack`) | `ann_car`, `ann_car_eval`, `ann_car_eval_weights` | 9 → 2 | throttle, steering ∈ [−1, 1] | Σ vx |
| Acrobot (torque ±1) | `ann_acrobot`, … | 6 → 3 (or 6 → 1 continuous) | argmax → torque −1 / 0 / +1 | environment return + `reward_shaping_scale`·Δ(tip height) |
| Mountain Car (discrete) | `ann_disc_mc`, … | 2 → 3 | argmax → push left / none / right | −1 per step + `reward_shaping_scale`·Δsin(3x) |

```bash
OMP_NUM_THREADS=64 ./run_in.sh wann_ann ./build/ann_acrobot -d p/acrobot_ann.json -o acro -s 42       # train
./run_in.sh wann_ann ./build/ann_acrobot_eval -f log/acro_best.out -d p/acrobot_ann.json -n 20 -S best   # evaluate / trajectory CSV
./run_in.sh wann_ann ./build/ann_acrobot_eval -f log/acro_best.out -d p/acrobot_ann.json -a             # reward per shared weight
```

Use the same `-d` for training and evaluation (it defines the task geometry). Parallelism: one OpenMP task per
(individual, shared weight) pair. All three binaries of a task take the same `-d`, `-p`, `-s`, `-o` conventions as the SNN ones
([`../wann_snn/apps/README.md`](../wann_snn/apps/README.md)).

* **Inputs.** Each observation channel is mapped to [−1, 1] over the range the SNN code uses for its encoders (there
  mapped to [0, 1]) and clamped; the car uses value/bound. `ann_nInput` may be smaller than the full observation.
* **Discrete actions** use `argmax`, first maximum wins ties (as `np.argmax`). A network whose outputs are all equal
  (e.g. no connections) always picks action 0 — unlike the SNN code, where "no spikes" is the neutral action.
* **Shaping.** `reward_shaping_scale` has the same terms as `wann_snn` and is on in the provided configs (Acrobot and
  Mountain Car: 10); set it to 0 for the plain return. The evaluators print both the shaped fitness and the environment return.
* **Shared weights** are signed: `{−2, −1, −0.5, 0.5, 1, 2}` (`alg_wDist: "standard"`, `alg_nVals: 6`), otherwise
  `linspace(−ann_absWCap, ann_absWCap, alg_nVals)`. Unlike the SNN code, where the shared weight is a magnitude and the sign
  comes from the connection's polarity.

## Pipeline

`scripts/` has the same screening → revalidation → bootstrap pipeline as `wann_snn`, with the same algorithm, CLI and output
layout (see [`scripts/README.md`](scripts/README.md)). The ANN screening searches nine hyperparameters (`alg_probMoo`,
`prob_addConn`, `prob_addNode`, `prob_enable`, `prob_mutAct`, `prob_initEnable`, `select_cullRatio`, `select_eliteRatio`,
`select_tournSize`) with the SNN screening's ranges (`alg_probMoo` stops at 0.70, so the original WANN's 0.80 is outside the
search). The SNN-specific parameters and the encoder/decoder combinations do not exist here, so the run key is just the task
(`car`, `acrobot`, `disc_mc`); there is no automatic revalidation + bootstrap after phase 3, since that step compares the SNN
against baselines and this component *is* the baseline.

```bash
python wann_ann/scripts/eval_p3_weights.py --task car              # revalidation of the shipped networks
bash wann_ann/scripts/run_eval_all.sh                              # revalidation + bootstrap + plots for the three tasks
```

## Tests

```bash
ctest --test-dir build -R ann_              # forward-pass equivalence, equivalence with the Python original, operators
```

`ann_env_replay_<task>` (built with the tests) replay trajectories recorded by `wann_snn` through the ANN environments to
check that both sides implement the same environment (`tests/env/check_against_snn.sh`).
