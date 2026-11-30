# sg — surrogate-gradient spiking networks

The "SG" baseline of the paper: spiking policies of **LIF neurons** ([snnTorch](https://github.com/jeshraghian/snntorch)) trained
with PPO and **surrogate gradients**, on the same environments as the evolved networks, with **memristor noise**
injectable into the synaptic layers (during training or evaluation) and **post-training weight quantization**. A Spanish
version of the original documentation, with more detail, is in [`README.es.md`](README.es.md).

```
obs ─ normalise ─ NoisyLinear ─┬─ LIF ─ NoisyLinear ─ LIF ─ NoisyLinear ─ LI ─ mean ─► N(μ, σ)   (action)
    (RLTools, C++)             │   T simulation steps, BPTT with a surrogate gradient
                               └─ constant current over the T steps (direct encoding)
```

```
sg/
  sgrl/      Python package: snn.py (actor), policy.py, ppo.py, noise.py (memristor models), quantize.py, envs.py, train.py …
  csrc/      pybind11 module _rlt_envs: vectorised rl-tools environments (N environments per object, autoreset, OpenMP)
  scripts/   train / evaluate / noise sweeps / quantization / screening / Optuna / plots
  tests/     pytest suite (65 tests; includes a few tiny PPO smoke runs)
  patches/   sgrl_occupancy.patch, sgrl_cmo_mapping.patch (historical; apply_sgrl_cmo_mapping.py supersedes them)
```

* **Environments**: `Pendulum`, `Acrobot`, `AcrobotSwingup`, `MountainCarContinuous`, `MountainCarDiscrete`, `CarTrack`,
  `Bottleneck` (BipedalWalker, in the original project, is not part of this repository). `Acrobot`, `MountainCarDiscrete`
  and `CarTrack` are **exactly** those of `wann_snn` — Acrobot with torque ±1 (rl-tools uses ±5), Mountain Car as
  `MountainCar-v0` (force 0.001, goal 0.5, −1 per step, 200 steps), the car track with 50 mm cells — so that results are
  comparable; `tests/test_wann_envs.py` pins their reference trajectories.
* **Reward shaping** (`--reward-shaping SCALE`, default 0): the same potential-based shaping `wann_snn` trains with
  (scale 10 for Acrobot and Mountain Car; Racing Car has none). It changes only the reward the learning sees: evaluation
  returns, logs and Optuna scores are always the environment's own.
* **Algorithm**: own PPO (`sgrl/ppo.py`) in PyTorch; RLTools only provides the environments. The critic is an analogue MLP
  without noise; only the actor is meant to be deployed. `--neuron ann` gives an MLP baseline with the same PPO and layers.
* **Noise**: `sgrl/noise.py` is the PyTorch port of `wann_snn/include/wann/memristor_noise.hpp` (itself a port of aihwkit):
  `simple`, `pcm`, `reram` (Wan 2022), `reramcmo`.

## Setup

The dependencies are heavy (PyTorch), so `sg/` has its own environment and workspace:

```bash
make venv-sg        # runs/sg/.venv with sg/requirements.txt, and `pip install -e sg --no-deps`
make sg-envs        # compile sgrl/_rlt_envs*.so (needs the submodule third_party/rl-tools)
make stage          # copy the shipped checkpoints into the workspace (python stage_data.py --only sg)
make sg-test        # pytest (a few tiny PPO smoke runs)
```

Run everything from the workspace `runs/sg/`, which has the layout the scripts have always used (`runs/`,
`screening/`, `optuna/`, `runs_quant/`, …) plus links to the code (`sgrl/`, `scripts/`, …). The shell scripts in `scripts/`
enter it by themselves; for Python use `cd runs/sg` (or `. runs/sg/.venv/bin/activate`). New runs therefore never write
into the versioned `data/`.

**The noise module must be the patched one.** Occupancy (`--occupancy`) and the ReRAM-CMO mapping (`--reramcmo-mapping
legacy|pair|single`) are applied on top of the original `sgrl/noise.py` by
`python wann_snn/scripts/apply_sgrl_cmo_mapping.py sg` (idempotent; `--check` only reports). The default behaviour
(`legacy`, occupancy 1) is unchanged. The paper's CMO results were produced with the patched module.

## Using it

```bash
cd runs/sg
# train (the SG networks of the paper were found with the screening below, not by hand)
python -m sgrl.train --env Acrobot --neuron lif --steps 300000 --reward-shaping 10 …      # writes runs/<name>/{config.json,log.csv,best.pt,final.pt,final_eval.json}
python scripts/plot_training.py runs/<name>                                              # training curves (--watch 30 while it runs)

# evaluate under noise (protocol of wann_<task>_noise: per seed and chip, program once, read --reads-per-chip times)
python scripts/noise_eval.py runs/<name>/final.pt --noise-model pcm --noise-scales 0,1,2,4 \
    --t-inference 0,3600,86400 --n-chips 20 --episodes 10 --out noise_pcm.csv
python scripts/summarize_noise.py --csv noise_pcm.csv --out summary.csv
python scripts/run_noise_sweeps.py runs/<name>/final.pt --n-chips 20 --jobs 3 --grid --ablation   # all sweeps + figures; --dry-run prints the commands

# post-training weight quantization (schemes `odin`: B-bit magnitude + sign, and `symmetric`)
python scripts/quantize_eval.py …
```

Noise: every weight of the actor layers is mapped to a differential conductance pair
`w = (G⁺ − G⁻)·w_max/g_max`. *Programming* noise is drawn once per simulated chip and stays fixed (for PCM the drift
coefficient of each device is drawn there too); *read* noise is fresh at each read, plus the drift at `t` seconds after
programming. Biases are digital. Hardware-aware training (`--train-noise-model pcm`) draws a new chip every PPO iteration.
`reram` accepts only t ∈ {1 s, 1 day, 2 days}; `reramcmo` uses `g_max = 25`, `g_min = 1` µS, **not** Falcone et al.'s
measurements (aihwkit ships no values). `tests/test_all.py::test_noise_models_match_cpp_port` pins the mean and sd of the
noisy weight against the C++ implementation (40 000 chips, all four models).

### Hyperparameter search

`scripts/screening.py` is the search used for the networks in `data/sg`: the same three-phase procedure as the WANN
screening (phase 1: rounds of N low-fidelity trials with TPE and median pruning, bins of each hyperparameter that are
significantly worse are removed; phase 2: TPE at full budget in the reduced space; phase 3: the best K with several fresh
seeds), over 13 PPO + SNN hyperparameters (12 for Acrobot and Mountain Car, where `sim_steps` is fixed at 20):

```bash
python scripts/screening.py --task acrobot --mode all --jobs 8        # tasks: acrobot, disc_mc, car; results in screening/<task>/
scripts/screening_all.sh        # the three tasks one after another, networks with as many CONNECTIONS as the WANN of each task
scripts/screening_all_neuronas.sh   # … as many NEURONS (→ runs_neuronas/)       scripts/screening_all_64.sh   # 64×64 actors (→ runs_64x64/)
scripts/screening_tmux.sh [todo|conexiones|neuronas|64x64]    # searches in parallel, one tmux window each
```

`scripts/optuna_search.py` / `optuna_report.py` are the earlier Optuna-based search (`optuna/<study>.db`, SQLite) that
produced `runs_default/`. These are training scripts and are expensive.

## Data

The trained checkpoints and screenings used in the paper are in [`../data/sg`](../data/README.md#surrogate-gradient-networks-sg):
`runs/` (same number of connections as the WANN of each task), `runs_neuronas/` (same neurons), `runs_64x64/`,
`runs_default/` (64×64 from the Optuna search) and `quant/` (quantized copies). Checkpoints written before the switch from
Norse to snnTorch cannot be loaded.
