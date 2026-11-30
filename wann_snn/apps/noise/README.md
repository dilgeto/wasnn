# Memristor-noise robustness — `wann_<task>_noise`

**Evaluation only, no training.** Measures how robust an evolved network is when its synaptic weights are stored in
memristive devices: programming noise (writing the chip) and read noise plus conductance drift (each inference),
using the device models of [`include/wann/memristor_noise.hpp`](../../include/wann/memristor_noise.hpp).

The models are ports of the ones in IBM's [aihwkit](https://github.com/IBM/aihwkit):

| `--noise-model` | Device | Reference |
|---|---|---|
| `pcm` | phase-change memory | Nandakumar et al., ICECS 2019 |
| `reram` | ReRAM | Wan et al., Nature 2022 |
| `reramcmo` | ReRAM CMO/HfOx (continuous `log t` drift) | Falcone et al., IBM Research Europe–Zurich |
| `simple` | two-coefficient placeholder | — |
| `none` | no noise (regression check) | — |

Binaries: `wann_car_noise`, `wann_acrobot_noise`, `wann_disc_mc_noise` (one source, `main_car_noise.cpp`, compiled per task with
`NOISE_TASK_*`) and `memnoise_stats`, which only samples the noise models (mean and sd per weight) so that they can be
compared with aihwkit (`wann_snn/scripts/compare_with_aihwkit.py`, `check_cmo_noise_parity.py`).

## Modes

* `--mode shared` — one noisy scalar for the whole network (cheap; blind to synapse-to-synapse fragility).
* `--mode per-synapse` — every enabled connection gets its own independently sampled noisy value: the realistic case of
  N distinct physical devices. A conductance is a differential pair, `w = (G⁺ − G⁻)·w_max/g_max`.

With `--noise-model none`, `per-synapse` gives exactly the same result as `shared` (checked for all three tasks).

## Usage

```bash
./build/wann_car_noise -f net.out -d p/car_snn.json [-p overrides.json] (--weight-index N | --weight VAL) \
    [--mode shared|per-synapse] [--noise-model none|simple|pcm|reram|reramcmo] \
    [--n-chips N] [--reads-per-chip N] [--t-inference t1,t2,…] [--w-max V] [--noise-scale F] \
    [--prog-noise-scale F] [--read-noise-scale F] [--drift-scale F] [--n-levels N] \
    [--reramcmo-g-max V] [--reramcmo-g-min V] [--reramcmo-mapping legacy|pair|single] --seeds s0,s1,…
```

| Flag | Meaning | Default |
|---|---|---|
| `-f`, `-d`, `--seeds` | network, configuration, seeds (**required**) | — |
| `--weight-index` / `--weight` | one of them is **required**: index into the weight table, or a weight value | — |
| `--mode`, `--noise-model` | see above | `shared`, `none` |
| `--n-chips` | simulated chip instances (programming noise is redrawn for each) | `100` |
| `--reads-per-chip` | inferences per chip, each with fresh read noise. Needs `> 1` to separate between-chip from within-chip variance | `1` |
| `--t-inference` | seconds since programming, comma-separated; matters for `pcm`/`reram`/`reramcmo` (drift). `reram` accepts only its measured times (1 s, 1 day, 2 days); `reramcmo` any value, but `0` bypasses drift and read noise | `0` (pcm), `1,86400,172800` (reram), `1` (reramcmo) |
| `--w-max` | logical weight that maps to `g_max` (|w| = `w_max`) | the largest value of the weight table (`8`) |
| `--noise-scale` | multiplier on all three mechanisms (`0` none, `1` the model's default, `2` double) | `1` |
| `--prog-noise-scale`, `--read-noise-scale`, `--drift-scale` | per-mechanism scales for one-at-a-time ablation (default: `--noise-scale`). `reram` has a single value for all three | |
| `--n-levels` | quantize each conductance to N distinguishable levels when programming | `0` (continuous) |
| `--reramcmo-g-max`, `--reramcmo-g-min` | conductance range (µS) of the CMO model. aihwkit has no default; ours are illustrative, not Falcone's measurements. With `g_min > 0` the idle branch of every pair sits at `g_min` even without noise | `25`, `1` |
| `--reramcmo-mapping` | weight→conductance mapping: `legacy` (historical), `pair` (g_min on both branches, aihwkit's `SinglePairConductanceConverter`), `single` (one device per weight, aihwkit's `ReRamCMONoiseModel`) | `legacy` |

Output: CSV on stdout, one row per `(seed, chip, read, t_inference, scales)` with the reward averaged over
`alg_nReps` episodes: `seed,chip,read,t_inference,mode,noise_model,weight,prog_noise_scale,read_noise_scale,drift_scale,weight_rmse,reward_shaped,reward_original`.
`weight_rmse` is the RMS error between the realised and the nominal weights, normalised by `w_max` — the same unit
in every model, so it is a common axis to compare them.

```bash
# only programming noise (read and drift switched off)
./run_in.sh wann_snn ./build/wann_car_noise -f log/<...>_best.out -d p/car_snn.json --weight-index 1 \
    --mode per-synapse --noise-model pcm --prog-noise-scale 1 --read-noise-scale 0 --drift-scale 0 \
    --n-chips 30 --reads-per-chip 3 --seeds 0,1 > car_noise_prog_only.csv
```

## Orchestration scripts (`../../scripts`)

| Script | Does |
|---|---|
| `summarize_car_noise.py` | mean, total / between-chip / within-chip sd, 10/50/90 percentiles, bootstrap CI (resampling chips), fraction of chips above a threshold |
| `run_car_noise_sweeps.py` | intensity sweep, time sweep (60 s – 1 year, log grid) and optional scale×time grid, with figures; `--weight-indices 1,3,5`, `--jobs`, `--dry-run`, `--skip-plots` |
| `run_noise_compare.py` | **WANN vs. surrogate-gradient networks under noise**, all tasks, one scheduler (below) |
| `plot_noise_compare.py`, `stats_noise_compare.py`, `plot_paper_noise*.py` | figures and statistics of that comparison |
| `compare_with_aihwkit.py`, `check_cmo_noise_parity.py` | check the noise models against aihwkit |

### WANN vs. surrogate gradients — `run_noise_compare.py`

Compares the evolved networks of every task with the checkpoints of `sg/` using the same noise models, the same
generator per (seed, chip) and the same environment. It needs the SG workspace (`make venv-sg sg-envs stage`, with the
patched `sg/sgrl/noise.py`, see [`../../../sg/README.md`](../../../sg/README.md)). Each job is one cell (model, scale, time,
mechanism) of one seed of one model; the scheduler keeps `--jobs` processes alive and at most `--jobs-sgrl` Python/torch
ones (~0.5 GB each). It is resumable (atomic `parts/`) and a failed job does not stop the rest.

```bash
python wann_snn/scripts/run_noise_compare.py --dry-run                         # plan, chosen models, estimate
python wann_snn/scripts/run_noise_compare.py --jobs 500 --jobs-sgrl 250        # the three tasks
python wann_snn/scripts/run_noise_compare.py --replicas --task acrobot …       # the 11-network protocol of the paper
bash   wann_snn/scripts/run_paper_noise_occupancy.sh                           # the paper sweeps (DRY=1 shows the plan)
```

Methods compared: WANN, SG with the same number of connections (`sgrl_con`) and of neurons (`sgrl_neu`), SG 64×64, and
their 3-bit quantized versions (`--sg-quant-bits 3`; quantize first, inject noise afterwards; WANN is not quantized
because all its synapses have a single magnitude ±w). The fair metric is **retention**,
`(return − floor)/(noise-free return − floor)`, with floor = reward of the worst outcome (Racing Car 0, Mountain Car −200,
Acrobot −500), computed on the original (unshaped) reward.

**Occupancy.** The share of the conductance range the largest weight uses (`w_max` effective = `w_max/occupancy`) is a
knob of the comparison (`--occupancies 0.25 1`): at equal occupancy WANN and SG are compared on the same footing.
In the paper protocol each WANN network is evaluated with `--weight <ODIN level> --w-max <level/occupancy>`, which is what
`--replicas` does.

The noise tools use the *compiled* weight table, not `alg_weight_vals`: for networks trained with another table pass the
weight value explicitly and check `--w-max`.
