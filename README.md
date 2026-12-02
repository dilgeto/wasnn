# wasnn

**Code for the submitted paper "Topology-Driven Inductive Biases for Robust Spiking Neural Networks in Neuromorphic Hardware".**
This repository contains the code, trained networks and analysis scripts needed to reproduce its results.

Code, trained networks and analysis scripts for **evolving Weight Agnostic Neural Networks (WANNs) that
control spiking neural networks (SNNs)**, and for comparing them with classical-ANN WANNs and with
surrogate-gradient SNNs, including their robustness on neuromorphic / memristive hardware.

A WANN evolves only the *topology* of a network; every connection shares one scalar weight, and a
topology is scored on how well it works across a whole set of shared-weight values. Here the evolved
topology is run as a network of Izhikevich neurons (spikes in, spikes out) that drives a classic-control
reinforcement-learning task.

| Task | Environment |
|---|---|
| **Racing Car** | rl-tools `CarTrack`, 9 observations, throttle and steering |
| **Acrobot** | rl-tools acrobot with torque ±1 |
| **Mountain Car** | *discrete* `MountainCar-v0` dynamics (rl-tools-style environment) |

## What is in this repository

| Directory | Contents |
|---|---|
| [`snn/`](snn/README.md) | spiking-network simulator (Izhikevich neurons, encoders, decoders) |
| [`wann_snn/`](wann_snn/README.md) | WANN with SNN controllers: evolution, tasks, evaluation tools, memristor-noise models, ODIN export |
| [`wann_ann/`](wann_ann/README.md) | WANN with classical feed-forward ANNs (the baseline the SNN version is compared with) |
| [`sg/`](sg/README.md) | surrogate-gradient SNNs trained with PPO (snnTorch), with memristor-noise injection and weight quantization |
| [`p/`](p/README.md) | base hyperparameter files, one per task |
| [`data/`](data/README.md) | the evolved networks, their hyperparameter screenings and training logs (versioned) |
| `third_party/` | [`rl-tools`](third_party/README.md) (git submodule) and a small overlay with the Mountain Car environment |
| `runs/` | **not versioned**: workspaces where everything you run is written |

Each directory has its own README with the details.

## Quick start

```bash
git clone --recursive <this repository> && cd wasnn      # --recursive fetches third_party/rl-tools
make build           # compile everything into ./build        (see "Requirements")
make stage           # copy the published networks into the workspaces under runs/
make smoke           # evaluate one shipped network per task with the binaries you just built (no training)
make venv            # Python environment for the analysis scripts (.venv)
```

`make help` lists every target. [`REPRODUCING.md`](REPRODUCING.md) explains how to re-evaluate the
shipped networks, regenerate the analyses and figures, and retrain.

### Requirements

* C++17 compiler (developed with GCC), **CMake ≥ 3.16**, **OpenMP**
* [`nlohmann_json`](https://github.com/nlohmann/json) (system package; fetched automatically if missing)
* [`CLI11`](https://github.com/CLIUtils/CLI11) for the two simulator demos, and [`Catch2` ≥ 3](https://github.com/catchorg/Catch2) for
  the simulator unit tests — both optional (the targets are skipped with a warning if they are not installed)
* Python ≥ 3.10 for the scripts: `requirements.txt` (analysis), `requirements-optional.txt`, `sg/requirements.txt` (PyTorch)
* Graphviz `dot` for the topology plots (`graph.py`)

Everything runs on Linux. Training is compute-heavy (it was done on a many-core cluster); evaluating the
shipped networks takes seconds to minutes on a laptop.

### Where things run: workspaces

The C++ binaries and the Python scripts read and write paths relative to the current directory
(`p/…`, `log/…`, `screening_full/…`, `eval_results/…`). To keep the repository clean, all of that happens in a
**workspace** — `runs/wann_snn/`, `runs/wann_ann/` or `runs/sg/` — which mirrors that layout and links
`build/` and `p/`. The scripts create and enter their workspace by themselves; for a binary use

```bash
./run_in.sh wann_snn ./build/wann_car_eval ...      # runs it inside runs/wann_snn/
```

`make stage` (or `python stage_data.py`) fills the workspaces with the networks in `data/`.

## External repositories

Some comparisons need material that is not part of this repository and is expected next to it
(`../<name>`): the PPO/DQN baselines `racing-car-ppo`, `dqn-Acrobot-v1`, `ppo-MountainCar-v0` (bootstrap
comparisons) and `ODIN-SG-WANN-datos` (measurements taken on the ODIN FPGA board).
[`REPRODUCING.md`](REPRODUCING.md) says which step needs which.

## License

GNU General Public License v3 (see [`LICENSE`](LICENSE), inherited from the simulator). `rl-tools`, included
as a submodule, is MIT-licensed. The Mountain Car environment in `third_party/rl_tools_overlay/` is a C++
translation, in rl-tools format, of Gymnasium's Python `MountainCar-v0` / `MountainCarContinuous-v0` (MIT,
Farama Foundation); see [`third_party/README.md`](third_party/README.md) for the sources and references.

## Citation

If you use this code, please cite the paper (submitted):
*Topology-Driven Inductive Biases for Robust Spiking Neural Networks in Neuromorphic Hardware*.
