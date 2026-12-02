# third_party

## `rl-tools/` (git submodule)

[rl-tools](https://github.com/rl-tools/rl-tools) (MIT) is a header-only C++ reinforcement-learning library. Only its
environments are used here: the Racing Car (`car`) and Acrobot, and the machinery they need. It is pinned at commit
`b32d9985`. Fetch it with

```bash
git submodule update --init third_party/rl-tools      # or: make submodule  (build.sh does it if the headers are missing)
```

## `rl_tools_overlay/`

The **MountainCar** environment (`rl_tools/rl/environments/mountain_car/`, three headers) is *not* part of upstream
rl-tools. It is a C++ translation of the Python Mountain Car environments of
[Gymnasium](https://github.com/Farama-Foundation/Gymnasium) (`gymnasium/envs/classic_control/`), adapted to the
format of the rl-tools environments (specification, state and parameter structs, and the
`initial_state`/`step`/`reward`/`observe`/`terminated` functions):

| Gymnasium environment | Python source | Use here |
|---|---|---|
| `MountainCarContinuous-v0` | [`continuous_mountain_car.py`](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/classic_control/continuous_mountain_car.py) | dynamics, reward and termination of the header; its values are the `DefaultParameters` |
| `MountainCar-v0` | [`mountain_car.py`](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/classic_control/mountain_car.py) | the discrete task of the experiments: parameters overridden with force 0.001, goal at 0.5, no action cost and no goal bonus; the caller adds the reward of -1 per step and the 200-step limit (`wann_snn/src/SnnDiscMCTask.cpp`, `wann_ann/src/AnnDiscMCTask.cpp`, `sg/csrc/rlt_envs.cpp`) |

Differences from the Python code: the scalar type is a template parameter (`double` here, `float32` in Gymnasium), the gravity
constant 0.0025 is hard-coded, there is no rendering, and the time limit is left to the caller. Gymnasium is
MIT-licensed (Copyright (c) 2016 OpenAI, Copyright (c) 2022 Farama Foundation); the header comment of
`mountain_car.h` keeps that notice.
The directory has the same layout as the include tree of rl-tools, so it is added as a second include path
(`rl_tools_iface` in the top-level `CMakeLists.txt` does it). Its headers include rl-tools through `<rl_tools/…>`.

## References

* M. Towers et al. *Gymnasium: A Standardized Interface for Reinforcement Learning Environments.* arXiv:2407.17032, 2024.
  Source of the Mountain Car environments translated in `rl_tools_overlay/`.
* A. W. Moore. *Efficient Memory-based Learning for Robot Control.* PhD thesis, University of Cambridge, 1990.
  Origin of the Mountain Car task.
* J. Eschmann, D. Albani, G. Loianno. *RLtools: A Fast, Portable Deep Reinforcement Learning Library for Continuous Control.*
  Journal of Machine Learning Research 25(301):1–19, 2024. The library of the other environments (`rl-tools/`).
