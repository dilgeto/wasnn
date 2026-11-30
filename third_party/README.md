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
rl-tools; it was written for this project, in the style of the other rl-tools environments (its default parameters
are those of the continuous `MountainCarContinuous`). The discrete task used here overrides them with Gymnasium
`MountainCar-v0` values (force 0.001, goal at 0.5, 200 steps; see `wann_snn/src/SnnDiscMCTask.cpp` and `sg/csrc/rlt_envs.cpp`).
The directory has the same layout as the include tree of rl-tools, so it is added as a second include path
(`rl_tools_iface` in the top-level `CMakeLists.txt` does it). Its headers include rl-tools through `<rl_tools/…>`.
