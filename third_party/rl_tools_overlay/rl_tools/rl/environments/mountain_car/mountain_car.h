#include <rl_tools/version.h>
#if (defined(RL_TOOLS_DISABLE_INCLUDE_GUARDS) || !defined(RL_TOOLS_RL_ENVIRONMENTS_MOUNTAIN_CAR_MOUNTAIN_CAR_H)) && (RL_TOOLS_USE_THIS_VERSION == 1)
#pragma once
#define RL_TOOLS_RL_ENVIRONMENTS_MOUNTAIN_CAR_MOUNTAIN_CAR_H

#include <rl_tools/math/operations_generic.h>
#include <rl_tools/rl/environments/environments.h>

// Mountain Car for rl-tools: a C++ translation of the Python Mountain Car environments of
// Gymnasium (classic_control), rewritten in the format of the rl-tools environments
// (Specification / State / Parameters structs plus the free functions of operations_generic.h).
//
// Source (Gymnasium, Farama Foundation; MIT License,
// Copyright (c) 2016 OpenAI, Copyright (c) 2022 Farama Foundation):
//   * MountainCarContinuous-v0 — DefaultParameters below, and the step/reward/termination code:
//     https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/classic_control/continuous_mountain_car.py
//   * MountainCar-v0 (discrete actions) — obtained with a different PARAMETERS struct
//     (power 0.001, goal 0.5, no action cost, no goal bonus; the -1 per step reward and
//     the 200-step limit are applied by the caller). Used by wann_snn/src/SnnDiscMCTask.cpp,
//     wann_ann/src/AnnDiscMCTask.cpp and sg/csrc/rlt_envs.cpp:
//     https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/classic_control/mountain_car.py
// The task itself is due to A. W. Moore, "Efficient Memory-based Learning for Robot Control",
// PhD thesis, University of Cambridge, 1990.
//
// Differences from the Python code: the scalar type is the template parameter T (double in this
// repository, float32 in Gymnasium); the gravity constant 0.0025 is hard-coded in step(); no
// rendering; the time limit is not part of the environment.
// See third_party/README.md for the references.

RL_TOOLS_NAMESPACE_WRAPPER_START
namespace rl_tools::rl::environments::mountain_car {

    template <typename T>
    struct DefaultParameters {
        static constexpr T min_action    = -1;
        static constexpr T max_action    =  1;
        static constexpr T min_position  = -1.2;
        static constexpr T max_position  =  0.6;
        static constexpr T max_speed     =  0.07;
        static constexpr T power         =  0.0015;
        static constexpr T goal_position =  0.45;
        static constexpr T goal_velocity =  0;
        static constexpr T action_cost   =  0.1;
        static constexpr T goal_reward   =  100;
        static constexpr T initial_position_min = -0.6;
        static constexpr T initial_position_max = -0.4;
    };

    template <typename T_T, typename T_TI, typename T_PARAMETERS = DefaultParameters<T_T>>
    struct Specification {
        using T          = T_T;
        using TI         = T_TI;
        using PARAMETERS = T_PARAMETERS;
    };

    template <typename T, typename TI>
    struct State {
        static constexpr TI DIM = 2;
        T position;
        T velocity;
    };

    template <typename TI>
    struct Observation {
        static constexpr TI DIM = 2;
    };

} // namespace mountain_car
RL_TOOLS_NAMESPACE_WRAPPER_END

RL_TOOLS_NAMESPACE_WRAPPER_START
namespace rl_tools::rl::environments {

    template <typename T_SPEC>
    struct MountainCarContinuous : Environment<typename T_SPEC::T, typename T_SPEC::TI> {
        using SPEC       = T_SPEC;
        using T          = typename SPEC::T;
        using TI         = typename SPEC::TI;
        using State      = mountain_car::State<T, TI>;
        using Parameters = typename SPEC::PARAMETERS;
        using Observation          = mountain_car::Observation<TI>;
        using ObservationPrivileged = Observation;
        static constexpr TI N_AGENTS         = 1;
        static constexpr TI ACTION_DIM       = 1;
        static constexpr TI EPISODE_STEP_LIMIT = 999;
    };

} // namespace rl_tools::rl::environments
RL_TOOLS_NAMESPACE_WRAPPER_END

#endif
