#include <rl_tools/version.h>
#if (defined(RL_TOOLS_DISABLE_INCLUDE_GUARDS) || !defined(RL_TOOLS_RL_ENVIRONMENTS_MOUNTAIN_CAR_OPERATIONS_GENERIC_H)) && (RL_TOOLS_USE_THIS_VERSION == 1)
#pragma once
#define RL_TOOLS_RL_ENVIRONMENTS_MOUNTAIN_CAR_OPERATIONS_GENERIC_H

#include "mountain_car.h"
#include <rl_tools/rl/environments/operations_generic.h>

// C++ translation of Gymnasium's Mountain Car (classic_control, MIT License): see the header
// comment of mountain_car.h for the sources, the license and the differences.
// https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/classic_control/continuous_mountain_car.py
// https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/classic_control/mountain_car.py

RL_TOOLS_NAMESPACE_WRAPPER_START
namespace rl_tools::rl::environments::mountain_car {
    template <typename T>
    RL_TOOLS_FUNCTION_PLACEMENT T clip(T x, T min, T max) {
        return x < min ? min : (x > max ? max : x);
    }
}
RL_TOOLS_NAMESPACE_WRAPPER_END

RL_TOOLS_NAMESPACE_WRAPPER_START
namespace rl_tools {

    template <typename DEVICE, typename SPEC>
    RL_TOOLS_FUNCTION_PLACEMENT void malloc(DEVICE& device, const rl::environments::MountainCarContinuous<SPEC>& env) { }

    template <typename DEVICE, typename SPEC>
    RL_TOOLS_FUNCTION_PLACEMENT void free(DEVICE& device, const rl::environments::MountainCarContinuous<SPEC>& env) { }

    template <typename DEVICE, typename SPEC>
    RL_TOOLS_FUNCTION_PLACEMENT void init(DEVICE& device, const rl::environments::MountainCarContinuous<SPEC>& env) { }

    template <typename DEVICE, typename SPEC, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT void sample_initial_parameters(DEVICE& device, const rl::environments::MountainCarContinuous<SPEC>& env, typename rl::environments::MountainCarContinuous<SPEC>::Parameters& parameters, RNG& rng) { }

    template <typename DEVICE, typename SPEC>
    RL_TOOLS_FUNCTION_PLACEMENT void initial_parameters(DEVICE& device, const rl::environments::MountainCarContinuous<SPEC>& env, typename rl::environments::MountainCarContinuous<SPEC>::Parameters& parameters) { }

    template <typename DEVICE, typename SPEC>
    RL_TOOLS_FUNCTION_PLACEMENT void initial_state(DEVICE& device, const rl::environments::MountainCarContinuous<SPEC>& env, typename rl::environments::MountainCarContinuous<SPEC>::Parameters& parameters, typename rl::environments::MountainCarContinuous<SPEC>::State& state) {
        state.position = -0.5;
        state.velocity =  0;
    }

    template <typename DEVICE, typename SPEC, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT void sample_initial_state(DEVICE& device, const rl::environments::MountainCarContinuous<SPEC>& env, typename rl::environments::MountainCarContinuous<SPEC>::Parameters& parameters, typename rl::environments::MountainCarContinuous<SPEC>::State& state, RNG& rng) {
        state.position = random::uniform_real_distribution(typename DEVICE::SPEC::RANDOM(),
            SPEC::PARAMETERS::initial_position_min,
            SPEC::PARAMETERS::initial_position_max,
            rng);
        state.velocity = 0;
    }

    template <typename DEVICE, typename SPEC, typename ACTION_SPEC, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT typename SPEC::T step(DEVICE& device, const rl::environments::MountainCarContinuous<SPEC>& env, typename rl::environments::MountainCarContinuous<SPEC>::Parameters& parameters, const typename rl::environments::MountainCarContinuous<SPEC>::State& state, const Matrix<ACTION_SPEC>& action, typename rl::environments::MountainCarContinuous<SPEC>::State& next_state, RNG& rng) {
        static_assert(ACTION_SPEC::ROWS == 1);
        static_assert(ACTION_SPEC::COLS == 1);
        using namespace rl::environments::mountain_car;
        using T      = typename SPEC::T;
        using PARAMS = typename SPEC::PARAMETERS;

        // Same update as Gymnasium's step(): v += force*power - 0.0025*cos(3x), clip v, x += v, clip x.
        T force    = clip(get(action, 0, 0), PARAMS::min_action, PARAMS::max_action);
        T velocity = state.velocity + force * PARAMS::power - (T)0.0025 * math::cos(device.math, (T)3 * state.position);
        velocity   = clip(velocity, -PARAMS::max_speed, PARAMS::max_speed);
        T position = state.position + velocity;
        position   = clip(position, PARAMS::min_position, PARAMS::max_position);

        // Inelastic wall at min_position
        if (position == PARAMS::min_position && velocity < 0) {
            velocity = 0;
        }

        next_state.position = position;
        next_state.velocity = velocity;
        return (T)1; // discrete time step
    }

    template <typename DEVICE, typename SPEC, typename ACTION_SPEC, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT typename SPEC::T reward(DEVICE& device, const rl::environments::MountainCarContinuous<SPEC>& env, typename rl::environments::MountainCarContinuous<SPEC>::Parameters& parameters, const typename rl::environments::MountainCarContinuous<SPEC>::State& state, const Matrix<ACTION_SPEC>& action, const typename rl::environments::MountainCarContinuous<SPEC>::State& next_state, RNG& rng) {
        using T      = typename SPEC::T;
        using PARAMS = typename SPEC::PARAMETERS;

        T a      = get(action, 0, 0);
        T r      = -PARAMS::action_cost * a * a;
        bool reached = next_state.position >= PARAMS::goal_position && next_state.velocity >= PARAMS::goal_velocity;
        if (reached) {
            r += PARAMS::goal_reward;
        }
        return r;
    }

    template <typename DEVICE, typename SPEC, typename OBS_TYPE_SPEC, typename OBS_SPEC, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT void observe(DEVICE& device, const rl::environments::MountainCarContinuous<SPEC>& env, const typename rl::environments::MountainCarContinuous<SPEC>::Parameters& parameters, const typename rl::environments::MountainCarContinuous<SPEC>::State& state, const rl::environments::mountain_car::Observation<OBS_TYPE_SPEC>&, Matrix<OBS_SPEC>& observation, RNG& rng) {
        static_assert(OBS_SPEC::ROWS == 1);
        static_assert(OBS_SPEC::COLS == 2);
        set(observation, 0, 0, state.position);
        set(observation, 0, 1, state.velocity);
    }

    template <typename DEVICE, typename SPEC, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT bool terminated(DEVICE& device, const rl::environments::MountainCarContinuous<SPEC>& env, typename rl::environments::MountainCarContinuous<SPEC>::Parameters& parameters, const typename rl::environments::MountainCarContinuous<SPEC>::State& state, RNG& rng) {
        using PARAMS = typename SPEC::PARAMETERS;
        return state.position >= PARAMS::goal_position && state.velocity >= PARAMS::goal_velocity;
    }

    template <typename DEVICE, typename SPEC>
    RL_TOOLS_FUNCTION_PLACEMENT typename SPEC::T abs_diff(DEVICE& device, const rl::environments::mountain_car::State<typename SPEC::T, typename SPEC::TI>& s1, const rl::environments::mountain_car::State<typename SPEC::T, typename SPEC::TI>& s2) {
        using T = typename SPEC::T;
        T acc = 0;
        acc += math::abs(device.math, s1.position - s2.position);
        acc += math::abs(device.math, s1.velocity - s2.velocity);
        return acc;
    }

} // namespace rl_tools
RL_TOOLS_NAMESPACE_WRAPPER_END

#endif
