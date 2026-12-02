#include <rl_tools/version.h>
#if (defined(RL_TOOLS_DISABLE_INCLUDE_GUARDS) || !defined(RL_TOOLS_RL_ENVIRONMENTS_MOUNTAIN_CAR_OPERATIONS_CPU_H)) && (RL_TOOLS_USE_THIS_VERSION == 1)
#pragma once
#define RL_TOOLS_RL_ENVIRONMENTS_MOUNTAIN_CAR_OPERATIONS_CPU_H

#include "mountain_car.h"
#include "operations_generic.h"

#include <string>

RL_TOOLS_NAMESPACE_WRAPPER_START
namespace rl_tools {

    template <typename DEVICE, typename SPEC>
    std::string json(DEVICE&, rl::environments::MountainCarContinuous<SPEC>& env) {
        return "{}";
    }

    template <typename DEVICE, typename SPEC>
    std::string json(DEVICE&, rl::environments::MountainCarContinuous<SPEC>& env, typename rl::environments::MountainCarContinuous<SPEC>::Parameters& parameters) {
        return "{}";
    }

    template <typename DEVICE, typename SPEC>
    std::string json(DEVICE&, rl::environments::MountainCarContinuous<SPEC>& env, typename rl::environments::MountainCarContinuous<SPEC>::Parameters& parameters, typename rl::environments::MountainCarContinuous<SPEC>::State& state) {
        std::string out = "{";
        out += "\"position\":" + std::to_string(state.position) + ",";
        out += "\"velocity\":" + std::to_string(state.velocity);
        out += "}";
        return out;
    }

    template <typename DEVICE, typename SPEC>
    std::string get_description(DEVICE& device, rl::environments::MountainCarContinuous<SPEC>& env) {
        return "C++ translation (rl-tools format) of Gymnasium MountainCarContinuous-v0 / MountainCar-v0 (MIT).";
    }

} // namespace rl_tools
RL_TOOLS_NAMESPACE_WRAPPER_END

#endif
