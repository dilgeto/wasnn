// include/encoding/rl_encoder.hpp
#ifndef RL_ENCODER_HPP
#define RL_ENCODER_HPP

#include "encoder.hpp"
#include <cstddef>
#include <utility>

// Encoder optimised for Reinforcement Learning
// Deterministic and fast, designed for continuous observations
class RLEncoder : public Encoder {
public:
    enum class EncodingType {
        POPULATION, // Multiple neurons per feature with Gaussian receptive fields
        RATE,       // Constant frequency (deterministic)
        TEMPORAL,   // Timing-based: one spike per feature, time ∝ (1 - value)
        SMALL,      // 2 neurons per feature: direct current ∝ |value|×weight,
                    // negative neuron active if value<0, positive if value≥0
        LARGE,      // N neurons per feature (neurons_per_var): direct current to the
                    // neuron of the active interval → multiple spikes from the Izhikevich dynamics
        INTERVAL    // N neurons per feature: spike trains at rate max_rate (pre-computed)
    };

private:
    EncodingType type;
    double max_rate;
    size_t population_size;   // For POPULATION coding
    size_t neurons_per_var;   // For INTERVAL coding (neurons per variable)

public:
    RLEncoder(EncodingType type = EncodingType::POPULATION,
              double max_rate = 100.0,
              size_t population_size = 5,
              size_t neurons_per_var = 20);

    // Basic encoding (for a single feature, RATE/TEMPORAL types)
    std::vector<double> encode(double value, double duration, double dt) const override;

    // Encode the complete observation of the environment (RATE/TEMPORAL/POPULATION)
    std::vector<std::vector<double>> encodeObservation(
        const std::vector<double>& observation,
        double duration,
        double dt) const;

    // Encode with population coding (multiple neurons per feature with Gaussian RFs)
    std::vector<std::vector<double>> encodePopulation(
        double value,
        double duration,
        double dt) const;

    // --- SMALL ---
    // Direct translation of the encoding of ANNarchy-NEAT (bastianloyola).
    // 2 neurons per feature: [negative, positive].
    // Returns the current to inject into each neuron via setInputCurrents():
    //   value < 0  →  {|value|×weight,        0}
    //   value ≥ 0  →  {0,              value×weight}
    // Unlike SIGN_MAGNITUDE (rate coding), no spike
    // trains are generated here: the current is passed directly to the neuron's dynamics.
    std::pair<double, double> encodeSmall(double value, double weight = 1.0) const;

    // Encodes the complete observation with SMALL (2×N currents).
    // Result: [I_neg_0, I_pos_0, I_neg_1, I_pos_1, ...]
    // Use with Network::setInputCurrents() at each simulation step.
    std::vector<double> encodeObservationSmall(
        const std::vector<double>& observation,
        double weight = 1.0) const;

    // --- LARGE ---
    // Translation of cartpole2/cartpole3 of ANNarchy-NEAT (bastianloyola).
    // neurons_per_var neurons per feature; the range [low, high] is divided into
    // neurons_per_var uniform intervals. Only the neuron of the active interval
    // receives direct current (current_val), the rest receive 0.
    // The neuron fires multiple times naturally (Izhikevich dynamics),
    // unlike INTERVAL, which pre-computes spike trains at a fixed rate.
    // Use the result with Network::setInputCurrents() at each simulation step.
    std::vector<double> encodeLarge(
        double value,
        double low, double high,
        double current_val = 20.0) const;

    // Encodes the complete observation with LARGE (neurons_per_var × N currents).
    std::vector<double> encodeObservationLarge(
        const std::vector<double>& observation,
        const std::vector<std::pair<double, double>>& limits,
        double current_val = 20.0) const;

    // --- INTERVAL ---
    // N neurons per feature with spike trains pre-computed at rate max_rate.
    // Only the neuron of the active interval fires; the intervals are uniform in [low, high].
    std::vector<std::vector<double>> encodeInterval(
        double value,
        double duration,
        double dt,
        double low,
        double high) const;

    // Encodes the complete observation with INTERVAL (neurons_per_var × N spike trains).
    std::vector<std::vector<double>> encodeObservationInterval(
        const std::vector<double>& observation,
        const std::vector<std::pair<double,double>>& limits,
        double duration,
        double dt) const;

    void setType(EncodingType t) { type = t; }
    void setPopulationSize(size_t size) { population_size = size; }
    void setNeuronsPerVar(size_t n) { neurons_per_var = n; }
    size_t getNeuronsPerVar() const { return neurons_per_var; }
};

#endif