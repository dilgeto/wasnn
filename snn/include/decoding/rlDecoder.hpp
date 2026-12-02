// include/decoding/rl_decoder.hpp
#ifndef RL_DECODER_HPP
#define RL_DECODER_HPP

#include <vector>

// Decoder to convert output spikes into actions
class RLDecoder {
public:
    enum class DecodingType {
        SPIKE_COUNT,       // Count spikes — the neuron with the most spikes wins
        FIRST_SPIKE,       // The neuron that fired first wins / latency → continuous value
        RATE,              // Average frequency → continuous value
        WINNER_TAKES_ALL,  // Rate normalised per window (argmax per neuron)
        VOTING,            // Window divided into sub-windows; winner per sub-window accumulates votes
        GROUP_SPIKE_COUNT  // Sums spikes of groups of neurons per action, the group with the most wins
    };

private:
    DecodingType type;
    double window_duration;  // Observation window in ms
    int vote_windows;        // Number of sub-windows for VOTING
    int neurons_per_group;   // Neurons per group for GROUP_SPIKE_COUNT

public:
    RLDecoder(DecodingType type = DecodingType::WINNER_TAKES_ALL,
              double window_duration = 50.0,
              int vote_windows = 5,
              int neurons_per_group = 20);

    // Decode to a discrete action (e.g., up, down, left, right)
    int decodeDiscreteAction(const std::vector<std::vector<double>>& output_spikes) const;

    // Decode to a discrete action grouping neurons (GROUP_SPIKE_COUNT)
    // neurons_per_group neurons per action; the group with the most total spikes wins
    int decodeGroupedAction(
        const std::vector<std::vector<double>>& output_spikes,
        int neurons_per_group) const;

    // Decode to a continuous action (e.g., torque, velocity)
    double decodeContinuousAction(const std::vector<double>& spike_times) const;

    // Decode a continuous action normalised to [-1, 1].
    // max_spikes: number of spikes that corresponds to the maximum action (+1).
    double decodeContinuousAction(const std::vector<double>& spike_times, double max_spikes) const;

    // Decode multiple continuous outputs
    std::vector<double> decodeContinuousActions(
        const std::vector<std::vector<double>>& output_spikes) const;

    void setType(DecodingType t) { type = t; }
    void setWindowDuration(double duration) { window_duration = duration; }
    void setVoteWindows(int n) { vote_windows = n; }
    void setNeuronsPerGroup(int n) { neurons_per_group = n; }
    int getNeuronsPerGroup() const { return neurons_per_group; }
};

#endif