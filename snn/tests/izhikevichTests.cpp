#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <algorithm>
#include <numeric>
#include <vector>
#include "core/neuron.hpp"

// Simulates a neuron with constant offset current (as in Izhikevich's paper).
// Returns the spike times in ms.
static std::vector<double> simulate(NeuronType type, double i_offset,
                                    double duration, double dt = 1.0) {
    IzhikevichNeuron neuron(type, i_offset);
    std::vector<double> spike_times;
    for (double t = 0; t < duration; t += dt) {
        neuron.step(dt);
        if (neuron.hasSpiked()) spike_times.push_back(t);
    }
    return spike_times;
}

// Computes the inter-spike intervals (ISI) from the spike times.
static std::vector<double> computeISIs(const std::vector<double>& spikes) {
    std::vector<double> isis;
    isis.reserve(spikes.size());
    for (size_t i = 1; i < spikes.size(); i++)
        isis.push_back(spikes[i] - spikes[i - 1]);
    return isis;
}

// ─── 1. Tonic firing ──────────────────────────────────────────────────────────

TEST_CASE("RS: tonic firing with sufficient current") {
    auto spikes = simulate(NeuronType::REGULAR_SPIKING, 10.0, 500.0);
    REQUIRE(spikes.size() >= 5);
}

TEST_CASE("FS: tonic firing with sufficient current") {
    auto spikes = simulate(NeuronType::FAST_SPIKING, 10.0, 500.0);
    REQUIRE(spikes.size() >= 5);
}

TEST_CASE("IB: firing with sufficient current") {
    auto spikes = simulate(NeuronType::INTRINSICALLY_BURSTING, 10.0, 500.0);
    REQUIRE(spikes.size() >= 5);
}

TEST_CASE("CH: firing with sufficient current") {
    auto spikes = simulate(NeuronType::CHATTERING, 10.0, 500.0);
    REQUIRE(spikes.size() >= 5);
}

// ─── 2. Silence without current ───────────────────────────────────────────────

TEST_CASE("RS: no spikes without current") {
    auto spikes = simulate(NeuronType::REGULAR_SPIKING, 0.0, 500.0);
    REQUIRE(spikes.empty());
}

TEST_CASE("FS: no spikes without current") {
    auto spikes = simulate(NeuronType::FAST_SPIKING, 0.0, 500.0);
    REQUIRE(spikes.empty());
}

// ─── 3. Frequency adaptation in RS ───────────────────────────────────────────
// The parameter d=8 (high) increases u after each spike, reducing the firing rate.
// → The ISIs must grow over time (last ISI > first ISI).

TEST_CASE("RS: frequency adaptation (increasing ISIs)") {
    auto spikes = simulate(NeuronType::REGULAR_SPIKING, 10.0, 1000.0);
    REQUIRE(spikes.size() >= 6);

    auto isis = computeISIs(spikes);

    // Compare the mean of the first 3 ISIs with the last 3
    double early_mean = (isis[0] + isis[1] + isis[2]) / 3.0;
    double late_mean  = (isis[isis.size()-3] + isis[isis.size()-2] + isis[isis.size()-1]) / 3.0;

    INFO("ISI early mean: " << early_mean << " ms, late mean: " << late_mean << " ms");
    REQUIRE(late_mean > early_mean);
}

// ─── 4. No adaptation in FS ──────────────────────────────────────────────────
// FS: a=0.1 (fast recovery), d=2 (little adaptation per spike).
// → The ISIs must stay stable: ratio last/first < 1.5

TEST_CASE("FS: no significant frequency adaptation") {
    auto spikes = simulate(NeuronType::FAST_SPIKING, 10.0, 1000.0);
    REQUIRE(spikes.size() >= 10);

    auto isis = computeISIs(spikes);
    double ratio = isis.back() / isis.front();

    INFO("ISI ratio (last/first): " << ratio);
    REQUIRE(ratio < 1.5);
}

// ─── 5. FS fires faster than RS ──────────────────────────────────────────────
// FS has a=0.1 and d=2 vs RS a=0.02 and d=8 → higher sustained firing rate.

TEST_CASE("FS fires faster than RS with the same current") {
    auto rs_spikes = simulate(NeuronType::REGULAR_SPIKING, 10.0, 500.0);
    auto fs_spikes = simulate(NeuronType::FAST_SPIKING,    10.0, 500.0);

    INFO("RS spikes: " << rs_spikes.size() << ", FS spikes: " << fs_spikes.size());
    REQUIRE(fs_spikes.size() > rs_spikes.size());
}

// ─── 6. IB: initial burst ────────────────────────────────────────────────────
// IB: c=-55 → the voltage resets higher after each spike, which causes
// the first spikes of the episode to be very close to each other (burst).
// → At least one of the first ISIs must be very short (< 10 ms).

TEST_CASE("IB: initial burst with short ISIs") {
    auto spikes = simulate(NeuronType::INTRINSICALLY_BURSTING, 10.0, 500.0);
    REQUIRE(spikes.size() >= 4);

    auto isis = computeISIs(spikes);

    // Look for at least one very short ISI in the first 5 intervals
    size_t n = std::min(isis.size(), size_t(5));
    double min_early_isi = *std::min_element(isis.begin(), isis.begin() + n);

    INFO("Minimum early ISI: " << min_early_isi << " ms");
    REQUIRE(min_early_isi < 10.0);
}

// ─── 7. CH: rhythmic bursting ────────────────────────────────────────────────
// CH: c=-50 → even higher reset → rhythmic bursts.
// The pattern alternates intra-burst (short) and inter-burst (long) ISIs.
// → The ratio between the maximum and the minimum ISI must be high (bimodal distribution).

TEST_CASE("CH: rhythmic bursting (bimodal ISIs)") {
    auto spikes = simulate(NeuronType::CHATTERING, 10.0, 1000.0);
    REQUIRE(spikes.size() >= 8);

    auto isis = computeISIs(spikes);
    double min_isi = *std::min_element(isis.begin(), isis.end());
    double max_isi = *std::max_element(isis.begin(), isis.end());

    INFO("ISI min: " << min_isi << " ms, max: " << max_isi << " ms, ratio: " << max_isi / min_isi);
    REQUIRE(max_isi / min_isi > 3.0);
}

// ─── 8. IB: adaptation towards tonic firing ──────────────────────────────────
// After the initial burst, IB settles into regular tonic firing.
// → The late ISIs must be larger than the first ones (burst → tonic).

TEST_CASE("IB: transition from initial burst to tonic firing") {
    auto spikes = simulate(NeuronType::INTRINSICALLY_BURSTING, 10.0, 1000.0);
    REQUIRE(spikes.size() >= 8);

    auto isis = computeISIs(spikes);

    double early_min = *std::min_element(isis.begin(), isis.begin() + 3);
    double late_mean = (isis[isis.size()-3] + isis[isis.size()-2] + isis[isis.size()-1]) / 3.0;

    INFO("ISI early min: " << early_min << " ms, late mean: " << late_mean << " ms");
    REQUIRE(late_mean > early_min * 2.0);
}

// ─── 9. Consistency of setNeuronType ─────────────────────────────────────────
// Changing the type on the fly must produce the same behaviour
// as building directly with that type.

TEST_CASE("setNeuronType: behaviour equivalent to the constructor") {
    // RS → FS on the fly
    IzhikevichNeuron n1(NeuronType::FAST_SPIKING, 10.0);
    IzhikevichNeuron n2(NeuronType::REGULAR_SPIKING, 10.0);
    n2.setNeuronType(NeuronType::FAST_SPIKING);
    n2.setIOffset(10.0);

    // Both neurons must produce the same spike sequence
    std::vector<bool> spikes1, spikes2;
    for (int i = 0; i < 200; i++) {
        n1.step(1.0);
        n2.step(1.0);
        spikes1.push_back(n1.hasSpiked());
        spikes2.push_back(n2.hasSpiked());
    }
    REQUIRE(spikes1 == spikes2);
}
