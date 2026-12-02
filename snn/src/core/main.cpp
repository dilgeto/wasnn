#include <CLI/CLI.hpp>
#include <iostream>
#include <chrono>
#include <omp.h>
#include "../../include/core/network.hpp"
#include "../../include/core/simulator.hpp"

static Network* buildBaseNetwork(double dt) {
    Network* net = new Network(dt);
    int in1 = net->addInputNeuron(NeuronType::REGULAR_SPIKING);
    int in2 = net->addInputNeuron(NeuronType::REGULAR_SPIKING);
    int h1  = net->addHiddenNeuron(NeuronType::REGULAR_SPIKING);
    int h2  = net->addHiddenNeuron(NeuronType::REGULAR_SPIKING);
    int out = net->addOutputNeuron(NeuronType::REGULAR_SPIKING);
    net->addSynapse(in1, h1);
    net->addSynapse(in1, h2);
    net->addSynapse(in2, h1);
    net->addSynapse(in2, h2);
    net->addSynapse(h1,  out);
    net->addSynapse(h2,  out);
    return net;
}

int main(int argc, char** argv) {
    CLI::App app{"SNN parallel simulation demo"};

    double duration   = 100.0;
    double dt         = 1.0;
    double weight     = 20.0;
    int    pop_size   = 8;

    app.add_option("-t,--duration", duration,  "Simulation duration (ms)")->check(CLI::PositiveNumber);
    app.add_option("-d,--timestep", dt,         "Timestep (ms)")->check(CLI::PositiveNumber);
    app.add_option("-w,--weight",   weight,     "Shared weight")->check(CLI::Number);
    app.add_option("-p,--pop",      pop_size,   "Population size")->check(CLI::PositiveNumber);

    CLI11_PARSE(app, argc, argv);

    // ── Build population ───────────────────────────────────────────────────
    SimulationConfig cfg;
    cfg.dt                  = dt;
    cfg.evaluation_duration = duration;

    Simulator sim(cfg);

    // Base network: the same for all; each clone is independent
    Network* base = buildBaseNetwork(dt);
    sim.addNetwork(base, /*take_ownership=*/true);

    for (int i = 1; i < pop_size; i++)
        sim.cloneNetwork(0);

    // Apply a different mutation to each individual so they are not identical
    for (int i = 0; i < pop_size; i++) {
        Individual ind = sim.getIndividual(i);
        // Alternate hidden neuron type according to the index
        NeuronType t = (i % 2 == 0) ? NeuronType::FAST_SPIKING
                                     : NeuronType::CHATTERING;
        ind.changeActivation(2, t);   // hidden neuron h1
    }

    std::cout << "Population: " << sim.getNetworkCount() << " networks\n";
    std::cout << "OpenMP threads available: " << omp_get_max_threads() << "\n\n";

    std::vector<double> inputs = {10.0, 10.0};

    // ── Sequential evaluation (reference) ──────────────────────────────────
    auto t0 = std::chrono::high_resolution_clock::now();

    std::vector<SimulationResult> seq_results(pop_size);
    for (int i = 0; i < pop_size; i++)
        seq_results[i] = sim.simulate(i, inputs, weight, duration);

    double seq_ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t0).count();

    // ── Parallel evaluation ────────────────────────────────────────────────
    sim.resetAll();

    auto t1 = std::chrono::high_resolution_clock::now();

    auto par_results = sim.simulateAll(inputs, weight, duration);

    double par_ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t1).count();

    // ── Results ────────────────────────────────────────────────────────────────
    std::cout << "Red | Spikes (seq) | Spikes (par)\n";
    std::cout << "----+-------------+-------------\n";
    for (int i = 0; i < pop_size; i++) {
        std::cout << "  " << i
                  << " |     " << static_cast<int>(seq_results[i].total_spikes)
                  << "       |     " << static_cast<int>(par_results[i].total_spikes)
                  << "\n";
    }

    std::cout << "\nSequential time: " << seq_ms << " ms\n";
    std::cout << "Parallel time:     " << par_ms << " ms\n";
    std::cout << "Speedup:           " << seq_ms / par_ms << "x\n";

    return 0;
}
