# snn — spiking-network simulator

A small C++17 simulator of networks of **Izhikevich neurons**, together with the spike encoders and decoders
used to connect it to reinforcement-learning environments. `wann_snn/` evolves the topologies that this
simulator runs.

```
snn/
  include/{core,encoding,decoding}/    headers
  src/{core,encoding,decoding}/        implementation
  tests/                               Catch2 unit tests
  scripts/                             plots of single-neuron behaviour (firing patterns, current injection)
```

## Components

| Part | Files | What it does |
|---|---|---|
| Neurons | `core/neuron.hpp` | `IzhikevichNeuron`: the Izhikevich neuron as defined in [ANNarchy](https://github.com/ANNarchy/ANNarchy) (Vitay et al., 2015), ported from the `IZHIKEVICH` neuron of ANNarchy-NEAT (conductances `g_exc`/`g_inh` with exponential decay, `i_offset`, `noise`); 25 neuron types, the firing patterns of Izhikevich (2004, *Which model to use for cortical spiking neurons?*); `NeuronType` selects the `(a, b, c, d)` parameters |
| Synapses and network | `core/synapse.hpp`, `core/network.hpp` | conductance-based synapses (AMPA/GABA-like decay), per-synapse weights, fixed time step |
| Engine | `core/simulator.hpp` | drives a network for a given duration and collects spikes |
| Encoders | `encoding/` | observation → input spikes: Poisson, rate and time-to-first-spike encoders, and `RLEncoder` (deterministic and fast, for continuous observations: population, rate, temporal, `small` = 2 neurons per variable, `large` = N neurons per variable, interval) |
| Decoders | `decoding/` | `RLDecoder`: output spikes → action by spike count, first spike (latency), rate, winner-take-all, voting over sub-windows, or group spike count |

The environments themselves are not part of the simulator: `wann_snn/` couples it to
[rl-tools](../third_party/README.md) environments. The names used in the configuration files
(`snn_encoder`: `current`, `poisson`, `rate`, `ttfs`, `ttfs_log`, `small`, `large`; `snn_decoder`: `spike_count`, `rate`,
`first_spike`, `voting`, `rate_argmax`, `population_vector`) are described in [`p/README.md`](../p/README.md).

## Build and test

The simulator is built by the top-level CMake (`make build` at the repository root). It produces three static
libraries, `snn_core`, `snn_encoding` and `snn_engine`, plus two optional demos that need
[CLI11](https://github.com/CLIUtils/CLI11):

* `build/snn_simulator` — parallel-simulation demo of a population (duration, time step, shared weight, population size as options)
* `build/snn_current_injection` — injects a constant current into one neuron of each of the six classical types and writes the traces
  (`scripts/plot_current_injection.py` and `scripts/plot_firing_patterns_paper.py` draw the firing-pattern figure from them)
* `build/snn_tests` — unit tests (needs Catch2 ≥ 3; run with `make test`)

The simulator is compiled with `-O3 -march=native` in Release mode (its original flags). The library target
flags are scoped to this directory and do not affect `wann_snn/` or `wann_ann/`.

**Known test failure.** `snn_tests` case *"FS: no significant frequency adaptation"* (fast-spiking neuron
shows no significant spike-frequency adaptation) fails. It fails identically in the simulator's original,
pre-built test binaries, so it predates this repository; the rest of the suite (19 of 20 cases) passes.

## References

* **Neuron model.** `IzhikevichNeuron` ports the Izhikevich neuron of ANNarchy, through the `IZHIKEVICH`
  neuron of ANNarchy-NEAT (bastianloyola), which is also the source of the `small` and `large` encoders of
  `RLEncoder`. The differences from that neuron are listed in the comment above the class in
  `include/core/neuron.hpp`.
  - J. Vitay, H. Ü. Dinkelbach, F. H. Hamker. *ANNarchy: a code generation approach to neural simulations on
    parallel hardware.* Frontiers in Neuroinformatics 9:19, 2015. doi:[10.3389/fninf.2015.00019](https://doi.org/10.3389/fninf.2015.00019)
* **Neuron dynamics and firing patterns.**
  - E. M. Izhikevich. *Simple model of spiking neurons.* IEEE Transactions on Neural Networks 14(6):1569–1572, 2003.
  - E. M. Izhikevich. *Which model to use for cortical spiking neurons?* IEEE Transactions on Neural Networks
    15(5):1063–1070, 2004.
