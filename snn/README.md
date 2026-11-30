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
| Neurons | `core/neuron.hpp` | `IzhikevichNeuron`: 25 neuron types, the firing patterns of Izhikevich (2004, *Which model to use for cortical spiking neurons?*); `NeuronType` selects the `(a, b, c, d)` parameters |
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

**Known test failure.** `snn_tests` case *"FS: sin adaptación significativa de frecuencia"* (fast-spiking neuron
shows no significant spike-frequency adaptation) fails. It fails identically in the simulator's original,
pre-built test binaries, so it predates this repository; the rest of the suite (19 of 20 cases) passes.
