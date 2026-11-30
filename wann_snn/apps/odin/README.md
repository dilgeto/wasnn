# ODIN — export and on-chip evaluation

[ODIN](../../hw/README.md) is the neuromorphic spiking core (Izhikevich neurons, 3-bit synapses, up to 256 neurons)
implemented on an FPGA (ZCU104 / PYNQ). These tools take an already evolved Racing Car network to it. Nothing is
trained on the chip.

| Tool | Where it runs | What it does |
|---|---|---|
| `wann_car_odin_export` | any x86 machine | converts an evolved network (`.out` + `.wi`) to a JSON configuration for the core |
| `odin_bootstrap.py` | the board, **once per power cycle** | loads the overlay and configures the GPIO (PYNQ) |
| `wann_car_odin_eval` | the board only (`-DWASNN_ODIN_HW=ON`, `/dev/mem`, `sudo`) | runs Racing Car episodes on the real chip |
| `wann_snn/scripts/bootstrap_compare_car_odin_{auto,manual}.py` | the board | same statistics as the software bootstrap, but the SNN episodes come from the chip |

**Read [`../../hw/README.md`](../../hw/README.md) before touching the hardware**: running `wann_car_odin_eval` without
the overlay loaded can freeze the whole board (SSH included) and only a physical power cycle recovers it.

## Export — `wann_car_odin_export`

```bash
./build/wann_car_odin_export [-f net.out] [-d config.json] [-w weight_index] [-k run_key] [-o out.json] [--thr 0-7]
```

| Flag | Meaning | Default |
|---|---|---|
| `-f` | saved network | `log/snn_car_best.out` |
| `-d` | configuration | `p/car_snn.json` |
| `-w` | shared-weight index; if absent the `.wi` next to the network is read (error if missing) | `.wi` |
| `-k` | `run_key` (metadata) | empty |
| `-o` | output JSON | `odin_config.json` |
| `--thr` | force the Izhikevich threshold (0–7, 3 bits) of every neuron | `izhParamsFor()` values |

Besides converting weights and neurons it splits every node whose outgoing synapses have mixed sign into two physical
neurons that receive the same inputs and fire in lockstep (the hardware allows one sign per pre-synaptic neuron).
If that pushes the network above 256 neurons the export fails with an explicit error. Only the six classical neuron
types (`ann_actRange = [1..6]`) and only `snn_encoder: ttfs` with `snn_decoder: first_spike` are supported; a network
with a population-vector decoder has not been checked.

## On the board

```bash
sudo -E python3 wann_snn/apps/odin/odin_bootstrap.py /path/to/odin.bit          # once per power cycle; then: cat /sys/class/fpga_manager/fpga0/state  → operating
sudo ./build/wann_car_odin_eval -c odin_config.json -d p/car_snn.json -n 10 -s 0 -m <window_ms> [--csv] [--profile] [--steps N]
```

`-m` (`--window-ms`) must equal the `snn_window_ms` the network was trained with (default 40; a warning is printed if it
is not given). `--csv` prints only `episode,reward`; `--profile` splits the time between environment, encoder, AER and
decoder. Building on the board: `cmake -B build -DWASNN_ODIN_HW=ON -DWASNN_BUILD_TESTS=OFF` (the board only ships Catch2 v2)
or `make odin`.
