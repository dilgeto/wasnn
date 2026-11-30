# hw — running an evolved Racing Car network on the ODIN core (ZCU104 / PYNQ)

Guide to running an already evolved WANN+SNN network on the real **ODIN** neuromorphic core instead of the software
simulator. Everything here is **evaluation only**: nothing is ever trained on the chip. The tools are described in
[`../apps/odin/README.md`](../apps/odin/README.md); this page is about the hardware.

| Part | Files |
|---|---|
| Export of a trained network to an ODIN configuration | `OdinExport.cpp`, `include/wann/OdinExport.h`, `apps/odin/main_odin_export.cpp` → `wann_car_odin_export` |
| Driver of the real core (a C++ port of the Python `odin.py`; talks to the AXI peripherals through `/dev/mem`) | `OdinDriver.cpp`, `OdinNetwork.cpp`, `include/wann/hw/` |
| Racing Car task running on the chip | `SnnCarOdinTask.cpp`, `apps/odin/main_car_odin_eval.cpp` → `wann_car_odin_eval` |
| Overlay loader | `apps/odin/odin_bootstrap.py` |
| Statistics against the ANN baseline | `wann_snn/scripts/bootstrap_compare_car_odin_{auto,manual}.py` |

The bitstream used (identical md5 everywhere): `/home/xilinx/jupyter_notebooks/neat_comun_ranc_odin/odin.bit`.

## ⚠️ The real risk

The programmable logic (PL) of a Zynq **does not keep the bitstream across reboots or power cycles**. If
`wann_car_odin_eval` writes through `/dev/mem` to an AXI-Lite peripheral that is not clocked because the overlay was
not loaded in this boot, the ARM core can hang **completely** — not just the process but the whole system, SSH
included. There is no software recovery; only a physical power cycle.

**Rule: run step 1 (`odin_bootstrap.py`) after EVERY power cycle / reboot, before any binary that talks to ODIN.**

### Known incidents and what they fixed

* A later `-n 4` run froze the board again after a successful `-n 2`, this time with the PL programmed. Gaps found in
  the code and fixed: `OdinDriver` now always leaves the chip in a safe state (`GATE_ACTIVITY=1`) on exit (the
  destructor calls `stop()`); `OdinNetwork::applyInputSpikes()` now checks the return code of `sendVirtual()` and throws
  on the first failed AER handshake instead of continuing on a broken bus; `fastReset()` resets the AER bus at the start of
  each episode.
* Root cause of the failed handshakes (`aer_in handshake failed (rc=-2)`): `OdinDriver::loadConfig()` leaves the chip
  stopped on purpose (needed to program neurons and synapses safely) but **nothing ever called `start()`**, so every
  earlier hardware run had executed against a stopped chip. `OdinNetwork` now calls `start()` right after `loadConfig()`.
* These reduce the risk but cannot remove it: a hang at the AXI-bus level depends on the Vivado design (whether it has a
  timeout monitor), not on application code.

**Retry protocol after a power cycle** — one step at a time, never jumping to the count that failed:
1. step 1 below, and check that `fpga_manager` says `operating`;
2. rebuild (`cmake --build build --target wann_car_odin_eval`);
3. one episode: `sudo ./build/wann_car_odin_eval … -n 1 -m <window>` — it must finish cleanly;
4. a second, separate process with `-n 1` (a new invocation, not the same one);
5. only then `-n 2`, then `-n 4`.

## Step 1 — load the overlay (once per power cycle)

```bash
sudo -E python3 wann_snn/apps/odin/odin_bootstrap.py /home/xilinx/jupyter_notebooks/neat_comun_ranc_odin/odin.bit
cat /sys/class/fpga_manager/fpga0/state          # must say: operating — otherwise STOP
```

`-E` matters: it keeps `XILINX_XRT` and the rest of your shell environment (without it `pyxrt` fails with
`No Devices Found` or `No module named 'pynq'`). If `sudo -E` is not enough, point at the venv interpreter:
`sudo -E /usr/local/share/pynq-venv/bin/python3 wann_snn/apps/odin/odin_bootstrap.py <path>/odin.bit`.
The script prints the physical addresses of the IP cores (`axi_gpio_0..3`, `axi_quad_spi_0`), which are already set in
`include/wann/hw/OdinRegisters.h` (`ODIN_REGISTERS_CONFIGURED = true`); re-run it only if the bitstream changes.

## Step 2 — build on the board

The board only has Catch2 v2, so the tests are switched off:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DWASNN_ODIN_HW=ON -DWASNN_BUILD_TESTS=OFF
cmake --build build -j$(nproc) --target wann_car_odin_export wann_car_odin_eval wann_eval_weights_car
```

`wann_eval_weights_car` is not part of the ODIN path, but `bootstrap_compare_car_odin_auto.py` uses it to revalidate and
choose the winner in software.

## Step 3 — export a network

```bash
./build/wann_car_odin_export -f <path to .out> -d p/car_snn.json -o odin_config.json
```

* `-w <index>` forces a shared weight; otherwise the `.wi` next to the `.out` is read.
* A node whose outgoing synapses mix excitatory and inhibitory signs (common, because `mutToggleExcitatory` does not
  respect Dale's law) is split into two physical neurons that receive the same inputs and fire in lockstep. If the
  count exceeds 256 neurons the export fails: that network cannot be deployed as is.
* Neurons map to the chip's real Izhikevich mode (bit 0 of the 128-bit word = 0), **only for the six classical behaviours**
  of `car_snn.json` (`ann_actRange = [1..6]`).

## Step 4 — run on the chip

```bash
sudo ./build/wann_car_odin_eval -c odin_config.json -d p/car_snn.json -n 10 -s 0 -m <window_ms>
```

`-m` **must equal** the `snn_window_ms` the model was trained with (a pruned model may use another window, e.g. 20).
`sudo` is needed because `OdinDriver` opens `/dev/mem`. Start-up resets the 65 536 synapses and 256 neurons before
loading the network; several `[1/5]…[5/5]` lines appear and it can take seconds — normal while new lines keep coming.

## Step 5 — statistics against the ANN

```bash
# from a phase-3 run (has a run_key under log/full_p3_<run_key>/): revalidates, picks the winner (seed, weight), compares
sudo -E python3 wann_snn/scripts/bootstrap_compare_car_odin_auto.py --run-key <run_key> --window-ms 40 --n 30
# a loose .out (e.g. a hand-pruned network): straight to the bootstrap, no revalidation
sudo -E python3 wann_snn/scripts/bootstrap_compare_car_odin_manual.py --model-file <path to .out> --window-ms 20 --n 30
```

Both write `bootstrap_results/<name>/{rewards,bootstrap_samples,summary_stats,ci_results}.csv` plus a figure, in the same
format as the software bootstrap, with the `snn` rows holding the ODIN episodes.

## Performance

`OdinNetwork::step()` waits a fixed minimum of 1 ms per internal tick (`drainSpikes`) regardless of activity (an
uncalibrated placeholder). With a window of N ms there are N ticks per environment step and up to 1000 steps per episode:
a floor of up to **N seconds per episode** from that wait alone. Use `--profile` to see where the time really goes.

## Caveats

* **Izhikevich, only six behaviours.** The chip supports 20, but the bit combination that reproduces each was never
  published: `izhParamsFor()` in `OdinExport.cpp` is our own reading of the public RTL, limited to the six this model uses.
  The numeric values (`thr`, `rfr`, `spk_ref`, …) are a starting point, not calibrated. A wider `ann_actRange` raises an error.
* **Dale's law:** see step 3.
* **ttfs / first_spike only:** `SnnCarOdinTask` supports nothing else; anything else throws at construction.
* **`SnnCarOdinTask` is a separate implementation** of `SnnCarTask` (not a shared template, on purpose, to keep the
  evolution code safe). If `SnnCarTask` changes the observation normalisation or its constants (`BOUND`, `VX_MAX`, …) the
  change has to be replicated here.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Could not find … Catch2 … version "3"` | the board only has Catch2 v2 | configure with `-DWASNN_BUILD_TESTS=OFF` |
| `wann_eval_weights_car` not found | target not built | `cmake --build build --target wann_eval_weights_car` |
| no phase-3 models for `run_key=…` | the model is not from `screening_full.py --mode phase3` | use `…_manual.py` instead of `…_auto.py` |
| `No module named 'pynq'` under `sudo` | `sudo` reset the `PATH` | `sudo -E …` or `sudo /usr/local/share/pynq-venv/bin/python3 …` |
| `RuntimeError: No Devices Found` / "is the XRT environment sourced?" | `XILINX_XRT` missing under `sudo` | `sudo -E …` |
| `OdinDriver: cannot open /dev/mem` | not run with `sudo` | prefix with `sudo` |
| `OdinRegisters.h still has placeholder…` | physical addresses not filled in | run `odin_bootstrap.py` and copy the `phys_addr` values into `OdinRegisters.h` |
| **the whole system stops responding (SSH too)** | overlay not loaded in this boot and `/dev/mem` hit an unclocked peripheral | physical power cycle, then ALWAYS step 1 before touching the hardware |
