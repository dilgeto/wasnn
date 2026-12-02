// wann_car_odin_export – converts an already evolved car network (format
// exportNet/.out + .wi) into a configuration ready for the ODIN core
// (mapping of neurons to physical addresses 0..255, Izhikevich parameters
// per neuron, synapse table with 3-bit weight).
//
// This tool runs on the development machine (x86) — it needs neither the
// ZCU104 nor the full SNN simulator, only the already trained .out/.wi
// file. The JSON it produces is consumed by the hardware driver
// (include/wann/hw/OdinDriver.h, still pending the real register
// map of the overlay).
//
// Usage:
//   ./wann_car_odin_export -f log/full_p3_car_ttfs_first_spike_40ms/rank00_seed00_best.out \
//                           -d p/car_snn.json -o odin_config.json
//   ./wann_car_odin_export -f net.out -w 3 -o odin_config.json   (forces wi=3)
//   ./wann_car_odin_export -f net.out -o odin_config.json --thr 3
//       (overrides the IZH thr of ALL neurons to 3, instead of the
//       values of izhParamsFor() in OdinExport.cpp. thr is a 3-bit
//       field in the real hardware (0-7) — it is NOT the same scale as the
//       v>=30 threshold of the classic Izhikevich model that snn uses
//       (that is mV in the continuous ODE; this is an internal count of
//       ODIN's digital accumulator, with no comparable units). See
//       hw/README.md.

#include "wann/Hyperparams.h"
#include "wann/Ind.h"
#include "wann/OdinExport.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

namespace {
// Mirrors SnnCarTask::WEIGHT_VALS (src/SnnCarTask.h) — duplicated so this
// tool doesn't need to link the full car task/rl-tools stack. Keep in sync.
constexpr int    N_WEIGHTS   = 6;
constexpr double WEIGHT_VALS[N_WEIGHTS] = {0.5, 1.0, 2.0, 3.0, 5.0, 8.0};
constexpr double WEIGHT_MAX  = WEIGHT_VALS[N_WEIGHTS - 1];

int quantizeMagnitude3bit(double sharedWeight) {
    double frac = std::abs(sharedWeight) / WEIGHT_MAX;
    int bucket = static_cast<int>(std::lround(std::clamp(frac, 0.0, 1.0) * 7.0));
    return std::clamp(bucket, 0, 7);
}
} // namespace

int main(int argc, char* argv[]) {
    std::string netFile    = "log/snn_car_best.out";
    std::string configFile = "p/car_snn.json";
    std::string outFile    = "odin_config.json";
    std::string runKey;
    int         wiArg      = -1;  // -1 = read from .wi next to netFile
    int         thrOverride = -1; // -1 = use the values of izhParamsFor()

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if      (arg == "-f" && i+1 < argc) { netFile    = argv[++i]; }
        else if (arg == "-d" && i+1 < argc) { configFile = argv[++i]; }
        else if (arg == "-o" && i+1 < argc) { outFile    = argv[++i]; }
        else if (arg == "-w" && i+1 < argc) { wiArg      = std::atoi(argv[++i]); }
        else if (arg == "-k" && i+1 < argc) { runKey     = argv[++i]; }
        else if (arg == "--thr" && i+1 < argc) { thrOverride = std::atoi(argv[++i]); }
        else {
            std::cerr << "Usage: wann_car_odin_export [-f net.out] [-d config.json]"
                         " [-w weight_index] [-k run_key] [-o output.json] [--thr 0-7]\n";
            return 1;
        }
    }
    if (thrOverride != -1 && (thrOverride < 0 || thrOverride > 7)) {
        std::cerr << "--thr must be in [0,7] (3-bit field in hardware)\n";
        return 1;
    }

    wann::Hyperparams hyp;
    try { hyp = wann::loadHyp(configFile); }
    catch (const std::exception& e) {
        std::cerr << "Error loading config: " << e.what() << '\n';
        return 1;
    }

    std::vector<double> wVec;
    std::vector<int>    aVec;
    try {
        auto [w, a, wKey] = wann::importNet(netFile);
        wVec = std::move(w);
        aVec = std::move(a);
        (void)wKey;
    } catch (const std::exception& e) {
        std::cerr << "Error loading network: " << e.what() << '\n';
        return 1;
    }

    int chosenWi = wiArg;
    if (chosenWi < 0) {
        std::string wiFile = netFile.substr(0, netFile.rfind('.')) + ".wi";
        std::ifstream wif(wiFile);
        if (!wif) {
            std::cerr << "Could not find " << wiFile << " and no explicit -w was passed; "
                         "cannot choose the winning shared weight.\n";
            return 1;
        }
        wif >> chosenWi;
    }
    if (chosenWi < 0 || chosenWi >= N_WEIGHTS) {
        std::cerr << "weight_index out of range: " << chosenWi << '\n';
        return 1;
    }
    const double sharedWeight = WEIGHT_VALS[chosenWi];
    const int    magnitude3bit = quantizeMagnitude3bit(sharedWeight);

    if (runKey.empty()) {
        // Best-effort guess from the netFile's directory name; purely cosmetic.
        auto slash = netFile.find_last_of('/');
        runKey = (slash == std::string::npos) ? "car" : netFile.substr(0, slash);
    }

    try {
        auto cfg = wann::buildOdinConfig(wVec, aVec, hyp.ann_nInput, hyp.ann_nOutput,
                                          sharedWeight, chosenWi, magnitude3bit,
                                          "car", runKey);
        if (thrOverride != -1) {
            for (auto& n : cfg.neurons) {
                n.izh.thr = thrOverride;
                // reson_en needs rfr < thr (ODIN's verified param rules,
                // otherwise the neuron fires on its own); the catalog's
                // resonators use rfr=0.
                if (n.izh.resonEn && n.izh.rfr >= n.izh.thr) n.izh.rfr = 0;
            }
            std::cout << "thr overridden to " << thrOverride
                      << " in the " << cfg.neurons.size() << " neurons\n";
        }
        wann::writeOdinConfig(outFile, cfg);
        std::cout << "ODIN config written to " << outFile
                  << " (" << cfg.nNeurons << " neurons / " << wann::ODIN_MAX_NEURONS
                  << " maximum, " << cfg.synapses.size() << " synapses, "
                  << "shared weight=" << sharedWeight
                  << " -> 3-bit magnitude=" << magnitude3bit << ")\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
