// wann_car_odin_eval – runs N car episodes on the real ODIN core
// (ZCU104/PYNQ), using the configuration exported by wann_car_odin_export.
//
// Only built with -DWANN_ODIN_HW=ON. Before running it, on each power
// cycle / bitstream reload, you must run once:
//   python3 odin_bootstrap.py /path/to/odin.bit
// (downloads the overlay and makes PYNQ configure the address of the AXI
// GPIOs — see that script). It also needs
// include/wann/hw/OdinRegisters.h to have the 5 real physical addresses
// (odin_bootstrap.py itself prints them) — until then this binary
// compiles but fails when constructing OdinDriver with an explicit error.
//
// Uso:
//   ./wann_car_odin_eval -c odin_config.json -d p/car_snn.json -n 10 -s 0 -m 40
//
// -m/--window-ms MUST match the snn_window_ms the exported model
// was trained with (Hyperparams field — car_snn.json has it, but it is
// requested explicitly here because a pruned model may have been evolved with
// a window different from the base one and there is no way to know it from the .out alone).
//
// --csv: prints ONLY "episode,reward\n0,123.45\n..." to stdout (everything
// else goes to stderr) — meant so that a Python script captures stdout
// directly with pd.read_csv(io.StringIO(...)), the same as
// bootstrap_auto_lib.eval_snn() does with the wann_eval_weights_car binary
// (--episode-detail). Used by bootstrap_compare_car_odin_auto.py.
//
// --profile: when finished, prints (to stderr in --csv mode) the breakdown of
// accumulated wall-clock time between the RL environment (rl-tools) and the ODIN
// hardware path (encoder, sending AER events, waiting for AER_OUT, decoder)
// — to diagnose on the chip itself whether what dominates the total time is
// the spiking network/AER protocol or the environment, instead of assuming it.

#include "wann/Hyperparams.h"
#include "wann/OdinExport.h"
#include "wann/SnnCarOdinTask.h"
#include "wann/hw/OdinDriver.h"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>

int main(int argc, char* argv[]) {
    // std::cout is fully buffered once piped/redirected (e.g. `| tee log`) —
    // if the process hangs or freezes the whole board mid-run, everything
    // printed so far can be sitting in that buffer and never reach the
    // pipe/file. Force a flush after every write so the log always reflects
    // exactly how far execution got, no matter how it ends. (Don't rely on
    // `stdbuf` for this from the outside: under sudo the dynamic linker
    // ignores LD_PRELOAD for privileged processes, so `stdbuf` silently has
    // no effect there.)
    std::cout.setf(std::ios::unitbuf);
    std::cerr.setf(std::ios::unitbuf);

    std::string cfgFile    = "odin_config.json";
    std::string configFile = "p/car_snn.json";
    int         nEpisodes  = 10;
    int         seed       = 0;
    double      windowMs   = 40.0;
    bool        windowMsSet = false;
    bool        csvMode    = false;
    bool        profile    = false;
    int         maxSteps   = 0;   // 0 = default (1000 steps per episode)

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if      (arg == "-c" && i+1 < argc) { cfgFile    = argv[++i]; }
        else if (arg == "-d" && i+1 < argc) { configFile = argv[++i]; }
        else if (arg == "-n" && i+1 < argc) { nEpisodes  = std::atoi(argv[++i]); }
        else if (arg == "-s" && i+1 < argc) { seed       = std::atoi(argv[++i]); }
        else if ((arg == "-m" || arg == "--window-ms") && i+1 < argc) {
            windowMs = std::atof(argv[++i]); windowMsSet = true;
        } else if (arg == "--csv") { csvMode = true;
        } else if (arg == "--profile") { profile = true;
        } else if (arg == "--steps" && i+1 < argc) { maxSteps = std::atoi(argv[++i]);
        } else {
            std::cerr << "Usage: wann_car_odin_eval [-c odin_config.json] "
                         "[-d config.json] [-n episodes] [-s seed] [-m window_ms] "
                         "[--csv] [--profile] [--steps N]\n";
            return 1;
        }
    }
    if (!windowMsSet) {
        std::cerr << "Warning: -m/--window-ms not specified, using the default "
                     "40 ms (WANN_CAR_SIM_WINDOW_MS) — confirm that it matches "
                     "the exported model, some (e.g. pruned) use another window.\n";
    }

    wann::Hyperparams hyp;
    try { hyp = wann::loadHyp(configFile); }
    catch (const std::exception& e) {
        std::cerr << "Error loading config: " << e.what() << '\n';
        return 1;
    }

    // In --csv mode every diagnostic line goes to stderr so stdout is pure
    // CSV for a caller to pipe into pandas.
    std::ostream& log = csvMode ? std::cerr : std::cout;

    try {
        auto cfg = wann::readOdinConfig(cfgFile);
        log << "ODIN config loaded from " << cfgFile
            << " (" << cfg.nNeurons << " neurons, "
            << cfg.synapses.size() << " synapses, run_key=" << cfg.runKey << ")\n";

        wann::hw::OdinDriver driver;
        wann::SnnCarOdinTask task(hyp, cfg, driver, windowMs);
        if (maxSteps > 0) task.setEpisodeSteps(maxSteps);

        log << "Evaluating " << nEpisodes << " episodes on hardware "
               "(base seed=" << seed << ")...\n\n";
        auto rewards = task.evalEpisodes(nEpisodes, seed);

        if (profile) {
            const auto& t = task.timings();
            double total = t.envUs + t.encodeUs + t.aerSendUs + t.aerDrainUs + t.decodeUs;
            auto pct = [&](double us) { return total > 0.0 ? 100.0 * us / total : 0.0; };
            log << std::fixed << std::setprecision(3);
            log << "\n--- Time breakdown (" << t.nEnvSteps << " environment steps, "
                << t.nTicks << " internal ticks) ---\n"
                << "RL environment (rl-tools observe/step/reward/terminated): "
                << t.envUs / 1e6 << " s  (" << std::setprecision(1) << pct(t.envUs) << "%)\n"
                << std::setprecision(3)
                << "Encoder (TTFS):                                      "
                << t.encodeUs / 1e6 << " s  (" << std::setprecision(1) << pct(t.encodeUs) << "%)\n"
                << std::setprecision(3)
                << "AER send (network -> ODIN, sendVirtual):                "
                << t.aerSendUs / 1e6 << " s  (" << std::setprecision(1) << pct(t.aerSendUs) << "%)\n"
                << std::setprecision(3)
                << "AER_OUT wait/read (drainSpikes):                     "
                << t.aerDrainUs / 1e6 << " s  (" << std::setprecision(1) << pct(t.aerDrainUs) << "%)\n"
                << std::setprecision(3)
                << "Decoder (RLDecoder):                                 "
                << t.decodeUs / 1e6 << " s  (" << std::setprecision(1) << pct(t.decodeUs) << "%)\n"
                << std::setprecision(3)
                << "Total measured:                                      " << total / 1e6 << " s\n"
                << "Average per tick (AER send+wait):                    "
                << (t.nTicks > 0 ? (t.aerSendUs + t.aerDrainUs) / t.nTicks : 0.0) << " us\n\n";
        }

        if (profile) {
            const auto& counts = task.network().addrSpikeCounts();
            log << "--- Spikes seen on AER_OUT per address ---\n";
            bool any = false;
            for (int a = 0; a < 256; ++a)
                if (counts[a] > 0) { log << "  addr " << a << ": " << counts[a] << '\n'; any = true; }
            if (!any) log << "  (none: no neuron fired)\n";
            log << "--- Per episode (steps / steps with a spike on output 0 / on output 1) ---\n";
            const auto& ei = task.episodeInfo();
            for (std::size_t e = 0; e < ei.size(); ++e)
                log << "  ep " << e << ": " << ei[e].steps << " / " << ei[e].out0Steps
                    << " / " << ei[e].out1Steps << '\n';
            log << "Expected output addresses:";
            for (const auto& g : task.network().outputAddrs())
                for (int a : g) log << ' ' << a;
            log << "\n\n";
        }

        if (csvMode) {
            std::cout << "episode,reward\n" << std::fixed << std::setprecision(6);
            for (int i = 0; i < nEpisodes; ++i) std::cout << i << ',' << rewards[i] << '\n';
            return 0;
        }

        double mean = std::accumulate(rewards.begin(), rewards.end(), 0.0) / nEpisodes;
        double sq = 0; for (double r : rewards) sq += (r - mean) * (r - mean);
        double stdev = std::sqrt(sq / nEpisodes);

        std::cout << std::fixed << std::setprecision(2);
        for (int i = 0; i < nEpisodes; ++i)
            std::cout << "  ep " << std::setw(3) << i << ": reward=" << rewards[i] << '\n';
        std::cout << "\nSummary (" << nEpisodes << " episodes on ODIN): mean=" << mean
                  << "  dev=" << stdev << '\n';
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
