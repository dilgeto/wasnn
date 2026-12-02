// wann_car_noise / wann_acrobot_noise / wann_disc_mc_noise – evaluate the robustness of an already trained network to
// memristor noise (write/programming + read), in two selectable modes:
//
//   --mode shared       : a single noisy value (sampled from the chosen
//                         noise model) applied to the WHOLE network equally,
//                         exactly as evalEpisodes()/getDistFitness() already
//                         do today — the "chip" is treated as a single
//                         memristor. Cheap, requires no change to the simulator,
//                         but cannot see fragility to synapse-to-synapse
//                         dispersion.
//   --mode per-synapse  : each enabled connection receives its own
//                         noisy value, sampled independently — a different
//                         physical memristor per synapse.
//
// --noise-model none|simple|pcm|reram|reramcmo selects the model of
// memristor_noise.hpp (DeviceModel/PCMDeviceModel/ReRamWan2022DeviceModel/
// ReRamCMODeviceModel, header defaults; "none" adds no noise
// — it serves as a regression check: with --mode per-synapse --noise-model none
// the result must coincide EXACTLY with --mode shared for the same
// --weight). "reramcmo" additionally needs --reramcmo-g-max/--reramcmo-g-min
// (no reliable default — see memristor_noise.hpp).
//
// It only evaluates episodes with an already trained network — it never trains.
//
// --noise-scale scales the intensity of the chosen model (0=no noise, 1=the
// header's default values, 2=double). --prog-noise-scale/
// --read-noise-scale/--drift-scale break it down per mechanism for one-at-a-time
// ablation (if not passed, they fall back to --noise-scale). ReRAM (Wan2022) does not
// separate programming from drift/read in its model — a single value for
// the three; ReRamCMO does separate them, like PCM.
//
// Each row also prints weight_rmse: the RMSE of the weights actually
// realised (after the noise) against the nominal ones, normalised by w_max —
// unlike noise_scale, it is the SAME unit in the four models, so
// it serves as a common axis to compare simple/pcm/reram/reramcmo with each other.
//
// --n-levels N: quantizes the conductance to N distinguishable levels when
// programming (<=1 = continuous, as always). It is not part of any Nandakumar/Wan
// data — an additional mechanism to study the effect of a finite
// programming resolution (differential pair, each branch
// separately).
//
// Uso:
//   ./wann_car_noise -f red.out -d p/car_snn.json [-p overrides.json] \
//       (--weight-index N | --weight VAL) \
//       [--mode shared|per-synapse] [--noise-model none|simple|pcm|reram|reramcmo] \
//       [--n-chips N] [--reads-per-chip N] [--t-inference t1,t2,...] \
//       [--w-max V] [--noise-scale F] \
//       [--prog-noise-scale F] [--read-noise-scale F] [--drift-scale F] \
//       [--n-levels N] [--reramcmo-g-max V] [--reramcmo-g-min V] [--reramcmo-mapping legacy|pair|single] \
//       --seeds s0,s1,...

#include "wann/Hyperparams.h"
#include "wann/Ind.h"
// The task is fixed at compile time (car by default; NOISE_TASK_ACROBOT /
// NOISE_TASK_DISC_MC for the other two binaries) for the same reason as
// main_eval_weights.cpp: two SnnXxxTask.cpp in the same binary clash over
// non-inline rl-tools symbols. Everything else (noise models, protocol,
// CSV) is task-independent.
#if defined(NOISE_TASK_ACROBOT)
#include "wann/SnnAcrobotTask.h"
using NoiseTask = wann::SnnAcrobotTask;
#elif defined(NOISE_TASK_DISC_MC)
#include "wann/SnnDiscMCTask.h"
using NoiseTask = wann::SnnDiscMCTask;
#else
#include "wann/SnnCarTask.h"
using NoiseTask = wann::SnnCarTask;
#endif
#include "wann/memristor_noise.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<int> parseInts(const std::string& csv) {
    std::vector<int> v;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) v.push_back(std::stoi(tok));
    return v;
}

std::vector<double> parseDoubles(const std::string& csv) {
    std::vector<double> v;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) v.push_back(std::stod(tok));
    return v;
}

double meanOf(const std::vector<double>& v) {
    double total = 0.0;
    for (double x : v) total += x;
    return v.empty() ? 0.0 : total / static_cast<double>(v.size());
}

// Enabled connections of wVec (sparse N×N layout), in the SAME order
// (i,j) that SnnCarTask::buildNetwork(wVec,aVec) uses to call addSynapse —
// it must be kept in sync with that function if its loop changes. 'positions'
// receives the flat index i*N+j of each connection; the returned value is the signed
// nominal weight (+weightVal if wVec[i*N+j] > 0, -weightVal if < 0).
std::vector<double> nominalConnections(const std::vector<double>& wVec, double weightVal,
                                        std::vector<int>& positions) {
    const int N = static_cast<int>(std::sqrt(static_cast<double>(wVec.size())));
    std::vector<double> nominal;
    positions.clear();
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            if (i == j) continue;
            const double w = wVec[i * N + j];
            if (w != 0.0) {
                nominal.push_back(w > 0.0 ? weightVal : -weightVal);
                positions.push_back(i * N + j);
            }
        }
    return nominal;
}

// Scatters noisyCompact (same indexing as nominalConnections/positions)
// back into an N×N vector to feed
// SnnCarTask::evalEpisodesPerSynapse().
std::vector<double> scatter(const std::vector<double>& noisyCompact,
                             const std::vector<int>& positions, size_t fullSize) {
    std::vector<double> out(fullSize, 0.0);
    for (size_t k = 0; k < positions.size(); ++k) out[positions[k]] = noisyCompact[k];
    return out;
}

struct Args {
    std::string netFile, configFile, overrideFile, seedsArg;
    std::string mode = "shared";
    std::string noiseModel = "none";
    int weightIndex = -1;
    double weight = -1.0;
    int nChips = 100;
    int readsPerChip = 1;
    std::string tInferenceArg;
    double wMax = -1.0;  // -1 = unspecified -> default below
    double noiseScale = 1.0;
    // Sentinel -1 = "this flag was not passed, use noiseScale". They allow
    // mechanism-by-mechanism ablation (e.g. --read-noise-scale 0
    // --drift-scale 0 to measure ONLY programming/D2D noise).
    double progNoiseScale = -1.0;
    double readNoiseScale = -1.0;
    double driftScaleArg  = -1.0;
    int nLevels = 0;  // <=1 (or 0) = continuous conductance, as always
    // reramcmo has no reliable default in aihwkit (see memristor_noise.hpp)
    // — these ARE values of this binary, not Falcone et al.'s; pass your
    // own if you have real measurements.
    double reramcmoGMax = 25.0;
    double reramcmoGMin = 1.0;
    // ReRAM-CMO weight->conductance mapping (see CmoMapping in memristor_noise.hpp): legacy = historical (default),
    // pair = differential pair with g_min on both branches, single = one affine device (as in aihwkit).
    std::string reramcmoMapping = "legacy";
};

void printUsage(const char* argv0) {
    std::cerr << "Uso: " << argv0
              << " -f red.out -d config.json [-p overrides.json] "
                 "(--weight-index N | --weight VAL) "
                 "[--mode shared|per-synapse] [--noise-model none|simple|pcm|reram|reramcmo] "
                 "[--n-chips N] [--reads-per-chip N] [--t-inference t1,t2,...] "
                 "[--w-max V] [--noise-scale F] "
                 "[--prog-noise-scale F] [--read-noise-scale F] [--drift-scale F] "
                 "[--n-levels N] [--reramcmo-g-max V] [--reramcmo-g-min V] [--reramcmo-mapping legacy|pair|single] "
                 "--seeds s0,s1,...\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if      (arg == "-f"               && i+1 < argc) { a.netFile      = argv[++i]; }
        else if (arg == "-d"               && i+1 < argc) { a.configFile   = argv[++i]; }
        else if (arg == "-p"               && i+1 < argc) { a.overrideFile = argv[++i]; }
        else if (arg == "--seeds"          && i+1 < argc) { a.seedsArg     = argv[++i]; }
        else if (arg == "--mode"           && i+1 < argc) { a.mode         = argv[++i]; }
        else if (arg == "--noise-model"    && i+1 < argc) { a.noiseModel   = argv[++i]; }
        else if (arg == "--weight-index"   && i+1 < argc) { a.weightIndex  = std::stoi(argv[++i]); }
        else if (arg == "--weight"         && i+1 < argc) { a.weight       = std::stod(argv[++i]); }
        else if (arg == "--n-chips"        && i+1 < argc) { a.nChips       = std::stoi(argv[++i]); }
        else if (arg == "--reads-per-chip" && i+1 < argc) { a.readsPerChip = std::stoi(argv[++i]); }
        else if (arg == "--t-inference"    && i+1 < argc) { a.tInferenceArg = argv[++i]; }
        else if (arg == "--w-max"          && i+1 < argc) { a.wMax         = std::stod(argv[++i]); }
        else if (arg == "--noise-scale"    && i+1 < argc) { a.noiseScale   = std::stod(argv[++i]); }
        else if (arg == "--prog-noise-scale" && i+1 < argc) { a.progNoiseScale = std::stod(argv[++i]); }
        else if (arg == "--read-noise-scale" && i+1 < argc) { a.readNoiseScale = std::stod(argv[++i]); }
        else if (arg == "--drift-scale"      && i+1 < argc) { a.driftScaleArg  = std::stod(argv[++i]); }
        else if (arg == "--n-levels"         && i+1 < argc) { a.nLevels        = std::stoi(argv[++i]); }
        else if (arg == "--reramcmo-g-max"   && i+1 < argc) { a.reramcmoGMax   = std::stod(argv[++i]); }
        else if (arg == "--reramcmo-g-min"   && i+1 < argc) { a.reramcmoGMin   = std::stod(argv[++i]); }
        else if (arg == "--reramcmo-mapping" && i+1 < argc) { a.reramcmoMapping = argv[++i]; }
        else { printUsage(argv[0]); return 1; }
    }

    if (a.netFile.empty() || a.configFile.empty() || a.seedsArg.empty()) {
        std::cerr << "Missing required arguments (-f, -d, --seeds).\n";
        printUsage(argv[0]);
        return 1;
    }
    if (a.mode != "shared" && a.mode != "per-synapse") {
        std::cerr << "--mode must be 'shared' or 'per-synapse'.\n";
        return 1;
    }
    if (a.noiseModel != "none" && a.noiseModel != "simple" &&
        a.noiseModel != "pcm" && a.noiseModel != "reram" && a.noiseModel != "reramcmo") {
        std::cerr << "--noise-model must be 'none', 'simple', 'pcm', 'reram' or 'reramcmo'.\n";
        return 1;
    }
    if ((a.weightIndex < 0) == (a.weight < 0.0)) {
        std::cerr << "Pass exactly one of --weight-index N or --weight VAL.\n";
        return 1;
    }

    wann::Hyperparams hyp;
    try {
        hyp = wann::loadHyp(a.configFile);
        if (!a.overrideFile.empty()) wann::updateHyp(hyp, a.overrideFile);
    } catch (const std::exception& e) {
        std::cerr << "Error loading config: " << e.what() << '\n';
        return 1;
    }

    auto [wVec, aVec, wKey] = wann::importNet(a.netFile);
    NoiseTask task(hyp);

    const double weightVal = (a.weightIndex >= 0)
        ? NoiseTask::WEIGHT_VALS[a.weightIndex]
        : a.weight;

    const double wMaxDefault = *std::max_element(
        NoiseTask::WEIGHT_VALS,
        NoiseTask::WEIGHT_VALS + NoiseTask::N_WEIGHTS);
    const double wMax = (a.wMax > 0.0) ? a.wMax : wMaxDefault;

    std::vector<double> tInference = {0.0};
    if (!a.tInferenceArg.empty()) {
        tInference = parseDoubles(a.tInferenceArg);
    } else if (a.noiseModel == "reram") {
        tInference = {1.0, 86400.0, 172800.0};
    } else if (a.noiseModel == "reramcmo") {
        // t_inference==0 is a TOTAL bypass in this model (no drift and no
        // read noise, see memristor_noise.hpp) — 1s as the default so
        // that the default intensity sweep does exercise the three
        // mechanisms, not only programming.
        tInference = {1.0};
    }

    std::vector<int> positions;
    const std::vector<double> nominal = nominalConnections(wVec, weightVal, positions);

    // What is effectively "programmed on the chip": a single value (shared) or
    // one per enabled connection (per-synapse). Fixed for the whole run;
    // the only thing that changes per chip is the noise sampled from this.
    const std::vector<double> baseWeights =
        (a.mode == "shared") ? std::vector<double>{weightVal} : nominal;

    const auto seeds = parseInts(a.seedsArg);

    // --noise-scale scales the intensity of each model (1.0 = the header's
    // default values, adjusted by IBM/literature; 0.0 = no noise;
    // 2.0 = double). --prog-noise-scale/--read-noise-scale/--drift-scale
    // (if passed) break it down per mechanism, for one-at-a-time ablation —
    // if not passed, they fall back to --noise-scale (the usual behaviour).
    // ReRAM does not distinguish programming from drift/read in its model (see
    // memristor_noise.hpp): it uses a single progScale for the three.
    const double progScale  = (a.progNoiseScale >= 0.0) ? a.progNoiseScale : a.noiseScale;
    const double readScale  = (a.readNoiseScale >= 0.0) ? a.readNoiseScale : a.noiseScale;
    const double driftScale = (a.driftScaleArg  >= 0.0) ? a.driftScaleArg  : a.noiseScale;

    memnoise::DeviceModel dmSimple;
    dmSimple.c0 *= progScale;
    dmSimple.c1 *= progScale;
    dmSimple.c2 *= progScale;
    dmSimple.r0 *= readScale;
    dmSimple.n_levels = a.nLevels;

    memnoise::PCMDeviceModel dmPcm;
    dmPcm.prog_noise_scale = progScale;
    dmPcm.read_noise_scale = readScale;
    dmPcm.drift_scale      = driftScale;
    dmPcm.n_levels         = a.nLevels;

    memnoise::ReRamWan2022DeviceModel dmReram;
    dmReram.noise_scale = progScale;
    dmReram.n_levels    = a.nLevels;

    memnoise::ReRamCMODeviceModel dmReramCmo;
    dmReramCmo.g_max = a.reramcmoGMax;
    dmReramCmo.g_min = a.reramcmoGMin;
    if      (a.reramcmoMapping == "legacy") dmReramCmo.mapping = memnoise::CmoMapping::Legacy;
    else if (a.reramcmoMapping == "pair")   dmReramCmo.mapping = memnoise::CmoMapping::Pair;
    else if (a.reramcmoMapping == "single") dmReramCmo.mapping = memnoise::CmoMapping::Single;
    else { std::cerr << "--reramcmo-mapping must be legacy, pair or single.\n"; return 1; }
    dmReramCmo.prog_noise_scale = progScale;
    dmReramCmo.read_noise_scale = readScale;
    dmReramCmo.drift_scale      = driftScale;
    dmReramCmo.n_levels         = a.nLevels;

    std::cout << "seed,chip,read,t_inference,mode,noise_model,weight,"
                 "prog_noise_scale,read_noise_scale,drift_scale,weight_rmse,"
                 "reward_shaped,reward_original\n";
    std::cout << std::scientific;

    for (int seed : seeds) {
        for (int chip = 0; chip < a.nChips; ++chip) {
            // An own RNG per (seed,chip): each "chip" is an independent programming
            // instance; (seed,chip) determines its seed
            // reproducibly.
            std::mt19937_64 rng(static_cast<uint64_t>(seed) * 1000003ULL +
                                 static_cast<uint64_t>(chip));

            // The four crossbars are always built (cheap: it only assembles
            // vectors, it consumes no RNG) but only the one of the chosen model ends up
            // being used (program()/read_weights()) — this way the read loop
            // does not have to be repeated five times, once per model.
            memnoise::NoisyCrossbar             simple(baseWeights, wMax, dmSimple);
            memnoise::PCMNoisyCrossbar           pcm(baseWeights, wMax, dmPcm);
            memnoise::ReRamWan2022NoisyCrossbar  reram(baseWeights, wMax, dmReram);
            memnoise::ReRamCMONoisyCrossbar      reramcmo(baseWeights, wMax, dmReramCmo);

            // readFn(t_inference) -> fresh READ noise (new on each
            // call); the WRITE noise/the drift coefficients were
            // fixed once above, via program(), for this chip.
            std::function<std::vector<double>(double)> readFn;
            if (a.noiseModel == "simple") {
                simple.program(rng);
                readFn = [&](double) {
                    std::vector<double> out;
                    simple.read_weights(rng, out);
                    return out;
                };
            } else if (a.noiseModel == "pcm") {
                pcm.program(rng);
                readFn = [&](double t) {
                    std::vector<double> out;
                    pcm.read_weights(rng, t, out);
                    return out;
                };
            } else if (a.noiseModel == "reram") {
                reram.program(rng);
                readFn = [&](double t) {
                    std::vector<double> out;
                    reram.read_weights(rng, t, out);
                    return out;
                };
            } else if (a.noiseModel == "reramcmo") {
                reramcmo.program(rng);
                readFn = [&](double t) {
                    std::vector<double> out;
                    reramcmo.read_weights(rng, t, out);
                    return out;
                };
            } else {  // "none": no noise, regression check against evalEpisodes()
                readFn = [&](double) { return baseWeights; };
            }

            for (int read = 0; read < a.readsPerChip; ++read) {
                for (double t : tInference) {
                    // Wide spacing: leaves room for hyp.alg_nReps internal
                    // episodes per row (evalEpisodes/evalEpisodesPerSynapse
                    // add baseSeed+i for i in [0, nReps)).
                    const long long baseSeed =
                        static_cast<long long>(seed) * 10000000LL +
                        static_cast<long long>(chip) * 10000LL +
                        static_cast<long long>(read) * 100LL;

                    const std::vector<double> noisy = readFn(t);

                    // Common metric across models: RMSE of the realised
                    // weights vs. the nominal ones, normalised by w_max —
                    // unlike noise_scale (which is not the same unit
                    // in simple/pcm/reram), this one is directly
                    // comparable across the three.
                    double sqErrSum = 0.0;
                    for (size_t k = 0; k < noisy.size(); ++k) {
                        const double err = noisy[k] - baseWeights[k];
                        sqErrSum += err * err;
                    }
                    const double weightRmse =
                        std::sqrt(sqErrSum / static_cast<double>(noisy.size())) / wMax;

                    double rewardShaped, rewardOriginal;
                    if (a.mode == "shared") {
                        auto [shaped, original] = task.evalEpisodes(
                            wVec, aVec, std::fabs(noisy[0]), hyp.alg_nReps, baseSeed);
                        rewardShaped = meanOf(shaped);
                        rewardOriginal = meanOf(original);
                    } else {
                        const auto synapseMagnitudes = scatter(noisy, positions, wVec.size());
                        auto [shaped, original] = task.evalEpisodesPerSynapse(
                            wVec, aVec, synapseMagnitudes, hyp.alg_nReps, baseSeed);
                        rewardShaped = meanOf(shaped);
                        rewardOriginal = meanOf(original);
                    }

                    std::cout << seed << ',' << chip << ',' << read << ',' << t << ','
                               << a.mode << ',' << a.noiseModel << ',' << weightVal << ','
                               << progScale << ',' << readScale << ',' << driftScale << ','
                               << weightRmse << ','
                               << rewardShaped << ',' << rewardOriginal << '\n';
                }
            }
        }
    }

    return 0;
}
