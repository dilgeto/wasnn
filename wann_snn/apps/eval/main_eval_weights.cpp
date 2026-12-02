// wann_eval_weights_{acrobot,car,disc_mc} – loads a saved network and evaluates
// the N_WEIGHTS shared weights for a list of seeds. Prints a CSV to
// stdout with one row per seed; the average across seeds is computed in
// the Python script that orchestrates this tool (see eval_p3_weights.py).
//
// --reward shaped   (default) uses getDistFitness(), as in training.
// --reward original uses the reward without shaping. getDistFitness() only
//   exposes the shaped reward, so for "original" the same sweep is reproduced
//   (same weights, same episodes/seeds — episodeSeed =
//   seed*10000 + wi*100 + rep, identical to evaluate()/getDistFitness())
//   but calling evalEpisodes() and averaging its original component.
//
// The concrete task is fixed at compile time (one of
// EVAL_TASK_ACROBOT / EVAL_TASK_CAR / EVAL_TASK_DISC_MC / EVAL_TASK_BIPEDAL) because each
// TaskXxx.cpp instantiates non-inline rl-tools symbols that clash (multiple
// definition) if two of them are linked into the same binary.
//
// Uso:
//   ./wann_eval_weights_acrobot -f log/.../rank00_seed00_best.out \
//       -d p/acrobot_snn.json [-p overrides.json] --seeds 0,1,2,3,4,5,6,7,8,9 \
//       [--reward shaped|original]
//
// --episode-detail --weight-index N: instead of the average per (seed, weight),
// prints each of the nReps individual episodes that were averaged
// to give that number, for weight N and each seed of --seeds. It serves to
// inspect which episodes make up an "eval_seed_X" value of *_best.csv
// (weight_index comes from that same row). CSV: seed,episode,reward.
//
// --nreps N: overrides hyp.alg_nReps ONLY in memory for this run
// (does not touch p/*.json, which still governs training). Since
// getDistFitness() uses the task's internal nReps_ (copied from hyp when
// constructing it), the override applies equally to --reward shaped, original and
// --episode-detail.
//
// --weights v0,v1,...: instead of the N_WEIGHTS compiled weights (WEIGHT_VALS),
// sweeps the given values (e.g. weights outside the training grid
// to measure out-of-sample agnosticism). Same CSV output (seed,w0,w1,...,
// one column per given weight, in that order); same per-episode seed scheme
// (seed*10000 + k*100 + rep, k = position in the list). Respects --reward.
//
// Post-hoc ablations (evaluation only; they transform the already loaded wVec/aVec,
// they do not touch the file or the training). They are applied in this order and
// can be combined, although the intended use is one per run:
//   --ablate-inhibitory      w<0 -> 0 (the inhibitory synapses are removed).
//   --flip-inhibitory        w<0 -> +|w| (same topology, all excitatory).
//   --drop-random-exc K      removes K excitatory synapses at random (control for
//                            --ablate-inhibitory with K = number of inhibitory ones).
//   --force-neuron-type N    all neurons (inputs, bias, hidden,
//                            outputs) switch to type N (1..6 = ann_actRange).
//   --shuffle-types          permutes the types among neurons (same
//                            histogram of types, different assignment).
//   --ablate-seed S          RNG seed of the two random controls.
// A summary of what was modified is printed to stderr.

#include "wann/Hyperparams.h"
#include "wann/Ind.h"
#include "wann/Task.h"

#if defined(EVAL_TASK_ACROBOT)
    #include "wann/SnnAcrobotTask.h"
    using EvalTask = wann::SnnAcrobotTask;
#elif defined(EVAL_TASK_CAR)
    #include "wann/SnnCarTask.h"
    using EvalTask = wann::SnnCarTask;
#elif defined(EVAL_TASK_DISC_MC)
    #include "wann/SnnDiscMCTask.h"
    using EvalTask = wann::SnnDiscMCTask;
#elif defined(EVAL_TASK_BIPEDAL)
    #include "wann/SnnBipedalTask.h"
    using EvalTask = wann::SnnBipedalTask;
#else
    #error "Define EVAL_TASK_ACROBOT, EVAL_TASK_CAR, EVAL_TASK_DISC_MC o EVAL_TASK_BIPEDAL"
#endif

#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<int> parseSeeds(const std::string& csv) {
    std::vector<int> seeds;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) seeds.push_back(std::stoi(tok));
    }
    return seeds;
}

// Reproduces the getDistFitness() sweep but returns the original
// reward (no shaping): same weights, same number of repetitions
// (nReps) and same per-episode seed scheme (seed*10000 + wi*100 + rep).
std::vector<double> getDistFitnessOriginal(EvalTask& task,
                                            const std::vector<double>& wVec,
                                            const std::vector<int>&    aVec,
                                            int seed, int nReps) {
    const int nW = task.numWeightVals();
    std::vector<double> rewards(nW, 0.0);
    for (int wi = 0; wi < nW; ++wi) {
        const int baseSeed = seed * 10000 + wi * 100;
        auto [shaped, original] = task.evalEpisodes(wVec, aVec,
                                                     task.weightVal(wi),
                                                     nReps, baseSeed);
        double total = 0.0;
        for (double o : original) total += o;
        rewards[wi] = total / static_cast<double>(nReps);
    }
    return rewards;
}

struct AblationOpts {
    bool ablateInhibitory = false;
    bool flipInhibitory   = false;
    int  dropRandomExc    = -1;   // < 0 = off
    int  forceNeuronType  = -1;   // < 0 = off
    bool shuffleTypes     = false;
    unsigned ablateSeed   = 0;
    bool any() const {
        return ablateInhibitory || flipInhibitory || dropRandomExc >= 0 ||
               forceNeuronType >= 0 || shuffleTypes;
    }
};

// Applies the ablations to the loaded network. wVec is a sparse N×N (0 = no
// connection); the sign is the polarity (>0 excitatory), as buildNetwork()
// reads it. Returns false (with a message) if any parameter is invalid.
bool applyAblation(const AblationOpts& o, std::vector<double>& wVec,
                   std::vector<int>& aVec) {
    int nExc = 0, nInh = 0;
    for (double w : wVec) { if (w > 0.0) ++nExc; else if (w < 0.0) ++nInh; }
    std::cerr << "[ablation] original: exc=" << nExc << " inh=" << nInh
              << " neurons=" << aVec.size() << '\n';

    if (o.ablateInhibitory) {
        for (double& w : wVec) if (w < 0.0) w = 0.0;
        std::cerr << "[ablation] inhibitory removed: " << nInh << '\n';
    }
    if (o.flipInhibitory) {
        for (double& w : wVec) if (w < 0.0) w = -w;
        std::cerr << "[ablation] inhibitory flipped to excitatory: "
                  << nInh << '\n';
    }
    std::mt19937 rng(o.ablateSeed);
    if (o.dropRandomExc >= 0) {
        std::vector<int> exc;
        for (int k = 0; k < static_cast<int>(wVec.size()); ++k)
            if (wVec[k] > 0.0) exc.push_back(k);
        if (o.dropRandomExc > static_cast<int>(exc.size())) {
            std::cerr << "--drop-random-exc " << o.dropRandomExc
                      << " > available excitatory ones (" << exc.size() << ").\n";
            return false;
        }
        std::shuffle(exc.begin(), exc.end(), rng);
        for (int k = 0; k < o.dropRandomExc; ++k) wVec[exc[k]] = 0.0;
        std::cerr << "[ablation] excitatory removed at random: "
                  << o.dropRandomExc << '\n';
    }
    if (o.forceNeuronType >= 0) {
        if (o.forceNeuronType < 1 || o.forceNeuronType > 6) {
            std::cerr << "--force-neuron-type must be in 1..6.\n";
            return false;
        }
        std::fill(aVec.begin(), aVec.end(), o.forceNeuronType);
        std::cerr << "[ablation] all neurons -> type "
                  << o.forceNeuronType << '\n';
    }
    if (o.shuffleTypes) {
        std::shuffle(aVec.begin(), aVec.end(), rng);
        std::cerr << "[ablation] neuron types permuted\n";
    }
    return true;
}

} // namespace

int main(int argc, char* argv[]) {
    std::string netFile, configFile, overrideFile, seedsArg;
    std::string rewardArg = "shaped";
    bool episodeDetail = false;
    int weightIndex = -1;
    int nRepsOverride = -1;
    std::string weightsArg;
    AblationOpts abl;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if      (arg == "-f"            && i+1 < argc) { netFile      = argv[++i]; }
        else if (arg == "-d"            && i+1 < argc) { configFile   = argv[++i]; }
        else if (arg == "-p"            && i+1 < argc) { overrideFile = argv[++i]; }
        else if (arg == "--seeds"       && i+1 < argc) { seedsArg     = argv[++i]; }
        else if (arg == "--reward"      && i+1 < argc) { rewardArg    = argv[++i]; }
        else if (arg == "--episode-detail")             { episodeDetail = true; }
        else if (arg == "--weight-index"&& i+1 < argc) { weightIndex  = std::stoi(argv[++i]); }
        else if (arg == "--nreps"       && i+1 < argc) { nRepsOverride = std::stoi(argv[++i]); }
        else if (arg == "--weights"     && i+1 < argc) { weightsArg   = argv[++i]; }
        else if (arg == "--ablate-inhibitory")          { abl.ablateInhibitory = true; }
        else if (arg == "--flip-inhibitory")            { abl.flipInhibitory   = true; }
        else if (arg == "--drop-random-exc" && i+1 < argc) { abl.dropRandomExc = std::stoi(argv[++i]); }
        else if (arg == "--force-neuron-type" && i+1 < argc) { abl.forceNeuronType = std::stoi(argv[++i]); }
        else if (arg == "--shuffle-types")              { abl.shuffleTypes     = true; }
        else if (arg == "--ablate-seed" && i+1 < argc)  { abl.ablateSeed = static_cast<unsigned>(std::stoul(argv[++i])); }
        else {
            std::cerr << "Uso: " << argv[0]
                       << " -f red.out -d config.json [-p overrides.json] "
                          "--seeds s0,s1,... [--reward shaped|original] "
                          "[--episode-detail --weight-index N] [--nreps N] [--weights v0,v1,...] "
                          "[--ablate-inhibitory|--flip-inhibitory|--drop-random-exc K|"
                          "--force-neuron-type N|--shuffle-types] [--ablate-seed S]\n";
            return 1;
        }
    }

    if (netFile.empty() || configFile.empty() || seedsArg.empty()) {
        std::cerr << "Missing required arguments (-f, -d, --seeds).\n";
        return 1;
    }
    if (rewardArg != "shaped" && rewardArg != "original") {
        std::cerr << "--reward must be 'shaped' or 'original', received: "
                   << rewardArg << '\n';
        return 1;
    }
    if (episodeDetail && weightIndex < 0) {
        std::cerr << "--episode-detail requires --weight-index N (>= 0).\n";
        return 1;
    }
    const bool useOriginal = (rewardArg == "original");

    wann::Hyperparams hyp;
    try {
        hyp = wann::loadHyp(configFile);
        if (!overrideFile.empty()) wann::updateHyp(hyp, overrideFile);
    } catch (const std::exception& e) {
        std::cerr << "Error loading config: " << e.what() << '\n';
        return 1;
    }
    if (nRepsOverride > 0) hyp.alg_nReps = nRepsOverride;

    auto [wVec, aVec, wKey] = wann::importNet(netFile);
    if (abl.any() && !applyAblation(abl, wVec, aVec)) return 1;

    EvalTask task(hyp);
    const int nW = task.numWeightVals();
    const auto seeds = parseSeeds(seedsArg);

    if (episodeDetail) {
        if (weightIndex >= nW) {
            std::cerr << "--weight-index " << weightIndex
                       << " out of range (0.." << (nW - 1) << ").\n";
            return 1;
        }
        std::cout << "seed,episode,reward\n";
        std::cout << std::scientific;
        for (int seed : seeds) {
            const int baseSeed = seed * 10000 + weightIndex * 100;
            auto [shaped, original] = task.evalEpisodes(wVec, aVec,
                                                         task.weightVal(weightIndex),
                                                         hyp.alg_nReps, baseSeed);
            const auto& rewards = useOriginal ? original : shaped;
            for (int ep = 0; ep < static_cast<int>(rewards.size()); ++ep)
                std::cout << seed << ',' << ep << ',' << rewards[ep] << '\n';
        }
        return 0;
    }

    if (!weightsArg.empty()) {
        std::vector<double> wvals;
        {
            std::stringstream ss(weightsArg);
            std::string tok;
            while (std::getline(ss, tok, ','))
                if (!tok.empty()) wvals.push_back(std::stod(tok));
        }
        std::cout << "seed";
        for (size_t k = 0; k < wvals.size(); ++k) std::cout << ",w" << k;
        std::cout << '\n' << std::scientific;
        for (int seed : seeds) {
            std::cout << seed;
            for (size_t k = 0; k < wvals.size(); ++k) {
                auto [shaped, original] = task.evalEpisodes(
                    wVec, aVec, wvals[k], hyp.alg_nReps,
                    seed * 10000 + static_cast<int>(k) * 100);
                const auto& rw = useOriginal ? original : shaped;
                double total = 0.0;
                for (double r : rw) total += r;
                std::cout << ',' << total / static_cast<double>(rw.size());
            }
            std::cout << '\n';
        }
        return 0;
    }

    std::cout << "seed";
    for (int w = 0; w < nW; ++w) std::cout << ",w" << w;
    std::cout << '\n';

    std::cout << std::scientific;
    for (int seed : seeds) {
        auto rewards = useOriginal
            ? getDistFitnessOriginal(task, wVec, aVec, seed, hyp.alg_nReps)
            : task.getDistFitness(wVec, aVec, seed);
        std::cout << seed;
        for (double r : rewards) std::cout << ',' << r;
        std::cout << '\n';
    }

    return 0;
}
