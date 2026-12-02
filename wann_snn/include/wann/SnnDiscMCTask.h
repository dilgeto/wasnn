#pragma once

#include "Task.h"
#include "Hyperparams.h"
#include "Ind.h"
#include "SnnConfig.h"

#include <core/network.hpp>

#include <utility>
#include <vector>

namespace wann {

// ITask implementation: WANN + SNN simulator + rl-tools MountainCar discrete
// (matches Gymnasium MountainCar-v0 exactly).
// The environment is the rl-tools translation of Gymnasium's Python Mountain Car in
// third_party/rl_tools_overlay/rl_tools/rl/environments/mountain_car/ (see its header comment and
// third_party/README.md). Source of MountainCar-v0:
//   https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/classic_control/mountain_car.py
//
// Observation (2 dims):
//   position ∈ [-1.2, 0.6]
//   velocity ∈ [-0.07, 0.07]
//
// Action (3 discrete): 0 = push left, 1 = no push, 2 = push right
//   Decoded via winner-takes-all on 3 output neurons.
//
// Physics: force = (winner - 1) * power,  power = 0.001  (Gymnasium discrete)
// Reward:  -1 per step (no action cost, no goal bonus)
// Terminal: position >= 0.5 && velocity >= 0, or step 200
class SnnDiscMCTask : public ITask {
public:
    static constexpr int    N_WEIGHTS     = 6;
    static const     double WEIGHT_VALS[N_WEIGHTS];
    static constexpr double BIAS_CURRENT  = 50.0;
    // Legacy fixed values, used when snn_micro_active=false (see ctor).
    static constexpr double SIM_WINDOW_MS = 20.0;
    static constexpr double LEGACY_TTFS_THRESHOLD = 1e-9;
    static constexpr int    N_ACTIONS     = 3;

    explicit SnnDiscMCTask(const Hyperparams& hyp);

    std::vector<double> evaluate(const Ind& ind, int seed = -1);

    // Build the network topology for one individual. Independent of weight
    // value (the shared scalar is applied at simulation time in
    // Network::step(), not baked into synapses here), so callers can build
    // this once per individual and reuse (copy) it across weight values
    // instead of re-parsing the genome for each one.
    Network buildNetwork(const Ind& ind) const;

    // Evaluate a single (individual, weight-value) pair from a pre-built
    // topology — the finer-grained unit evalPop() dispatches on so idle
    // threads always have work near the end of a generation, instead of
    // only per full individual. Copies templateNet internally so concurrent
    // calls sharing the same template are safe.
    double evaluateWeight(const Network& templateNet, int wi, int seed = -1) const;

    std::vector<double> getDistFitness(
            const std::vector<double>& wVec,
            const std::vector<int>&    aVec,
            int seed = -1) override;

    int numWeightVals() const override { return N_WEIGHTS; }
    // Shared-weight value at index wi (hyp.alg_weight_vals or WEIGHT_VALS).
    double weightVal(int wi) const { return weightVals_[wi]; }

    // Run nEpisodes with the given shared weight.
    // Returns {shaped_rewards, original_rewards}; shaped includes the potential-based bonus.
    std::pair<std::vector<double>,std::vector<double>>
    evalEpisodes(const std::vector<double>& wVec,
                 const std::vector<int>&    aVec,
                 double weight, int nEpisodes,
                 int baseSeed) const;

    // Like evalEpisodes(), but each enabled connection receives its own
    // magnitude from synapseMagnitudes (same sparse N×N layout as wVec,
    // position i*N+j) instead of a shared scalar — for the
    // memristor-noise robustness analysis (memristor_noise.hpp / main_car_noise.cpp
    // compiled with NOISE_TASK_*). The sign is still given by wVec; of
    // synapseMagnitudes only the absolute value is used.
    std::pair<std::vector<double>,std::vector<double>>
    evalEpisodesPerSynapse(const std::vector<double>& wVec,
                           const std::vector<int>&    aVec,
                           const std::vector<double>& synapseMagnitudes,
                           int nEpisodes, int baseSeed) const;

    // Columns: step,position,velocity,action,reward
    // bestWi: index into WEIGHT_VALS for the logged episode.
    // evalSeed: training evaluate() seed (directSeed=false) or direct episode seed (directSeed=true).
    void exportTrajectory(const std::vector<double>& wVec,
                          const std::vector<int>&    aVec,
                          int bestWi, int evalSeed,
                          const std::string& outFile,
                          bool directSeed = false) const;

    double evaluateOriginal(const Ind& ind, int seed) const;

private:
    std::vector<double> weightVals_;
    int        nInput_;
    int        nOutput_;
    int        nReps_;
    SnnEncoder encoder_;
    SnnDecoder decoder_;
    bool       resetBetweenSteps_;
    double     rewardShapingScale_;
    bool       microActive_;    // snn_micro_active: honour the four fields below
    double     windowMs_;       // ms per env step
    double     tauExc_;         // Izhikevich AMPA conductance decay (ms)
    double     tauInh_;         // Izhikevich GABA conductance decay (ms)
    double     ttfsThreshold_;  // TTFS: observation values below this never spike

    static NeuronType wannActToNeuronType(int actId);

    // synapseMagnitudes (optional): sparse N×N layout like wVec; if not
    // null, it additionally sets net.setSynapseWeight(sid, fabs(synapseMagnitudes[i*N+j]))
    // for each synapse created (see evalEpisodesPerSynapse()).
    Network buildNetwork(const std::vector<double>& wVec,
                         const std::vector<int>&    aVec,
                         const std::vector<double>* synapseMagnitudes = nullptr) const;

    // perSynapseWeights: if true, uses net.step() (per-synapse weights already set
    // by buildNetwork(..., synapseMagnitudes)) instead of net.step(sharedWeight)
    // — sharedWeight is ignored in that case.
    std::pair<double,double> runEpisode(Network& net, double sharedWeight, long long episodeSeed,
                                        bool perSynapseWeights = false) const;
};

} // namespace wann
