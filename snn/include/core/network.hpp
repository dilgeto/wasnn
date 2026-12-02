#ifndef NETWORK_HPP
#define NETWORK_HPP

#include <cstddef>
#include <vector>
#include "neuron.hpp"
#include "synapse.hpp"

class Network {
private:
    // Main containers
    std::vector<IzhikevichNeuron> neurons;
    std::vector<Synapse> synapses;

    // Weight per synapse for the "per-synapse" mode (see setSynapseWeight()).
    // Parallel to `synapses` (same index = same synapse id), 0.0 by
    // default. Only kept in sync on additions (addSynapse); it is not
    // re-synchronised in removeSynapse/insertNeuron/cascade of isolated neurons — valid
    // only on a freshly built network that is not mutated again after
    // the weights are set (the use case: evaluating an already trained topology).
    std::vector<double> synapse_weights;

    // Mapping for fast access to connections
    // post_synapses[i] = list of indices of synapses that LEAVE neuron i
    std::vector<std::vector<int>> post_synapses;
    
    // pre_synapses[i] = list of indices of synapses that ARRIVE at neuron i
    std::vector<std::vector<int>> pre_synapses;
    
    // Layer information
    std::vector<int> input_neurons;
    std::vector<int> output_neurons;
    std::vector<int> hidden_neurons;
    
    // Simulation state
    double current_time;
    double dt;

    // Topology
    bool allow_recurrent;

    // Internal removal helpers
    void removeSynapseOnly(int syn_id);
    void removeNeuronOnly(int neuron_id);
    bool isIsolated(int neuron_id) const;
    void cascadeRemoveIsolated();

    // Returns true if 'target' is reachable from 'start' following outgoing synapses
    bool canReach(int start, int target) const;
    
public:
    // Constructor y copia
    Network(double timestep = 1.0, bool allow_recurrent = true);
    Network* clone() const { return new Network(*this); }
    
    // Network construction
    int addNeuron(NeuronType type);
    int addInputNeuron(NeuronType type);
    int addOutputNeuron(NeuronType type);
    int addHiddenNeuron(NeuronType type);
    
    // Add synapse WITHOUT weight
    int addSynapse(int pre_id, int post_id, bool excitatory = true);

    // Topology removal (with cascade: hidden neurons left isolated are removed)
    void removeSynapse(int syn_id);
    void removeNeuron(int neuron_id);

    // Result of insertNeuron: IDs needed to revert the mutation
    struct NeuronInsertionResult {
        int neuron_id;    // new hidden neuron (-1 if it failed)
        int syn_in;       // synapse pre → new neuron
        int syn_out;      // synapse new neuron → post
        int syn_disabled; // original disabled synapse
    };

    // Mutation: inserts a hidden neuron by disabling the existing synapse.
    // The two new synapses inherit the original g_type.
    NeuronInsertionResult insertNeuron(int syn_id, NeuronType type = NeuronType::REGULAR_SPIKING);

    // Enable / disable elements (reversible, WANN style)
    void disableSynapse(int syn_id);
    void enableSynapse(int syn_id);
    void disableNeuron(int neuron_id);
    void enableNeuron(int neuron_id);
    
    // Simulation - the shared weight is passed as a parameter
    void step(double shared_weight);
    void reset();
    void run(double duration, double shared_weight);

    // "Per-synapse" variants: they use the weight set per synapse via
    // setSynapseWeight() instead of a shared scalar. They neither modify nor
    // share code with step(double)/run(double,double) — see the comment
    // on `synapse_weights` above about their scope.
    void setSynapseWeight(int syn_id, double magnitude);
    void step();
    void run(double duration);

    // Input/Output
    void setInputCurrent(int neuron_id, double current);
    void setInputCurrents(const std::vector<double>& currents);
    
    std::vector<bool> getSpikes() const;
    std::vector<bool> getOutputSpikes() const;
    std::vector<double> getVoltages() const;
    std::vector<int> getOutputNeuronIds() const { return output_neurons; }
    std::vector<int> getInputNeuronIds() const { return input_neurons; }
    
    // Recurrence
    void setRecurrent(bool recurrent) { allow_recurrent = recurrent; }
    bool isRecurrent() const { return allow_recurrent; }

    // Network information
    size_t getNeuronCount() const { return neurons.size(); }
    size_t getSynapseCount() const { return synapses.size(); }
    size_t getActiveNeuronCount() const;
    size_t getActiveSynapseCount() const;
    size_t getInputCount() const { return input_neurons.size(); }
    size_t getOutputCount() const { return output_neurons.size(); }
    double getCurrentTime() const { return current_time; }
    double getTimestep() const { return dt; }
    
    // Direct access (for analysis)
    const IzhikevichNeuron& getNeuron(int id) const { return neurons[id]; }
    void setNeuronType(int neuron_id, NeuronType type) { neurons[neuron_id].setNeuronType(type); }

    // Applies the same conductance decay time constants
    // (AMPA/GABA) to ALL neurons of the network. Call after building
    // the complete topology (new neurons added afterwards are not
    // retroactively affected if it is called before).
    void setTimeConstants(double tau_exc, double tau_inh);
    void setSynapseExcitatory(int syn_id, bool excitatory) { synapses[syn_id].setExcitatory(excitatory); }
    const Synapse& getSynapse(int id) const { return synapses[id]; }
    
    // Debug
    void printInfo() const;
    void printTopology() const;
    
    // Methods for RL

    // Apply spikes encoded directly to input neurons
    void applyInputSpikes(const std::vector<std::vector<double>>& encoded_spikes,
                         double current_time);
    
    // Run and collect output spikes during a window
    std::vector<std::vector<double>> runAndCollectOutputSpikes(
        double duration,
        double shared_weight);
    
    // Fast reset (without clearing the topology)
    void fastReset();
};

#endif