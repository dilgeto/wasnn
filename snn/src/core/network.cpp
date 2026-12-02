#include <algorithm>
#include <iostream>
#include "../../include/core/network.hpp"

Network::Network(double timestep, bool allow_recurrent)
    : current_time(0.0), dt(timestep), allow_recurrent(allow_recurrent) {
}

int Network::addNeuron(NeuronType type) {
    int id = neurons.size();
    neurons.emplace_back(type);
    
    // Expand mapping vectors
    post_synapses.push_back(std::vector<int>());
    pre_synapses.push_back(std::vector<int>());
    
    return id;
}

// TODO: include the desired activation function
int Network::addInputNeuron(NeuronType type) {
    int id = addNeuron(type);
    input_neurons.push_back(id);
    return id;
}

// TODO: include the desired activation function
int Network::addOutputNeuron(NeuronType type) {
    int id = addNeuron(type);
    output_neurons.push_back(id);
    return id;
}

int Network::addHiddenNeuron(NeuronType type) {
    int id = addNeuron(type);
    hidden_neurons.push_back(id);
    return id;
}

bool Network::canReach(int start, int target) const {
    // Iterative DFS from 'start' following outgoing synapses
    std::vector<bool> visited(neurons.size(), false);
    std::vector<int> stack = {start};
    while (!stack.empty()) {
        int cur = stack.back(); stack.pop_back();
        if (cur == target) return true;
        if (visited[cur]) continue;
        visited[cur] = true;
        for (int syn_id : post_synapses[cur])
            stack.push_back(synapses[syn_id].getPostNeuronId());
    }
    return false;
}

// Add synapse - topology ONLY, no weight
int Network::addSynapse(int pre_id, int post_id, bool excitatory) {
    // Validation
    if (pre_id < 0 || pre_id >= static_cast<int>(neurons.size()) ||
        post_id < 0 || post_id >= static_cast<int>(neurons.size())) {
        std::cerr << "Error: Invalid neuron IDs in synapse (" 
                  << pre_id << " -> " << post_id << ")" << std::endl;
        return -1;
    }
    
    // Avoid self-connections
    if (pre_id == post_id) {
        std::cerr << "Warning: Self-connection not allowed ("
                  << pre_id << " -> " << post_id << ")" << std::endl;
        return -1;
    }

    // In feed-forward mode, reject synapses that would create a cycle
    if (!allow_recurrent && canReach(post_id, pre_id)) {
        std::cerr << "Warning: Recurrent connection rejected in feed-forward mode ("
                  << pre_id << " -> " << post_id << ")" << std::endl;
        return -1;
    }
    
    int synapse_id = synapses.size();
    synapses.emplace_back(pre_id, post_id, excitatory);
    synapse_weights.push_back(0.0);

    // Update mappings
    post_synapses[pre_id].push_back(synapse_id);
    pre_synapses[post_id].push_back(synapse_id);
    
    return synapse_id;
}

// Simulation step - KEY: receives the shared weight
void Network::step(double shared_weight) {
    // 1. Propagate spikes of the previous step as conductances
    for (size_t i = 0; i < neurons.size(); i++) {
        if (!neurons[i].isEnabled() || !neurons[i].hasSpiked()) continue;
        for (int syn_id : post_synapses[i]) {
            const Synapse& syn = synapses[syn_id];
            if (!syn.isEnabled()) continue;
            int post_id = syn.getPostNeuronId();
            if (!neurons[post_id].isEnabled()) continue;
            double w = syn.getCurrent(shared_weight);
            if (syn.isExcitatory())
                neurons[post_id].addExcConductance(w);
            else
                neurons[post_id].addInhConductance(w);
        }
    }

    // 2. Integrate each enabled neuron
    for (size_t i = 0; i < neurons.size(); i++) {
        if (neurons[i].isEnabled()) neurons[i].step(dt);
    }

    // 3. Advance time
    current_time += dt;
}

// Run the simulation for a duration with a shared weight
void Network::run(double duration, double shared_weight) {
    double end_time = current_time + duration;

    while (current_time < end_time) {
        step(shared_weight);
    }
}

// Sets the (non-negative) magnitude of a synapse for the "per-synapse" mode.
// The sign (excitatory/inhibitory) is still decided by syn.isExcitatory(),
// not by this value.
void Network::setSynapseWeight(int syn_id, double magnitude) {
    synapse_weights[syn_id] = magnitude;
}

// "Per-synapse" simulation step - each synapse uses its own weight instead
// of the shared scalar. Exact copy of step(double) except for the weight source.
void Network::step() {
    for (size_t i = 0; i < neurons.size(); i++) {
        if (!neurons[i].isEnabled() || !neurons[i].hasSpiked()) continue;
        for (int syn_id : post_synapses[i]) {
            const Synapse& syn = synapses[syn_id];
            if (!syn.isEnabled()) continue;
            int post_id = syn.getPostNeuronId();
            if (!neurons[post_id].isEnabled()) continue;
            double w = syn.getCurrent(synapse_weights[syn_id]);
            if (syn.isExcitatory())
                neurons[post_id].addExcConductance(w);
            else
                neurons[post_id].addInhConductance(w);
        }
    }

    for (size_t i = 0; i < neurons.size(); i++) {
        if (neurons[i].isEnabled()) neurons[i].step(dt);
    }

    current_time += dt;
}

void Network::run(double duration) {
    double end_time = current_time + duration;

    while (current_time < end_time) {
        step();
    }
}

// Full network reset
void Network::reset() {
    // Reset neurons
    for (auto& neuron : neurons) {
        neuron.reset();
    }
    
    // Reset time
    current_time = 0.0;
}

// Set input current to a specific neuron
void Network::setInputCurrent(int neuron_id, double current) {
    if (neuron_id >= 0 && neuron_id < static_cast<int>(neurons.size())) {
        neurons[neuron_id].addExcConductance(current);
    }
}

// Set currents to all input neurons
void Network::setInputCurrents(const std::vector<double>& currents) {
    size_t n = std::min(currents.size(), input_neurons.size());
    for (size_t i = 0; i < n; i++) {
        if (neurons[input_neurons[i]].isEnabled())
            neurons[input_neurons[i]].addExcConductance(currents[i]);
    }
}

void Network::setTimeConstants(double tau_exc, double tau_inh) {
    for (auto& n : neurons) {
        n.setTauExc(tau_exc);
        n.setTauInh(tau_inh);
    }
}

// Get the spike state of all neurons
std::vector<bool> Network::getSpikes() const {
    std::vector<bool> spikes(neurons.size());
    for (size_t i = 0; i < neurons.size(); i++) {
        spikes[i] = neurons[i].hasSpiked();
    }
    return spikes;
}

// Get spikes of output neurons only
std::vector<bool> Network::getOutputSpikes() const {
    std::vector<bool> spikes(output_neurons.size());
    for (size_t i = 0; i < output_neurons.size(); i++) {
        const auto& n = neurons[output_neurons[i]];
        spikes[i] = n.isEnabled() && n.hasSpiked();
    }
    return spikes;
}

// Get voltages of all neurons
std::vector<double> Network::getVoltages() const {
    std::vector<double> voltages(neurons.size());
    for (size_t i = 0; i < neurons.size(); i++) {
        voltages[i] = neurons[i].getVoltage();
    }
    return voltages;
}

// Debug information
void Network::printInfo() const {
    std::cout << "\n=== Network Information ===" << std::endl;
    std::cout << "Total neurons: " << neurons.size() << std::endl;
    std::cout << "  Input neurons: " << input_neurons.size() << std::endl;
    std::cout << "  Hidden neurons: " << hidden_neurons.size() << std::endl;
    std::cout << "  Output neurons: " << output_neurons.size() << std::endl;
    std::cout << "Total synapses: " << synapses.size() << std::endl;
    std::cout << "Current time: " << current_time << " ms" << std::endl;
    std::cout << "Timestep: " << dt << " ms" << std::endl;
    
    // Compute memory usage
    size_t neuron_mem = neurons.size() * sizeof(IzhikevichNeuron);
    size_t synapse_mem = synapses.size() * sizeof(Synapse);
    size_t total_mem = neuron_mem + synapse_mem;
    
    std::cout << "Memory usage:" << std::endl;
    std::cout << "  Neurons: " << neuron_mem / 1024.0 << " KB" << std::endl;
    std::cout << "  Synapses: " << synapse_mem / 1024.0 << " KB" << std::endl;
    std::cout << "  Total: " << total_mem / 1024.0 << " KB" << std::endl;
    std::cout << "=========================" << std::endl;
}

// Show the network topology
void Network::printTopology() const {
    std::cout << "\n=== Network Topology ===" << std::endl;
    
    std::cout << "\nInput neurons: ";
    for (int id : input_neurons) {
        std::cout << id << " ";
    }
    std::cout << std::endl;
    
    std::cout << "Hidden neurons: ";
    for (int id : hidden_neurons) {
        std::cout << id << " ";
    }
    std::cout << std::endl;
    
    std::cout << "Output neurons: ";
    for (int id : output_neurons) {
        std::cout << id << " ";
    }
    std::cout << std::endl;
    
    std::cout << "\nConnections:" << std::endl;
    for (size_t i = 0; i < synapses.size(); i++) {
        const auto& syn = synapses[i];
        std::cout << "  [" << i << "] " 
                  << syn.getPreNeuronId() << " -> " 
                  << syn.getPostNeuronId() << std::endl;
    }
    std::cout << "=========================" << std::endl;
}

void Network::applyInputSpikes(
    const std::vector<std::vector<double>>& encoded_spikes,
    double current_time) {
    
    size_t n = std::min(encoded_spikes.size(), input_neurons.size());
    
    for (size_t i = 0; i < n; i++) {
        int neuron_id = input_neurons[i];
        
        // Check whether there is any spike at the current time
        for (double spike_time : encoded_spikes[i]) {
            // If the spike occurs at this time step (with tolerance)
            if (std::abs(spike_time - current_time) < dt / 2.0) {
                // Inject strong current to force a spike
                neurons[neuron_id].addExcConductance(100.0);
            }
        }
    }
}

std::vector<std::vector<double>> Network::runAndCollectOutputSpikes(
    double duration,
    double shared_weight) {
    
    std::vector<std::vector<double>> output_spike_times(output_neurons.size());
    
    double start_time = current_time;
    double end_time = start_time + duration;
    
    while (current_time < end_time) {
        step(shared_weight);
        
        // Collect output spikes
        for (size_t i = 0; i < output_neurons.size(); i++) {
            if (neurons[output_neurons[i]].hasSpiked()) {
                output_spike_times[i].push_back(current_time - start_time);
            }
        }
    }
    
    return output_spike_times;
}

void Network::fastReset() {
    for (auto& neuron : neurons) {
        neuron.reset();
    }
    current_time = 0.0;
}

// ===== MUTATIONS =====

Network::NeuronInsertionResult Network::insertNeuron(int syn_id, NeuronType type) {
    NeuronInsertionResult fail{-1, -1, -1, -1};
    if (syn_id < 0 || syn_id >= static_cast<int>(synapses.size())) {
        std::cerr << "insertNeuron: invalid synapse ID " << syn_id << std::endl;
        return fail;
    }

    int pre_id  = synapses[syn_id].getPreNeuronId();
    int post_id = synapses[syn_id].getPostNeuronId();
    bool exc    = synapses[syn_id].isExcitatory();

    // Disable the original synapse (reversible)
    synapses[syn_id].disable();

    int new_id  = addHiddenNeuron(type);
    int syn_in  = addSynapse(pre_id, new_id,  exc);
    int syn_out = addSynapse(new_id, post_id, exc);

    return {new_id, syn_in, syn_out, syn_id};
}

// ===== ENABLE / DISABLE (WANN) =====

void Network::disableSynapse(int syn_id) {
    if (syn_id >= 0 && syn_id < static_cast<int>(synapses.size()))
        synapses[syn_id].disable();
}

void Network::enableSynapse(int syn_id) {
    if (syn_id >= 0 && syn_id < static_cast<int>(synapses.size()))
        synapses[syn_id].enable();
}

void Network::disableNeuron(int neuron_id) {
    if (neuron_id >= 0 && neuron_id < static_cast<int>(neurons.size()))
        neurons[neuron_id].disable();
}

void Network::enableNeuron(int neuron_id) {
    if (neuron_id >= 0 && neuron_id < static_cast<int>(neurons.size()))
        neurons[neuron_id].enable();
}

size_t Network::getActiveNeuronCount() const {
    size_t count = 0;
    for (const auto& n : neurons) if (n.isEnabled()) count++;
    return count;
}

size_t Network::getActiveSynapseCount() const {
    size_t count = 0;
    for (const auto& s : synapses) if (s.isEnabled()) count++;
    return count;
}

// ===== TOPOLOGY REMOVAL =====

bool Network::isIsolated(int id) const {
    return post_synapses[id].empty() && pre_synapses[id].empty();
}

// Removes a synapse and updates the adjacency mappings (without cascade).
// Uses swap-and-pop to keep vectors contiguous.
void Network::removeSynapseOnly(int syn_id) {
    int pre_id  = synapses[syn_id].getPreNeuronId();
    int post_id = synapses[syn_id].getPostNeuronId();

    // Delete from the adjacency lists
    auto& out = post_synapses[pre_id];
    out.erase(std::remove(out.begin(), out.end(), syn_id), out.end());
    auto& in = pre_synapses[post_id];
    in.erase(std::remove(in.begin(), in.end(), syn_id), in.end());

    int last = static_cast<int>(synapses.size()) - 1;
    if (syn_id != last) {
        // The last synapse moves to position syn_id; update references
        int lp = synapses[last].getPreNeuronId();
        int lq = synapses[last].getPostNeuronId();
        std::replace(post_synapses[lp].begin(), post_synapses[lp].end(), last, syn_id);
        std::replace(pre_synapses[lq].begin(),  pre_synapses[lq].end(),  last, syn_id);
        synapses[syn_id] = synapses[last];
    }
    synapses.pop_back();
}

// Removes a neuron (assumes it no longer has synapses) and updates indices (without cascade).
void Network::removeNeuronOnly(int neuron_id) {
    // Remove from its role list
    for (auto* list : {&input_neurons, &hidden_neurons, &output_neurons}) {
        list->erase(std::remove(list->begin(), list->end(), neuron_id), list->end());
    }

    int last = static_cast<int>(neurons.size()) - 1;
    if (neuron_id != last) {
        // The last neuron moves to neuron_id; update synapses and role lists
        for (int sid : post_synapses[last])
            synapses[sid].setPreNeuronId(neuron_id);
        for (int sid : pre_synapses[last])
            synapses[sid].setPostNeuronId(neuron_id);

        for (auto* list : {&input_neurons, &hidden_neurons, &output_neurons})
            std::replace(list->begin(), list->end(), last, neuron_id);

        neurons[neuron_id]       = neurons[last];
        post_synapses[neuron_id] = post_synapses[last];
        pre_synapses[neuron_id]  = pre_synapses[last];
    }
    neurons.pop_back();
    post_synapses.pop_back();
    pre_synapses.pop_back();
}

void Network::cascadeRemoveIsolated() {
    bool changed = true;
    while (changed) {
        changed = false;
        for (int id : hidden_neurons) {
            if (isIsolated(id)) {
                removeNeuronOnly(id);
                changed = true;
                break;  // hidden_neurons changed; restart iteration
            }
        }
    }
}

void Network::removeSynapse(int syn_id) {
    if (syn_id < 0 || syn_id >= static_cast<int>(synapses.size())) {
        std::cerr << "removeSynapse: invalid ID " << syn_id << std::endl;
        return;
    }
    removeSynapseOnly(syn_id);
    cascadeRemoveIsolated();
}

void Network::removeNeuron(int neuron_id) {
    if (neuron_id < 0 || neuron_id >= static_cast<int>(neurons.size())) {
        std::cerr << "removeNeuron: invalid ID " << neuron_id << std::endl;
        return;
    }

    // Remove all connected synapses
    while (!post_synapses[neuron_id].empty())
        removeSynapseOnly(post_synapses[neuron_id][0]);
    while (!pre_synapses[neuron_id].empty())
        removeSynapseOnly(pre_synapses[neuron_id][0]);

    removeNeuronOnly(neuron_id);
    cascadeRemoveIsolated();
}
