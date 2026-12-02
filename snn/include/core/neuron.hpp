#ifndef NEURON_HPP
#define NEURON_HPP

#include <random>

// The first 6 are Izhikevich's classic cortical/thalamic classes
// (Fig. 2 of Izhikevich, "Which Model to Use for Cortical Spiking Neurons?",
// IEEE Trans. Neural Networks 15(5), 2004). The following 19 cover the 20
// firing patterns of Fig. 1 of the same work (RESONATOR already covers the
// "Resonator" pattern of that figure, with almost identical (a,b,c,d), so it
// is not duplicated).
//
// Note: some pairs share exactly the same (a,b,c,d) in Izhikevich's original table
// — the different behaviour that gives each its name depends on the
// input current protocol (brief pulse, ramp, negative pulse
// followed by release), not only on the model parameters. With the
// current they actually receive from the evolved network they may
// behave identically to their pair:
//   SPIKE_LATENCY == TONIC_SPIKING (same a,b,c,d)
//   INTEGRATOR == CLASS1_EXCITABLE (same a,b,c,d)
//   THRESHOLD_VARIABILITY == REBOUND_SPIKE (same a,b,c,d)
enum class NeuronType {
    REGULAR_SPIKING,
    FAST_SPIKING,
    INTRINSICALLY_BURSTING,
    CHATTERING,
    LOW_THRESHOLD_SPIKING,
    RESONATOR,
    TONIC_SPIKING,
    PHASIC_SPIKING,
    TONIC_BURSTING,
    PHASIC_BURSTING,
    MIXED_MODE,
    SPIKE_FREQUENCY_ADAPTATION,
    CLASS1_EXCITABLE,
    CLASS2_EXCITABLE,
    SPIKE_LATENCY,
    SUBTHRESHOLD_OSCILLATIONS,
    INTEGRATOR,
    REBOUND_SPIKE,
    REBOUND_BURST,
    THRESHOLD_VARIABILITY,
    BISTABILITY,
    DEPOLARIZING_AFTERPOTENTIAL,
    ACCOMMODATION,
    INHIBITION_INDUCED_SPIKING,
    INHIBITION_INDUCED_BURSTING
};

// Izhikevich neuron, ported from ANNarchy.
//
// The model is the Izhikevich (2003, 2004) neuron as it is defined in ANNarchy
// (Vitay, Dinkelbach & Hamker, 2015, Front. Neuroinform. 9:19,
// doi:10.3389/fninf.2015.00019), and in particular the IZHIKEVICH neuron of
// ANNarchy-NEAT (bastianloyola), the spiking NEAT implementation whose
// encoders are also ported in encoding/rlEncoder.hpp:
//
//   I         = g_exc - g_inh + i_offset + noise * Uniform(-0.5, 0.5)
//   dv/dt     = 0.04*v*v + 5*v + 140 - u + I
//   du/dt     = a*(b*v - u)
//   tau_exc * dg_exc/dt = -g_exc,   tau_inh * dg_inh/dt = -g_inh
//   spike: v >= 30    reset: v = c, u += d
//
// The variable and parameter names (g_exc, g_inh, i_offset, noise) follow ANNarchy's.
// Differences from the ANNarchy-NEAT neuron:
//   * separate excitatory/inhibitory time constants (defaults 5 / 10 ms;
//     ANNarchy-NEAT uses a single tau_I = 10 ms for both);
//   * v and u are integrated with explicit Euler in two dt/2 sub-steps
//     (as in Izhikevich's original code), with the conductances decayed
//     exactly (g *= exp(-dt/tau)) once per step;
//   * v/u are clamped to a wide numerical safety range (see V_SAFETY_*);
//   * the (a, b, c, d) presets of NeuronType come from Izhikevich (2004).
class IzhikevichNeuron {
private:
    // Parameters of the differential equations
    double a; // Recovery rate
    double b; // Sensitivity to v
    double c; // Voltage reset
    double d; // Increase of u after the spike
    double v; // Membrane potential (voltage)
    double u; // Recovery
    double i_offset; // Constant offset current (mA)
    double noise;    // Amplitude of uniform noise [-0.5, 0.5] * noise
    bool spiked;     // Indicates whether the neuron fires or not
    bool enabled;    // false = disabled (WANN: does not take part in the simulation)
    double g_exc;   // Excitatory conductance (AMPA)
    double g_inh;   // Inhibitory conductance (GABA)
    double tau_exc; // AMPA time constant (ms)
    double tau_inh; // GABA time constant (ms)

    static constexpr double V_THRESHOLD = 30.0;
    // Numerical safety net (NOT the firing threshold — that is still
    // V_THRESHOLD): some combinations (a,b,c,d) — e.g. BISTABILITY
    // (a=1, b=1.5) — can make the 0.04*v*v term of the Izhikevich
    // model diverge to Inf/NaN under Euler with dt=1ms. v/u are clamped to
    // these ranges after each sub-step ONLY to cut that divergence.
    // Deliberately far outside any normal trajectory — a healthy
    // spike can overshoot V_THRESHOLD by a few tens within
    // a sub-step (verified with the 6 original types: spike count
    // and v identical with and without this clamp) and these bounds do not touch it.
    // Do not use V_THRESHOLD as the upper bound: that DOES alter the dynamics of
    // well-behaved neurons near the threshold (tested empirically).
    static constexpr double V_SAFETY_MAX = 1.0e4;
    static constexpr double V_SAFETY_MIN = -1.0e4;
    static constexpr double U_SAFETY_LIMIT = 1.0e6;

    // Noise generator (thread-local to avoid race conditions)
    static thread_local std::mt19937 rng;
    static thread_local std::uniform_real_distribution<double> uniform;

public:
    IzhikevichNeuron(NeuronType type, double i_offset = 0.0, double noise = 0.0,
                     double tau_exc = 5.0, double tau_inh = 10.0);
    IzhikevichNeuron(double a, double b, double c, double d,
                     double i_offset = 0.0, double noise = 0.0,
                     double tau_exc = 5.0, double tau_inh = 10.0);

    void step(double dt);
    void addExcConductance(double g);  // Excitatory conductance: g_exc += g
    void addInhConductance(double g);  // Inhibitory conductance: g_inh += g
    void reset();

    bool hasSpiked() const { return spiked; }
    bool isEnabled() const { return enabled; }
    void enable()          { enabled = true; }
    void disable()         { enabled = false; }
    double getVoltage() const { return v; }
    double getRecovery() const { return u; }
    double getGExc() const { return g_exc; }
    double getGInh() const { return g_inh; }

    void setNeuronType(NeuronType type);

    void setVoltage(double voltage) { v = voltage; }
    void setRecovery(double recovery) { u = recovery; }
    void setIOffset(double offset) { i_offset = offset; }
    void setNoise(double n) { noise = n; }
    void setTauExc(double tau) { tau_exc = tau; }
    void setTauInh(double tau) { tau_inh = tau; }

    double getIOffset() const { return i_offset; }
    double getNoise() const { return noise; }
};

#endif
