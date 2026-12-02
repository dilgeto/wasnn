// memristor_noise.hpp
// Memristor noise model to evaluate networks (e.g. WANN) in C++17.
//
// Two noise sources, with different temporal nature:
//   1) WRITE (programming) noise: sampled ONCE per "loaded chip"
//      and stays fixed during the whole inference.
//   2) READ noise: re-sampled at EVERY inference (every read of the device).
//
// Weight mapping with a differential pair: w = (G+ - G-) * (w_max / g_max).
//
// This file has four independent models:
//   - DeviceModel / NoisyCrossbar: simple two-coefficient model (original placeholder,
//     useful for generic sensitivity sweeps; its coefficients are NOT calibrated
//     against any real device — see TODO).
//   - PCMDeviceModel / PCMNoisyCrossbar: literal port of
//     `aihwkit.inference.noise.pcm.PCMLikeNoiseModel` (IBM aihwkit, MIT license),
//     fitted to real PCM measurements — Nandakumar et al., ICECS (2019). It includes
//     programming noise, power-law drift and accumulated
//     read noise (1/f).
//   - ReRamWan2022DeviceModel / ReRamWan2022NoisyCrossbar: literal port of
//     `aihwkit.inference.noise.reram.ReRamWan2022NoiseModel` (same library/license),
//     fitted to data published by Wan et al., Nature (2022) for ReRAM — no continuous
//     drift law, only three measured time instants (1 s / 1 day / 2 days).
//   - ReRamCMODeviceModel / ReRamCMONoisyCrossbar: literal port of
//     `aihwkit.inference.noise.reram.ReRamCMONoiseModel` (same library/license),
//     fitted to filamentary CMO/HfOx ReRAM devices (Falcone et al., IBM Research
//     Europe-Zurich). Unlike the other two: it DOES have continuous drift in log(t)
//     (like PCM), but `g_max`/`g_min` have no default value in aihwkit (they must be
//     set with your own measurements) and the programming polynomial is not normalised by
//     g_max — see the notes next to the struct.
//
// Source of the ported models (verified line by line against the source code,
// "master" revision read on 2026-10-08/2026-10-14):
//   https://github.com/IBM/aihwkit/blob/master/src/aihwkit/inference/noise/pcm.py
//   https://github.com/IBM/aihwkit/blob/master/src/aihwkit/inference/noise/reram.py
//   https://github.com/IBM/aihwkit/blob/master/src/aihwkit/inference/noise/base.py
// aihwkit is MIT licensed (IBM); this port reimplements only the scalar formulas
// (no Tensor/batch, no PyTorch) to fit with the rest of this header.
//
// TODO: the coefficients of DeviceModel (the simple model) are PLACEHOLDERS. Those of
//       PCMDeviceModel/ReRamWan2022DeviceModel/ReRamCMODeviceModel ARE fitted to
//       real devices (see the citations above), but they are still generic ones from the
//       literature, not calibrated to this project's specific chip/device —
//       replace them if those measurements are available.

#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <vector>

namespace memnoise {

// Finite conductance levels: a real device can only settle in one
// of N distinguishable states between 0 and g_max (finite programming/
// verification resolution), not at any continuous value. n_levels <= 1 = not
// quantized (the usual behaviour, preserved exactly). It is applied only to the
// ALREADY WRITTEN state (in program(), after the programming noise) — not at each
// read, which is still a continuous measurement of that fixed physical state.
namespace detail {
inline double quantizeConductance(double g, double g_max, int n_levels) {
    if (n_levels <= 1) return g;
    const double step = g_max / static_cast<double>(n_levels - 1);
    return std::clamp(std::round(g / step) * step, 0.0, g_max);
}
}  // namespace detail

struct DeviceModel {
    double g_max = 1.0;                 // maximum conductance (arbitrary unit, e.g. µS)

    // sigma_prog(g) = g_max * max(c0 + c1*u + c2*u^2, 0),  u = g / g_max  (state-dependent)
    double c0 = 0.03, c1 = 0.0, c2 = 0.0;

    // sigma_read(g) = g_max * r0 * u^read_exp
    //   read_exp = 0   -> constant noise
    //   read_exp = 0.5 -> ~sqrt(g) dependence
    double r0 = 0.01;
    double read_exp = 0.5;

    // Distinguishable conductance levels when programming (<=1 = continuous).
    int n_levels = 0;

    double sigma_prog(double g) const {
        const double u = std::clamp(g / g_max, 0.0, 1.0);
        return g_max * std::max(c0 + c1 * u + c2 * u * u, 0.0);
    }
    double sigma_read(double g) const {
        const double u = std::clamp(g / g_max, 0.0, 1.0);
        return g_max * r0 * (read_exp == 0.0 ? 1.0 : std::pow(u, read_exp));
    }
};

class NoisyCrossbar {
public:
    // weights: logical weights (one entry per active connection). w_max: |w| that maps to g_max.
    NoisyCrossbar(std::vector<double> weights, double w_max, DeviceModel dev)
        : dev_(dev), w_max_(w_max), n_(weights.size()),
          g_target_pos_(n_), g_target_neg_(n_), g_prog_pos_(n_), g_prog_neg_(n_) {
        for (size_t i = 0; i < n_; ++i) {
            const double g = std::clamp(std::abs(weights[i]) / w_max_, 0.0, 1.0) * dev_.g_max;
            g_target_pos_[i] = weights[i] > 0 ? g : 0.0;
            g_target_neg_[i] = weights[i] < 0 ? g : 0.0;
        }
        g_prog_pos_ = g_target_pos_;
        g_prog_neg_ = g_target_neg_;
    }

    // (1) Load noise: call ONCE per simulated chip instance.
    template <class RNG>
    void program(RNG& rng) {
        std::normal_distribution<double> Z(0.0, 1.0);
        auto draw = [&](double g) {
            const double gp = std::clamp(g + dev_.sigma_prog(g) * Z(rng), 0.0, dev_.g_max);
            return detail::quantizeConductance(gp, dev_.g_max, dev_.n_levels);
        };
        for (size_t i = 0; i < n_; ++i) {
            g_prog_pos_[i] = draw(g_target_pos_[i]);
            g_prog_neg_[i] = draw(g_target_neg_[i]);
        }
    }

    // (2) Read noise: call at EVERY inference. Returns the effective weights.
    template <class RNG>
    void read_weights(RNG& rng, std::vector<double>& out) const {
        out.resize(n_);
        std::normal_distribution<double> Z(0.0, 1.0);
        auto rd = [&](double g) {
            return std::clamp(g + dev_.sigma_read(g) * Z(rng), 0.0, dev_.g_max);
        };
        const double scale = w_max_ / dev_.g_max;
        for (size_t i = 0; i < n_; ++i)
            out[i] = (rd(g_prog_pos_[i]) - rd(g_prog_neg_[i])) * scale;
    }

    size_t size() const { return n_; }

private:
    DeviceModel dev_;
    double w_max_;
    size_t n_;
    std::vector<double> g_target_pos_, g_target_neg_, g_prog_pos_, g_prog_neg_;
};

// ===========================================================================
// Port from aihwkit: shared polynomial programming noise
// ===========================================================================
//
// Both PCMLikeNoiseModel.apply_programming_noise_to_conductance and
// ReRamWan2022NoiseModel._apply_poly in aihwkit implement exactly the same body
// (they are duplicated in the original Python, they do not share a function): a polynomial in
// ascending powers of u = g_target/g_max, rescaled by g_max/g_max_ref, used as the
// standard deviation of additive Gaussian noise on g_target, clipped to >= 0 (with no
// upper bound — that is how it is in aihwkit, it is not an oversight of this port).
namespace detail {

template <class RNG>
double applyPolyProgrammingNoise(double g_target, const std::vector<double>& coeff,
                                  double g_max, double g_max_ref, double noise_scale,
                                  RNG& rng) {
    double mat = 1.0;
    double sig = coeff.empty() ? 0.0 : coeff[0];
    for (size_t i = 1; i < coeff.size(); ++i) {
        mat *= g_target / g_max;
        sig += mat * coeff[i];
    }
    sig *= g_max / g_max_ref;
    std::normal_distribution<double> Z(0.0, 1.0);
    return std::max(g_target + noise_scale * sig * Z(rng), 0.0);
}

}  // namespace detail

// ===========================================================================
// Port of PCMLikeNoiseModel (aihwkit.inference.noise.pcm), fitted to real PCM —
// Nandakumar et al., ICECS (2019): https://ieeexplore.ieee.org/abstract/document/8964852
// ===========================================================================
struct PCMDeviceModel {
    double g_max = 25.0;  // µS; the genome's |w_max| is mapped to this value.

    // Coefficients of the programming-noise polynomial (ascending: c0 + c1*u + c2*u^2,
    // u = g/g_max), fitted by IBM at a reference g_max = 25 µS.
    std::vector<double> prog_coeff = {0.26348, 1.9650, -1.1731};
    double prog_coeff_g_max_reference = 25.0;
    double prog_noise_scale = 1.0;
    double read_noise_scale = 1.0;
    double drift_scale = 1.0;

    double t_read = 250.0e-9;  // s; parameter of the 1/f noise fit.
    double t_0 = 20.0;         // s; "first read instant" of the drift fit.

    // Distinguishable conductance levels when programming (<=1 = continuous, by
    // default — that is how aihwkit's original model came, which assumes continuous
    // conductance). It does not represent any data of Nandakumar et al.; it is an
    // additional mechanism to study the effect of a finite programming resolution.
    int n_levels = 0;
};

// Same differential pair (G+/G-) as NoisyCrossbar, but with power-law drift and
// accumulated read noise depending on the time elapsed since
// programming (t_inference, in seconds). The drift coefficient nu is drawn ONCE
// per branch in program() and reused in all reads of that chip — just as
// aihwkit separates apply_programming_noise() (once) from apply_drift_noise() (per read):
// aihwkit's convenience function apply_noise(), on the other hand, redraws nu on
// every call, and therefore is NOT suitable for modelling one same chip read several times (its own
// docstring says so).
class PCMNoisyCrossbar {
public:
    PCMNoisyCrossbar(std::vector<double> weights, double w_max, PCMDeviceModel dev)
        : dev_(dev), w_max_(w_max), n_(weights.size()),
          g_target_pos_(n_), g_target_neg_(n_), g_prog_pos_(n_), g_prog_neg_(n_),
          nu_pos_(n_), nu_neg_(n_) {
        for (size_t i = 0; i < n_; ++i) {
            const double g = std::clamp(std::abs(weights[i]) / w_max_, 0.0, 1.0) * dev_.g_max;
            g_target_pos_[i] = weights[i] > 0 ? g : 0.0;
            g_target_neg_[i] = weights[i] < 0 ? g : 0.0;
        }
        g_prog_pos_ = g_target_pos_;
        g_prog_neg_ = g_target_neg_;
    }

    // (1) Write noise + draw of nu (drift): call ONCE per simulated chip.
    template <class RNG>
    void program(RNG& rng) {
        for (size_t i = 0; i < n_; ++i) {
            g_prog_pos_[i] = detail::quantizeConductance(detail::applyPolyProgrammingNoise(
                g_target_pos_[i], dev_.prog_coeff, dev_.g_max, dev_.prog_coeff_g_max_reference,
                dev_.prog_noise_scale, rng), dev_.g_max, dev_.n_levels);
            g_prog_neg_[i] = detail::quantizeConductance(detail::applyPolyProgrammingNoise(
                g_target_neg_[i], dev_.prog_coeff, dev_.g_max, dev_.prog_coeff_g_max_reference,
                dev_.prog_noise_scale, rng), dev_.g_max, dev_.n_levels);
            // nu is drawn from the ORIGINAL (pre-noise) target, as in aihwkit
            // (generate_drift_coefficients is called with g_target, not with g_prog).
            nu_pos_[i] = sampleDriftNu(g_target_pos_[i], rng);
            nu_neg_[i] = sampleDriftNu(g_target_neg_[i], rng);
        }
    }

    // (2) Drift + accumulated read noise (1/f) at t_inference seconds after
    // programming. Call at EVERY inference; nu is fixed, the read noise is new
    // each time.
    template <class RNG>
    void read_weights(RNG& rng, double t_inference, std::vector<double>& out) const {
        out.resize(n_);
        const double scale = w_max_ / dev_.g_max;
        for (size_t i = 0; i < n_; ++i) {
            const double gp = driftAndRead(g_prog_pos_[i], nu_pos_[i], t_inference, rng);
            const double gn = driftAndRead(g_prog_neg_[i], nu_neg_[i], t_inference, rng);
            out[i] = (gp - gn) * scale;
        }
    }

    size_t size() const { return n_; }

private:
    // generate_drift_coefficients: nu = |mu(u) + sigma(u)*Z|, u = |g_target|/g_max,
    // with mu/sigma fitted piecewise (in log(u)) and clipped to the measured ranges.
    template <class RNG>
    double sampleDriftNu(double g_target, RNG& rng) const {
        constexpr double kZeroClip = 1e-7;  // avoids log(0) when g_target == 0
        const double g_rel = std::max(std::fabs(g_target) / dev_.g_max, kZeroClip);
        const double lg = std::log(g_rel);
        const double mu = std::clamp(-0.0155 * lg + 0.0244, 0.049, 0.1);
        const double sig = std::clamp(-0.0125 * lg - 0.0059, 0.008, 0.045);
        std::normal_distribution<double> Z(0.0, 1.0);
        return dev_.drift_scale * std::fabs(mu + sig * Z(rng));
    }

    // apply_drift_noise_to_conductance: power-law drift from g_prog, plus accumulated
    // 1/f noise whose variance grows with log(time elapsed since programming).
    template <class RNG>
    double driftAndRead(double g_prog, double nu, double t_inference, RNG& rng) const {
        const double t = t_inference + dev_.t_0;
        const double g_drift = (t > dev_.t_0) ? g_prog * std::pow(t / dev_.t_0, -nu) : g_prog;
        const double q_s = std::min(
            0.0088 / std::max(std::pow(std::fabs(g_prog) / dev_.g_max, 0.65), 1e-3), 0.2);
        const double sig_noise = q_s * std::sqrt(std::log((t + dev_.t_read) / (2.0 * dev_.t_read)));
        std::normal_distribution<double> Z(0.0, 1.0);
        const double g_final =
            g_drift + std::fabs(g_drift) * dev_.read_noise_scale * sig_noise * Z(rng);
        return std::max(g_final, 0.0);
    }

    PCMDeviceModel dev_;
    double w_max_;
    size_t n_;
    std::vector<double> g_target_pos_, g_target_neg_, g_prog_pos_, g_prog_neg_, nu_pos_, nu_neg_;
};

// ===========================================================================
// Port of ReRamWan2022NoiseModel (aihwkit.inference.noise.reram), fitted to published
// ReRAM data — Wan et al., Nature (2022): https://www.nature.com/articles/s41586-022-04992-8
// ===========================================================================
//
// Unlike PCM, this model does NOT have a continuous drift law: the authors only
// had measurements at three fixed instants (1 s, 1 day, 2 days), each with its
// own 4th-degree polynomial fit. read_weights() must be called with t_inference
// EXACTLY equal to one of those keys (like aihwkit, which raises ArgumentError
// otherwise) — there is no way to interpolate to an intermediate instant with this model.
//
// Note on a default value of aihwkit: its __init__, when coeff_dic is not passed,
// only assigns the attribute `prog_coeff_g_max_reference = 40.0`, but `_apply_poly`
// actually reads `self.coeff_g_max_reference` (previously set to `self.g_max`, not to 40.0) —
// a name mismatch that, in aihwkit's default configuration, leaves the
// g_max/g_max_ref rescaling at 1.0 unless the g_max used is already 40 µS or the user
// passes coeff_g_max_reference=40.0 explicitly. Here it is deliberately fixed: g_max and
// coeff_g_max_reference default to 40.0 (the real reference value of the
// fit, according to aihwkit's own docstring), so that the rescaling does what the
// paper documents instead of reproducing that bug.
struct ReRamWan2022DeviceModel {
    double g_max = 40.0;  // µS; the genome's |w_max| is mapped to this value.
    double coeff_g_max_reference = 40.0;
    double noise_scale = 1.0;

    // Distinguishable conductance levels when programming (<=1 = continuous, by
    // default). It does not represent any data of Wan et al.; an additional mechanism
    // to study the effect of a finite programming resolution.
    int n_levels = 0;

    // t_inference (s) -> ascending coefficients [c0..c4] in µS (Wan et al., Nature 2022,
    // fit by IBM). std::map sorts by ascending key: program() always uses
    // the smallest key (like aihwkit: min(coeff_dic.keys())).
    std::map<double, std::vector<double>> coeff_dic = {
        {1.0, {0.348, 16.030, -43.853, 45.393, -16.815}},          // 1 s
        {86400.0, {0.701, 22.086, -50.773, 47.095, -16.458}},      // 1 day
        {172800.0, {0.782, 20.274, -43.507, 37.062, -11.934}},     // 2 days
    };
};

class ReRamWan2022NoisyCrossbar {
public:
    ReRamWan2022NoisyCrossbar(std::vector<double> weights, double w_max,
                               ReRamWan2022DeviceModel dev)
        : dev_(std::move(dev)), w_max_(w_max), n_(weights.size()),
          g_target_pos_(n_), g_target_neg_(n_), g_prog_pos_(n_), g_prog_neg_(n_) {
        if (dev_.coeff_dic.empty())
            throw std::invalid_argument("ReRamWan2022NoisyCrossbar: empty coeff_dic");
        for (size_t i = 0; i < n_; ++i) {
            const double g = std::clamp(std::abs(weights[i]) / w_max_, 0.0, 1.0) * dev_.g_max;
            g_target_pos_[i] = weights[i] > 0 ? g : 0.0;
            g_target_neg_[i] = weights[i] < 0 ? g : 0.0;
        }
    }

    // (1) Write noise: call ONCE per simulated chip. It uses the polynomial of the
    // lowest time key of coeff_dic (typically "1 s"), like aihwkit.
    template <class RNG>
    void program(RNG& rng) {
        const auto& coeff0 = dev_.coeff_dic.begin()->second;
        for (size_t i = 0; i < n_; ++i) {
            g_prog_pos_[i] = detail::quantizeConductance(detail::applyPolyProgrammingNoise(
                g_target_pos_[i], coeff0, dev_.g_max, dev_.coeff_g_max_reference,
                dev_.noise_scale, rng), dev_.g_max, dev_.n_levels);
            g_prog_neg_[i] = detail::quantizeConductance(detail::applyPolyProgrammingNoise(
                g_target_neg_[i], coeff0, dev_.g_max, dev_.coeff_g_max_reference,
                dev_.noise_scale, rng), dev_.g_max, dev_.n_levels);
        }
    }

    // (2) Conductance "at t_inference seconds": re-applies the noise polynomial of the
    // requested time key on g_prog (the value ALREADY written in program(), not the original
    // target) — that is how aihwkit does it: there is no trajectory from g_prog, each
    // measured instant has its own separately fitted distribution.
    template <class RNG>
    void read_weights(RNG& rng, double t_inference, std::vector<double>& out) const {
        auto it = dev_.coeff_dic.find(t_inference);
        if (it == dev_.coeff_dic.end())
            throw std::invalid_argument(
                "ReRamWan2022NoisyCrossbar: t_inference must be an exact key of "
                "coeff_dic (default: 1.0 / 86400.0 / 172800.0 seconds)");
        out.resize(n_);
        const double scale = w_max_ / dev_.g_max;
        for (size_t i = 0; i < n_; ++i) {
            const double gp = detail::applyPolyProgrammingNoise(
                g_prog_pos_[i], it->second, dev_.g_max, dev_.coeff_g_max_reference,
                dev_.noise_scale, rng);
            const double gn = detail::applyPolyProgrammingNoise(
                g_prog_neg_[i], it->second, dev_.g_max, dev_.coeff_g_max_reference,
                dev_.noise_scale, rng);
            out[i] = (gp - gn) * scale;
        }
    }

    size_t size() const { return n_; }

private:
    ReRamWan2022DeviceModel dev_;
    double w_max_;
    size_t n_;
    std::vector<double> g_target_pos_, g_target_neg_, g_prog_pos_, g_prog_neg_;
};

// ===========================================================================
// Port of ReRamCMONoiseModel (aihwkit.inference.noise.reram), fitted to
// filamentary CMO/HfOx ReRAM devices — Falcone et al., IBM Research
// Europe-Zurich (cited by aihwkit as "In Review" at the time of porting
// this, with no confirmed public DOI).
// ===========================================================================
//
// Real differences with respect to PCM/ReRamWan2022 (they are not oversights of this port,
// that is how it is in aihwkit):
//   - The programming-noise polynomial is NOT normalised by g_max — it uses
//     raw g_target, not u=g_target/g_max. aihwkit's own code makes it
//     explicit with a comment: `mat *= g_target  # / self.g_max`.
//     `coeff_g_max_reference` does not exist as a separate parameter either: aihwkit's
//     __init__ always sets it to self.g_max, so the rescaling
//     g_max/coeff_g_max_reference is ALWAYS 1 (unlike the name bug
//     of ReRamWan2022) — which is why it is not even computed here, it is a no-op.
//   - aihwkit's generate_drift_coefficients() is a no-op ("conductance relaxation
//     is independent of the conductance level"): there is no
//     coefficient to draw once per chip in program(), unlike PCM's
//     nu.
//   - At t_inference == 0, aihwkit returns g_prog WITHOUT ANY change (literal
//     bypass) — not "zero drift + some read noise" as in PCM.
//   - aihwkit uses SingleDeviceConductanceConverter (one device per weight,
//     with its own g_min) instead of SinglePairConductanceConverter. Here it is applied
//     the same way separately to each branch of the differential pair (g_target_pos_/neg_)
//     to fit with the rest of this header — our adaptation, not literal.
//   - g_max/g_min: ReRamCMONoiseModel receives them as None and passes them to its
//     SingleDeviceConductanceConverter, which (verified 2026-11-18 against aihwkit
//     master, conductance.py) uses by default g_max = 88.199997 and g_min = 9.0 µS.
//     Those are the "aihwkit" values for this model (those of this header
//     stay NaN on purpose: the crossbar's constructor throws if they are not
//     set explicitly; pass 88.199997 / 9.0 to reproduce aihwkit).
//   - aihwkit does NOT clip g_prog in its _apply_poly. With Legacy mapping it DOES get
//     clipped here (programming to [0, g_max]; drift to a small epsilon before the
//     log10) — a historical defensive addition: with the inactive branch at 0 the noise
//     would give negative conductances and NaN in log10. With Pair/Single the
//     programming is not clipped (exact replica of aihwkit; the conductances are >= g_min > 0);
//     only the epsilon before the log10 remains, which is never reached in that range.
//   - Acceptance window: see progCoeff() (aihwkit de facto uses the 0.2 % one).
// How the weight is mapped to conductance in ReRAM-CMO:
//   Legacy  differential pair, inactive branch at 0 and read clipped to >= g_min per branch: the read weight is
//           max(g,g_min)-g_min, so (even with zero noise) weights with g < g_min are zeroed and the others shrink.
//           It is the historical behaviour (default) and it mainly distorts networks with disparate weights.
//   Pair    differential pair with g_min on BOTH branches (inactive branch = g_min, active = g_min + |w|/w_max·(g_max-g_min)):
//           the floor cancels in G+ - G-, just like aihwkit's SinglePairConductanceConverter. It is NOT what aihwkit
//           uses for this model (see Single).
//   Single  one device per weight, affine mapping: the matrix's minimum weight -> g_min and the maximum -> g_max
//           (aihwkit's SingleDeviceConductanceConverter, the converter of ReRamCMONoiseModel). All conductances
//           are born within [g_min, g_max], so the final clipping only cuts noise/drift excursions. No
//           differential pair: the common drift shifts all weights (it does not cancel). The occupancy (occ = max|w|/w_max)
//           is an extension of ours: the range is used centred and clipped to occ·(g_max-g_min); with occ = 1 it is
//           aihwkit's literal mapping.
enum class CmoMapping { Legacy, Pair, Single };

struct ReRamCMODeviceModel {
    // No reliable default value — aihwkit does not ship one for this
    // model either (ValueError if not passed). Set them to real measurements of the
    // CMO/HfOx device itself before use; NaN makes it fail fast if you
    // forget, instead of simulating with an invented number.
    double g_max = std::numeric_limits<double>::quiet_NaN();  // µS
    double g_min = std::numeric_limits<double>::quiet_NaN();  // µS

    double prog_noise_scale = 1.0;
    double read_noise_scale = 1.0;
    double drift_scale = 1.0;

    // (With Pair/Single mapping this key is interpreted as in aihwkit: in PERCENT, see progCoeff(); with the default
    // value 2e-2 that de facto selects the 0.2 % window.)
    // Acceptance window of the program-and-verify loop (0.2% = stricter/
    // less noise; 2% = looser/more noise) — it must be an exact
    // key of prog_coeff; otherwise the smallest available one is used (like
    // aihwkit: min(coeff_dict.keys())).
    double acceptance_range = 2e-2;

    // acceptance_range -> ascending coefficients [c0,c1] in µS, LINEAR in
    // raw g_target (not normalised). Fitted by IBM to the characterisation of
    // CMO/HfOx devices.
    std::map<double, std::vector<double>> prog_coeff = {
        {0.2e-2, {0.00081107, 0.00106879}},
        {2.0e-2, {0.0112185391, 0.01129027418}},
    };

    // Drift: shift of the mean and widening of the deviation with
    // log(t_inference), independent of the conductance level.
    double decay_mean = -0.08900206;
    double decay_std_slope = 0.04201137, decay_std_intercept = 0.41183342;

    // Accumulated read noise.
    double read_K = 0.0277316483;
    double t_read = 1.0e-6;  // s

    // Distinguishable conductance levels when programming (<=1 = continuous).
    int n_levels = 0;

    // Weight -> conductance mapping (see CmoMapping). Default Legacy = historical behaviour.
    CmoMapping mapping = CmoMapping::Legacy;
};

class ReRamCMONoisyCrossbar {
public:
    ReRamCMONoisyCrossbar(std::vector<double> weights, double w_max, ReRamCMODeviceModel dev)
        : dev_(dev), w_max_(w_max), n_(weights.size()),
          g_target_pos_(n_), g_target_neg_(n_), g_prog_pos_(n_), g_prog_neg_(n_) {
        if (!(dev_.g_max > 0.0))
            throw std::invalid_argument(
                "ReRamCMONoisyCrossbar: g_max > 0 must be set — this model does not bring a "
                "default value in aihwkit, we do not invent one here");
        if (!(dev_.g_min >= 0.0) || !(dev_.g_min < dev_.g_max))
            throw std::invalid_argument("ReRamCMONoisyCrossbar: 0 <= g_min < g_max must be set");
        // Compensated: useful range [g_min, g_max] -> the inactive branch rests at
        // g_min and the active one rises `g` above g_min; uncompensated: offset 0 and span g_max.
        if (dev_.mapping == CmoMapping::Single) {
            double lo = 0.0, hi = 0.0, amax = 0.0;
            if (n_ > 0) { lo = hi = weights[0]; }
            for (double w : weights) { lo = std::min(lo, w); hi = std::max(hi, w); amax = std::max(amax, std::abs(w)); }
            if (!(hi - lo > 1e-12)) {  // a single value: aihwkit would divide by 0; use the symmetric range +-|w|
                const double m = amax > 0.0 ? amax : 1.0;
                lo = -m; hi = m;
            }
            const double occ = amax > 0.0 ? std::clamp(amax / w_max_, 0.0, 1.0) : 1.0;
            const double total = dev_.g_max - dev_.g_min;
            w_lo_ = lo;
            g_lo_ = dev_.g_min + 0.5 * (1.0 - occ) * total;   // occ = 1 -> g_min
            sc_ = occ * total / (hi - lo);                    // µS per unit of weight
            for (size_t i = 0; i < n_; ++i) {
                g_target_pos_[i] = g_lo_ + (weights[i] - w_lo_) * sc_;
                g_target_neg_[i] = 0.0;
            }
        } else {
            // Pair: useful range [g_min, g_max], inactive branch at g_min; Legacy: offset 0 and span g_max.
            offset_ = dev_.mapping == CmoMapping::Pair ? dev_.g_min : 0.0;
            span_ = dev_.g_max - offset_;
            for (size_t i = 0; i < n_; ++i) {
                const double g = std::clamp(std::abs(weights[i]) / w_max_, 0.0, 1.0) * span_;
                g_target_pos_[i] = offset_ + (weights[i] > 0 ? g : 0.0);
                g_target_neg_[i] = offset_ + (weights[i] < 0 ? g : 0.0);
            }
        }
        g_prog_pos_ = g_target_pos_;
        g_prog_neg_ = g_target_neg_;
    }

    // (1) Write noise: call ONCE per simulated chip. No drift coefficient
    // to draw (generate_drift_coefficients is a no-op in this model).
    template <class RNG>
    void program(RNG& rng) {
        const auto& coeff = progCoeff();
        for (size_t i = 0; i < n_; ++i) {
            g_prog_pos_[i] = progNoise(g_target_pos_[i], coeff, rng);
            if (dev_.mapping != CmoMapping::Single) g_prog_neg_[i] = progNoise(g_target_neg_[i], coeff, rng);
        }
    }

    // (2) Drift (log-linear, independent of the state) + accumulated read noise,
    // at t_inference seconds after programming. At t_inference==0
    // it returns g_prog unchanged (like aihwkit).
    template <class RNG>
    void read_weights(RNG& rng, double t_inference, std::vector<double>& out) const {
        out.resize(n_);
        if (dev_.mapping == CmoMapping::Single) {
            for (size_t i = 0; i < n_; ++i)
                out[i] = w_lo_ + (driftAndRead(g_prog_pos_[i], t_inference, rng) - g_lo_) / sc_;
            return;
        }
        const double scale = w_max_ / span_;
        for (size_t i = 0; i < n_; ++i) {
            const double gp = driftAndRead(g_prog_pos_[i], t_inference, rng);
            const double gn = driftAndRead(g_prog_neg_[i], t_inference, rng);
            out[i] = (gp - gn) * scale;
        }
    }

    size_t size() const { return n_; }

private:
    // With Pair/Single mapping the model replicates aihwkit AS IS (the only thing that differs from aihwkit is the mapping under
    // test); Legacy keeps the historical behaviour bit by bit. The differences that Legacy keeps:
    //   - keys of the acceptance window (see progCoeff) and
    //   - clipping of g_prog to [0, g_max] in programming (see progNoise).
    bool aihwkitExact() const { return dev_.mapping != CmoMapping::Legacy; }

    const std::vector<double>& progCoeff() const {
        if (aihwkitExact()) {
            // aihwkit (reram.py, verified 2026-11-18, commit 86681d9): coeff_dict = {0.2: [...], 2: [...]} with keys in
            // PERCENT and `acceptance_range = 2e-2` by default. 0.02 is not a key -> the constructor falls back to
            // min(coeff_dict.keys()) = 0.2, so by default aihwkit uses the coefficients of the 0.2 % (the lowest-
            // noise ones, ~10x less than those of the 2 %). The lookup is replicated as is: the key is compared in
            // aihwkit's units (percent), not as a fraction; passing 0.2 or 2 selects that window, any other value falls back to the minimum.
            for (const auto& kv : dev_.prog_coeff)
                if (std::fabs(kv.first * 100.0 - dev_.acceptance_range) < 1e-9) return kv.second;
            return dev_.prog_coeff.begin()->second;  // min key
        }
        auto it = dev_.prog_coeff.find(dev_.acceptance_range);
        if (it == dev_.prog_coeff.end()) it = dev_.prog_coeff.begin();  // min key (historical: keys as a fraction)
        return it->second;
    }

    // _apply_poly: linear polynomial in RAW g_target (not normalised by
    // g_max — see the note of the section). Clipping to [0, g_max] added here
    // (aihwkit does not have it in this model).
    template <class RNG>
    double progNoise(double g_target, const std::vector<double>& coeff, RNG& rng) const {
        double mat = 1.0;
        double sig = coeff.empty() ? 0.0 : coeff[0];
        for (size_t i = 1; i < coeff.size(); ++i) {
            mat *= g_target;
            sig += mat * coeff[i];
        }
        std::normal_distribution<double> Z(0.0, 1.0);
        const double g_prog = g_target + dev_.prog_noise_scale * sig * Z(rng);
        // aihwkit does not clip g_prog in programming (only the final clipping of the read, to [g_min, g_max]); with the
        // Pair/Single mappings the target conductances are in [g_min, g_max] with g_min > 0, so the lower clipping
        // is not needed and the upper one would bias the devices that end up at g_max. Legacy still clips.
        if (aihwkitExact() && dev_.n_levels <= 1) return g_prog;
        return detail::quantizeConductance(std::clamp(g_prog, 0.0, dev_.g_max),
                                            dev_.g_max, dev_.n_levels);
    }

    // apply_drift_noise_to_conductance: shifts mean and deviation with
    // log(t_inference) (not depending on the conductance level), plus read noise
    // via log10(g_drift). Clipping to a small epsilon before the log10
    // added here so as not to propagate NaN if the drift pushed g_drift to <= 0
    // (aihwkit does not have it).
    template <class RNG>
    double driftAndRead(double g_prog, double t_inference, RNG& rng) const {
        if (t_inference == 0.0) return g_prog;
        std::normal_distribution<double> Z(0.0, 1.0);
        const double lt = std::log(t_inference);
        const double g_mean = g_prog + dev_.decay_mean * lt * dev_.drift_scale;
        const double sigma_relax = dev_.decay_std_slope * lt + dev_.decay_std_intercept;
        const double g_drift = g_mean + Z(rng) * sigma_relax * dev_.drift_scale;
        constexpr double kFloor = 1e-6;  // avoids log10(<=0); not in aihwkit
        const double sigma_read = dev_.read_K * std::log10(std::max(g_drift, kFloor)) *
            std::sqrt(std::log((t_inference + dev_.t_read) / (2.0 * dev_.t_read)));
        const double g_final = g_drift + Z(rng) * sigma_read * dev_.read_noise_scale;
        return std::clamp(g_final, dev_.g_min, dev_.g_max);
    }

    ReRamCMODeviceModel dev_;
    double w_max_;
    size_t n_;
    double offset_ = 0.0, span_ = 0.0;  // Pair: (g_min, g_max-g_min); Legacy: (0, g_max)
    double w_lo_ = 0.0, g_lo_ = 0.0, sc_ = 1.0;  // Single: minimum weight and conductance, µS per unit of weight
    std::vector<double> g_target_pos_, g_target_neg_, g_prog_pos_, g_prog_neg_;
};

}  // namespace memnoise

#ifdef MEMNOISE_DEMO
#include <cstdio>
int main() {
    using namespace memnoise;
    // WANN: all connections share the same weight w (here 0.5, with different signs).
    std::vector<double> w = {0.5, -0.5, 0.5, 0.5, -0.5};
    std::mt19937_64 rng(42);

    std::printf("-- simple model (placeholder) --\n");
    {
        NoisyCrossbar xb(w, /*w_max=*/2.0, DeviceModel{});
        for (int chip = 0; chip < 3; ++chip) {
            xb.program(rng);
            for (int inf = 0; inf < 2; ++inf) {
                std::vector<double> we;
                xb.read_weights(rng, we);
                std::printf("chip %d inf %d:", chip, inf);
                for (double x : we) std::printf(" %+.3f", x);
                std::printf("\n");
            }
        }
    }

    std::printf("-- PCM (aihwkit PCMLikeNoiseModel) --\n");
    {
        PCMNoisyCrossbar xb(w, /*w_max=*/2.0, PCMDeviceModel{});
        for (int chip = 0; chip < 3; ++chip) {
            xb.program(rng);
            for (double t_inference : {0.0, 3600.0, 86400.0}) {  // t=0, 1h, 1 day
                std::vector<double> we;
                xb.read_weights(rng, t_inference, we);
                std::printf("chip %d t=%.0fs:", chip, t_inference);
                for (double x : we) std::printf(" %+.3f", x);
                std::printf("\n");
            }
        }
    }

    std::printf("-- ReRAM (aihwkit ReRamWan2022NoiseModel) --\n");
    {
        ReRamWan2022NoisyCrossbar xb(w, /*w_max=*/2.0, ReRamWan2022DeviceModel{});
        for (int chip = 0; chip < 3; ++chip) {
            xb.program(rng);
            for (double t_inference : {1.0, 86400.0, 172800.0}) {
                std::vector<double> we;
                xb.read_weights(rng, t_inference, we);
                std::printf("chip %d t=%.0fs:", chip, t_inference);
                for (double x : we) std::printf(" %+.3f", x);
                std::printf("\n");
            }
        }
    }

    std::printf("-- ReRAM CMO/HfOx (aihwkit ReRamCMONoiseModel) --\n");
    {
        // g_max/g_min: no default in aihwkit (see the struct's note) — these
        // two numbers are only illustrative so that the demo runs, NOT a
        // measurement from Falcone et al.
        ReRamCMODeviceModel dev;
        dev.g_max = 25.0;
        dev.g_min = 1.0;
        ReRamCMONoisyCrossbar xb(w, /*w_max=*/2.0, dev);
        for (int chip = 0; chip < 3; ++chip) {
            xb.program(rng);
            for (double t_inference : {0.0, 3600.0, 86400.0}) {  // t=0, 1h, 1 day
                std::vector<double> we;
                xb.read_weights(rng, t_inference, we);
                std::printf("chip %d t=%.0fs:", chip, t_inference);
                for (double x : we) std::printf(" %+.3f", x);
                std::printf("\n");
            }
        }
    }
}
#endif
