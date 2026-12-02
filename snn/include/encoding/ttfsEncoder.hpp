#ifndef TTFS_ENCODER_HPP
#define TTFS_ENCODER_HPP

#include "encoder.hpp"

// Time-to-First-Spike encoder
// The value is encoded as the time of the single spike within the window:
//   high value  →  early spike
//   low value   →  late spike (or none if it falls below the threshold)
//
// Linear formula:  t_spike = (1 - value) * t_max
// Log formula:     t_spike = (1 - log(1 + value * (e-1))) * t_max
class TTFSEncoder : public Encoder {
public:
    enum class Mapping {
        LINEAR,       // t = (1 - v) * t_max
        LOGARITHMIC   // higher resolution for low values
    };

private:
    Mapping mapping;
    double threshold;  // Values below do not generate a spike [0, 1]
    double t_max_ratio; // Fraction of duration used as t_max (default 1.0)

public:
    TTFSEncoder(Mapping mapping = Mapping::LINEAR,
                double threshold = 0.0,
                double t_max_ratio = 1.0);

    // Returns a vector with a single spike (or empty if value < threshold)
    std::vector<double> encode(double value, double duration, double dt) const override;

    void setMapping(Mapping m) { mapping = m; }
    void setThreshold(double t) { threshold = t; }
    void setTMaxRatio(double r) { t_max_ratio = r; }
};

#endif