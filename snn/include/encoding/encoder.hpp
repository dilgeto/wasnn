#ifndef ENCODER_HPP
#define ENCODER_HPP

#include <vector>

// Abstract base class for all encoders
class Encoder {
public:
    virtual ~Encoder() = default;
    
    // Encode a scalar value into a spike pattern
    // value: value to encode [0, 1]
    // duration: duration of the encoding in ms
    // dt: time step in ms
    // return: vector of spike times in ms
    virtual std::vector<double> encode(double value, double duration, double dt) const = 0;
    
    // Encode a vector of values
    virtual std::vector<std::vector<double>> encodeVector(
        const std::vector<double>& values, 
        double duration, 
        double dt) const;
    
protected:
    // Normalise value to the range [0, 1]
    double normalize(double value, double min_val, double max_val) const;
    
    // Validate that the value is in range
    bool isValid(double value) const;
};

#endif