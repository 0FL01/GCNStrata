#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace nemo {
struct TargetSignal { double entropy, surprise; };

// Full target logits, T=1. Shift before exponentiation and keep the chosen
// token in log space even if its probability underflows. Both units are nats.
inline TargetSignal target_signal(const std::vector<float>& logits, int chosen) {
    const double peak=*std::max_element(logits.begin(),logits.end());
    double mass=0, moment=0;
    for (double x:logits) {
        double delta=peak-x, w=std::exp(-delta);
        mass+=w;
        moment+=w*delta;
    }
    if (!std::isfinite(moment) || !(mass>=1)) throw std::runtime_error("invalid target signal");
    double z=std::log(mass);
    return {z+moment/mass,z+(peak-logits.at(chosen))};
}
} // namespace nemo
