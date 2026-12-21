#pragma once
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace nemo {
// Scan ID order, retaining the lower ID on exact ties. No control filtering.
struct MarginPair {
    int a=-1, b=-1;
    explicit MarginPair(const std::vector<float>& scores) {
        for (int i=0;i<int(scores.size());++i) {
            if (!std::isfinite(scores[i])) throw std::runtime_error("nonfinite margin logits");
            if (a<0 || scores[i]>scores[a]) { b=a; a=i; }
            else if (b<0 || scores[i]>scores[b]) b=i;
        }
        if (b<0) throw std::runtime_error("missing margin candidates");
    }
    static double gap(float first,float second) {
        if (!std::isfinite(first) || !std::isfinite(second)) throw std::runtime_error("nonfinite margin");
        return double(first)-double(second);
    }
    std::string report(double base,double dal,double t2) const {
        std::ostringstream out;
        out.precision(std::numeric_limits<double>::max_digits10);
        out<<a<<' '<<b<<' '<<base<<' '<<dal<<' '<<t2;
        return out.str();
    }
};
} // namespace nemo
