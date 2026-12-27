#pragma once
#include <array>
// Stage 0 only. A text ID determines its embedding and all six raw GDP
// projections. Neither the convolution nor any later state belongs here.
namespace nemo::first {
constexpr int slots=512;
struct Tags {
    std::array<int,slots> id{};
    static unsigned index(int token) { return (unsigned(token)*2654435761u) >> 23; }
    bool hit(int token) const { return id[index(token)]==token+1; }
    void evict(int token) { id[index(token)]=0; }
    void publish(int token) { id[index(token)]=token+1; }
    void clear() { id.fill(0); }
};
static_assert(sizeof(unsigned)==4 && slots==(1<<9));
} // namespace nemo::first
