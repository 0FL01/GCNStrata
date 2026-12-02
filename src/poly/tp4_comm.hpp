#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>

namespace strata::poly {

// The four gfx906 ranks of a resident Inkling model. Device IDs are the HIP-visible order.
class Tp4Comm {
public:
    static constexpr int kRanks = 4;
    static std::shared_ptr<Tp4Comm> create(int max_floats);
    ~Tp4Comm();
    void all_reduce(int rank, float* data, int n, void* stream);
    void broadcast(int rank, float* data, int n, void* stream);
    void gather(int rank, float* root, const float* src, int offset, int n, void* stream);
    void abort();
    void check() const;

private:
    Tp4Comm() = default;
    void barrier(int rank);
    static constexpr int kSmall = 8 * 2304;
    int max_ = 0;
    uint32_t* abort_ = nullptr;
    std::array<std::atomic<uint64_t>, kRanks> arrived_{};
    std::array<uint64_t, kRanks> epoch_{};
    std::array<bool, kRanks> small_ready_{};
    struct Mail {
        float* leaf[kRanks][2]{};
        float* sum[kRanks][2]{};
        uint32_t* flags[kRanks]{};
        uint32_t* gen[kRanks]{};
    } mail_;
    uint16_t* send_[kRanks]{};
    uint16_t* recv_[kRanks]{};
    float* output_[kRanks]{};
    float* root_ = nullptr;
};

} // namespace strata::poly
