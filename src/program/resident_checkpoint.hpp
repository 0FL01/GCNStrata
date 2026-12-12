#pragma once

#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/elementwise.hpp"
#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <memory>

namespace strata::program { class ResidentCheckpoints; }
namespace strata::core {
struct ResidentCheckpointLease {
    const program::ResidentCheckpoints* bank;
    size_t slot, tokens;
};
}

namespace strata::program {

// One writer per owner: prefill serializes consecutive callbacks of a given
// stage, and joins the pipeline before a prompt boundary or a restore. The
// consumer can prune on another thread. Only the final strong reference to
// the immutable lease releases a slot; neither LRU order nor length is a key.
class ResidentCheckpoints {
    using Checkpoint = core::ConversationCheckpoint;
    using Lease = core::ResidentCheckpointLease;
    // Six retained, plus publication before eviction and one producer spare.
    // A stage waits for its successor's previous invocation before forwarding
    // the next chunk. At PP4 the head can lead by three chunks (<=12288
    // tokens), less than the periodic stride. Prompt saves run after drain.
    static constexpr size_t slots = 8;
    std::array<std::weak_ptr<const Lease>, slots> busy_;
    const core::SessionState* session_ = nullptr;
    core::ConversationStateSizes z_{};
    int owner_ = -1;
    size_t stride_ = 0;
    unsigned char* base_ = nullptr;
    cudaStream_t stream_ = nullptr;

    bool current() const {
        int device = -1;
        return cudaGetDevice(&device) == cudaSuccess && device == owner_;
    }
    bool targets(const core::SessionState& ss, size_t n) const {
        if (&ss != session_ || !current() || !n || n > size_t(ss.max_cells)) return false;
        for (int j = 0; j < ss.qsa_alloc; ++j) {
            const auto& q = ss.qsa_states[ss.qsa_ord0 + j];
            if (q.kv_mode || !q.kv_int8 || !q.idx_tail || !q.idx_dead || !q.idx_block_pos || !q.idx_pooled ||
                q.max_cells < int64_t(n) || q.idx_pooled_rows <= int64_t(n / 4)) return false;
        }
        return true;
    }
    bool transfer(const core::SessionState& ss, const Lease& lease, bool restore) {
        auto* p = base_ + stride_ * lease.slot;
        auto floats = [&](float* live, size_t bytes) {
            auto* saved = reinterpret_cast<float*>(p);
            p += bytes;
            if (bytes) kernels::copy_from_mapped(restore ? live : saved, restore ? saved : live,
                                                 bytes / sizeof(float), stream_);
            return saved;
        };
        floats(ss.gdn_state, z_.gdn);
        floats(ss.ple_hist, z_.ple);
        for (int j = 0; j < ss.qsa_alloc; ++j) {
            const auto& q = ss.qsa_states[ss.qsa_ord0 + j];
            floats(q.idx_tail, z_.tail);
            const auto* dead = floats(q.idx_dead, z_.dead);
            auto* pos = reinterpret_cast<int32_t*>(p);
            kernels::copy_i32_from_mapped(restore ? q.idx_block_pos : pos, restore ? pos : q.idx_block_pos, 1, stream_);
            p += 16; // aligned start for the next float4 copy
            if (restore) {
                const size_t width = z_.dead / sizeof(float);
                kernels::copy_from_mapped(q.idx_pooled + lease.tokens / 4 * width, dead, width, stream_);
            }
        }
        // Never publish or recycle a lease with work still in flight.
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        std::fprintf(stderr, "PP4_GPU_CKPT %s owner=%d tokens=%zu slot=%zu\n",
                     restore ? "restore" : "save", owner_, lease.tokens, lease.slot);
        return true;
    }
public:
    ResidentCheckpoints() = default;
    ResidentCheckpoints(const ResidentCheckpoints&) = delete;
    ResidentCheckpoints& operator=(const ResidentCheckpoints&) = delete;
    ~ResidentCheckpoints() {
        if (!base_ && !stream_) return;
        const core::OnDevice on(owner_);
        if (stream_) cudaStreamDestroy(stream_);
        if (base_) cudaFree(base_);
    }
    bool init(int device, const core::SessionState& ss, const core::ModelGeometry& g, size_t floor) {
        owner_ = device;
        session_ = &ss;
        std::string error;
        if (!current() || ss.layer_lo != 10 * device || ss.layer_hi != 10 * (device + 1) ||
            ss.extra_qsa || ss.extra_gdn || ss.qsa_ord0 != ss.layer_lo / 4 ||
            ss.qsa_alloc != ss.layer_hi / 4 - ss.qsa_ord0 || ss.gdn_alloc != 10 - ss.qsa_alloc ||
            !ss.gdn_state || !ss.ple_hist || !ss.qsa_states || ss.max_cells <= 0 ||
            g.qsa_interval != 4 || g.idx_block != 4 || g.idx_key_dim != 128 ||
            !core::conversation_session_sizes(g, ss, z_, error) || !targets(ss, 1)) return false;
        if ((z_.gdn | z_.ple | z_.tail | z_.dead) % 16 || z_.block_pos != 4) return false;
        stride_ = z_.gdn + z_.ple + ss.qsa_alloc * (z_.tail + z_.dead + 16);
        size_t free = 0, total = 0;
        if (cudaMemGetInfo(&free, &total) != cudaSuccess || free < floor + stride_ * slots ||
            cudaMalloc(reinterpret_cast<void**>(&base_), stride_ * slots) != cudaSuccess ||
            cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaMemGetInfo(&free, &total) != cudaSuccess || free < floor) return false;
        std::fprintf(stderr, "PP4_GPU_CKPT ready owner=%d cache=6 slots=%zu bytes=%zu free=%zu floor=%zu\n",
                     owner_, slots, stride_ * slots, free, floor);
        return true;
    }
    bool save(Checkpoint& c, const core::SessionState& ss) {
        if (!targets(ss, c.ids.size()) || c.resident || !c.gdn.empty()) return false;
        for (size_t i = 0; i < slots; ++i) if (busy_[i].expired()) {
            auto lease = std::make_shared<const Lease>(Lease{this, i, c.ids.size()});
            busy_[i] = lease;
            if (!transfer(ss, *lease, false)) return false;
            c.resident = std::move(lease);
            return true;
        }
        std::fprintf(stderr, "PP4_GPU_CKPT exhausted owner=%d tokens=%zu\n", owner_, c.ids.size());
        return false;
    }
    bool restore(const Checkpoint& c, core::SessionState& ss) {
        const auto* lease = c.resident.get();
        const size_t n = c.ids.size();
        if (!lease || lease->bank != this || lease->tokens != n || !targets(ss, n) ||
            cudaDeviceSynchronize() != cudaSuccess || !transfer(ss, *lease, true)) return false;
        ss.ple_prev[0] = n >= 2 ? c.ids[n - 2] : -1;
        ss.ple_prev[1] = c.ids.back();
        return true;
    }
};
} // namespace strata::program
