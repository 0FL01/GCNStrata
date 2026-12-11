#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace strata::core {
class WeightTable;
struct ModelGeometry;
struct SessionState;
struct VerifyHits;

// First closed persistent-rank chain: all 30 GDN mixers, full native row dots,
// per-rank recurrent/conv state and histories, whole-Q8-block producer/consumer.
// The HC/MoE/residual and ten QSA layers remain measured owner boundaries.
// Exactly one ordered full-window graph per device, never independent waiting
// helper graphs ahead of later owners. Prefill remains entirely canonical.
class Qwen4RankOwned {
public:
    struct Stage {
        int device = -1, begin = -1, end = -1, max_t = 0;
        const WeightTable* weights = nullptr;
        const ModelGeometry* geometry = nullptr;
        SessionState* session = nullptr;
        void* stream = nullptr;
        bool eligible = false;
        const VerifyHits* hits = nullptr;
    };
    Qwen4RankOwned();
    ~Qwen4RankOwned();
    Qwen4RankOwned(const Qwen4RankOwned&) = delete;
    Qwen4RankOwned& operator=(const Qwen4RankOwned&) = delete;
    static bool requested();
    static bool full_requested();
    bool enabled() const;
    bool active() const;
    bool full_active() const;
    bool setup(const std::array<Stage, 4>& stages, std::string& err);
    // Explicit generation transition, called only after canonical prefill.
    bool import_state(std::string& err);
    // Drain, materialize canonical state, invalidate the distributed generation.
    bool boundary(std::string& err);
    bool record(int layer, int T, const float* mixed, float* output, void* stream, std::string& err);
    // Full40 ownership keeps cached residual/consumer values on every rank.
    // Canonical residual boundaries are seed, layer1 PLE and final head only.
    bool full_seed(int T, const float* residual, void* stream, std::string& err);
    bool full_ple_input(int T, float* residual, float* output, float* inject, void* stream, std::string& err);
    bool full_ple_output(int T, const float* residual, void* stream, std::string& err);
    bool full_hc(int layer, int half, int T, bool apply, float* mixed, float* inject,
                 void* stream, std::string& err);
    bool full_qsa_output(int layer, int T, const float* output, void* stream, std::string& err);
    bool full_moe(int layer, int T, void* stream, std::string& err);
    bool full_final(int T, float* residual, float* output, float* inject, void* stream, std::string& err);
    bool bind_owner(int owner, int T, void* raw_graph, std::string& err);
    bool capture(int T, std::string& err);
    bool launch(int T, std::string& err);
    bool finish(std::string& err);
    bool commit(int n_keep, int T, std::string& err);
    bool wait_commit(std::string& err);
    bool check_capacity(std::string& err) const;
    void signal();
    bool drain(int timeout_ms);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
    std::atomic<uint32_t*> cancel_{nullptr};
};
} // namespace strata::core
