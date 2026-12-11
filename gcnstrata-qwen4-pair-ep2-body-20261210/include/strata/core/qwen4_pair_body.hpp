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

// Two permanent 20-layer pairs. Dense/HC/GDN/shared/router are local complete
// replicas; native whole experts belong to expert_id&1. Canonical QSA/PLE and
// the four SessionState owners keep their original physical identity.
class Qwen4PairBody {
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
    Qwen4PairBody();
    ~Qwen4PairBody();
    Qwen4PairBody(const Qwen4PairBody&) = delete;
    Qwen4PairBody& operator=(const Qwen4PairBody&) = delete;
    static bool requested();
    bool enabled() const;
    bool active() const;
    bool setup(const std::array<Stage, 4>& stages, std::string& err);
    bool import_state(std::string& err);
    bool boundary(std::string& err);
    bool record(int layer, int T, const float* mixed, float* output, void* stream, std::string& err);
    bool full_seed(int T, const float* residual, void* stream, std::string& err);
    bool full_ple_input(int T, float* residual, float* output, float* inject, void* stream, std::string& err);
    bool full_ple_output(int T, const float* residual, void* stream, std::string& err);
    bool full_hc(int layer, int half, int T, bool apply, float* mixed, float* inject,
                 void* stream, std::string& err);
    bool full_qsa_output(int layer, int T, const float* output, void* stream, std::string& err);
    bool full_moe(int layer, int T, void* stream, std::string& err);
    bool full_final(int T, float* residual, float* output, float* inject, void* stream, std::string& err);
    bool begin_stage(int owner, int T, void* stream, std::string& err);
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
