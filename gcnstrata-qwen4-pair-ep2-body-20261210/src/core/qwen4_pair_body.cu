#include "strata/core/qwen4_pair_body.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qwen4_ep2.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace strata::core {
namespace K = strata::kernels;

bool Qwen4PairBody::requested() {
    const char* e = std::getenv("STRATA_Q4_PAIR_BODY");
    return e && std::strcmp(e, "0") != 0;
}

#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906)
namespace {
constexpr int N = 2048, C = 8192, V = 4096, Hk = 16, Hv = 32;
constexpr int Rec = Hv * 128 * 128, State = Rec + C * 3;
constexpr int Phases = 53, FlagStride = 16, MaxT = 8, Carry = C + N + 4;
constexpr size_t Reserve = size_t(768) << 20;
constexpr unsigned long long WaitNs = 5000000000ull;
constexpr int ordinal(int layer) { return layer - layer / 4; }
constexpr int first_layer(int d) { return (d / 2) * 20; }
constexpr int hc_plane(int layer, int half) { return (layer % 20) * 2 + half; }
constexpr int qsa_phase(int layer) { return 3 + layer / 4; }
constexpr int moe_phase(int layer) { return 13 + layer; }
bool reject(const char* why, std::string& err) { err = std::string("Qwen4 paired body: ") + why; return false; }
bool check(cudaError_t code, const char* operation, std::string& err) {
    if (code == cudaSuccess) return true;
    err = std::string("Qwen4 paired body: ") + operation + ": " + cudaGetErrorString(code); return false;
}
bool is_on(const char* name) { const char* e = std::getenv(name); return e && std::strcmp(e, "0"); }
template<class T> bool alloc(T*& p, size_t count, bool uncached, std::string& err) {
    const auto rc = uncached ? hipExtMallocWithFlags((void**)&p, count * sizeof(T), hipDeviceMallocUncached)
                             : cudaMalloc((void**)&p, count * sizeof(T));
    return check(rc, "allocation", err) && check(cudaMemset(p, 0, count * sizeof(T)), "allocation clear", err);
}
__device__ void fail(uint32_t* control, uint32_t reason) {
    *(volatile uint32_t*)(control + 2) = reason; __threadfence_system();
}
struct Flags { uint32_t* at[4]{}; };
struct Destinations { uint32_t* at[4]{}; };
__global__ void signal_kernel(Flags flags, const uint32_t* control) {
    if (threadIdx.x) return;
    __threadfence_system();
    const uint32_t epoch = *(const volatile uint32_t*)control;
    for (int d = 0; d < 4; ++d) if (flags.at[d]) *(volatile uint32_t*)flags.at[d] = epoch;
    __threadfence_system();
}
__global__ void wait_kernel(Flags flags, uint32_t* control) {
    if (threadIdx.x) return;
    const auto begin = wall_clock64();
    const uint32_t epoch = *(const volatile uint32_t*)control;
    for (;;) {
        if (*(const volatile uint32_t*)(control + 1)) { fail(control, 4); return; }
        if (*(const volatile uint32_t*)(control + 2)) return;
        bool complete = true;
        for (int d = 0; d < 4; ++d) if (flags.at[d]) {
            const uint32_t seen = *(const volatile uint32_t*)flags.at[d];
            if (seen > epoch) { fail(control, 8); return; }
            complete = complete && seen == epoch;
        }
        if (complete) break;
        if ((wall_clock64() - begin) * 40ull > WaitNs) { fail(control, 1); return; }
        __nanosleep(100);
    }
    __threadfence_system();
}
__global__ void publish_kernel(const uint32_t* input, Destinations target, int words) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x)
        for (int d = 0; d < 4; ++d) if (target.at[d])
            reinterpret_cast<volatile uint32_t*>(target.at[d])[i] = input[i];
    __threadfence_system();
}
__global__ void cached_copy_kernel(uint32_t* out, const volatile uint32_t* in, int words) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) out[i] = in[i];
}
__global__ void prove_bytes_kernel(const uint32_t* copy, const uint32_t* source, size_t words, uint32_t* control) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x)
        if (copy[i] != source[i]) fail(control, 16);
}
__global__ void copy_experts_kernel(uint4* out, const unsigned long long* original,
                                     size_t expert_vec4, int parity, bool prove, uint32_t* control) {
    const size_t count = 128 * expert_vec4;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const int e = int(i / expert_vec4) * 2 + parity;
        const auto* src = reinterpret_cast<const uint4*>(original[e]);
        const uint4 v = src[i % expert_vec4];
        if (!prove) out[i] = v;
        else { const uint4 a = out[i]; if (a.x != v.x || a.y != v.y || a.z != v.z || a.w != v.w) fail(control, 16); }
    }
}
// Each phase receives into a distinct inbox until whole-window drain. Routing
// IDs and weight bits are checked in the same transfer, never a hidden exchange.
__global__ void send_parts_kernel(const float* parts, const float* partial, const int32_t* ids,
                                  const float* weights, uint32_t* inbox, int T, int parity, bool reduced) {
    const int entries = T * 8, payload = reduced ? T * N : entries * N;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < payload; i += gridDim.x * blockDim.x) {
        if (reduced || (ids[i / N] & 1) == parity)
            reinterpret_cast<volatile uint32_t*>(inbox)[i] = reinterpret_cast<const uint32_t*>(reduced ? partial : parts)[i];
    }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < entries; i += gridDim.x * blockDim.x) {
        reinterpret_cast<volatile uint32_t*>(inbox)[payload + i] = uint32_t(ids[i]);
        reinterpret_cast<volatile uint32_t*>(inbox)[payload + entries + i] = reinterpret_cast<const uint32_t*>(weights)[i];
    }
    __threadfence_system();
}
__global__ void receive_parts_kernel(float* parts, float* peer_partial, const int32_t* ids,
                                     const float* weights, const volatile uint32_t* inbox,
                                     int T, int parity, bool reduced, uint32_t* control) {
    const int entries = T * 8, payload = reduced ? T * N : entries * N;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < entries; i += gridDim.x * blockDim.x)
        if (inbox[payload + i] != uint32_t(ids[i]) || inbox[payload + entries + i] != reinterpret_cast<const uint32_t*>(weights)[i])
            fail(control, 32);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < payload; i += gridDim.x * blockDim.x)
        if (reduced || (ids[i / N] & 1) != parity)
            reinterpret_cast<uint32_t*>(reduced ? peer_partial : parts)[i] = inbox[i];
}
__global__ void send_carry_kernel(const float* residual, const float* output, const float* inject,
                                  Destinations to, int T) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < T * Carry; i += gridDim.x * blockDim.x) {
        const uint32_t v = i < T * C ? reinterpret_cast<const uint32_t*>(residual)[i] :
            i < T * (C + N) ? reinterpret_cast<const uint32_t*>(output)[i - T * C] :
                             reinterpret_cast<const uint32_t*>(inject)[i - T * (C + N)];
        for (int d = 0; d < 4; ++d) if (to.at[d]) reinterpret_cast<volatile uint32_t*>(to.at[d])[i] = v;
    }
    __threadfence_system();
}
__global__ void receive_carry_kernel(float* residual, float* output, float* inject,
                                     const volatile uint32_t* from, int T) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < T * Carry; i += gridDim.x * blockDim.x) {
        if (i < T * C) reinterpret_cast<uint32_t*>(residual)[i] = from[i];
        else if (i < T * (C + N)) reinterpret_cast<uint32_t*>(output)[i - T * C] = from[i];
        else reinterpret_cast<uint32_t*>(inject)[i - T * (C + N)] = from[i];
    }
}
} // namespace

struct Qwen4PairBody::Impl {
    struct HcWeights { const float* norm = nullptr; const uint16_t *down = nullptr, *up = nullptr, *inject = nullptr; };
    struct Layer {
        const uint8_t *qkv = nullptr, *z = nullptr, *out = nullptr;
        const uint16_t *alpha = nullptr, *beta = nullptr;
        const float *conv = nullptr, *gamma = nullptr, *dt = nullptr, *a = nullptr;
        float* state = nullptr;
    };
    struct MoeWeights {
        const uint16_t *router = nullptr, *scalar = nullptr;
        K::NativeSharedWeights shared{};
    };
    struct Rank {
        cudaStream_t stream = nullptr;
        cudaEvent_t owner_ready = nullptr, finished = nullptr, committed = nullptr;
        uint32_t *control = nullptr, *flags = nullptr;
        uint8_t *bank = nullptr, *expert_bank = nullptr;
        size_t bank_bytes = 0, expert_bytes = 0;
        std::array<size_t, 40> expert_offset{};
        unsigned long long *pointers = nullptr, *original = nullptr;
        int32_t *plan = nullptr, *ids = nullptr;
        float *residual = nullptr, *norm = nullptr, *rs = nullptr, *low = nullptr, *mixed = nullptr, *inject = nullptr;
        float *mixer_out = nullptr, *moe_out = nullptr, *logits = nullptr, *weights = nullptr, *parts = nullptr;
        float *shared_gate = nullptr, *shared_up = nullptr, *shared_scalar = nullptr, *shared_out = nullptr;
        uint16_t* shared_bf16 = nullptr;
        float *state = nullptr, *qkv = nullptr, *h = nullptr, *gate = nullptr, *beta = nullptr, *z = nullptr, *y = nullptr;
        uint8_t *xq = nullptr, *hq = nullptr, *shared_q = nullptr, *expert_scratch = nullptr;
        uint32_t *seed_wire = nullptr, *qsa_wire = nullptr, *carry_wire = nullptr, *moe_wire = nullptr;
        float *carry = nullptr, *partial = nullptr, *peer_partial = nullptr;
        unsigned* hc_sync = nullptr;
        std::array<HcWeights, 40> hc{};
        std::array<MoeWeights, 20> moe{};
        std::array<Layer, 15> layer{};
        cudaGraph_t owner_raw[9]{}, peer_raw[9]{};
        cudaGraphExec_t world[9]{}, commit = nullptr;
        bool launched = false, commit_live = false;
    };
    std::array<Stage, 4> stage{};
    std::array<Rank, 4> rank{};
    std::array<K::NativeExpertLayout, 40> expert_layout{};
    std::array<unsigned long long, 40 * 256> original_experts{};
    std::array<int, 40 * 256> expert_slot{};
    std::array<uint64_t, 40 * 256> expert_byte_offset{};
    uint32_t* host = nullptr;
    int max_t = 0, width = 0;
    uint64_t generation = 0, commit_sequence = 0, kept_total = 0;
    int last_keep = 0;
    bool ready = false, active = false, flight = false, ple = false, reduced = false;
    bool state_proof = false, proof_pending = false;

    ~Impl();
    bool capacity(std::string& err) const;
    bool source_closure(std::string& err) const;
    bool prove_state(std::string& err);
    float* mixed(int d, int layer, int half) { return rank[d].mixed + size_t(hc_plane(layer, half)) * max_t * N; }
    float* inject(int d, int layer, int half) { return rank[d].inject + size_t(hc_plane(layer, half)) * max_t * 4; }
    float* mixer(int d, int layer) { return rank[d].mixer_out + size_t(layer % 20) * max_t * N; }
    float* moe(int d, int layer) { return rank[d].moe_out + size_t(layer % 20) * max_t * N; }
    size_t wire_words() const { return size_t(max_t) * (reduced ? N : 8 * N) + size_t(max_t) * 16; }
    bool broadcast(int d, int owner, int phase, int words, const float* input, float* output,
                   uint32_t* inbox, cudaStream_t cs, std::string& err);
    bool handoff(int d, int T, bool send, cudaStream_t cs, std::string& err);
    bool record_hc(int d, int layer, int half, int T, bool apply, cudaStream_t cs, std::string& err);
    bool record_gdn(int d, int layer, int T, cudaStream_t cs, std::string& err);
    bool record_moe(int d, int layer, int T, cudaStream_t cs, std::string& err);
};

bool Qwen4PairBody::Impl::record_hc(int d, int layer, int half, int T, bool apply, cudaStream_t cs, std::string& err) {
    auto& r = rank[d]; const int plane = hc_plane(layer, half); const auto& w = r.hc[plane];
    K::FusedGrArgs args[8];
    for (int t = 0; t < T; ++t) {
        auto& a = args[t]; a.R = a.R_out = r.residual + size_t(t) * C; a.apply = apply;
        a.bo_prev = half ? mixer(d, layer) : (layer > first_layer(d) ? moe(d, layer - 1) : layer == 20 ? r.carry + max_t * C : nullptr);
        a.inj_prev = half ? inject(d, layer, 0) : (layer > first_layer(d) ? inject(d, layer - 1, 1) : layer == 20 ? r.carry + max_t * (C + N) : nullptr);
        if (a.bo_prev) a.bo_prev += size_t(t) * N;
        if (a.inj_prev) a.inj_prev += t * 4;
        a.w_norm = w.norm; a.w_down = w.down; a.w_up = w.up; a.w_inject = w.inject;
        a.eps = 1e-6f; a.lo = r.low + size_t(t) * 256; a.rs = r.rs + t * 4;
        a.inject_out = inject(d, layer, half) + t * 4; a.mixed = mixed(d, layer, half) + size_t(t) * N;
    }
    (void)K::fused_gr_read_multi(args, T, r.norm, cs, nullptr, 0, r.hc_sync);
    return check(cudaGetLastError(), "replicated native HC", err);
}

bool Qwen4PairBody::Impl::record_gdn(int d, int layer, int T, cudaStream_t cs, std::string& err) {
    auto& r = rank[d]; const int gi = ordinal(layer) - ordinal(first_layer(d)); const auto& w = r.layer[gi];
    float* qkv = r.qkv + size_t(gi) * max_t * C; float* h = r.h + size_t(gi) * max_t * C;
    float* gate = r.gate + size_t(gi) * max_t * Hv; float* beta = r.beta + size_t(gi) * max_t * Hv;
    const float* input = mixed(d, layer, 0);
    K::native_quantize_q8_1(input, r.xq, N, T, cs);
    K::native_mmvq(8, w.qkv, r.xq, qkv, N, C, T, cs);
    K::native_mmvq(8, w.z, r.xq, r.z, N, V, T, cs);
    K::gdn_conv_ab_multi(w.state + Rec, qkv, w.conv, h, C, 2 * Hk, 1e-6f,
                        T, 0, false, input, w.alpha, w.beta, w.dt, w.a, gate, beta, N, Hv, cs);
    K::gdn_step_norm_multi(w.state, h, C, gate, beta, r.z, w.gamma, 1e-6f, r.y, Hk, Hv, T, nullptr, cs);
    K::native_quantize_q8_1(r.y, r.hq, V, T, cs);
    K::native_mmvq(8, w.out, r.hq, mixer(d, layer), V, N, T, cs);
    return check(cudaGetLastError(), "replicated native GDN", err);
}

bool Qwen4PairBody::Impl::record_moe(int d, int layer, int T, cudaStream_t cs, std::string& err) {
    auto& r = rank[d]; auto& peer = rank[d ^ 1]; auto& w = r.moe[layer % 20]; const int parity = d & 1;
    const float* input = mixed(d, layer, 1);
    if (T == 1) K::bf16_gemv_fp32_mmvf(input, w.router, r.logits, N, 256, cs);
    else K::bf16_gemv_fp32_mmvf_cols(input, w.router, r.logits, N, 256, T, cs);
    K::router_top10(r.logits, T, 256, 8, r.ids, r.weights, cs);
    K::native_quantize_q8_1(input, r.xq, N, T, cs);
    if (!K::qwen4_ep2_plan(r.ids, T, r.pointers + (layer % 20) * 256, parity, r.plan,
                          max_t * 8, r.control + 2, cs) ||
        !K::qwen4_ep2_experts(expert_layout[layer], r.plan, max_t * 8, T, r.xq,
                             r.expert_scratch, r.parts, cs)) return reject("native owned expert plan/dispatch", err);
    K::shared_expert_multi(T, input, r.shared_bf16, w.shared, w.scalar,
                          r.shared_gate, r.shared_up, r.shared_scalar, r.shared_out, N, 512, cs, r.xq, 0);
    if (reduced && !K::qwen4_ep2_partial_reduce_v1(r.parts, r.ids, r.weights, r.partial, T, parity, cs))
        return reject("partial v1 reduction scope", err);
    const size_t offset = size_t(layer % 20) * wire_words();
    send_parts_kernel<<<16, 256, 0, cs>>>(r.parts, r.partial, r.ids, r.weights, peer.moe_wire + offset, T, parity, reduced);
    Flags sent{}, seen{}; sent.at[d ^ 1] = peer.flags + (moe_phase(layer) * 4 + d) * FlagStride;
    seen.at[d ^ 1] = r.flags + (moe_phase(layer) * 4 + (d ^ 1)) * FlagStride;
    signal_kernel<<<1, 64, 0, cs>>>(sent, r.control); wait_kernel<<<1, 64, 0, cs>>>(seen, r.control);
    receive_parts_kernel<<<16, 256, 0, cs>>>(r.parts, r.peer_partial, r.ids, r.weights,
                                           r.moe_wire + offset, T, parity, reduced, r.control);
    if (reduced) {
        if (!K::qwen4_ep2_partial_finish_v1(parity ? r.peer_partial : r.partial,
                                           parity ? r.partial : r.peer_partial, r.shared_out, moe(d, layer), T, cs))
            return reject("partial v1 final reduction scope", err);
    } else K::native_moe_combine_multi(r.parts, r.weights, r.shared_out, moe(d, layer), N, 8, T, cs);
    if (layer == 19 && d == 1 && !handoff(d, T, true, cs, err)) return false;
    return check(cudaGetLastError(), "whole-expert pair closure", err);
}

Qwen4PairBody::Impl::~Impl() {
    for (int d = 0; d < 4; ++d) {
        const OnDevice on(d); auto& r = rank[d];
        if (r.stream) (void)cudaStreamSynchronize(r.stream);
        for (auto e : r.world) if (e) (void)cudaGraphExecDestroy(e);
        if (r.commit) (void)cudaGraphExecDestroy(r.commit);
        for (auto g : r.owner_raw) if (g) (void)cudaGraphDestroy(g);
        for (auto g : r.peer_raw) if (g) (void)cudaGraphDestroy(g);
        for (auto e : {r.owner_ready, r.finished, r.committed}) if (e) (void)cudaEventDestroy(e);
        for (void* p : std::initializer_list<void*>{r.flags, r.bank, r.expert_bank, r.pointers, r.original,
             r.plan, r.ids, r.residual, r.norm, r.rs, r.low, r.mixed, r.inject, r.mixer_out, r.moe_out,
             r.logits, r.weights, r.parts, r.shared_gate, r.shared_up, r.shared_scalar, r.shared_out,
             r.shared_bf16, r.state, r.qkv, r.h, r.gate, r.beta, r.z, r.y, r.xq, r.hq, r.shared_q,
             r.expert_scratch, r.seed_wire, r.qsa_wire, r.carry_wire, r.moe_wire, r.carry,
             r.partial, r.peer_partial, r.hc_sync}) if (p) (void)cudaFree(p);
        if (r.stream) (void)cudaStreamDestroy(r.stream);
    }
    if (host) (void)cudaFreeHost(host);
}

bool Qwen4PairBody::Impl::capacity(std::string& err) const {
    for (int d = 0; d < 4; ++d) {
        const OnDevice on(d); size_t free = 0, total = 0;
        if (!check(cudaMemGetInfo(&free, &total), "capacity", err)) return false;
        if (free < Reserve) return reject("768 MiB reserve exhausted", err);
    }
    return true;
}

bool Qwen4PairBody::Impl::source_closure(std::string& err) const {
    for (int layer = 0; layer < 40; ++layer) {
        const auto& s = stage[layer / 10]; const auto& hits = *s.hits;
        if (!s.session || !s.session->gdn_state || !hits.h_res || !hits.cache_base)
            return reject("canonical owner allocation disappeared", err);
        for (int e = 0; e < 256; ++e) {
            const int at = layer * 256 + e, slot = hits.h_res[at];
            if (slot != expert_slot[at] || slot < 0 || slot >= hits.n_slots)
                return reject("resident expert ownership changed", err);
            const uint64_t off = hits.slot_off ? hits.slot_off[slot] : uint64_t(slot) * uint64_t(hits.blob);
            if (off != expert_byte_offset[at] || reinterpret_cast<unsigned long long>(hits.cache_base + off) != original_experts[at])
                return reject("resident expert storage changed", err);
        }
        if (layer % 4 != 3) {
            const int owner = layer / 10, gi = ordinal(layer) - ordinal(first_layer(owner));
            const float* expected = s.session->gdn_state + size_t(ordinal(layer) - s.session->gdn_ord0) * State;
            if (rank[owner].layer[gi].state != expected) return reject("borrowed canonical GDN pointer changed", err);
        }
    }
    return true;
}

bool Qwen4PairBody::Impl::prove_state(std::string& err) {
    if (!state_proof || !proof_pending || !active) return true;
    for (int d = 0; d < 4; ++d) {
        const OnDevice on(d); auto& r = rank[d];
        for (int l = first_layer(d); l < first_layer(d) + 20; ++l) if (l % 4 != 3 && l / 10 != d) {
            const int gi = ordinal(l) - ordinal(first_layer(d));
            const float* expected = stage[l / 10].session->gdn_state + size_t(ordinal(l) - stage[l / 10].session->gdn_ord0) * State;
            prove_bytes_kernel<<<256, 256, 0, r.stream>>>(reinterpret_cast<const uint32_t*>(r.layer[gi].state),
                reinterpret_cast<const uint32_t*>(expected), State, r.control);
        }
    }
    for (int d = 0; d < 4; ++d) {
        const OnDevice on(d);
        if (!check(cudaStreamSynchronize(rank[d].stream), "direct clone/canonical byte proof", err)) return false;
    }
    if (*(const volatile uint32_t*)(host + 1) || *(const volatile uint32_t*)(host + 2))
        return reject("clone/canonical state byte proof failed or cancelled", err);
    std::fprintf(stderr, "strata paired state proof: generation=%llu commit=%llu T=%d keep=%d kept=%llu layers=30 words=16465920 exact=1\n",
        (unsigned long long)generation, (unsigned long long)commit_sequence, width, last_keep, (unsigned long long)kept_total);
    proof_pending = false; return true;
}

bool Qwen4PairBody::Impl::broadcast(int d, int owner, int phase, int words, const float* input, float* output,
                                   uint32_t* inbox, cudaStream_t cs, std::string& err) {
    auto& r = rank[d]; const int peer = owner ^ 1;
    if (d == owner) {
        auto& p = rank[peer];
        uint32_t* target = phase < 2 ? p.seed_wire + size_t(phase) * max_t * C :
                           p.qsa_wire + size_t((phase - 3) % 5) * max_t * N;
        Destinations to{}; to.at[peer] = target;
        publish_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<const uint32_t*>(input), to, words);
        Flags sent{}; sent.at[peer] = p.flags + (phase * 4 + owner) * FlagStride;
        signal_kernel<<<1, 64, 0, cs>>>(sent, r.control);
        if (output != input) cached_copy_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<uint32_t*>(output),
                                                                  reinterpret_cast<const uint32_t*>(input), words);
    } else {
        if (d != peer) return reject("broadcast outside permanent pair", err);
        Flags seen{}; seen.at[owner] = r.flags + (phase * 4 + owner) * FlagStride;
        wait_kernel<<<1, 64, 0, cs>>>(seen, r.control);
        cached_copy_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<uint32_t*>(output), inbox, words);
    }
    return check(cudaGetLastError(), "canonical pair island transfer", err);
}

bool Qwen4PairBody::Impl::handoff(int d, int T, bool send, cudaStream_t cs, std::string& err) {
    auto& r = rank[d];
    if (send) {
        if (d != 1) return reject("pair handoff requires layer19 canonical owner", err);
        Destinations to{}; Flags sent{};
        for (int peer : {2, 3}) {
            to.at[peer] = rank[peer].carry_wire;
            sent.at[peer] = rank[peer].flags + (2 * 4 + 1) * FlagStride;
        }
        send_carry_kernel<<<16, 256, 0, cs>>>(r.residual, moe(d, 19), inject(d, 19, 1), to, T);
        signal_kernel<<<1, 64, 0, cs>>>(sent, r.control);
    } else {
        if (d < 2) return reject("pair handoff receiver", err);
        Flags seen{}; seen.at[1] = r.flags + (2 * 4 + 1) * FlagStride;
        wait_kernel<<<1, 64, 0, cs>>>(seen, r.control);
        receive_carry_kernel<<<16, 256, 0, cs>>>(r.residual, r.carry + max_t * C,
                                               r.carry + max_t * (C + N), r.carry_wire, T);
    }
    return check(cudaGetLastError(), "complete pending pair handoff", err);
}
