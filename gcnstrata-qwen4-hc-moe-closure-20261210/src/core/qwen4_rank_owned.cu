#include "strata/core/qwen4_rank_owned.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qwen4_q8_policy.hpp"
#include "strata/kernels/qwen4_rank_partition.hpp"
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
using P = K::Qwen4GdnPartition;
bool Qwen4RankOwned::requested() {
    const char* e = std::getenv("STRATA_Q4_RANK_OWNED");
    return e && std::strcmp(e, "0") != 0;
}

#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906)
namespace {
constexpr int Ranks = 4, Gdn = 30, FlagStride = 16, MaxT = 8;
constexpr size_t Reserve = size_t(768) << 20;
constexpr unsigned long long WaitNs = 5000000000ull;
bool reject(const char* why, std::string& err) { err = std::string("Qwen4 rank ownership: ") + why; return false; }
bool check(cudaError_t code, const char* operation, std::string& err) {
    if (code == cudaSuccess) return true;
    err = std::string("Qwen4 rank ownership: ") + operation + ": " + cudaGetErrorString(code); return false;
}
template<class T> bool alloc(T*& p, size_t count, bool uncached, std::string& err) {
    const auto code = uncached ? hipExtMallocWithFlags((void**)&p, count * sizeof(T), hipDeviceMallocUncached)
                              : cudaMalloc((void**)&p, count * sizeof(T));
    return check(code, "allocation", err) && check(cudaMemset(p, 0, count * sizeof(T)), "allocation clear", err);
}
bool is_on(const char* name) { const char* e = std::getenv(name); return e && std::strcmp(e, "0"); }
cudaError_t copy_state(void* dst, int to, const void* src, int from, size_t bytes, cudaStream_t stream) {
    return to == from ? cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream) :
                        cudaMemcpyPeerAsync(dst, to, src, from, bytes, stream);
}
int ordinal(int layer) { return layer - layer / 4; }
__device__ void fail(uint32_t* control, uint32_t reason) {
    *(volatile uint32_t*)(control + 2) = reason; __threadfence_system();
}
struct Flags { uint32_t* at[4]{}; };
__global__ void signal_kernel(Flags flags, const uint32_t* control) {
    if (threadIdx.x) return;
    const uint32_t epoch = *(const volatile uint32_t*)control;
    __threadfence_system();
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
struct Destinations { uint32_t* at[4]{}; };
__global__ void publish_kernel(const uint32_t* input, Destinations target, int words) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) {
        const uint32_t x = input[i];
        for (int d = 0; d < 4; ++d) if (target.at[d]) reinterpret_cast<volatile uint32_t*>(target.at[d])[i] = x;
    }
    __threadfence_system();
}
__global__ void cached_copy_kernel(uint32_t* out, const volatile uint32_t* in, int words) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) out[i] = in[i];
}
__global__ void gather_q8_kernel(const uint32_t* q8, Destinations target, int rank, int T) {
    constexpr int LocalWords = P::values / 32 * 9, FullWords = P::full_values / 32 * 9;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < T * LocalWords; i += gridDim.x * blockDim.x) {
        const int block = (i % LocalWords) / 9;
        const int offset = (i / LocalWords) * FullWords + P::q8_block(rank, block) * 9 + i % 9;
        const uint32_t x = q8[i];
        for (int d = 0; d < 4; ++d) reinterpret_cast<volatile uint32_t*>(target.at[d])[offset] = x;
    }
    __threadfence_system();
}
__global__ void return_kernel(const uint32_t* compact, uint32_t* full, int rank, int T) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < T * 512; i += gridDim.x * blockDim.x)
        reinterpret_cast<volatile uint32_t*>(full)[(i / 512) * 2048 + rank * 512 + i % 512] = compact[i];
    __threadfence_system();
}
__global__ void collect_kernel(const volatile uint32_t* in, uint32_t* out, int owner, int T) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < T * 2048; i += gridDim.x * blockDim.x)
        if ((i % 2048) / 512 != owner) out[i] = in[i];
}
// mode 0 QKV, 1 value rows, 2 ordinary contiguous rows, 3 value-head rows.
__device__ int original_row(int rank, int row, int mode, int rows) {
    return mode == 4 ? row : mode == 0 ? P::qkv_row(rank, row) : mode == 1 ? P::value_row(rank, row) :
           mode == 3 ? P::value_head(rank, row) : rank * rows + row;
}
__global__ void pack_weight_kernel(uint8_t* copy, const uint8_t* source, int rank, int rows, int row_bytes, int mode) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size_t(rows) * row_bytes;
         i += size_t(gridDim.x) * blockDim.x) {
        const int row = int(i / row_bytes);
        copy[i] = source[size_t(original_row(rank, row, mode, rows)) * row_bytes + i % row_bytes];
    }
}
__global__ void prove_weight_kernel(const uint8_t* copy, const uint8_t* source, int rank, int rows,
                                    int row_bytes, int mode, uint32_t* control) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size_t(rows) * row_bytes;
         i += size_t(gridDim.x) * blockDim.x) {
        const int row = int(i / row_bytes);
        if (copy[i] != source[size_t(original_row(rank, row, mode, rows)) * row_bytes + i % row_bytes]) fail(control, 16);
    }
}
__global__ void import_kernel(float* packed, const float* canonical, int rank, int layers) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size_t(layers) * P::state;
         i += size_t(gridDim.x) * blockDim.x)
        packed[i] = canonical[(i / P::state) * P::full_state + P::state_word(rank, i % P::state)];
}
__global__ void export_kernel(const float* packed, float* canonical, int rank, int layers) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size_t(layers) * P::state;
         i += size_t(gridDim.x) * blockDim.x)
        canonical[(i / P::state) * P::full_state + P::state_word(rank, i % P::state)] = packed[i];
}
} // namespace

struct Qwen4RankOwned::Impl {
    struct Layer {
        const uint8_t *qkv = nullptr, *z = nullptr, *out = nullptr;
        const uint16_t *alpha = nullptr, *beta = nullptr;
        const float *conv = nullptr, *gamma = nullptr, *dt = nullptr, *a = nullptr;
    };
    struct Rank {
        cudaStream_t stream = nullptr;
        cudaEvent_t owner_ready = nullptr, finished = nullptr, committed = nullptr;
        uint32_t* control = nullptr;
        uint8_t* bank = nullptr;
        uint32_t *ready = nullptr, *mid = nullptr, *done = nullptr, *boundary = nullptr;
        float *input = nullptr, *local_input = nullptr, *result = nullptr, *compact = nullptr;
        float *state = nullptr, *transfer = nullptr, *qkv = nullptr, *h = nullptr, *gate = nullptr, *beta = nullptr;
        float *z = nullptr, *y = nullptr;
        uint8_t *xq = nullptr, *hq = nullptr, *gather = nullptr, *fullq = nullptr;
        std::array<Layer, Gdn> layer{};
        cudaGraph_t owner_raw[9]{}, peer_raw[4][9]{};
        cudaGraphExec_t world[9]{}, commit = nullptr;
        bool launched = false, commit_live = false;
    };
    std::array<Stage, 4> stage{};
    std::array<Rank, 4> rank{};
    uint32_t* host = nullptr;
    bool ready = false, active = false, flight = false, dirty = false, qfuse = false;
    int max_t = 0, width = 0;
    uint64_t generation = 0;
    size_t bank_bytes = 0;
    ~Impl() {
        for (int d = 0; d < 4; ++d) {
            const OnDevice on(d); auto& r = rank[d];
            if (r.stream) (void)cudaStreamSynchronize(r.stream);
            for (auto e : r.world) if (e) (void)cudaGraphExecDestroy(e);
            if (r.commit) (void)cudaGraphExecDestroy(r.commit);
            for (auto g : r.owner_raw) if (g) (void)cudaGraphDestroy(g);
            for (const auto& owner : r.peer_raw) for (auto g : owner) if (g) (void)cudaGraphDestroy(g);
            for (auto e : {r.owner_ready, r.finished, r.committed}) if (e) (void)cudaEventDestroy(e);
            for (void* p : std::initializer_list<void*>{r.bank, r.ready, r.mid, r.done, r.boundary,
                           r.input, r.local_input, r.result, r.compact, r.state, r.transfer,
                           r.qkv, r.h, r.gate, r.beta, r.z, r.y, r.xq, r.hq, r.gather, r.fullq})
                if (p) (void)cudaFree(p);
            if (r.stream) (void)cudaStreamDestroy(r.stream);
        }
        if (host) (void)cudaFreeHost(host);
    }
    bool capacity(std::string& err) const {
        for (int d = 0; d < 4; ++d) {
            const OnDevice on(d); size_t free = 0, total = 0;
            if (!check(cudaMemGetInfo(&free, &total), "capacity", err)) return false;
            if (free < Reserve) return reject("768 MiB reserve exhausted", err);
        }
        return true;
    }
    bool record_rank(int d, int layer, int T, float* owner_output, void* stream, std::string& err) {
        auto& r = rank[d]; const int gi = ordinal(layer), owner = layer / 10;
        const auto& w = r.layer[gi]; const auto cs = static_cast<cudaStream_t>(stream);
        auto* qkv = r.qkv + size_t(gi) * max_t * P::channels;
        auto* h = r.h + size_t(gi) * max_t * P::channels;
        auto* gate = r.gate + size_t(gi) * max_t * P::hv;
        auto* beta = r.beta + size_t(gi) * max_t * P::hv;
        auto* state = r.state + size_t(gi) * P::state;
        K::native_quantize_q8_1(r.local_input, r.xq, P::input, T, cs);
        auto mm = [&](const void* weights, const void* input, float* output, int k, int rows, int full_rows, int ldy) {
            const auto policy = K::qwen4_q8_policy(k, full_rows, T);
            return policy.rows_per_wave ? K::native_qwen4_q8_rows_variant(weights, input, output, k, rows, ldy, T,
                policy.rows_per_wave, policy.activation_lds, cs) :
                K::native_qwen4_q8_rows(weights, input, output, k, rows, ldy, T, cs);
        };
        if (!mm(w.qkv, r.xq, qkv, 2048, P::channels, 8192, P::channels) ||
            !mm(w.z, r.xq, r.z, 2048, P::values, 4096, P::values)) return reject("native Q8 row dispatch refused", err);
        K::gdn_conv_ab_multi(state + P::recurrent, qkv, w.conv, h, P::channels, 2 * P::hk, 1e-6f,
            T, 0, false, r.local_input, w.alpha, w.beta, w.dt, w.a, gate, beta, P::input, P::hv, cs);
        K::gdn_step_norm_multi(state, h, P::channels, gate, beta, r.z, w.gamma, 1e-6f, r.y,
            P::hk, P::hv, T, nullptr, cs, 0, qfuse ? r.hq : nullptr);
        if (!qfuse) K::native_quantize_q8_1(r.y, r.hq, P::values, T, cs);
        Destinations outputs{}; Flags signal{}, observed{};
        for (int peer = 0; peer < 4; ++peer) {
            outputs.at[peer] = reinterpret_cast<uint32_t*>(rank[peer].gather);
            signal.at[peer] = rank[peer].mid + (gi * 4 + d) * FlagStride;
            observed.at[peer] = r.mid + (gi * 4 + peer) * FlagStride;
        }
        gather_q8_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<uint32_t*>(r.hq), outputs, d, T);
        signal_kernel<<<1, 64, 0, cs>>>(signal, r.control);
        wait_kernel<<<1, 64, 0, cs>>>(observed, r.control);
        cached_copy_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<uint32_t*>(r.fullq),
            reinterpret_cast<const volatile uint32_t*>(r.gather), T * (4096 / 32) * 9);
        if (!mm(w.out, r.fullq, owner_output ? owner_output + d * 512 : r.compact,
                4096, 512, 2048, owner_output ? 2048 : 512)) return reject("native output Q8 dispatch refused", err);
        if (!owner_output) {
            return_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<uint32_t*>(r.compact),
                reinterpret_cast<uint32_t*>(rank[owner].result), d, T);
            Flags done{}; done.at[0] = rank[owner].done + (gi * 4 + d) * FlagStride;
            signal_kernel<<<1, 64, 0, cs>>>(done, r.control);
        }
        return check(cudaGetLastError(), "closed GDN chain", err);
    }
};

Qwen4RankOwned::Qwen4RankOwned() = default;
Qwen4RankOwned::~Qwen4RankOwned() { signal(); cancel_.store(nullptr, std::memory_order_release); }
bool Qwen4RankOwned::enabled() const { return p_ && p_->ready; }
bool Qwen4RankOwned::active() const { return enabled() && p_->active; }
bool Qwen4RankOwned::check_capacity(std::string& err) const { return !enabled() || p_->capacity(err); }

bool Qwen4RankOwned::setup(const std::array<Stage, 4>& stages, std::string& err) {
    if (!requested()) return true;
    if (std::strcmp(std::getenv("STRATA_Q4_RANK_OWNED"), "1")) return reject("strict control must equal 1", err);
    if (p_) return reject("setup is immutable and cannot be retried", err);
    for (const char* name : {"STRATA_Q4_TP_SELECTIVE", "STRATA_Q4_DENSE_PEERS", "STRATA_Q4_EP_WINDOW",
             "STRATA_Q4_MOE_TP", "STRATA_Q4_MOE_WORLDGRAPH", "STRATA_QWEN4_TREE", "STRATA_ONE_TOKEN_COMMIT"})
        if (is_on(name)) return reject("another state/peer experiment or one-token self commit is active", err);
    const int mt = stages[0].max_t;
    for (int d = 0; d < 4; ++d) {
        const auto& s = stages[d]; const auto* g = s.geometry;
        if (s.device != d || s.begin != d * 10 || s.end != d * 10 + 10 || s.max_t != mt || mt < 2 || mt > 8 ||
            !s.eligible || !s.weights || !s.session || !s.stream || !g || g->n_layers != 40 ||
            g->n_embd != 2048 || g->ssm_k_heads != 16 || g->ssm_v_heads != 32 || g->ssm_state_size != 128 ||
            g->ssm_conv_channels != 8192 || g->ssm_d_conv != 4 || g->ssm_value_dim != 4096 ||
            g->qsa_interval != 4 || !P::epsilon_matches(g->rms_eps) || !s.session->gdn_state ||
            s.session->gdn_ord0 != ordinal(s.begin) || s.session->gdn_alloc != ordinal(s.end) - ordinal(s.begin))
            return reject("requires fully resident ordinary PP4 split10/20/30 Qwen4 geometry", err);
    }
    int count = 0;
    if (!check(cudaGetDeviceCount(&count), "device count", err) || count != 4) return reject("exactly four visible GPUs required", err);
    for (int d = 0; d < 4; ++d) {
        const OnDevice on(d); cudaDeviceProp prop{};
        if (!check(cudaGetDeviceProperties(&prop, d), "device properties", err) ||
            std::strncmp(prop.gcnArchName, "gfx906", 6) || prop.warpSize != 64) return reject("four gfx906 wave64 GPUs required", err);
        for (int peer = 0; peer < 4; ++peer) if (peer != d) {
            int access = 0;
            if (!check(cudaDeviceCanAccessPeer(&access, d, peer), "peer query", err) || !access) return reject("direct peer access required", err);
            const auto rc = cudaDeviceEnablePeerAccess(peer, 0);
            if (rc == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
            else if (!check(rc, "peer enable", err)) return false;
        }
    }
    p_ = std::make_unique<Impl>(); auto& p = *p_; p.stage = stages; p.max_t = mt;
    const char* qfuse = std::getenv("STRATA_QFUSE");
    p.qfuse = qfuse && std::atoi(qfuse) != 0; // the existing verifier selector, including its default
    if (!check(hipHostMalloc((void**)&p.host, 64, hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent),
               "coherent control", err)) return false;
    std::memset(p.host, 0, 64);
    struct Matrix { const uint8_t* source; size_t offset; int rows, row_bytes, mode, which, layer; };
    std::vector<Matrix> matrices;
    auto add = [&](const WeightRef* w, int rows, int rb, int mode, int which, int gi, bool native) {
        p.bank_bytes = (p.bank_bytes + 255) & ~size_t(255);
        matrices.push_back({static_cast<const uint8_t*>(native ? w->native_data : w->data), p.bank_bytes, rows, rb, mode, which, gi});
        p.bank_bytes += size_t(rows) * rb;
    };
    for (int layer = 0; layer < 40; ++layer) if (layer % 4 != 3) {
        const auto& st = stages[layer / 10]; const auto& wt = *st.weights; const int gi = ordinal(layer);
        const auto get = [&](const char* suffix) { return wt.find("blk." + std::to_string(layer) + "." + suffix); };
        const auto* qkv = get("attn_qkv.weight"); const auto* z = get("attn_gate.weight"); const auto* out = get("ssm_out.weight");
        const auto* alpha = get("ssm_alpha.weight"); const auto* beta = get("ssm_beta.weight"); const auto* conv = get("ssm_conv1d.weight");
        const auto* gamma = get("ssm_norm.weight"); const auto* dt = get("ssm_dt.bias"); const auto* a = get("ssm_a");
        if (!qkv || !z || !out || !alpha || !beta || !conv || !gamma || !dt || !a)
            return reject("GDN weight missing", err);
        for (const auto* w : {qkv, z, out}) if (w->native_type != 8 || !w->native_data) return reject("original native Q8_0 projections required", err);
        if (qkv->ne0 != 2048 || qkv->ne1 != 8192 || z->ne0 != 2048 || z->ne1 != 4096 || out->ne0 != 4096 || out->ne1 != 2048 ||
            alpha->kind != WeightKind::Bf16InF32 || beta->kind != WeightKind::Bf16InF32 ||
            alpha->ne0 != 2048 || alpha->ne1 != 32 || beta->ne0 != 2048 || beta->ne1 != 32 ||
            alpha->bytes != 131072 || beta->bytes != 131072 || !alpha->data || !beta->data ||
            conv->kind != WeightKind::F32 || conv->bytes != 8192 * 4 * 4 || !conv->data ||
            gamma->kind != WeightKind::F32 || gamma->bytes != 128 * 4 || !gamma->data ||
            dt->kind != WeightKind::F32 || dt->bytes != 32 * 4 || !dt->data ||
            a->kind != WeightKind::F32 || a->bytes != 32 * 4 || !a->data)
            return reject("GDN exact weight extent or representation differs", err);
        add(qkv, 2048, 2048 / 32 * 34, 0, 0, gi, true);
        add(z, 1024, 2048 / 32 * 34, 1, 1, gi, true);
        add(out, 512, 4096 / 32 * 34, 2, 2, gi, true);
        add(alpha, 8, 2048 * 2, 3, 3, gi, false); add(beta, 8, 2048 * 2, 3, 4, gi, false);
        add(conv, 2048, 4 * 4, 0, 5, gi, false);
        // The per-column norm is replicated unchanged, not divided by heads.
        p.bank_bytes = (p.bank_bytes + 255) & ~size_t(255);
        matrices.push_back({static_cast<const uint8_t*>(gamma->data), p.bank_bytes, 1, 128 * 4, 4, 6, gi}); p.bank_bytes += 128 * 4;
        add(dt, 8, 4, 3, 7, gi, false); add(a, 8, 4, 3, 8, gi, false);
    }
    for (int d = 0; d < 4; ++d) {
        const OnDevice on(d); auto& r = p.rank[d];
        size_t free = 0, total = 0;
        if (!check(cudaMemGetInfo(&free, &total), "initial reserve", err) || free < Reserve + p.bank_bytes + (size_t(64) << 20))
            return reject("rank allocation would consume reserve", err);
        if (!check(cudaHostGetDevicePointer((void**)&r.control, p.host, 0), "control map", err) ||
            !check(cudaStreamCreateWithFlags(&r.stream, cudaStreamNonBlocking), "rank stream", err) ||
            !check(cudaEventCreateWithFlags(&r.owner_ready, cudaEventDisableTiming), "owner event", err) ||
            !check(cudaEventCreateWithFlags(&r.finished, cudaEventDisableTiming), "finish event", err) ||
            !check(cudaEventCreateWithFlags(&r.committed, cudaEventDisableTiming), "commit event", err)) return false;
        if (!alloc(r.bank, p.bank_bytes, false, err) || !alloc(r.ready, Gdn * FlagStride, true, err) ||
            !alloc(r.mid, Gdn * 4 * FlagStride, true, err) || !alloc(r.done, Gdn * 4 * FlagStride, true, err) ||
            !alloc(r.boundary, 4 * 4 * FlagStride, true, err) || !alloc(r.input, mt * 2048, true, err) ||
            !alloc(r.local_input, mt * 2048, false, err) || !alloc(r.result, mt * 2048, true, err) ||
            !alloc(r.compact, mt * 512, false, err) || !alloc(r.state, Gdn * P::state, false, err) ||
            !alloc(r.transfer, 8 * P::state, false, err) || !alloc(r.qkv, Gdn * mt * P::channels, false, err) ||
            !alloc(r.h, Gdn * mt * P::channels, false, err) || !alloc(r.gate, Gdn * mt * P::hv, false, err) ||
            !alloc(r.beta, Gdn * mt * P::hv, false, err) || !alloc(r.z, mt * P::values, false, err) ||
            !alloc(r.y, mt * P::values, false, err) || !alloc(r.xq, mt * (2048 / 32) * 36, false, err) ||
            !alloc(r.hq, mt * (1024 / 32) * 36, false, err) || !alloc(r.gather, mt * (4096 / 32) * 36, true, err) ||
            !alloc(r.fullq, mt * (4096 / 32) * 36, false, err)) return false;
        for (const auto& m : matrices) {
            auto* target = r.bank + m.offset;
            pack_weight_kernel<<<256, 256, 0, r.stream>>>(target, m.source, d, m.rows, m.row_bytes, m.mode);
            prove_weight_kernel<<<256, 256, 0, r.stream>>>(target, m.source, d, m.rows, m.row_bytes, m.mode, r.control);
            auto& w = r.layer[m.layer];
            switch (m.which) {
                case 0: w.qkv = target; break; case 1: w.z = target; break; case 2: w.out = target; break;
                case 3: w.alpha = reinterpret_cast<uint16_t*>(target); break; case 4: w.beta = reinterpret_cast<uint16_t*>(target); break;
                case 5: w.conv = reinterpret_cast<float*>(target); break; case 6: w.gamma = reinterpret_cast<float*>(target); break;
                case 7: w.dt = reinterpret_cast<float*>(target); break; case 8: w.a = reinterpret_cast<float*>(target); break;
            }
        }
        if (!check(cudaGetLastError(), "packed weights", err) || !check(cudaStreamSynchronize(r.stream), "weight proof", err) ||
            *(const volatile uint32_t*)(p.host + 2)) return reject("packed weight byte proof failed", err);
        std::fprintf(stderr, "strata Qwen4 rank ownership: rank%d all30 GDN banks copied/proved %zu bytes, HK4/HV8 paired heads, state=%zu bytes\n",
                     d, p.bank_bytes, size_t(Gdn) * P::state * 4);
        if (!check(cudaStreamBeginCapture(r.stream, cudaStreamCaptureModeThreadLocal), "commit capture", err)) return false;
        const bool batched = K::gdn_commit_layers(r.state, P::state, P::recurrent, r.qkv, mt * P::channels,
            r.h, mt * P::channels, r.gate, r.beta, mt * P::hv, P::channels, P::hk, P::hv, mt, Gdn,
            reinterpret_cast<const int32_t*>(r.control + 3), r.stream);
        if (!batched) {
            for (int gi = 0; gi < Gdn; ++gi) {
                K::gdn_conv_commit(r.state + gi * P::state + P::recurrent, r.qkv + gi * mt * P::channels,
                    P::channels, reinterpret_cast<const int32_t*>(r.control + 3), r.stream);
                K::gdn_step_norm_multi(r.state + gi * P::state, r.h + gi * mt * P::channels, P::channels,
                    r.gate + gi * mt * P::hv, r.beta + gi * mt * P::hv, r.z, r.layer[gi].gamma, 1e-6f, r.y,
                    P::hk, P::hv, mt, reinterpret_cast<const int32_t*>(r.control + 3), r.stream, mt);
            }
        }
        cudaGraph_t graph = nullptr;
        if (!check(cudaStreamEndCapture(r.stream, &graph), "commit capture end", err)) return false;
        const auto ce = cudaGraphInstantiate(&r.commit, graph, nullptr, nullptr, 0); (void)cudaGraphDestroy(graph);
        if (!check(ce, "commit instantiate", err)) return false;
    }
    if (!p.capacity(err)) return false;
    p.ready = true; cancel_.store(p.host + 1, std::memory_order_release);
    std::fprintf(stderr, "strata Qwen4 rank ownership: enabled decode-only persistent GDN chains, canonical prefill, explicit generations and boundary materialization; HC/MoE/QSA owner barriers retained\n");
    return true;
}

bool Qwen4RankOwned::import_state(std::string& err) {
    if (!requested()) return true;
    if (!enabled() || p_->active || p_->flight) return reject("import requires an idle invalid generation", err);
    const auto started = std::chrono::steady_clock::now();
    auto& p = *p_;
    if (!wait_commit(err) || *(const volatile uint32_t*)(p.host + 1) || *(const volatile uint32_t*)(p.host + 2))
        return reject("import after failed or cancelled generation", err);
    for (int owner = 0; owner < 4; ++owner) {
        const OnDevice on(owner); auto& r = p.rank[owner]; const auto& s = p.stage[owner];
        if (!check(cudaStreamSynchronize(static_cast<cudaStream_t>(s.stream)), "canonical import drain", err)) return false;
        const int first = ordinal(s.begin), count = ordinal(s.end) - first;
        for (int d = 0; d < 4; ++d) {
            import_kernel<<<256, 256, 0, r.stream>>>(r.transfer, s.session->gdn_state, d, count);
            if (!check(cudaGetLastError(), "state pack", err) ||
                !check(copy_state(p.rank[d].state + size_t(first) * P::state, d, r.transfer, owner,
                    size_t(count) * P::state * 4, r.stream), "state shard import", err) ||
                !check(cudaStreamSynchronize(r.stream), "state import completion", err)) return false;
        }
    }
    ++p.generation; p.active = true; p.dirty = false;
    const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    std::fprintf(stderr, "strata Qwen4 rank state: generation=%llu imported canonical state, 30 layers, no per-window state transport, import_ms=%.3f\n",
                 static_cast<unsigned long long>(p.generation), elapsed_ms);
    return true;
}

bool Qwen4RankOwned::boundary(std::string& err) {
    if (!enabled() || !p_->active) return true;
    const auto started = std::chrono::steady_clock::now();
    auto& p = *p_;
    if (p.flight) return reject("external boundary during an unfinished window", err);
    if (!wait_commit(err) || *(const volatile uint32_t*)(p.host + 2)) return reject("external boundary after rank failure", err);
    if (p.dirty) {
        for (int owner = 0; owner < 4; ++owner) {
            const OnDevice on(owner); auto& r = p.rank[owner]; const auto& s = p.stage[owner];
            if (!check(cudaStreamSynchronize(static_cast<cudaStream_t>(s.stream)), "canonical export drain", err)) return false;
            const int first = ordinal(s.begin), count = ordinal(s.end) - first;
            for (int d = 0; d < 4; ++d) {
                if (!check(copy_state(r.transfer, owner, p.rank[d].state + size_t(first) * P::state, d,
                        size_t(count) * P::state * 4, r.stream), "state shard export", err)) return false;
                export_kernel<<<256, 256, 0, r.stream>>>(r.transfer, s.session->gdn_state, d, count);
                if (!check(cudaGetLastError(), "state unpack", err) ||
                    !check(cudaStreamSynchronize(r.stream), "state export completion", err)) return false;
            }
        }
    }
    const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    std::fprintf(stderr, "strata Qwen4 rank state: generation=%llu materialized=%d canonical state, generation invalidated, export_ms=%.3f\n",
                 static_cast<unsigned long long>(p.generation), p.dirty ? 1 : 0, elapsed_ms);
    p.active = false; p.dirty = false; return true;
}

bool Qwen4RankOwned::record(int layer, int T, const float* mixed, float* output, void* stream, std::string& err) {
    if (!active() || layer < 0 || layer >= 40 || layer % 4 == 3 || T < 1 || T > p_->max_t ||
        !mixed || !output || stream != p_->stage[layer / 10].stream) return reject("owner mixer capture contract", err);
    auto& p = *p_; const int owner = layer / 10, gi = ordinal(layer); auto& r = p.rank[owner];
    const auto cs = static_cast<cudaStream_t>(stream);
    Destinations inputs{}; Flags ready{}, done{};
    for (int d = 0; d < 4; ++d) if (d != owner) {
        inputs.at[d] = reinterpret_cast<uint32_t*>(p.rank[d].input);
        ready.at[d] = p.rank[d].ready + gi * FlagStride;
        done.at[d] = r.done + (gi * 4 + d) * FlagStride;
    }
    publish_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<const uint32_t*>(mixed), inputs, T * 2048);
    signal_kernel<<<1, 64, 0, cs>>>(ready, r.control);
    cached_copy_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<uint32_t*>(r.local_input),
        reinterpret_cast<const volatile uint32_t*>(mixed), T * 2048);
    if (!p.record_rank(owner, layer, T, output, cs, err)) return false;
    wait_kernel<<<1, 64, 0, cs>>>(done, r.control);
    collect_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<const volatile uint32_t*>(r.result),
        reinterpret_cast<uint32_t*>(output), owner, T);
    return check(cudaGetLastError(), "owner mixer closure", err);
}

bool Qwen4RankOwned::bind_owner(int owner, int T, void* raw_graph, std::string& err) {
    if (!active() || owner < 0 || owner > 3 || T < 1 || T > p_->max_t || !raw_graph || p_->flight ||
        p_->rank[owner].owner_raw[T]) return reject("immutable owner graph binding", err);
    return check(hipGraphClone(&p_->rank[owner].owner_raw[T], static_cast<cudaGraph_t>(raw_graph)), "owner graph clone", err);
}

bool Qwen4RankOwned::capture(int T, std::string& err) {
    if (!active() || p_->flight || T < 1 || T > p_->max_t) return reject("world capture state", err);
    auto& p = *p_; bool complete = true;
    for (const auto& r : p.rank) complete = complete && r.world[T] != nullptr;
    if (complete) return true;
    for (const auto& r : p.rank) if (!r.owner_raw[T]) return reject("world owner graph is missing", err);
    for (int d = 0; d < 4; ++d) {
        const OnDevice on(d); auto& r = p.rank[d];
        if (r.world[T]) continue;
        for (int owner = 0; owner < 4; ++owner) if (owner != d && !r.peer_raw[owner][T]) {
            if (!check(cudaStreamBeginCapture(r.stream, cudaStreamCaptureModeThreadLocal), "foreign chain capture", err)) return false;
            bool ok = true;
            for (int layer = owner * 10; layer < owner * 10 + 10 && ok; ++layer) if (layer % 4 != 3) {
                Flags ready{}; ready.at[0] = r.ready + ordinal(layer) * FlagStride;
                wait_kernel<<<1, 64, 0, r.stream>>>(ready, r.control);
                cached_copy_kernel<<<16, 256, 0, r.stream>>>(reinterpret_cast<uint32_t*>(r.local_input),
                    reinterpret_cast<const volatile uint32_t*>(r.input), T * 2048);
                ok = p.record_rank(d, layer, T, nullptr, r.stream, err);
            }
            const auto code = cudaStreamEndCapture(r.stream, &r.peer_raw[owner][T]);
            if (!ok || !check(code, "foreign chain capture end", err)) return false;
        }
        cudaGraph_t world = nullptr;
        if (!check(hipGraphCreate(&world, 0), "world graph create", err)) return false;
        cudaGraphNode_t tail = nullptr; bool ok = true;
        for (int owner = 0; owner < 4 && ok; ++owner) {
            cudaGraphNode_t body = nullptr;
            const auto child = owner == d ? r.owner_raw[T] : r.peer_raw[owner][T];
            ok = check(hipGraphAddChildGraphNode(&body, world, tail ? &tail : nullptr, tail ? 1 : 0, child), "world stage child", err);
            if (!ok) break;
            ok = check(cudaStreamBeginCapture(r.stream, cudaStreamCaptureModeThreadLocal), "world barrier capture", err);
            if (!ok) break;
            Flags sent{}, seen{};
            for (int peer = 0; peer < 4; ++peer) {
                sent.at[peer] = p.rank[peer].boundary + (owner * 4 + d) * FlagStride;
                seen.at[peer] = r.boundary + (owner * 4 + peer) * FlagStride;
            }
            signal_kernel<<<1, 64, 0, r.stream>>>(sent, r.control);
            wait_kernel<<<1, 64, 0, r.stream>>>(seen, r.control);
            cudaGraph_t barrier = nullptr;
            const auto ke = cudaGetLastError(), ce = cudaStreamEndCapture(r.stream, &barrier);
            ok = check(ke, "world barrier kernels", err) && check(ce, "world barrier capture end", err);
            if (ok) ok = check(hipGraphAddChildGraphNode(&tail, world, &body, 1, barrier), "world barrier child", err);
            if (barrier) (void)cudaGraphDestroy(barrier);
        }
        if (ok) ok = check(cudaGraphInstantiate(&r.world[T], world, nullptr, nullptr, 0), "world instantiate", err);
        (void)cudaGraphDestroy(world);
        if (!ok || !check(cudaGraphUpload(r.world[T], r.stream), "world upload", err) ||
            !check(cudaStreamSynchronize(r.stream), "world upload completion", err)) return false;
    }
    if (!p.capacity(err)) return false;
    std::fprintf(stderr, "strata Qwen4 rank ownership: captured T%d, one ordered full40 graph/device, 30 closed distributed GDN chains, full-matrix Q8 policy\n", T);
    return true;
}

bool Qwen4RankOwned::launch(int T, std::string& err) {
    if (!active() || p_->flight || T < 1 || T > p_->max_t) return reject("world launch state", err);
    auto& p = *p_;
    if (!wait_commit(err)) return false;
    for (const auto& r : p.rank) if (!r.world[T] || r.launched) return reject("world graph closure incomplete", err);
    if (*(const volatile uint32_t*)(p.host + 1) || *(const volatile uint32_t*)(p.host + 2) || p.host[0] == UINT32_MAX)
        return reject("cancelled, failed or exhausted world epoch", err);
    ++p.host[0]; std::atomic_thread_fence(std::memory_order_seq_cst);
    p.flight = true; p.width = T;
    for (int d = 0; d < 4; ++d) {
        const OnDevice on(d); auto& r = p.rank[d];
        if (!check(cudaEventRecord(r.owner_ready, static_cast<cudaStream_t>(p.stage[d].stream)), "owner-ready event", err) ||
            !check(cudaStreamWaitEvent(r.stream, r.owner_ready, 0), "rank waits owner", err)) { signal(); return false; }
    }
    for (int d : {3, 2, 1, 0}) {
        const OnDevice on(d); auto& r = p.rank[d];
        if (!check(cudaGraphLaunch(r.world[T], r.stream), "world launch", err)) { signal(); return false; }
        r.launched = true;
        if (!check(cudaEventRecord(r.finished, r.stream), "world completion event", err) ||
            !check(cudaStreamWaitEvent(static_cast<cudaStream_t>(p.stage[d].stream), r.finished, 0), "owner waits world", err)) {
            signal(); return false;
        }
    }
    return true;
}

bool Qwen4RankOwned::finish(std::string& err) {
    if (!active() || !p_->flight) return reject("world completion without a flight", err);
    auto& p = *p_;
    for (int d = 0; d < 4; ++d) {
        const OnDevice on(d); auto& r = p.rank[d];
        if (!r.launched || !check(cudaEventSynchronize(r.finished), "world completion", err)) return false;
        r.launched = false;
    }
    p.flight = false;
    if (*(const volatile uint32_t*)(p.host + 2)) return reject("world epoch failed; outputs rejected", err);
    return true;
}

bool Qwen4RankOwned::commit(int n_keep, int T, std::string& err) {
    if (!active() || p_->flight || T != p_->width || n_keep < 1 || n_keep > T) return reject("rank commit extent/state", err);
    if (!wait_commit(err)) return false;
    auto& p = *p_; p.host[3] = uint32_t(n_keep); std::atomic_thread_fence(std::memory_order_seq_cst);
    p.dirty = true;
    for (int d = 0; d < 4; ++d) {
        const OnDevice on(d); auto& r = p.rank[d];
        if (!check(cudaGraphLaunch(r.commit, r.stream), "rank commit launch", err)) return false;
        r.commit_live = true;
        if (!check(cudaEventRecord(r.committed, r.stream), "rank commit event", err)) return false;
    }
    return true;
}

bool Qwen4RankOwned::wait_commit(std::string& err) {
    if (!enabled()) return true;
    for (int d = 0; d < 4; ++d) {
        const OnDevice on(d); auto& r = p_->rank[d];
        if (!r.commit_live) continue;
        // A failed event record must still drain the stream before parameters
        // or saved histories can be reused. Synchronizing the stream covers
        // both cases and runs only once per completed commit.
        if (!check(cudaStreamSynchronize(r.stream), "rank commit drain", err)) return false;
        r.commit_live = false;
    }
    return true;
}

void Qwen4RankOwned::signal() {
    if (auto* p = cancel_.load(std::memory_order_acquire)) { *(volatile uint32_t*)p = 1; std::atomic_thread_fence(std::memory_order_seq_cst); }
}
bool Qwen4RankOwned::drain(int timeout_ms) {
    if (!p_) return true;
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(timeout_ms, 0));
    for (;;) {
        bool done = true;
        for (int d = 0; d < 4; ++d) {
            const OnDevice on(d); const auto& r = p_->rank[d];
            if (r.stream && cudaStreamQuery(r.stream) == cudaErrorNotReady) done = false;
        }
        if (done) return true;
        if (std::chrono::steady_clock::now() >= until) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

#else
struct Qwen4RankOwned::Impl {};
Qwen4RankOwned::Qwen4RankOwned() = default;
Qwen4RankOwned::~Qwen4RankOwned() = default;
bool Qwen4RankOwned::enabled() const { return false; }
bool Qwen4RankOwned::active() const { return false; }
bool Qwen4RankOwned::setup(const std::array<Stage, 4>&, std::string& err) {
    if (!requested()) return true; err = "Qwen4 rank ownership requires HIP gfx906"; return false;
}
bool Qwen4RankOwned::import_state(std::string& err) { return !requested() || setup({}, err); }
bool Qwen4RankOwned::boundary(std::string&) { return true; }
bool Qwen4RankOwned::record(int, int, const float*, float*, void*, std::string&) { return false; }
bool Qwen4RankOwned::bind_owner(int, int, void*, std::string&) { return false; }
bool Qwen4RankOwned::capture(int, std::string&) { return false; }
bool Qwen4RankOwned::launch(int, std::string&) { return false; }
bool Qwen4RankOwned::finish(std::string&) { return false; }
bool Qwen4RankOwned::commit(int, int, std::string&) { return false; }
bool Qwen4RankOwned::wait_commit(std::string&) { return true; }
bool Qwen4RankOwned::check_capacity(std::string&) const { return true; }
void Qwen4RankOwned::signal() {}
bool Qwen4RankOwned::drain(int) { return true; }
#endif
} // namespace strata::core
