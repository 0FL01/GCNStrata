#include "strata/core/qwen4_rank_owned.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qwen4_q8_policy.hpp"
#include "strata/kernels/qwen4_rank_partition.hpp"
#include "strata/kernels/qwen4_hc_rank.hpp"
#include "strata/kernels/qwen4_rank_moe.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "../kernels/cuda/qwen4_rank_collective.cuh"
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
    const char* fused = std::getenv("STRATA_Q4_FULL_COLLECTIVE_FUSED");
    return (e && std::strcmp(e, "0") != 0) || full_requested() || (fused && std::strcmp(fused, "0") != 0);
}
bool Qwen4RankOwned::full_requested() {
    const char* e = std::getenv("STRATA_Q4_FULL_OWNED");
    return e && std::strcmp(e, "0") != 0;
}

#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906)
namespace {
constexpr int Ranks = 4, Gdn = 30, FlagStride = 16, MaxT = 8;
namespace RC = strata::kernels::qwen4_rank_collective;
constexpr size_t Reserve = size_t(768) << 20;
constexpr unsigned long long WaitNs = 5000000000ull;
constexpr int FullPhases = 322;
enum class FullArea { Seed, Low, Mixed, MixerOut, MoeOut };
constexpr int hc_plane(int layer, int half) { return 2 * layer + half; }
constexpr int hc_phase(int layer, int half) { return 2 + 2 * hc_plane(layer, half); }
constexpr int mixer_phase(int layer) { return 162 + layer; }
constexpr int moe_gu_phase(int layer, int shared) { return 202 + 2 * layer + shared; }
constexpr int moe_out_phase(int layer) { return 282 + layer; }
constexpr bool phase_bijection() {
    int used[FullPhases]{}; ++used[0]; ++used[1];
    for (int l = 0; l < 40; ++l) {
        for (int h = 0; h < 2; ++h) { ++used[hc_phase(l,h)]; ++used[hc_phase(l,h)+1]; }
        ++used[mixer_phase(l)]; ++used[moe_gu_phase(l,0)]; ++used[moe_gu_phase(l,1)]; ++used[moe_out_phase(l)];
    }
    for (int n : used) if (n != 1) return false;
    return true;
}
static_assert(phase_bijection(), "every full40 producer owns one distinct epoch mailbox");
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
using Flags = RC::Pointers;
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
using Destinations = RC::Pointers;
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
// Every phase owns a distinct receive plane through whole-window completion.
// A fast rank may publish the following layer while another consumes this one.
__global__ void gather_columns_kernel(const uint32_t* input, Destinations target,
                                      int T, int columns, int first, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < T * count; i += gridDim.x * blockDim.x) {
        const int offset = (i / count) * columns + first + i % count;
        const uint32_t value = input[offset];
        for (int d = 0; d < 4; ++d) reinterpret_cast<volatile uint32_t*>(target.at[d])[offset] = value;
    }
    __threadfence_system();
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
__global__ void gather_linear_q8_kernel(const uint32_t* input, Destinations target, int rank, int entries) {
    constexpr int Local = 4 * 9, Full = 16 * 9;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < entries * Local; i += gridDim.x * blockDim.x) {
        const int offset = (i / Local) * Full + rank * Local + i % Local;
        const uint32_t value = input[i];
        for (int d = 0; d < 4; ++d) reinterpret_cast<volatile uint32_t*>(target.at[d])[offset] = value;
    }
    __threadfence_system();
}
__global__ void copy_expert_rows_kernel(uint8_t* output, const unsigned long long* original,
                                       K::Qwen4MoeTpLayout layout, bool prove, uint32_t* control) {
    const size_t vectors = layout.bytes / sizeof(uint4);
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < 256 * vectors;
         i += size_t(gridDim.x) * blockDim.x) {
        const size_t expert = i / vectors, offset = (i % vectors) * sizeof(uint4);
        const int part = offset >= layout.packed[2] ? 2 : offset >= layout.packed[1] ? 1 : 0;
        const auto* source = reinterpret_cast<const uint4*>(original[expert] + layout.source[part] + offset - layout.packed[part]);
        auto* target = reinterpret_cast<uint4*>(output + expert * layout.bytes + offset);
        const uint4 value = *source;
        if (!prove) *target = value;
        else {
            const uint4 got = *target;
            if (value.x != got.x || value.y != got.y || value.z != got.z || value.w != got.w) fail(control, 16);
        }
    }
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
    return mode == 5 ? (row / 512) * 2048 + rank * 512 + row % 512 :
           mode == 4 ? row : mode == 0 ? P::qkv_row(rank, row) : mode == 1 ? P::value_row(rank, row) :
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
    struct HcWeights {
        const float* norm = nullptr;
        const uint16_t *down = nullptr, *up = nullptr, *inject = nullptr;
    };
    struct MoeWeights {
        const uint16_t* router = nullptr;
        K::Qwen4RankSharedWeights shared{};
    };
    struct FullRank {
        uint8_t *bank = nullptr, *expert_bank = nullptr;
        size_t expert_bytes = 0;
        std::array<size_t, 40> expert_offset{};
        uint32_t* flags = nullptr;
        unsigned long long *pointers = nullptr, *original = nullptr;
        K::Qwen4EpPlan* plan = nullptr;
        float *residual = nullptr, *norm = nullptr, *rs = nullptr, *seed_wire = nullptr;
        float *low = nullptr, *low_wire = nullptr, *mixed = nullptr, *mixed_wire = nullptr, *inject = nullptr;
        float *mixer_out = nullptr, *mixer_wire = nullptr, *moe_out = nullptr, *moe_wire = nullptr;
        float *logits = nullptr, *weights = nullptr, *gu = nullptr, *parts = nullptr;
        float *shared_gate = nullptr, *shared_up = nullptr, *shared_scalar = nullptr, *shared_out = nullptr;
        int32_t* ids = nullptr;
        uint8_t *routed_hq = nullptr, *shared_hq = nullptr, *routed_wire = nullptr, *shared_wire = nullptr;
        uint8_t *routed_fullq = nullptr, *shared_fullq = nullptr;
        std::array<HcWeights, 80> hc{};
        std::array<MoeWeights, 40> moe{};
    };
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
        FullRank full{};
        std::array<Layer, Gdn> layer{};
        cudaGraph_t owner_raw[9]{}, peer_raw[4][9]{};
        cudaGraphExec_t world[9]{}, commit = nullptr;
        bool launched = false, commit_live = false;
    };
    std::array<Stage, 4> stage{};
    std::array<Rank, 4> rank{};
    uint32_t* host = nullptr;
    bool ready = false, active = false, flight = false, dirty = false, qfuse = false, full = false, ple = false;
    bool fused_collective = false;
    int max_t = 0, width = 0;
    uint64_t generation = 0;
    size_t bank_bytes = 0, full_bank_bytes = 0;
    std::array<K::NativeExpertLayout, 40> expert_layout{};
    std::array<unsigned long long, 40 * 256> original_experts{};
    std::array<int, 40 * 256> expert_slot{};
    std::array<uint64_t, 40 * 256> expert_byte_offset{};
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
            auto& f = r.full;
            for (void* p : std::initializer_list<void*>{f.bank, f.expert_bank, f.flags, f.pointers, f.original, f.plan,
                           f.residual, f.norm, f.rs, f.seed_wire, f.low, f.low_wire, f.mixed, f.mixed_wire, f.inject,
                           f.mixer_out, f.mixer_wire, f.moe_out, f.moe_wire, f.logits, f.weights, f.gu, f.parts,
                           f.shared_gate, f.shared_up, f.shared_scalar, f.shared_out, f.ids,
                           f.routed_hq, f.shared_hq, f.routed_wire, f.shared_wire, f.routed_fullq, f.shared_fullq})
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
    float* full_plane(int d, FullArea area, int index, bool wire) {
        auto& f = rank[d].full;
        if (area == FullArea::Seed) return wire ? f.seed_wire + size_t(index) * max_t * 8192 : f.residual;
        if (area == FullArea::Low) return (wire ? f.low_wire : f.low) + size_t(index) * max_t * 256;
        if (area == FullArea::Mixed) return (wire ? f.mixed_wire : f.mixed) + size_t(index) * max_t * 2048;
        if (area == FullArea::MixerOut) return (wire ? f.mixer_wire : f.mixer_out) + size_t(index) * max_t * 2048;
        return (wire ? f.moe_wire : f.moe_out) + size_t(index) * max_t * 2048;
    }
    bool full_gather(int d, int T, FullArea area, int index, int phase, int columns,
                     int first, int count, cudaStream_t cs, std::string& err) {
        auto& r = rank[d]; Destinations dst{}; Flags sent{}, seen{};
        for (int peer = 0; peer < 4; ++peer) {
            dst.at[peer] = reinterpret_cast<uint32_t*>(full_plane(peer, area, index, true));
            sent.at[peer] = rank[peer].full.flags + (phase * 4 + d) * FlagStride;
            seen.at[peer] = r.full.flags + (phase * 4 + peer) * FlagStride;
        }
        if (fused_collective) {
            if (first != d * (columns / 4) || count != columns / 4 ||
                !RC::publish(reinterpret_cast<uint32_t*>(full_plane(d, area, index, false)), dst, sent, r.control,
                             {RC::Kind::Columns, T, columns, d}, cs) ||
                !RC::receive(reinterpret_cast<uint32_t*>(full_plane(d, area, index, false)),
                             reinterpret_cast<const volatile uint32_t*>(full_plane(d, area, index, true)),
                             seen, r.control, T * columns, cs)) return reject("fused full40 column collective admission", err);
            return true;
        }
        gather_columns_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<uint32_t*>(full_plane(d, area, index, false)),
                                                  dst, T, columns, first, count);
        signal_kernel<<<1, 64, 0, cs>>>(sent, r.control);
        wait_kernel<<<1, 64, 0, cs>>>(seen, r.control);
        cached_copy_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<uint32_t*>(full_plane(d, area, index, false)),
            reinterpret_cast<const volatile uint32_t*>(full_plane(d, area, index, true)), T * columns);
        return check(cudaGetLastError(), "full40 cached collective", err);
    }
    bool full_broadcast(int d, int owner, int T, FullArea area, int index, int phase, int columns,
                        const float* input, cudaStream_t cs, std::string& err) {
        auto& r = rank[d];
        if (d == owner) {
            if (!input) return reject("full40 broadcast source missing", err);
            Destinations dst{}; Flags sent{};
            for (int peer = 0; peer < 4; ++peer) {
                dst.at[peer] = reinterpret_cast<uint32_t*>(full_plane(peer, area, index, true));
                sent.at[peer] = rank[peer].full.flags + (phase * 4 + owner) * FlagStride;
            }
            publish_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<const uint32_t*>(input), dst, T * columns);
            signal_kernel<<<1, 64, 0, cs>>>(sent, r.control);
        }
        Flags seen{}; seen.at[0] = r.full.flags + (phase * 4 + owner) * FlagStride;
        wait_kernel<<<1, 64, 0, cs>>>(seen, r.control);
        cached_copy_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<uint32_t*>(full_plane(d, area, index, false)),
            reinterpret_cast<const volatile uint32_t*>(full_plane(d, area, index, true)), T * columns);
        return check(cudaGetLastError(), "full40 canonical island transfer", err);
    }
    bool record_full_hc(int d, int layer, int half, int T, bool apply, cudaStream_t cs, std::string& err) {
        auto& f = rank[d].full; const int plane = hc_plane(layer, half); const auto& w = f.hc[plane];
        K::FusedGrArgs args[8];
        for (int t = 0; t < T; ++t) {
            auto& a = args[t]; a.R = a.R_out = f.residual + size_t(t) * 8192; a.apply = apply;
            a.bo_prev = (half ? full_plane(d, FullArea::MixerOut, layer, false) :
                               layer ? full_plane(d, FullArea::MoeOut, layer - 1, false) : nullptr);
            if (a.bo_prev) a.bo_prev += size_t(t) * 2048;
            a.inj_prev = (half ? f.inject + size_t(hc_plane(layer, 0)) * max_t * 4 :
                                layer ? f.inject + size_t(hc_plane(layer - 1, 1)) * max_t * 4 : nullptr);
            if (a.inj_prev) a.inj_prev += t * 4;
            a.w_norm = w.norm; a.w_down = w.down; a.w_up = w.up; a.w_inject = w.inject;
            a.eps = 1e-6f; a.lo = full_plane(d, FullArea::Low, plane, false) + size_t(t) * 256;
            a.rs = f.rs + t * 4; a.inject_out = f.inject + (size_t(plane) * max_t + t) * 4;
            a.mixed = full_plane(d, FullArea::Mixed, plane, false) + size_t(t) * 2048;
        }
        if (!K::qwen4_hc_rank_begin(args, T, d, f.norm, cs)) return reject("full40 HC begin admission", err);
        if (!full_gather(d, T, FullArea::Low, plane, hc_phase(layer, half), 256, d * 64, 64, cs, err)) return false;
        if (!K::qwen4_hc_rank_finish(args, T, d, cs)) return reject("full40 HC finish admission", err);
        return full_gather(d, T, FullArea::Mixed, plane, hc_phase(layer, half) + 1, 2048, d * 512, 512, cs, err);
    }
    bool record_full_moe(int d, int layer, int T, cudaStream_t cs, std::string& err);
    bool full_source_closure(std::string& err) const;
    bool record_rank(int d, int layer, int T, float* owner_output, void* stream, std::string& err) {
        auto& r = rank[d]; const int gi = ordinal(layer), owner = layer / 10;
        const auto& w = r.layer[gi]; const auto cs = static_cast<cudaStream_t>(stream);
        auto* qkv = r.qkv + size_t(gi) * max_t * P::channels;
        auto* h = r.h + size_t(gi) * max_t * P::channels;
        auto* gate = r.gate + size_t(gi) * max_t * P::hv;
        auto* beta = r.beta + size_t(gi) * max_t * P::hv;
        auto* state = r.state + size_t(gi) * P::state;
        const float* input = full ? full_plane(d, FullArea::Mixed, hc_plane(layer, 0), false) : r.local_input;
        K::native_quantize_q8_1(input, r.xq, P::input, T, cs);
        auto mm = [&](const void* weights, const void* input, float* output, int k, int rows, int full_rows, int ldy) {
            const auto policy = K::qwen4_q8_policy(k, full_rows, T);
            return policy.rows_per_wave ? K::native_qwen4_q8_rows_variant(weights, input, output, k, rows, ldy, T,
                policy.rows_per_wave, policy.activation_lds, cs) :
                K::native_qwen4_q8_rows(weights, input, output, k, rows, ldy, T, cs);
        };
        if (!mm(w.qkv, r.xq, qkv, 2048, P::channels, 8192, P::channels) ||
            !mm(w.z, r.xq, r.z, 2048, P::values, 4096, P::values)) return reject("native Q8 row dispatch refused", err);
        K::gdn_conv_ab_multi(state + P::recurrent, qkv, w.conv, h, P::channels, 2 * P::hk, 1e-6f,
            T, 0, false, input, w.alpha, w.beta, w.dt, w.a, gate, beta, P::input, P::hv, cs);
        K::gdn_step_norm_multi(state, h, P::channels, gate, beta, r.z, w.gamma, 1e-6f, r.y,
            P::hk, P::hv, T, nullptr, cs, 0, qfuse ? r.hq : nullptr);
        if (!qfuse) K::native_quantize_q8_1(r.y, r.hq, P::values, T, cs);
        Destinations outputs{}; Flags signal{}, observed{};
        for (int peer = 0; peer < 4; ++peer) {
            outputs.at[peer] = reinterpret_cast<uint32_t*>(rank[peer].gather +
                (full ? size_t(gi) * max_t * (4096 / 32) * 36 : 0));
            signal.at[peer] = rank[peer].mid + (gi * 4 + d) * FlagStride;
            observed.at[peer] = r.mid + (gi * 4 + peer) * FlagStride;
        }
        const auto* local_gather = reinterpret_cast<const volatile uint32_t*>(r.gather +
            (full ? size_t(gi) * max_t * (4096 / 32) * 36 : 0));
        if (fused_collective) {
            if (!RC::publish(reinterpret_cast<uint32_t*>(r.hq), outputs, signal, r.control,
                             {RC::Kind::GdnQ81, T, 4096, d}, cs) ||
                !RC::receive(reinterpret_cast<uint32_t*>(r.fullq), local_gather, observed, r.control,
                             T * (4096 / 32) * 9, cs)) return reject("fused full40 GDN whole-Q8 collective admission", err);
        } else {
            gather_q8_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<uint32_t*>(r.hq), outputs, d, T);
            signal_kernel<<<1, 64, 0, cs>>>(signal, r.control);
            wait_kernel<<<1, 64, 0, cs>>>(observed, r.control);
            cached_copy_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<uint32_t*>(r.fullq), local_gather, T * (4096 / 32) * 9);
        }
        if (full) {
            float* output = full_plane(d, FullArea::MixerOut, layer, false);
            if (!mm(w.out, r.fullq, output + d * 512, 4096, 512, 2048, 2048))
                return reject("full40 native GDN output row dispatch", err);
            return full_gather(d, T, FullArea::MixerOut, layer, mixer_phase(layer), 2048, d * 512, 512, cs, err);
        }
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

bool Qwen4RankOwned::Impl::full_source_closure(std::string& err) const {
    if (!full) return true;
    for (int d = 0; d < 4; ++d) {
        const auto* hp = stage[d].hits;
        if (!hp || !hp->h_res || !hp->cache_base || hp->n_slots <= 0) return reject("full40 resident source missing", err);
        const auto& h = *hp;
        for (int layer = d * 10; layer < d * 10 + 10; ++layer) for (int expert = 0; expert < 256; ++expert) {
            const int at = layer * 256 + expert, slot = h.h_res[at];
            if (slot < 0 || slot >= h.n_slots || slot != expert_slot[at]) return reject("full40 resident slot changed", err);
            const uint64_t offset = h.slot_off ? h.slot_off[slot] : uint64_t(slot) * uint64_t(h.blob);
            if (offset != expert_byte_offset[at] || reinterpret_cast<unsigned long long>(h.cache_base + offset) != original_experts[at])
                return reject("full40 resident source address changed", err);
        }
    }
    return true;
}

bool Qwen4RankOwned::Impl::record_full_moe(int d, int layer, int T, cudaStream_t cs, std::string& err) {
    auto& r = rank[d]; auto& f = r.full; const auto& w = f.moe[layer];
    const float* input = full_plane(d, FullArea::Mixed, hc_plane(layer, 1), false);
    try {
        // Same Qwen4 256/top8 routing branch as moe_route_window, duplicated
        // over identical cached mixed values and proved BF16 router bytes.
        if (T == 1) K::bf16_gemv_fp32_mmvf(input, w.router, f.logits, 2048, 256, cs);
        else K::bf16_gemv_fp32_mmvf_cols(input, w.router, f.logits, 2048, 256, T, cs);
        K::router_top10(f.logits, T, 256, 8, f.ids, f.weights, cs);
        if (!K::qwen4_rank_moe_plan(f.ids, f.pointers + layer * 256, f.plan, T, r.control + 2, cs))
            return reject("full40 routed plan admission", err);
        K::native_quantize_q8_1(input, r.xq, 2048, T, cs);
        if (!K::native_qwen4_moe_tp_gu(expert_layout[layer], d, d != layer / 10, f.plan, T * 8,
                                      r.xq, f.gu, f.routed_hq, cs) ||
            !K::qwen4_rank_shared_gu(w.shared, r.xq, f.shared_gate, f.shared_up, f.shared_hq, T, cs))
            return reject("full40 routed/shared GU admission", err);
        auto gather = [&](bool shared) -> bool {
            const int entries = T * (shared ? 1 : 8), capacity = max_t * (shared ? 1 : 8);
            const int phase = moe_gu_phase(layer, shared ? 1 : 0);
            auto* input_q8 = shared ? f.shared_hq : f.routed_hq;
            auto* full_q8 = shared ? f.shared_fullq : f.routed_fullq;
            auto* local_wire = (shared ? f.shared_wire : f.routed_wire) + size_t(layer) * capacity * 16 * 36;
            Destinations dst{}; Flags sent{}, seen{};
            for (int peer = 0; peer < 4; ++peer) {
                auto& foreign = rank[peer].full;
                dst.at[peer] = reinterpret_cast<uint32_t*>((shared ? foreign.shared_wire : foreign.routed_wire) +
                    size_t(layer) * capacity * 16 * 36);
                sent.at[peer] = foreign.flags + (phase * 4 + d) * FlagStride;
                seen.at[peer] = f.flags + (phase * 4 + peer) * FlagStride;
            }
            if (fused_collective) {
                return RC::publish(reinterpret_cast<uint32_t*>(input_q8), dst, sent, r.control,
                                   {RC::Kind::LinearQ81, entries, 512, d}, cs) &&
                       RC::receive(reinterpret_cast<uint32_t*>(full_q8),
                                   reinterpret_cast<const volatile uint32_t*>(local_wire), seen,
                                   r.control, entries * 16 * 9, cs);
            }
            gather_linear_q8_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<uint32_t*>(input_q8), dst, d, entries);
            signal_kernel<<<1, 64, 0, cs>>>(sent, r.control);
            wait_kernel<<<1, 64, 0, cs>>>(seen, r.control);
            cached_copy_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<uint32_t*>(full_q8),
                reinterpret_cast<const volatile uint32_t*>(local_wire), entries * 16 * 9);
            return true;
        };
        if (!gather(false) || !gather(true)) return reject("fused full40 routed/shared whole-Q8 collective admission", err);
        if (!K::native_qwen4_moe_tp_down(expert_layout[layer], d, d != layer / 10, f.plan, T * 8,
                                        f.routed_fullq, f.parts, cs) ||
            !K::qwen4_rank_shared_down(w.shared, input, f.shared_fullq, f.shared_scalar, f.shared_out, T, false, cs) ||
            !K::qwen4_rank_moe_combine(f.parts, f.weights, f.shared_out, nullptr,
                                      full_plane(d, FullArea::MoeOut, layer, false), T, d, cs))
            return reject("full40 routed/shared down or canonical top8 combine admission", err);
        return full_gather(d, T, FullArea::MoeOut, layer, moe_out_phase(layer), 2048, d * 512, 512, cs, err);
    } catch (const std::exception& e) { err = std::string("Qwen4 full40 MoE: ") + e.what(); return false; }
}

Qwen4RankOwned::Qwen4RankOwned() = default;
Qwen4RankOwned::~Qwen4RankOwned() { signal(); cancel_.store(nullptr, std::memory_order_release); }
bool Qwen4RankOwned::enabled() const { return p_ && p_->ready; }
bool Qwen4RankOwned::active() const { return enabled() && p_->active; }
bool Qwen4RankOwned::full_active() const { return active() && p_->full; }
bool Qwen4RankOwned::check_capacity(std::string& err) const { return !enabled() || p_->capacity(err); }

bool Qwen4RankOwned::setup(const std::array<Stage, 4>& stages, std::string& err) {
    if (!requested()) return true;
    const char* fused = std::getenv("STRATA_Q4_FULL_COLLECTIVE_FUSED");
    if (fused && std::strcmp(fused, "0") && std::strcmp(fused, "1"))
        return reject("FULL_COLLECTIVE_FUSED must be exactly0 or1", err);
    if (fused && !std::strcmp(fused, "1") && !full_requested())
        return reject("fused collectives require FULL_OWNED=1", err);
    const char* rank_control = std::getenv("STRATA_Q4_RANK_OWNED");
    if (!rank_control || std::strcmp(rank_control, "1") ||
        (full_requested() && std::strcmp(std::getenv("STRATA_Q4_FULL_OWNED"), "1")))
        return reject("strict controls require RANK_OWNED=1 and optional FULL_OWNED=1", err);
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
    p.full = full_requested(); p.ple = stages[0].session->ple.ready();
    p.fused_collective = fused && !std::strcmp(fused, "1");
    if (p.fused_collective) std::fprintf(stderr, "strata Qwen4 full ownership: fused bounded collectives=1, one-CTA system-fence publish and guarded cached receive, large/island broadcasts unchanged\n");
    const char* qfuse = std::getenv("STRATA_QFUSE");
    p.qfuse = qfuse && std::atoi(qfuse) != 0; // the existing verifier selector, including its default
    if (p.full) {
        std::string why;
        if (!layer_verify_compatible(why) || p.qfuse || is_on("STRATA_HC_Q8") ||
            std::getenv("STRATA_ROUTE_PER_TOKEN") || std::getenv("STRATA_ROUTE_PROJ_PER_TOKEN") ||
            is_on("STRATA_Q4_KQUANT_REUSE") || is_on("STRATA_Q4_MICROPIPE"))
            return reject("full40 requires selected native BF16 routing, BF16 HC, QFUSE0 and one independent schedule", err);
        for (const auto& s : stages) if (!s.hits || !s.hits->h_res || !s.hits->cache_base ||
                s.geometry->hc != 4 || s.geometry->hc_lr != 256 || s.geometry->n_ff != 512 || s.geometry->n_expert != 256)
            return reject("full40 HC/MoE geometry or resident banks differ", err);
    }
    if (!check(hipHostMalloc((void**)&p.host, 64, hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent),
               "coherent control", err)) return false;
    std::memset(p.host, 0, 64);
    struct Matrix { const uint8_t* source; size_t offset; int rows, row_bytes, mode, which, layer; };
    std::vector<Matrix> matrices;
    std::vector<Matrix> full_matrices;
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
    if (p.full) {
        const auto& layout = K::cpu::expert_layout();
        if (!layout.native || layout.n_layers != 40 || layout.n_expert != 256 ||
            layout.fmt.size() < 40 || layout.bytes.size() < 40)
            return reject("full40 native expert layout missing", err);
        auto full_add = [&](const WeightRef* w, int rows, int rb, int mode, int which, int plane, bool native) {
            p.full_bank_bytes = (p.full_bank_bytes + 255) & ~size_t(255);
            full_matrices.push_back({static_cast<const uint8_t*>(native ? w->native_data : w->data),
                p.full_bank_bytes, rows, rb, mode, which, plane});
            p.full_bank_bytes += size_t(rows) * rb;
        };
        for (int layer = 0; layer < 40; ++layer) {
            const auto& st = stages[layer / 10]; const auto& wt = *st.weights; const auto& hits = *st.hits;
            const auto get = [&](const std::string& suffix) { return wt.find("blk." + std::to_string(layer) + "." + suffix); };
            for (int half = 0; half < 2; ++half) {
                const std::string prefix = half ? "hc_ffn_" : "hc_attn_";
                const auto* norm = get(prefix + "norm.weight"); const auto* down = get(prefix + "down.weight");
                const auto* up = get(prefix + "up.weight"); const auto* inject = get(prefix + "inject.weight");
                if (!norm || !down || !up || !inject || norm->kind != WeightKind::F32 ||
                    norm->bytes != 8192 * 4 || !norm->data ||
                    down->kind != WeightKind::Bf16InF32 || up->kind != WeightKind::Bf16InF32 ||
                    inject->kind != WeightKind::Bf16InF32 || !down->data || !up->data || !inject->data ||
                    down->ne0 != 8192 || down->ne1 != 256 || up->ne0 != 256 || up->ne1 != 8192 ||
                    inject->ne0 != 8192 || inject->ne1 != 4 ||
                    down->bytes != size_t(8192) * 256 * 2 || up->bytes != size_t(8192) * 256 * 2 ||
                    inject->bytes != size_t(8192) * 4 * 2 || down->q8_scale || up->q8_scale ||
                    down->hc_q8 || up->hc_q8 || inject->hc_q8)
                    return reject("full40 exact BF16 HC extent/representation differs", err);
                const int plane = hc_plane(layer, half);
                full_add(norm, 1, 8192 * 4, 4, 0, plane, false);
                full_add(down, 64, 8192 * 2, 2, 1, plane, false);
                full_add(up, 2048, 256 * 2, 5, 2, plane, false);
                full_add(inject, 4, 8192 * 2, 4, 3, plane, false);
            }
            const auto* router = get("ffn_gate_inp.weight");
            const auto* gate = get("ffn_gate_shexp.weight"); const auto* up = get("ffn_up_shexp.weight");
            const auto* down = get("ffn_down_shexp.weight"); const auto* scalar = get("ffn_gate_inp_shexp.weight");
            if (!router || !gate || !up || !down || !scalar || !router->data || !scalar->data ||
                router->kind != WeightKind::Bf16InF32 || router->ne0 != 2048 || router->ne1 != 256 ||
                router->bytes != size_t(2048) * 256 * 2 || scalar->kind != WeightKind::Bf16InF32 ||
                scalar->bytes != 2048 * 2 || scalar->ne0 != 2048 ||
                gate->native_type != 8 || up->native_type != 8 || down->native_type != 8 ||
                !gate->native_data || !up->native_data || !down->native_data ||
                gate->ne0 != 2048 || gate->ne1 != 512 || up->ne0 != 2048 || up->ne1 != 512 ||
                down->ne0 != 512 || down->ne1 != 2048)
                return reject("full40 BF16 router/scalar or native Q8 shared extent differs", err);
            full_add(router, 256, 2048 * 2, 4, 4, layer, false);
            full_add(gate, 128, 2048 / 32 * 34, 2, 5, layer, true);
            full_add(up, 128, 2048 / 32 * 34, 2, 6, layer, true);
            full_add(down, 512, 512 / 32 * 34, 2, 7, layer, true);
            full_add(scalar, 1, 2048 * 2, 4, 8, layer, false);
            const auto& fmt = layout.fmt[layer]; auto& original = p.expert_layout[layer];
            original = K::native_expert_layout(fmt.gu_type, fmt.d_type, fmt.n_embd, fmt.n_ff);
            if (fmt.n_embd != 2048 || fmt.n_ff != 512 || original.tail_off ||
                original.bytes != layout.blob_bytes(layer) || !original.bytes || original.bytes % sizeof(uint4))
                return reject("full40 original native expert extent differs", err);
            for (int d = 0; d < 4; ++d) {
                const auto shard = K::qwen4_moe_tp_layout(original, d, d != layer / 10);
                if (!shard.valid || shard.bytes % sizeof(uint4)) return reject("full40 exact expert row shard unsupported", err);
                if (d != layer / 10) {
                    auto& f = p.rank[d].full; f.expert_offset[layer] = f.expert_bytes;
                    f.expert_bytes += 256 * shard.bytes;
                }
            }
            for (int e = 0; e < 256; ++e) {
                const int at = layer * 256 + e, slot = hits.h_res[at];
                if (slot < 0 || slot >= hits.n_slots) return reject("full40 requires all 10240 resident experts", err);
                const uint64_t off = hits.slot_off ? hits.slot_off[slot] : uint64_t(slot) * uint64_t(hits.blob);
                if (off % sizeof(uint4) || (!hits.slot_off && original.bytes > uint64_t(hits.blob)) ||
                    (hits.slot_off && slot + 1 < hits.n_slots &&
                     (hits.slot_off[slot + 1] < off || hits.slot_off[slot + 1] - off < original.bytes)))
                    return reject("full40 expert source exceeds aligned resident slot", err);
                p.expert_slot[at] = slot; p.expert_byte_offset[at] = off;
                p.original_experts[at] = reinterpret_cast<unsigned long long>(hits.cache_base + off);
            }
        }
        if (!p.full_source_closure(err)) return false;
    }
    for (int d = 0; d < 4; ++d) {
        const OnDevice on(d); auto& r = p.rank[d];
        size_t free = 0, total = 0;
        const size_t extra = p.full ? p.full_bank_bytes + r.full.expert_bytes + (size_t(256) << 20) : 0;
        if (!check(cudaMemGetInfo(&free, &total), "initial reserve", err) || free < Reserve + p.bank_bytes + (size_t(64) << 20) + extra)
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
            !alloc(r.hq, mt * (1024 / 32) * 36, false, err) || !alloc(r.gather, (p.full ? Gdn : 1) * mt * (4096 / 32) * 36, true, err) ||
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
        if (p.full) {
            auto& f = r.full; const size_t cap = size_t(mt) * 8;
            if (!alloc(f.bank, p.full_bank_bytes, false, err) || !alloc(f.expert_bank, f.expert_bytes, false, err) ||
                !alloc(f.flags, FullPhases * 4 * FlagStride, true, err) || !alloc(f.pointers, 40 * 256, false, err) ||
                !alloc(f.original, 40 * 256, false, err) || !alloc(f.plan, 1, false, err) ||
                !alloc(f.residual, mt * 8192, false, err) || !alloc(f.norm, mt * 8192, false, err) ||
                !alloc(f.rs, mt * 4, false, err) || !alloc(f.seed_wire, 2 * mt * 8192, true, err) ||
                !alloc(f.low, 80 * mt * 256, false, err) || !alloc(f.low_wire, 80 * mt * 256, true, err) ||
                !alloc(f.mixed, 80 * mt * 2048, false, err) || !alloc(f.mixed_wire, 80 * mt * 2048, true, err) ||
                !alloc(f.inject, 80 * mt * 4, false, err) ||
                !alloc(f.mixer_out, 40 * mt * 2048, false, err) || !alloc(f.mixer_wire, 40 * mt * 2048, true, err) ||
                !alloc(f.moe_out, 40 * mt * 2048, false, err) || !alloc(f.moe_wire, 40 * mt * 2048, true, err) ||
                !alloc(f.logits, mt * 256, false, err) || !alloc(f.weights, cap, false, err) ||
                !alloc(f.ids, cap, false, err) || !alloc(f.gu, cap * 128 * 3, false, err) ||
                !alloc(f.parts, cap * 512, false, err) || !alloc(f.shared_gate, mt * 128, false, err) ||
                !alloc(f.shared_up, mt * 128, false, err) || !alloc(f.shared_scalar, mt, false, err) ||
                !alloc(f.shared_out, mt * 512, false, err) || !alloc(f.routed_hq, cap * 4 * 36, false, err) ||
                !alloc(f.shared_hq, mt * 4 * 36, false, err) || !alloc(f.routed_wire, 40 * cap * 16 * 36, true, err) ||
                !alloc(f.shared_wire, 40 * mt * 16 * 36, true, err) ||
                !alloc(f.routed_fullq, cap * 16 * 36, false, err) || !alloc(f.shared_fullq, mt * 16 * 36, false, err)) return false;
            for (const auto& m : full_matrices) {
                auto* target = f.bank + m.offset;
                pack_weight_kernel<<<256, 256, 0, r.stream>>>(target, m.source, d, m.rows, m.row_bytes, m.mode);
                prove_weight_kernel<<<256, 256, 0, r.stream>>>(target, m.source, d, m.rows, m.row_bytes, m.mode, r.control);
                if (m.which < 4) {
                    auto& w = f.hc[m.layer];
                    if (m.which == 0) w.norm = reinterpret_cast<float*>(target);
                    if (m.which == 1) w.down = reinterpret_cast<uint16_t*>(target);
                    if (m.which == 2) w.up = reinterpret_cast<uint16_t*>(target);
                    if (m.which == 3) w.inject = reinterpret_cast<uint16_t*>(target);
                } else {
                    auto& w = f.moe[m.layer];
                    if (m.which == 4) w.router = reinterpret_cast<uint16_t*>(target);
                    if (m.which == 5) w.shared.gate = target;
                    if (m.which == 6) w.shared.up = target;
                    if (m.which == 7) w.shared.down = target;
                    if (m.which == 8) w.shared.gate_inp = reinterpret_cast<uint16_t*>(target);
                }
            }
            if (!check(cudaMemcpy(f.original, p.original_experts.data(), sizeof(p.original_experts), cudaMemcpyHostToDevice),
                       "full40 original expert addresses", err)) return false;
            std::array<unsigned long long, 40 * 256> pointers{};
            for (int layer = 0; layer < 40; ++layer) {
                const auto shard = K::qwen4_moe_tp_layout(p.expert_layout[layer], d, d != layer / 10);
                for (int e = 0; e < 256; ++e) pointers[layer * 256 + e] = layer / 10 == d ?
                    p.original_experts[layer * 256 + e] + shard.source[0] :
                    reinterpret_cast<unsigned long long>(f.expert_bank + f.expert_offset[layer] + size_t(e) * shard.bytes);
                if (layer / 10 == d) continue;
                copy_expert_rows_kernel<<<1024, 256, 0, r.stream>>>(f.expert_bank + f.expert_offset[layer],
                    f.original + layer * 256, shard, false, r.control);
                copy_expert_rows_kernel<<<1024, 256, 0, r.stream>>>(f.expert_bank + f.expert_offset[layer],
                    f.original + layer * 256, shard, true, r.control);
            }
            if (!check(cudaMemcpy(f.pointers, pointers.data(), sizeof(pointers), cudaMemcpyHostToDevice),
                       "full40 packed expert addresses", err)) return false;
        }
        if (!check(cudaGetLastError(), "packed weights", err) || !check(cudaStreamSynchronize(r.stream), "weight proof", err) ||
            *(const volatile uint32_t*)(p.host + 2)) return reject("packed weight byte proof failed", err);
        std::fprintf(stderr, "strata Qwen4 rank ownership: rank%d all30 GDN banks copied/proved %zu bytes, HK4/HV8 paired heads, state=%zu bytes\n",
                     d, p.bank_bytes, size_t(Gdn) * P::state * 4);
        if (p.full) {
            auto& f = r.full;
            if (!check(cudaFree(f.original), "full40 temporary pointer release", err)) return false;
            f.original = nullptr;
            std::fprintf(stderr, "strata Qwen4 full ownership: rank%d all80 HC, all40 shared/router and foreign expert banks byte-proved, dense=%zu foreign=%zu bytes, owner experts borrowed\n",
                         d, p.full_bank_bytes, f.expert_bytes);
        }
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
    if (p.full) std::fprintf(stderr, "strata Qwen4 full ownership: enabled all40 HC/mixer/HC/MoE cached rank chain; persistent GDN, QSA/PLE canonical islands; no owner-return or PP stage barriers\n");
    else std::fprintf(stderr, "strata Qwen4 rank ownership: enabled decode-only persistent GDN chains, canonical prefill, explicit generations and boundary materialization; HC/MoE/QSA owner barriers retained\n");
    return true;
}

bool Qwen4RankOwned::import_state(std::string& err) {
    if (!requested()) return true;
    if (!enabled() || p_->active || p_->flight) return reject("import requires an idle invalid generation", err);
    const auto started = std::chrono::steady_clock::now();
    auto& p = *p_;
    if (!wait_commit(err) || !p.full_source_closure(err) ||
        *(const volatile uint32_t*)(p.host + 1) || *(const volatile uint32_t*)(p.host + 2))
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

bool Qwen4RankOwned::full_seed(int T, const float* residual, void* stream, std::string& err) {
    if (!full_active() || T < 1 || T > p_->max_t || !residual || stream != p_->stage[0].stream)
        return reject("full40 seed contract", err);
    return p_->full_broadcast(0, 0, T, FullArea::Seed, 0, 0, 8192, residual,
                              static_cast<cudaStream_t>(stream), err);
}
bool Qwen4RankOwned::full_ple_input(int T, float* residual, float* output, float* inject, void* stream, std::string& err) {
    if (!full_active() || !p_->ple || T < 1 || T > p_->max_t || !residual || !output || !inject ||
        stream != p_->stage[0].stream) return reject("full40 PLE input contract", err);
    auto& p = *p_; const auto cs = static_cast<cudaStream_t>(stream);
    cached_copy_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<uint32_t*>(residual),
        reinterpret_cast<uint32_t*>(p.rank[0].full.residual), T * 8192);
    cached_copy_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<uint32_t*>(output),
        reinterpret_cast<uint32_t*>(p.full_plane(0, FullArea::MoeOut, 0, false)), T * 2048);
    cached_copy_kernel<<<1, 64, 0, cs>>>(reinterpret_cast<uint32_t*>(inject),
        reinterpret_cast<uint32_t*>(p.rank[0].full.inject + hc_plane(0, 1) * p.max_t * 4), T * 4);
    return check(cudaGetLastError(), "full40 PLE canonical input", err);
}
bool Qwen4RankOwned::full_ple_output(int T, const float* residual, void* stream, std::string& err) {
    if (!full_active() || !p_->ple || T < 1 || T > p_->max_t || !residual || stream != p_->stage[0].stream)
        return reject("full40 PLE output contract", err);
    return p_->full_broadcast(0, 0, T, FullArea::Seed, 1, 1, 8192, residual,
                              static_cast<cudaStream_t>(stream), err);
}
bool Qwen4RankOwned::full_hc(int layer, int half, int T, bool apply, float* mixed, float* inject,
                            void* stream, std::string& err) {
    if (!full_active() || layer < 0 || layer >= 40 || half < 0 || half > 1 || T < 1 || T > p_->max_t ||
        !mixed || !inject || stream != p_->stage[layer / 10].stream ||
        apply != (half == 1 || (layer > 0 && !(layer == 1 && p_->ple))))
        return reject("full40 HC capture contract", err);
    auto& p = *p_; const int d = layer / 10, plane = hc_plane(layer, half); const auto cs = static_cast<cudaStream_t>(stream);
    if (!p.record_full_hc(d, layer, half, T, apply, cs, err)) return false;
    cached_copy_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<uint32_t*>(mixed),
        reinterpret_cast<uint32_t*>(p.full_plane(d, FullArea::Mixed, plane, false)), T * 2048);
    cached_copy_kernel<<<1, 64, 0, cs>>>(reinterpret_cast<uint32_t*>(inject),
        reinterpret_cast<uint32_t*>(p.rank[d].full.inject + size_t(plane) * p.max_t * 4), T * 4);
    return check(cudaGetLastError(), "full40 canonical mixed/tap view", err);
}
bool Qwen4RankOwned::full_qsa_output(int layer, int T, const float* output, void* stream, std::string& err) {
    if (!full_active() || layer < 0 || layer >= 40 || layer % 4 != 3 || T < 1 || T > p_->max_t ||
        !output || stream != p_->stage[layer / 10].stream) return reject("full40 QSA output contract", err);
    return p_->full_broadcast(layer / 10, layer / 10, T, FullArea::MixerOut, layer, mixer_phase(layer),
                              2048, output, static_cast<cudaStream_t>(stream), err);
}
bool Qwen4RankOwned::full_moe(int layer, int T, void* stream, std::string& err) {
    if (!full_active() || layer < 0 || layer >= 40 || T < 1 || T > p_->max_t ||
        stream != p_->stage[layer / 10].stream) return reject("full40 MoE capture contract", err);
    return p_->record_full_moe(layer / 10, layer, T, static_cast<cudaStream_t>(stream), err);
}
bool Qwen4RankOwned::full_final(int T, float* residual, float* output, float* inject, void* stream, std::string& err) {
    if (!full_active() || T < 1 || T > p_->max_t || !residual || !output || !inject || stream != p_->stage[3].stream)
        return reject("full40 final head input contract", err);
    auto& p = *p_; const auto cs = static_cast<cudaStream_t>(stream);
    cached_copy_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<uint32_t*>(residual),
        reinterpret_cast<uint32_t*>(p.rank[3].full.residual), T * 8192);
    cached_copy_kernel<<<16, 256, 0, cs>>>(reinterpret_cast<uint32_t*>(output),
        reinterpret_cast<uint32_t*>(p.full_plane(3, FullArea::MoeOut, 39, false)), T * 2048);
    cached_copy_kernel<<<1, 64, 0, cs>>>(reinterpret_cast<uint32_t*>(inject),
        reinterpret_cast<uint32_t*>(p.rank[3].full.inject + hc_plane(39, 1) * p.max_t * 4), T * 4);
    return check(cudaGetLastError(), "full40 final pending residual view", err);
}

bool Qwen4RankOwned::record(int layer, int T, const float* mixed, float* output, void* stream, std::string& err) {
    if (!active() || layer < 0 || layer >= 40 || layer % 4 == 3 || T < 1 || T > p_->max_t ||
        !mixed || !output || stream != p_->stage[layer / 10].stream) return reject("owner mixer capture contract", err);
    auto& p = *p_; const int owner = layer / 10, gi = ordinal(layer); auto& r = p.rank[owner];
    const auto cs = static_cast<cudaStream_t>(stream);
    if (p.full) return p.record_rank(owner, layer, T, nullptr, cs, err);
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
            if (p.full) {
                if (owner == 0) ok = p.full_broadcast(d, 0, T, FullArea::Seed, 0, 0, 8192, nullptr, r.stream, err);
                for (int layer = owner * 10; layer < owner * 10 + 10 && ok; ++layer) {
                    if (layer == 1 && p.ple)
                        ok = p.full_broadcast(d, 0, T, FullArea::Seed, 1, 1, 8192, nullptr, r.stream, err);
                    if (ok) ok = p.record_full_hc(d, layer, 0, T, layer > 0 && !(layer == 1 && p.ple), r.stream, err);
                    if (ok) ok = layer % 4 == 3 ?
                        p.full_broadcast(d, owner, T, FullArea::MixerOut, layer, mixer_phase(layer), 2048, nullptr, r.stream, err) :
                        p.record_rank(d, layer, T, nullptr, r.stream, err);
                    if (ok) ok = p.record_full_hc(d, layer, 1, T, true, r.stream, err);
                    if (ok) ok = p.record_full_moe(d, layer, T, r.stream, err);
                }
            } else {
                for (int layer = owner * 10; layer < owner * 10 + 10 && ok; ++layer) if (layer % 4 != 3) {
                    Flags ready{}; ready.at[0] = r.ready + ordinal(layer) * FlagStride;
                    wait_kernel<<<1, 64, 0, r.stream>>>(ready, r.control);
                    cached_copy_kernel<<<16, 256, 0, r.stream>>>(reinterpret_cast<uint32_t*>(r.local_input),
                        reinterpret_cast<const volatile uint32_t*>(r.input), T * 2048);
                    ok = p.record_rank(d, layer, T, nullptr, r.stream, err);
                }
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
            if (p.full) { tail = body; continue; }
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
    if (p.full) std::fprintf(stderr, "strata Qwen4 full ownership: captured T%d, four concurrent full40 HC/mixer/HC/MoE graphs, cached next-consumer planes and unique epoch inboxes\n", T);
    else std::fprintf(stderr, "strata Qwen4 rank ownership: captured T%d, one ordered full40 graph/device, 30 closed distributed GDN chains, full-matrix Q8 policy\n", T);
    return true;
}

bool Qwen4RankOwned::launch(int T, std::string& err) {
    if (!active() || p_->flight || T < 1 || T > p_->max_t) return reject("world launch state", err);
    auto& p = *p_;
    if (!wait_commit(err) || !p.full_source_closure(err)) return false;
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
bool Qwen4RankOwned::full_active() const { return false; }
bool Qwen4RankOwned::full_seed(int, const float*, void*, std::string&) { return false; }
bool Qwen4RankOwned::full_ple_input(int, float*, float*, float*, void*, std::string&) { return false; }
bool Qwen4RankOwned::full_ple_output(int, const float*, void*, std::string&) { return false; }
bool Qwen4RankOwned::full_hc(int, int, int, bool, float*, float*, void*, std::string&) { return false; }
bool Qwen4RankOwned::full_qsa_output(int, int, const float*, void*, std::string&) { return false; }
bool Qwen4RankOwned::full_moe(int, int, void*, std::string&) { return false; }
bool Qwen4RankOwned::full_final(int, float*, float*, float*, void*, std::string&) { return false; }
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
