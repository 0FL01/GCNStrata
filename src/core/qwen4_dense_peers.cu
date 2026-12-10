#include "strata/core/qwen4_dense_peers.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qwen4_dense_rows.hpp"
#include "strata/kernels/qwen4_q8_policy.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>

namespace strata::core {
namespace K = strata::kernels;

// A separate dataflow experiment. Peer transport remains uncached for PCIe
// coherence; repeated local consumers use the original cached owner arenas.
static bool local_cache_requested() {
    const char* value = std::getenv("STRATA_Q4_TP_LOCAL_CACHE");
    return value && std::strcmp(value, "0") != 0;
}

static bool q8_shape_requested() {
    const char* value = std::getenv("STRATA_Q4_TP_Q8_SHAPE");
    return value && std::strcmp(value, "0") != 0;
}

bool Qwen4DensePeers::requested() {
    const char* s = std::getenv("STRATA_Q4_DENSE_PEERS");
    return (s && s[0] != '0' && s[0] != '\0') || selective_requested() || local_cache_requested() || q8_shape_requested();
}
bool Qwen4DensePeers::selective_requested() {
    const char* s = std::getenv("STRATA_Q4_TP_SELECTIVE");
    return s && s[0] != '0' && s[0] != '\0';
}

#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906)
namespace {
constexpr int Peers = 3, Layers = 10, Phases = Layers * 2 + 1;
constexpr int FlagStride = 16, MaxInput = 4096, MaxOutput = 12288;
constexpr unsigned long long WaitNs = 5000000000ull;
bool check(cudaError_t code, const char* op, std::string& err) {
    if (code == cudaSuccess) return true;
    err = std::string("Qwen4 dense peers: ") + op + ": " + cudaGetErrorString(code); return false;
}
bool reject(const char* why, std::string& err) { err = std::string("Qwen4 dense peers: ") + why; return false; }
template<class T> bool alloc(T*& p, size_t count, bool uncached, std::string& err) {
    const auto rc = uncached ? hipExtMallocWithFlags((void**)&p, count * sizeof(T), hipDeviceMallocUncached)
                             : cudaMalloc((void**)&p, count * sizeof(T));
    return check(rc, "allocation", err) && check(cudaMemset(p, 0, count * sizeof(T)), "allocation clear", err);
}
// The previous row helper always uses R1/global, while selected full Qwen4
// matrices dispatch R2/LDS. Keep that old path as a controlled arm. This new
// opt-in chooses using the original full matrix geometry, not quarter rows.
// Quarter-row timing is not inferred from the full-matrix measurements.
bool q8_rows(const void* weights, const void* input, float* output, int k,
             int rows, int full_rows, int ldy, int T, bool use_shape, void* stream) {
    if (use_shape) {
        const auto shape = K::qwen4_q8_policy(k, full_rows, T);
        if (shape.rows_per_wave)
            return K::native_qwen4_q8_rows_variant(weights, input, output, k, rows, ldy, T,
                                                   shape.rows_per_wave, shape.activation_lds, stream);
    }
    return K::native_qwen4_q8_rows(weights, input, output, k, rows, ldy, T, stream);
}
__device__ void fail_window(uint32_t* control, uint32_t error) {
    // Nonzero is sticky for the lifetime of this instance. No PCIe atomics.
    *(volatile uint32_t*)(control + 2) = error;
    __threadfence_system();
}
__global__ void wait_kernel(const volatile uint32_t* a, const volatile uint32_t* b,
                            const volatile uint32_t* c, uint32_t* control) {
    if (threadIdx.x) return;
    const uint32_t expected = *(const volatile uint32_t*)control;
    const auto start = wall_clock64();
    for (;;) {
        if (*(const volatile uint32_t*)(control + 1)) { fail_window(control, 4); return; }
        if (*(const volatile uint32_t*)(control + 2)) return;
        const uint32_t x = *a, y = b ? *b : expected, z = c ? *c : expected;
        if (x == expected && y == expected && z == expected) break;
        if (x > expected || y > expected || z > expected) { fail_window(control, 8); return; }
        if ((wall_clock64() - start) * 40ull > WaitNs) { fail_window(control, 1); return; }
        __nanosleep(100);
    }
    __threadfence_system();
}
__global__ void ready_kernel(uint32_t* a, uint32_t* b, uint32_t* c, const uint32_t* control) {
    if (threadIdx.x) return;
    const uint32_t epoch = *(const volatile uint32_t*)control;
    __threadfence_system();
    *(volatile uint32_t*)a = epoch;
    *(volatile uint32_t*)b = epoch;
    *(volatile uint32_t*)c = epoch;
    __threadfence_system();
}
__global__ void done_kernel(uint32_t* done, const uint32_t* control) {
    if (threadIdx.x) return;
    __threadfence_system();
    *(volatile uint32_t*)done = *(const volatile uint32_t*)control;
    __threadfence_system();
}
struct Gather {
    const uint32_t* source[Peers];
    uint32_t* output[3];
    int rows[3], count, T, words;
};
struct MirrorRows {
    const uint32_t* source[3]{};
    uint32_t* output[3]{};
    int rows[3]{}, count = 0, T = 0;
};
// Peers have already fenced their uncached writes before owner_done. Copy only
// their three quarters, preserving the owner's original cached quarter and the
// verifier's full-history strides. This is a word copy, never a reduction.
__global__ void mirror_rows_kernel(MirrorRows p) {
    const int matrix = int(blockIdx.y);
    if (matrix >= p.count) return;
    const int rows = p.rows[matrix], quarter = rows / 4;
    const int foreign = rows - quarter;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < size_t(p.T) * foreign; i += size_t(gridDim.x) * blockDim.x) {
        const size_t at = (i / foreign) * rows + quarter + i % foreign;
        p.output[matrix][at] = reinterpret_cast<const volatile uint32_t*>(p.source[matrix])[at];
    }
}
struct DirectRows {
    const uint32_t* source = nullptr;
    uint32_t* output[3]{};
    int rows[3]{}, count = 0, T = 0, quarter = 0;
};
__global__ void direct_rows_kernel(DirectRows p) {
    size_t offset = 0;
    for (int m = 0; m < p.count; ++m) {
        const int rows = p.rows[m] / 4;
        for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size_t(p.T) * rows;
             i += size_t(gridDim.x) * blockDim.x) {
            const size_t target = (i / rows) * p.rows[m] + p.quarter * rows + i % rows;
            reinterpret_cast<volatile uint32_t*>(p.output[m])[target] = p.source[offset + i];
        }
        offset += size_t(p.T) * rows;
    }
    __threadfence_system();
}
__global__ void gather_kernel(Gather g) {
    const int peer = blockIdx.y;
    for (int i = int(blockIdx.x * blockDim.x + threadIdx.x); i < g.words; i += int(gridDim.x * blockDim.x)) {
        const auto at = K::qwen4_dense_row_address(g.rows,g.count,g.T,peer,i);
        // Full-word copy, not a partial-dot reduction. Remote DMA targets are
        // uncached, then this owner-local copy preserves existing histories.
        g.output[at.matrix][at.token * g.rows[at.matrix] + at.column] =
            reinterpret_cast<const volatile uint32_t*>(g.source[peer])[i];
    }
}
__global__ void compare_kernel(const uint4* copy, const uint4* original, size_t count, uint32_t* control) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const uint4 a = copy[i], b = original[i];
        if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) { fail_window(control, 16); return; }
    }
}
} // namespace

struct Qwen4DensePeers::Impl {
    struct Matrix {
        std::string name;
        const void* source = nullptr;
        int rows = 0;
        size_t offset = 0, bytes = 0;
        bool selected = true;
    };
    struct Phase { int input = 0, count = 0, rows = 0; std::array<Matrix,3> matrices{}; };
    struct Peer {
        int device = -1;
        uint32_t *control = nullptr, *ready = nullptr;
        uint8_t *bank = nullptr, *q8 = nullptr, *local_q8 = nullptr;
        float* output = nullptr;
        cudaStream_t stream = nullptr;
        cudaEvent_t done = nullptr;
        cudaGraphExec_t graph[9]{};
    };
    int owner = -1, lb = -1, max_t = 0, phase_count = Layers * 2;
    bool ready = false, in_flight = false;
    bool selective = false, local_cache = false, q8_shape = false, outputs_ready = false, setup_started = false;
    std::array<float*,4> uncached{}, cached{};
    std::array<size_t,4> uncached_words{};
    std::array<std::array<std::array<float*,3>,Phases>,9> bound{};
    std::array<const void*,9> bound_input{};
    uint32_t epoch = 0;
    size_t bank_bytes = 0, stage_words = 0;
    const WeightTable* weights = nullptr;
    const NativeHead* head = nullptr;
    uint32_t *host_control = nullptr, *owner_control = nullptr, *owner_done = nullptr;
    float* owner_stage = nullptr;
    std::array<Phase,Phases> phases{};
    std::array<Peer,Peers> peers{};

    ~Impl() {
        if (host_control) {
            *(volatile uint32_t*)(host_control + 1) = 1;
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        for (auto& peer : peers) if (peer.device >= 0) {
            const OnDevice on(peer.device);
            if (peer.stream) (void)cudaStreamSynchronize(peer.stream);
            for (auto g : peer.graph) if (g) (void)cudaGraphExecDestroy(g);
            if (peer.done) (void)cudaEventDestroy(peer.done);
            if (peer.stream) (void)cudaStreamDestroy(peer.stream);
            for (void* p : {static_cast<void*>(peer.ready), static_cast<void*>(peer.bank),
                            static_cast<void*>(peer.q8), static_cast<void*>(peer.local_q8), static_cast<void*>(peer.output)}) if (p) (void)cudaFree(p);
        }
        if (owner >= 0) {
            const OnDevice on(owner);
            if (owner_done) (void)cudaFree(owner_done);
            if (owner_stage) (void)cudaFree(owner_stage);
            for (auto* buffer : uncached) if (buffer) (void)cudaFree(buffer);
            if (host_control) (void)cudaFreeHost(host_control);
        }
    }
    bool output_range(const float* ptr, size_t words) const {
        const uintptr_t at = reinterpret_cast<uintptr_t>(ptr);
        for (size_t i = 0; i < uncached.size(); ++i) {
            const uintptr_t start = reinterpret_cast<uintptr_t>(local_cache ? cached[i] : uncached[i]);
            const size_t bytes = uncached_words[i] * sizeof(float);
            if (start && at >= start && at - start <= bytes && words <= (bytes - (at - start)) / sizeof(float)) return true;
        }
        return false;
    }
    float* transport_output(float* ptr, size_t words) const {
        if (!output_range(ptr, words)) return nullptr;
        if (!local_cache) return ptr;
        const uintptr_t at = reinterpret_cast<uintptr_t>(ptr);
        for (size_t i = 0; i < cached.size(); ++i) {
            const uintptr_t start = reinterpret_cast<uintptr_t>(cached[i]);
            const size_t bytes = uncached_words[i] * sizeof(float);
            if (start && at >= start && at - start <= bytes &&
                words <= (bytes - (at - start)) / sizeof(float))
                return reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(uncached[i]) + at - start);
        }
        return nullptr;
    }
    bool unchanged(std::string& err) const {
        for (const auto& phase : phases) for (int m = 0; m < phase.count; ++m) {
            const auto& matrix = phase.matrices[m];
            if (matrix.name == "output.weight") {
                if (!head || !head->loaded() || head->device() != owner || head->type() != 8 ||
                    head->weights() != matrix.source || head->weight_bytes() != matrix.bytes * 4 || head->split().n)
                    return reject("native Q8 head identity changed",err);
                continue;
            }
            const auto* w = weights->find(matrix.name);
            if (!w || w->native_type != 8 || w->native_data != matrix.source ||
                w->ne0 != phase.input || w->ne1 != matrix.rows)
                return reject("dense weight identity/shape changed", err);
        }
        return true;
    }
};

Qwen4DensePeers::Qwen4DensePeers() = default;
Qwen4DensePeers::~Qwen4DensePeers() { signal(); cancel_.store(nullptr, std::memory_order_release); }
bool Qwen4DensePeers::enabled() const { return p_ && p_->ready; }
bool Qwen4DensePeers::selective() const { return p_ && p_->selective; }
bool Qwen4DensePeers::active(int T) const { return enabled() && (!p_->selective || (T >= 2 && T <= p_->max_t)); }
bool Qwen4DensePeers::out_active(int T) const { return active(T) && !p_->selective; }

bool Qwen4DensePeers::check_capacity(std::string& err) const {
    if (!selective()) return true;
    for (int d = 0; d < 4; ++d) {
        const OnDevice on(d); size_t free = 0, total = 0;
        if (!check(cudaMemGetInfo(&free, &total), "selective capacity", err)) return false;
        if (free < (size_t(768) << 20)) return reject("selective TP consumed the 768 MiB device reserve", err);
    }
    return true;
}

bool Qwen4DensePeers::validate_owner_graph(int T, void* opaque, std::string& err) const {
    if (!selective() || !active(T)) return true;
    if (!opaque || !p_->bound_input[T]) return reject("selective owner graph identity",err);
    auto graph=static_cast<cudaGraph_t>(opaque); size_t count=0;
    if (!check(hipGraphGetNodes(graph,nullptr,&count),"selective graph inventory",err)) return false;
    std::vector<hipGraphNode_t> nodes(count);
    if (!check(hipGraphGetNodes(graph,nodes.data(),&count),"selective graph nodes",err)) return false;
    std::array<int,Peers> copies{};
    for (auto node:nodes) {
        hipGraphNodeType type;
        if (!check(hipGraphNodeGetType(node,&type),"selective node type",err)) return false;
        if (type!=hipGraphNodeTypeMemcpy) continue;
        hipMemcpy3DParms args{};
        if (!check(hipGraphMemcpyNodeGetParams(node,&args),"selective memcpy parameters",err)) return false;
        for (int rank=0;rank<Peers;++rank) if (args.dstPtr.ptr==p_->peers[rank].q8) {
            if (args.srcPtr.ptr!=p_->bound_input[T] || args.extent.width!=size_t(T)*2048/32*36 ||
                args.extent.height!=1 || args.extent.depth!=1) return reject("selective input DMA identity/extent",err);
            ++copies[rank];
        }
    }
    for (auto n:copies) if (n!=10+(p_->owner==3)) return reject("selective owner lost captured peer DMA nodes",err);
    return true;
}

bool Qwen4DensePeers::prepare_outputs(int device, int max_t, size_t qkv_words, size_t qfull_words,
                                     size_t z_words, size_t head_words, float*& qkv, float*& qfull,
                                     float*& z, float*& logits, std::string& err) {
    if (!selective_requested()) return true;
    if (std::strcmp(std::getenv("STRATA_Q4_TP_SELECTIVE"), "1") || p_ || device < 0 || device > 3 ||
        max_t < 2 || max_t > 8 || !qkv_words || qkv_words % (size_t(max_t)*8192) ||
        qkv_words > size_t(max_t)*30*8192 || qfull_words != size_t(max_t)*8192 ||
        z_words != size_t(max_t)*4096 || head_words != (device == 3 ? size_t(max_t)*248320 : 0))
        return reject("selective output geometry/lifetime", err);
    const bool local_cache = local_cache_requested();
    if (local_cache && std::strcmp(std::getenv("STRATA_Q4_TP_LOCAL_CACHE"), "1"))
        return reject("local cache control must be exactly zero or one", err);
    if (local_cache && (!qkv || !qfull || !z || (head_words && !logits)))
        return reject("local cache requires original persistent owner arenas", err);
    const OnDevice on(device);
    p_ = std::make_unique<Impl>(); auto& p = *p_;
    p.owner = device; p.max_t = max_t; p.selective = true; p.local_cache = local_cache; p.q8_shape = q8_shape_requested();
    if (local_cache) p.cached = {qkv, qfull, z, logits};
    p.uncached_words = {qkv_words, qfull_words, z_words, head_words};
    size_t words = 0; for (auto n : p.uncached_words) words += n;
    size_t free = 0, total = 0;
    if (!check(cudaMemGetInfo(&free, &total), "selective output capacity", err)) return false;
    if (words*sizeof(float) + (size_t(768)<<20) > free) return reject("selective outputs exceed reserve", err);
    for (size_t i = 0; i < p.uncached.size(); ++i)
        if (p.uncached_words[i] && !alloc(p.uncached[i], p.uncached_words[i], true, err)) return false;
    if (!local_cache) {
        qkv = p.uncached[0]; qfull = p.uncached[1]; z = p.uncached[2];
        if (head_words) logits = p.uncached[3];
    }
    p.outputs_ready = true;
    if (local_cache)
        std::fprintf(stderr, "strata Qwen4 selective TP: GPU%d local cached consumers; uncached remote mirrors only\n", device);
    std::fprintf(stderr, "strata Qwen4 selective TP: GPU%d uncached full-history/front/head %s %zu bytes; original arena retained\n", device, local_cache ? "mirrors" : "outputs", words*sizeof(float));
    return true;
}

bool Qwen4DensePeers::setup(int device, int lb, int le, int max_t, const WeightTable& wt,
                           const ModelGeometry& g, const NativeHead* head, bool eligible, std::string& err) {
    if (!requested()) return true;
    const bool selective = selective_requested();
    const bool local_cache = local_cache_requested();
    const bool q8_shape = q8_shape_requested();
    const char* selected_q8 = std::getenv("STRATA_Q4_Q8_POLICY");
    if (q8_shape && (!selective || !local_cache || std::strcmp(std::getenv("STRATA_Q4_TP_Q8_SHAPE"), "1") ||
                     !selected_q8 || std::strcmp(selected_q8, "1")))
        return reject("Q8 shape requires selective TP, local cache and selected Q8 policy with strict controls", err);
    if (local_cache && (!selective || std::strcmp(std::getenv("STRATA_Q4_TP_LOCAL_CACHE"), "1")))
        return reject("local cache requires explicit selective TP and strict control one", err);
    const char* old = std::getenv("STRATA_Q4_DENSE_PEERS");
    if (selective ? (std::strcmp(std::getenv("STRATA_Q4_TP_SELECTIVE"), "1") || (old && std::strcmp(old,"0")))
                  : (!old || std::strcmp(old,"1")))
        return reject("select exactly one strict dense-peers or selective-TP control", err);
    if (!eligible || device < 0 || device > 3 || lb != device * Layers || le != lb + Layers || max_t < 2 || max_t > 8 ||
        g.n_layers != 40 || g.n_embd != 2048 || g.qsa_interval != 4 || g.ssm_conv_channels != 8192 ||
        g.ssm_value_dim != 4096 || g.n_head != 16 || g.n_head_kv != 2 || g.head_dim != 256)
        return reject("requires ordinary Qwen4 PP4 split10/20/30, PW0, no split/branch/side mixer", err);
    if (enabled()) { if (p_->selective != selective || p_->local_cache != local_cache || p_->q8_shape != q8_shape) return reject("dense mode changed after setup",err); return p_->unchanged(err); }
    if (p_ && (p_->setup_started || !p_->outputs_ready || !selective || p_->local_cache != local_cache || p_->q8_shape != q8_shape || p_->owner != device || p_->max_t != max_t))
        return reject("an earlier setup failed or output binding differs", err);
    if (!p_) p_ = std::make_unique<Impl>();
    auto& p = *p_; p.setup_started = true;
    if (selective && !p.outputs_ready) return reject("uncached outputs were not prepared before capture", err);
    p.owner = device; p.lb = lb; p.max_t = max_t; p.weights = &wt;
    p.stage_words = size_t(max_t) * (device == 3 ? 248320 : MaxOutput) / 4;
    int count = 0;
    if (!check(cudaGetDeviceCount(&count), "device count", err) || count != 4)
        return reject("requires exactly four visible gfx906 devices", err);
    for (int d = 0; d < 4; ++d) {
        cudaDeviceProp prop{};
        if (!check(cudaGetDeviceProperties(&prop,d), "device properties",err) ||
            std::strncmp(prop.gcnArchName,"gfx906",6) != 0 || prop.warpSize != 64)
            return reject("requires four wave64 gfx906 devices",err);
    }
    for (int l = 0; l < Layers; ++l) {
        const bool qsa = is_qsa_layer(g,lb+l);
        for (int half = 0; half < 2; ++half) {
            auto& phase = p.phases[l*2+half];
            phase.input = half ? 4096 : 2048;
            phase.count = half ? 1 : (qsa ? 3 : 2);
            const char* names[3] = {half ? (qsa ? "attn_output.weight" : "ssm_out.weight") :
                                           (qsa ? "attn_q.weight" : "attn_qkv.weight"),
                                    qsa ? "attn_k.weight" : "attn_gate.weight", "attn_v.weight"};
            const int rows[3] = {half ? 2048 : 8192, qsa ? 512 : 4096, 512};
            for (int m = 0; m < phase.count; ++m) {
                auto& matrix = phase.matrices[m];
                matrix.name = "blk." + std::to_string(lb+l) + "." + names[m];
                const auto* w = wt.find(matrix.name);
                if (!w || w->native_type != 8 || !w->native_data || w->ne0 != phase.input || w->ne1 != rows[m])
                    return reject("all selected projections must be original Q8_0 rows",err);
                matrix.source = w->native_data; matrix.rows = rows[m];
                matrix.selected = !selective || (!half && rows[m] >= 4096);
                matrix.bytes = size_t(phase.input/32) * 34 * (matrix.rows/4);
                if (matrix.selected) {
                    p.bank_bytes = (p.bank_bytes+255)&~size_t(255);
                    matrix.offset = p.bank_bytes; p.bank_bytes += matrix.bytes;
                }
                phase.rows += matrix.rows;
            }
        }
    }
    if (p.owner == 3) {
        constexpr size_t head_bytes = size_t(2048/32)*34*248320;
        if (g.n_vocab != 248320 || !head || !head->loaded() || head->device() != p.owner ||
            head->type() != 8 || head->row_bytes() != size_t(2048/32)*34 ||
            head->weight_bytes() != head_bytes || head->split().n)
            return reject("last stage requires the original unsplit Q8_0 2048x248320 head",err);
        p.head = head; ++p.phase_count;
        auto& phase = p.phases[Layers*2]; phase.input = 2048; phase.count = 1; phase.rows = 248320;
        auto& matrix = phase.matrices[0]; matrix.name = "output.weight"; matrix.source = head->weights();
        matrix.rows = 248320; matrix.bytes = head_bytes/4;
        p.bank_bytes = (p.bank_bytes+255)&~size_t(255); matrix.offset = p.bank_bytes; p.bank_bytes += matrix.bytes;
    }
    {
        const OnDevice on(p.owner);
        if (!check(hipHostMalloc((void**)&p.host_control,64,hipHostMallocMapped|hipHostMallocPortable|hipHostMallocCoherent),"coherent control",err)) return false;
        std::memset(p.host_control,0,64);
        if (!check(cudaHostGetDevicePointer((void**)&p.owner_control,p.host_control,0),"owner control map",err)) return false;
        if (!selective) cancel_.store(p.host_control+1,std::memory_order_release);
        if (!alloc(p.owner_done,Peers*Phases*FlagStride,true,err) ||
            (!selective && !alloc(p.owner_stage,Peers*p.stage_words,true,err))) return false;
    }
    for (int rank = 0; rank < Peers; ++rank) {
        auto& peer = p.peers[rank]; peer.device = (p.owner+rank+1)%4;
        for (const auto pair : {std::pair<int,int>{p.owner,peer.device},{peer.device,p.owner}}) {
            const OnDevice on(pair.first); int access = 0;
            if (!check(cudaDeviceCanAccessPeer(&access,pair.first,pair.second),"peer query",err) || !access)
                return reject("direct peer access required",err);
            const auto rc = cudaDeviceEnablePeerAccess(pair.second,0);
            if (rc == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
            else if (!check(rc,"peer enable",err)) return false;
        }
        const OnDevice on(peer.device); size_t free_bytes = 0,total_bytes = 0;
        if (!check(cudaMemGetInfo(&free_bytes,&total_bytes),"helper capacity",err)) return false;
        if (p.bank_bytes+(size_t(768)<<20)+(size_t(8)<<20)>free_bytes)
            return reject("dense copies would consume the 768 MiB VRAM reserve",err);
        if (!check(cudaHostGetDevicePointer((void**)&peer.control,p.host_control,0),"peer control map",err) ||
            !check(cudaStreamCreateWithFlags(&peer.stream,cudaStreamNonBlocking),"peer stream",err) ||
            !check(cudaEventCreateWithFlags(&peer.done,cudaEventDisableTiming),"peer completion",err) ||
            !alloc(peer.ready,Phases*FlagStride,true,err) || !alloc(peer.bank,p.bank_bytes,false,err) ||
            !alloc(peer.q8,size_t(max_t)*MaxInput/32*36,true,err) || !alloc(peer.output,p.stage_words,false,err) ||
            (local_cache && !alloc(peer.local_q8,size_t(max_t)*MaxInput/32*36,false,err))) return false;
        for (const auto& phase : p.phases) for (int m = 0; m < phase.count; ++m) {
            const auto& matrix = phase.matrices[m];
            if (!matrix.selected) continue;
            const auto* source = static_cast<const uint8_t*>(matrix.source)+(rank+1)*matrix.bytes;
            auto* copy = peer.bank+matrix.offset;
            if (!check(cudaMemcpyPeerAsync(copy,peer.device,source,p.owner,matrix.bytes,peer.stream),"copy original dense rows",err)) return false;
            compare_kernel<<<256,256,0,peer.stream>>>(reinterpret_cast<const uint4*>(copy),reinterpret_cast<const uint4*>(source),matrix.bytes/sizeof(uint4),peer.control);
        }
        if (!check(cudaGetLastError(),"dense byte proof",err) || !check(cudaStreamSynchronize(peer.stream),"dense copy completion",err)) return false;
        if (*(const volatile uint32_t*)(p.host_control+2)) return reject("dense copied bytes differ",err);
        std::fprintf(stderr,"strata Qwen4 dense peers: GPU%d layers [%d,%d), output quarter %d on GPU%d, copied/proved %zu bytes\n",p.owner,lb,le,rank+1,peer.device,p.bank_bytes);
    }
    if (selective && !check_capacity(err)) return false;
    p.ready = true;
    if (q8_shape)
        std::fprintf(stderr, "strata Qwen4 selective TP: GPU%d original full-matrix Q8 shape policy active for all row quarters\n", p.owner);
    if (selective) {
        // Publish immutable peer stream handles to the watchdog only after all
        // setup allocations and startup byte checks have completed.
        cancel_.store(p.host_control+1,std::memory_order_release);
        std::fprintf(stderr,"strata Qwen4 selective TP: GPU%d front rows4096/8192%s, %s, T2..%d, one owner plus three foreign stage graphs\n",p.owner,p.owner==3?" and head248320":"",local_cache?"cached local consumers with uncached transport mirrors":"direct uncached row return",p.max_t);
    }
    return true;
}

bool Qwen4DensePeers::capture(int T,std::string& err) {
    if (!active(T)) return true;
    auto& p = *p_;
    if (T < 1 || T > p.max_t || p.in_flight) return reject("invalid or in-flight capture",err);
    for (int rank = 0; rank < Peers; ++rank) {
        auto& peer = p.peers[rank]; if (peer.graph[T]) continue;
        const OnDevice on(peer.device);
        if (!check(cudaStreamBeginCapture(peer.stream,cudaStreamCaptureModeThreadLocal),"peer capture begin",err)) return false;
        bool kernels_ok = true;
        for (int ph = 0; ph < p.phase_count && kernels_ok; ++ph) {
            const auto& phase = p.phases[ph];
            if (p.selective && ph % 2 == 1) continue;
            wait_kernel<<<1,64,0,peer.stream>>>(peer.ready+ph*FlagStride,nullptr,nullptr,peer.control);
            if (p.local_cache && !check(cudaMemcpyAsync(peer.local_q8, peer.q8,
                    size_t(T)*phase.input/32*36, cudaMemcpyDeviceToDevice, peer.stream),
                    "capture local Q8 cache copy", err)) { kernels_ok = false; break; }
            const void* input = p.local_cache ? peer.local_q8 : peer.q8;
            size_t offset = 0;
            DirectRows direct{}; direct.source = reinterpret_cast<const uint32_t*>(peer.output);
            direct.T = T; direct.quarter = rank+1;
            for (int m = 0; m < phase.count; ++m) {
                const auto& matrix = phase.matrices[m]; const int rows = matrix.rows/4;
                if (!matrix.selected) continue;
                if (p.selective) {
                    float* output = p.bound[T][ph][m];
                    if (!output || !p.output_range(output,size_t(T)*matrix.rows)) {
                        reject("owner must bind persistent uncached outputs before peer capture",err); kernels_ok=false; break;
                    }
                    float* transport = p.transport_output(output, size_t(T)*matrix.rows);
                    if (!transport) { reject("remote output mirror binding differs", err); kernels_ok = false; break; }
                    direct.output[direct.count] = reinterpret_cast<uint32_t*>(transport);
                    direct.rows[direct.count++] = matrix.rows;
                }
                if (!q8_rows(peer.bank+matrix.offset,input,peer.output+offset,
                             phase.input,rows,matrix.rows,rows,T,p.q8_shape,peer.stream)) {
                    reject("native exact Q8 row path unavailable",err); kernels_ok = false; break;
                }
                offset += size_t(T)*rows;
            }
            if (!kernels_ok) break;
            // The ordinary async API records a graph memcpy node. The HIP
            // PeerAsync entry point can bypass stream capture entirely.
            // Current device/stream is the source peer; both endpoints persist.
            if (p.selective) direct_rows_kernel<<<128,256,0,peer.stream>>>(direct);
            else kernels_ok = check(cudaMemcpyAsync(p.owner_stage+rank*p.stage_words,peer.output,
                                    offset*sizeof(float),cudaMemcpyDeviceToDevice,peer.stream),"capture result DMA",err);
            done_kernel<<<1,64,0,peer.stream>>>(p.owner_done+(rank*Phases+ph)*FlagStride,peer.control);
        }
        cudaGraph_t graph = nullptr;
        const auto launch_error = cudaGetLastError(), end_error = cudaStreamEndCapture(peer.stream,&graph);
        bool ok = check(launch_error,"peer capture kernels",err) && check(end_error,"peer capture end",err) && kernels_ok;
        if (ok) ok = check(cudaGraphInstantiate(&peer.graph[T],graph,nullptr,nullptr,0),"peer instantiate",err);
        if (graph) (void)cudaGraphDestroy(graph);
        if (ok) ok = check(cudaGraphUpload(peer.graph[T],peer.stream),"peer upload",err) && check(cudaStreamSynchronize(peer.stream),"peer upload completion",err);
        if (!ok) return false;
    }
    return true;
}

bool Qwen4DensePeers::record(int ph,int T,const void* q8,float* a,float* b,float* c,void* stream,std::string& err) {
    if (!active(T)) return true;
    auto& p = *p_; const auto cs = static_cast<cudaStream_t>(stream);
    if (ph < 0 || ph >= p.phase_count || T < 1 || T > p.max_t || !q8) return reject("record shape",err);
    const auto& phase = p.phases[ph]; float* outputs[3] = {a,b,c};
    for (int m = 0; m < phase.count; ++m) if (!outputs[m]) return reject("missing output",err);
    if (p.selective) {
        if (ph % 2 == 1) return reject("selective TP must leave output projections on their original path",err);
        if (p.bound_input[T] && p.bound_input[T]!=q8) return reject("selective input buffer changed within captured window",err);
        p.bound_input[T]=q8;
        for (int m = 0; m < phase.count; ++m) if (phase.matrices[m].selected) {
            if (!p.output_range(outputs[m],size_t(T)*phase.matrices[m].rows)) return reject("direct output is outside persistent uncached allocation",err);
            auto& bound=p.bound[T][ph][m];
            if (bound && bound!=outputs[m]) return reject("direct output pointer changed across graph variants",err);
            bound=outputs[m];
        }
    }
    for (auto& peer : p.peers)
        if (!check(cudaMemcpyAsync(peer.q8,q8,size_t(T)*phase.input/32*36,cudaMemcpyDeviceToDevice,cs),
                   "capture Q8 input DMA",err)) return false;
    ready_kernel<<<1,64,0,cs>>>(p.peers[0].ready+ph*FlagStride,p.peers[1].ready+ph*FlagStride,p.peers[2].ready+ph*FlagStride,p.owner_control);
    for (int m = 0; m < phase.count; ++m) {
        const auto& matrix = phase.matrices[m];
        if (!matrix.selected) {
            K::native_q8_0_mmvq(matrix.source,q8,outputs[m],phase.input,matrix.rows,T,cs);
            continue;
        }
        if (!q8_rows(matrix.source,q8,outputs[m],phase.input,matrix.rows/4,matrix.rows,matrix.rows,T,p.q8_shape,cs))
            return reject("native owner exact Q8 row path unavailable",err);
    }
    wait_kernel<<<1,64,0,cs>>>(p.owner_done+ph*FlagStride,p.owner_done+(Phases+ph)*FlagStride,p.owner_done+(2*Phases+ph)*FlagStride,p.owner_control);
    if (p.selective) {
        if (p.local_cache) {
            MirrorRows mirror{}; mirror.T = T;
            for (int m = 0; m < phase.count; ++m) if (phase.matrices[m].selected) {
                float* transport = p.transport_output(outputs[m], size_t(T)*phase.matrices[m].rows);
                if (!transport) return reject("owner output mirror binding differs", err);
                mirror.source[mirror.count] = reinterpret_cast<const uint32_t*>(transport);
                mirror.output[mirror.count] = reinterpret_cast<uint32_t*>(outputs[m]);
                mirror.rows[mirror.count++] = phase.matrices[m].rows;
            }
            if (mirror.count) mirror_rows_kernel<<<dim3(128,mirror.count),256,0,cs>>>(mirror);
        }
        return check(cudaGetLastError(),"owner selective phase",err);
    }
    Gather gather{}; gather.count = phase.count; gather.T = T; gather.words = T*phase.rows/4;
    for (int rank = 0; rank < Peers; ++rank) gather.source[rank] = reinterpret_cast<const uint32_t*>(p.owner_stage+rank*p.stage_words);
    for (int m = 0; m < phase.count; ++m) { gather.output[m] = reinterpret_cast<uint32_t*>(outputs[m]); gather.rows[m] = phase.matrices[m].rows; }
    gather_kernel<<<dim3(32,Peers),256,0,cs>>>(gather);
    return check(cudaGetLastError(),"owner dense phase",err);
}
bool Qwen4DensePeers::front(int layer,int T,const void* q8,float* a,float* b,float* c,void* stream,std::string& err) {
    return !enabled() || record((layer-p_->lb)*2,T,q8,a,b,c,stream,err);
}
bool Qwen4DensePeers::out(int layer,int T,const void* q8,float* result,void* stream,std::string& err) {
    return !enabled() || record((layer-p_->lb)*2+1,T,q8,result,nullptr,nullptr,stream,err);
}
bool Qwen4DensePeers::head(int T,const void* q8,float* result,void* stream,std::string& err) {
    return !enabled() || record(Layers*2,T,q8,result,nullptr,nullptr,stream,err);
}
bool Qwen4DensePeers::launch(int T,bool eligible,std::string& err) {
    if (!active(T)) return true;
    auto& p = *p_;
    if (!eligible || T < 1 || T > p.max_t || p.in_flight || p.epoch == UINT32_MAX)
        return reject("launch admission/lifetime",err);
    for (const auto& peer : p.peers) if (!peer.graph[T]) return reject("uncaptured width",err);
    if (!p.unchanged(err)) return false;
    if (*(const volatile uint32_t*)(p.host_control+1) || *(const volatile uint32_t*)(p.host_control+2))
        return reject("released/failed instance cannot run again",err);
    *(volatile uint32_t*)p.host_control = ++p.epoch;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    p.in_flight = true;
    for (auto& peer : p.peers) {
        const OnDevice on(peer.device);
        if (!check(cudaGraphLaunch(peer.graph[T],peer.stream),"peer graph launch",err) ||
            !check(cudaEventRecord(peer.done,peer.stream),"peer completion record",err)) { signal(); return false; }
        const auto rc = cudaStreamQuery(peer.stream);
        if (rc != cudaErrorNotReady && !check(rc,"peer graph submission",err)) { signal(); return false; }
    }
    return true;
}
bool Qwen4DensePeers::finish(std::string& err) {
    if (!enabled() || !p_->in_flight) return true;
    auto& p = *p_;
    for (auto& peer : p.peers) { const OnDevice on(peer.device); if (!check(cudaEventSynchronize(peer.done),"peer completion",err)) { signal(); return false; } }
    p.in_flight = false;
    const uint32_t error = *(const volatile uint32_t*)(p.host_control+2);
    if (error) { err = "Qwen4 dense peers: rejected window, error code " + std::to_string(error); return false; }
    return true;
}
void Qwen4DensePeers::signal() {
    if (auto* p = cancel_.load(std::memory_order_acquire)) std::atomic_ref<uint32_t>(*p).store(1,std::memory_order_release);
}
bool Qwen4DensePeers::drain(int timeout_ms) {
    if (!cancel_.load(std::memory_order_acquire)) return true;
    if (!p_) return true;
    signal(); const auto start = std::chrono::steady_clock::now();
    for (auto& peer : p_->peers) if (peer.stream) {
        const OnDevice on(peer.device);
        for (;;) {
            const auto rc = cudaStreamQuery(peer.stream);
            if (rc == cudaSuccess) break;
            if (rc != cudaErrorNotReady || std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now()-start).count() >= timeout_ms) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    // The serving thread alone mutates selective serving-state fields.
    if (!p_->selective) p_->in_flight = false;
    return true;
}
#else
struct Qwen4DensePeers::Impl {};
Qwen4DensePeers::Qwen4DensePeers() = default;
Qwen4DensePeers::~Qwen4DensePeers() = default;
bool Qwen4DensePeers::enabled() const { return false; }
bool Qwen4DensePeers::selective() const { return false; }
bool Qwen4DensePeers::active(int) const { return false; }
bool Qwen4DensePeers::out_active(int) const { return false; }
bool Qwen4DensePeers::check_capacity(std::string&) const { return true; }
bool Qwen4DensePeers::validate_owner_graph(int,void*,std::string&) const { return true; }
bool Qwen4DensePeers::prepare_outputs(int,int,size_t,size_t,size_t,size_t,float*&,float*&,float*&,float*&,std::string& err) {
    if (!selective_requested()) return true;
    err="selective TP requires the gfx906 HIP build"; return false;
}
bool Qwen4DensePeers::setup(int,int,int,int,const WeightTable&,const ModelGeometry&,const NativeHead*,bool,std::string& err) {
    if (!requested()) return true;
    err = "Qwen4 dense peers require the gfx906 HIP build"; return false;
}
bool Qwen4DensePeers::capture(int,std::string&) { return true; }
bool Qwen4DensePeers::launch(int,bool,std::string&) { return true; }
bool Qwen4DensePeers::front(int,int,const void*,float*,float*,float*,void*,std::string&) { return true; }
bool Qwen4DensePeers::out(int,int,const void*,float*,void*,std::string&) { return true; }
bool Qwen4DensePeers::record(int,int,const void*,float*,float*,float*,void*,std::string&) { return true; }
bool Qwen4DensePeers::head(int,const void*,float*,void*,std::string&) { return true; }
bool Qwen4DensePeers::finish(std::string&) { return true; }
void Qwen4DensePeers::signal() {}
bool Qwen4DensePeers::drain(int) { return true; }
#endif
} // namespace strata::core
