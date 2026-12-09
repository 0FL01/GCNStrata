#include "strata/core/qwen4_dense_peers.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qwen4_dense_rows.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <utility>

namespace strata::core {
namespace K = strata::kernels;

bool Qwen4DensePeers::requested() {
    const char* s = std::getenv("STRATA_Q4_DENSE_PEERS");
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
    };
    struct Phase { int input = 0, count = 0, rows = 0; std::array<Matrix,3> matrices{}; };
    struct Peer {
        int device = -1;
        uint32_t *control = nullptr, *ready = nullptr;
        uint8_t *bank = nullptr, *q8 = nullptr;
        float* output = nullptr;
        cudaStream_t stream = nullptr;
        cudaEvent_t done = nullptr;
        cudaGraphExec_t graph[9]{};
    };
    int owner = -1, lb = -1, max_t = 0, phase_count = Layers * 2;
    bool ready = false, in_flight = false;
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
                            static_cast<void*>(peer.q8), static_cast<void*>(peer.output)}) if (p) (void)cudaFree(p);
        }
        if (owner >= 0) {
            const OnDevice on(owner);
            if (owner_done) (void)cudaFree(owner_done);
            if (owner_stage) (void)cudaFree(owner_stage);
            if (host_control) (void)cudaFreeHost(host_control);
        }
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

bool Qwen4DensePeers::setup(int device, int lb, int le, int max_t, const WeightTable& wt,
                           const ModelGeometry& g, const NativeHead* head, bool eligible, std::string& err) {
    if (!requested()) return true;
    if (std::strcmp(std::getenv("STRATA_Q4_DENSE_PEERS"), "1") != 0)
        return reject("STRATA_Q4_DENSE_PEERS accepts only 0 or 1", err);
    if (!eligible || device < 0 || device > 3 || lb != device * Layers || le != lb + Layers || max_t < 2 || max_t > 8 ||
        g.n_layers != 40 || g.n_embd != 2048 || g.qsa_interval != 4 || g.ssm_conv_channels != 8192 ||
        g.ssm_value_dim != 4096 || g.n_head != 16 || g.n_head_kv != 2 || g.head_dim != 256)
        return reject("requires ordinary Qwen4 PP4 split10/20/30, PW0, no split/branch/side mixer", err);
    if (enabled()) return p_->unchanged(err);
    if (p_) return reject("an earlier setup failed", err);
    p_ = std::make_unique<Impl>(); auto& p = *p_;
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
                matrix.bytes = size_t(phase.input/32) * 34 * (matrix.rows/4);
                p.bank_bytes = (p.bank_bytes+255)&~size_t(255);
                matrix.offset = p.bank_bytes; p.bank_bytes += matrix.bytes;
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
        cancel_.store(p.host_control+1,std::memory_order_release);
        if (!alloc(p.owner_done,Peers*Phases*FlagStride,true,err) || !alloc(p.owner_stage,Peers*p.stage_words,true,err)) return false;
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
            !alloc(peer.q8,size_t(max_t)*MaxInput/32*36,true,err) || !alloc(peer.output,p.stage_words,false,err)) return false;
        for (const auto& phase : p.phases) for (int m = 0; m < phase.count; ++m) {
            const auto& matrix = phase.matrices[m];
            const auto* source = static_cast<const uint8_t*>(matrix.source)+(rank+1)*matrix.bytes;
            auto* copy = peer.bank+matrix.offset;
            if (!check(cudaMemcpyPeerAsync(copy,peer.device,source,p.owner,matrix.bytes,peer.stream),"copy original dense rows",err)) return false;
            compare_kernel<<<256,256,0,peer.stream>>>(reinterpret_cast<const uint4*>(copy),reinterpret_cast<const uint4*>(source),matrix.bytes/sizeof(uint4),peer.control);
        }
        if (!check(cudaGetLastError(),"dense byte proof",err) || !check(cudaStreamSynchronize(peer.stream),"dense copy completion",err)) return false;
        if (*(const volatile uint32_t*)(p.host_control+2)) return reject("dense copied bytes differ",err);
        std::fprintf(stderr,"strata Qwen4 dense peers: GPU%d layers [%d,%d), output quarter %d on GPU%d, copied/proved %zu bytes\n",p.owner,lb,le,rank+1,peer.device,p.bank_bytes);
    }
    p.ready = true; return true;
}

bool Qwen4DensePeers::capture(int T,std::string& err) {
    if (!enabled()) return true;
    auto& p = *p_;
    if (T < 1 || T > p.max_t || p.in_flight) return reject("invalid or in-flight capture",err);
    for (int rank = 0; rank < Peers; ++rank) {
        auto& peer = p.peers[rank]; if (peer.graph[T]) continue;
        const OnDevice on(peer.device);
        if (!check(cudaStreamBeginCapture(peer.stream,cudaStreamCaptureModeThreadLocal),"peer capture begin",err)) return false;
        bool kernels_ok = true;
        for (int ph = 0; ph < p.phase_count && kernels_ok; ++ph) {
            const auto& phase = p.phases[ph];
            wait_kernel<<<1,64,0,peer.stream>>>(peer.ready+ph*FlagStride,nullptr,nullptr,peer.control);
            size_t offset = 0;
            for (int m = 0; m < phase.count; ++m) {
                const auto& matrix = phase.matrices[m]; const int rows = matrix.rows/4;
                if (!K::native_qwen4_q8_rows(peer.bank+matrix.offset,peer.q8,peer.output+offset,
                                            phase.input,rows,rows,T,peer.stream)) {
                    reject("native exact Q8 row path unavailable",err); kernels_ok = false; break;
                }
                offset += size_t(T)*rows;
            }
            if (!kernels_ok) break;
            // The ordinary async API records a graph memcpy node. The HIP
            // PeerAsync entry point can bypass stream capture entirely.
            // Current device/stream is the source peer; both endpoints persist.
            kernels_ok = check(cudaMemcpyAsync(p.owner_stage+rank*p.stage_words,peer.output,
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
    if (!enabled()) return true;
    auto& p = *p_; const auto cs = static_cast<cudaStream_t>(stream);
    if (ph < 0 || ph >= p.phase_count || T < 1 || T > p.max_t || !q8) return reject("record shape",err);
    const auto& phase = p.phases[ph]; float* outputs[3] = {a,b,c};
    for (int m = 0; m < phase.count; ++m) if (!outputs[m]) return reject("missing output",err);
    for (auto& peer : p.peers)
        if (!check(cudaMemcpyAsync(peer.q8,q8,size_t(T)*phase.input/32*36,cudaMemcpyDeviceToDevice,cs),
                   "capture Q8 input DMA",err)) return false;
    ready_kernel<<<1,64,0,cs>>>(p.peers[0].ready+ph*FlagStride,p.peers[1].ready+ph*FlagStride,p.peers[2].ready+ph*FlagStride,p.owner_control);
    for (int m = 0; m < phase.count; ++m) {
        const auto& matrix = phase.matrices[m];
        if (!K::native_qwen4_q8_rows(matrix.source,q8,outputs[m],phase.input,matrix.rows/4,matrix.rows,T,cs))
            return reject("native owner exact Q8 row path unavailable",err);
    }
    wait_kernel<<<1,64,0,cs>>>(p.owner_done+ph*FlagStride,p.owner_done+(Phases+ph)*FlagStride,p.owner_done+(2*Phases+ph)*FlagStride,p.owner_control);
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
    if (!enabled()) return true;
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
    if (auto* p = cancel_.load(std::memory_order_acquire)) { *(volatile uint32_t*)p = 1; std::atomic_thread_fence(std::memory_order_seq_cst); }
}
bool Qwen4DensePeers::drain(int timeout_ms) {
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
    p_->in_flight = false; return true;
}
#else
struct Qwen4DensePeers::Impl {};
Qwen4DensePeers::Qwen4DensePeers() = default;
Qwen4DensePeers::~Qwen4DensePeers() = default;
bool Qwen4DensePeers::enabled() const { return false; }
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
