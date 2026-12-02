#include "tp4_comm.hpp"
#include "runtime.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <thread>

namespace strata::poly {
namespace {

struct RestoreDevice {
    int previous = 0;
    RestoreDevice() { ck(hipGetDevice(&previous), "TP4 get device"); }
    ~RestoreDevice() { (void) hipSetDevice(previous); }
};

template<class T> void allocate(T*& p, size_t count, bool uncached = false) {
    if (uncached)
        ck(hipExtMallocWithFlags(reinterpret_cast<void**>(&p), count * sizeof(T), hipDeviceMallocUncached), "TP4 mailbox");
    else ck(hipMalloc(&p, count * sizeof(T)), "TP4 buffer");
}

__device__ float4 plus(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ bool arrived(const volatile uint32_t* flag, uint32_t gen, const volatile uint32_t* abort) {
    for (int t = 0; t < 2000000; ++t) {
        if (*flag == gen) return true;
        if (*abort) return false;
        __builtin_amdgcn_s_sleep(1);
    }
    return false;
}

// Two producer phases, one CTA/rank. Each peer reads only its own uncached VRAM. Phase 1
// of g+1 cannot complete until every rank has consumed its result for g, so neither slot
// can be overwritten by g+2 while another rank is still reading it.
template<class Mail>
__global__ void owner(Mail m, float4* data, int rank, int size, volatile uint32_t* abort) {
    __shared__ uint32_t g, failed;
    const int t = threadIdx.x, q = size / 4;
    if (t == 0) { g = ++*m.gen[rank]; failed = *abort; }
    __syncthreads();
    if (failed) return;
    const int slot = g & 1u;
    for (int i = t; i < size; i += blockDim.x) {
        auto* dst = reinterpret_cast<float4*>(m.leaf[i / q][slot]);
        dst[rank * q + i % q] = data[i];
    }
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        for (int p = 0; p < 4; ++p) if (p != rank) ((volatile uint32_t*) m.flags[p])[slot * 8 + rank] = g;
        __threadfence_system();
        for (int p = 0; p < 4; ++p) if (p != rank && !arrived(m.flags[rank] + slot * 8 + p, g, abort)) {
            failed = 1; *abort = 1; break;
        }
        __threadfence_system();
    }
    __syncthreads();
    if (failed) return;
    for (int i = t; i < q; i += blockDim.x) {
        const auto* src = reinterpret_cast<const float4*>(m.leaf[rank][slot]) + i;
        const float4 value = plus(plus(src[0], src[q]), plus(src[2*q], src[3*q]));
        for (int p = 0; p < 4; ++p) reinterpret_cast<float4*>(m.sum[p][slot])[rank*q+i] = value;
    }
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        for (int p = 0; p < 4; ++p) if (p != rank) ((volatile uint32_t*) m.flags[p])[slot * 8 + 4 + rank] = g;
        __threadfence_system();
        for (int p = 0; p < 4; ++p) if (p != rank && !arrived(m.flags[rank] + slot * 8 + 4 + p, g, abort)) {
            failed = 1; *abort = 1; break;
        }
        __threadfence_system();
    }
    __syncthreads();
    if (!failed)
        for (int i = t; i < size; i += blockDim.x) data[i] = reinterpret_cast<const float4*>(m.sum[rank][slot])[i];
}

__global__ void pack(const float* src, __half* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void sum4(float* dst, const __half* a, const __half* b, const __half* c, const __half* d, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (__half2float(a[i]) + __half2float(b[i])) + (__half2float(c[i]) + __half2float(d[i]));
}

} // namespace

std::shared_ptr<Tp4Comm> Tp4Comm::create(int max_floats) {
    RestoreDevice guard;
    int devices = 0;
    ck(hipGetDeviceCount(&devices), "TP4 device count");
    if (devices != kRanks) throw std::runtime_error("TP4 requires exactly four HIP-visible GPUs");
    std::shared_ptr<Tp4Comm> c(new Tp4Comm);
    c->max_ = std::max(max_floats, kSmall);
    ck(hipHostMalloc(reinterpret_cast<void**>(&c->abort_), sizeof(uint32_t), hipHostMallocMapped), "TP4 abort");
    *c->abort_ = 0u;
    for (int r = 0; r < kRanks; ++r) {
        ck(hipSetDevice(r), "TP4 set device");
        for (int p = 0; p < kRanks; ++p) if (p != r) {
            int peer = 0;
            ck(hipDeviceCanAccessPeer(&peer, r, p), "TP4 test P2P");
            if (!peer) throw std::runtime_error("TP4 requires PCIe P2P between all rank pairs");
            auto e = hipDeviceEnablePeerAccess(p, 0);
            if (e != hipErrorPeerAccessAlreadyEnabled) ck(e, "TP4 enable P2P");
            (void) hipGetLastError();
        }
        for (int b = 0; b < 2; ++b) {
            allocate(c->mail_.leaf[r][b], kSmall, true);
            allocate(c->mail_.sum[r][b], kSmall, true);
        }
        allocate(c->mail_.flags[r], 16, true);
        allocate(c->mail_.gen[r], 1);
        ck(hipMemset(c->mail_.flags[r], 0, 16*sizeof(uint32_t)), "TP4 zero flags");
        ck(hipMemset(c->mail_.gen[r], 0, sizeof(uint32_t)), "TP4 zero generation");
        allocate(c->send_[r], c->max_);
        allocate(c->recv_[r], c->max_);
        ck(hipDeviceSynchronize(), "TP4 init sync");
    }
    std::fputs("strata-poly: TP4 all-peer P2P enabled (FP32 quarter-owner, FP16/FP32 RS/AG)\n", stderr);
    return c;
}

Tp4Comm::~Tp4Comm() {
    abort();
    int previous = 0;
    (void) hipGetDevice(&previous);
    for (int r = 0; r < kRanks; ++r)
        if (mail_.gen[r] && hipSetDevice(r) == hipSuccess) (void) hipDeviceSynchronize();
    for (int r = 0; r < kRanks; ++r) {
        if (!mail_.gen[r] && !mail_.leaf[r][0] && !mail_.flags[r]) continue;
        if (hipSetDevice(r) != hipSuccess) continue;
        for (int b = 0; b < 2; ++b) { (void) hipFree(mail_.leaf[r][b]); (void) hipFree(mail_.sum[r][b]); }
        (void) hipFree(mail_.flags[r]);
        (void) hipFree(mail_.gen[r]);
        (void) hipFree(send_[r]);
        (void) hipFree(recv_[r]);
    }
    if (abort_) (void) hipHostFree(abort_);
    (void) hipSetDevice(previous);
}

void Tp4Comm::abort() { if (abort_) __atomic_store_n(abort_, 1u, __ATOMIC_RELEASE); }
void Tp4Comm::check() const {
    if (__atomic_load_n(abort_, __ATOMIC_ACQUIRE)) throw std::runtime_error("TP4 communicator aborted");
}

void Tp4Comm::barrier(int rank) {
    check();
    const uint64_t g = ++epoch_[rank];
    arrived_[rank].store(g, std::memory_order_release);
    for (int r = 0; r < kRanks; ++r) while (arrived_[r].load(std::memory_order_acquire) < g) {
        check();
        std::this_thread::yield();
    }
}

void Tp4Comm::all_reduce(int rank, float* data, int n, void* stream) {
    check();
    if (n <= 0 || n > max_ || n % 16) throw std::runtime_error("unsupported TP4 all-reduce size");
    auto st = cs(stream);
    if (n <= kSmall) {
        // Start the first device rendezvous only after every rank has submitted and finished its first partial.
        if (!small_ready_[rank]) {
            ck(hipStreamSynchronize(st), "TP4 first producer");
            barrier(rank);
            small_ready_[rank] = true;
        }
        owner<<<1,256,0,st>>>(mail_, reinterpret_cast<float4*>(data), rank, n / 4, abort_);
        ck(hipGetLastError(), "TP4 owner");
        return;
    }
    const int q = n / kRanks;
    output_[rank] = data; // published by the scatter barrier
    pack<<<(n+255)/256,256,0,st>>>(data, reinterpret_cast<__half*>(send_[rank]), n);
    ck(hipGetLastError(), "TP4 pack");
    // Sender streams order pack before the outbound copies; only cross-rank consumption needs a barrier.
    for (int p = 0; p < kRanks; ++p) if (p != rank)
        ck(hipMemcpyPeerAsync(recv_[p] + rank*q, p, send_[rank] + p*q, rank, q*sizeof(uint16_t), st), "TP4 scatter");
    ck(hipStreamSynchronize(st), "TP4 scatter ready");
    barrier(rank);
    const __half* a[kRanks];
    for (int p = 0; p < kRanks; ++p)
        a[p] = reinterpret_cast<const __half*>(p == rank ? send_[rank] + rank*q : recv_[rank] + p*q);
    sum4<<<(q+255)/256,256,0,st>>>(data + rank*q, a[0], a[1], a[2], a[3], q);
    ck(hipGetLastError(), "TP4 sum");
    for (int p = 0; p < kRanks; ++p) if (p != rank) {
        // Every producer has finished reading its input, and inbound writes target disjoint chunks.
        ck(hipMemcpyPeerAsync(output_[p] + rank*q, p, data + rank*q, rank, q*sizeof(float), st), "TP4 all-gather");
    }
    ck(hipStreamSynchronize(st), "TP4 all-gather ready");
    barrier(rank);
}

void Tp4Comm::broadcast(int rank, float* data, int n, void* stream) {
    auto st = cs(stream);
    if (rank == 0) {
        root_ = data;
        ck(hipStreamSynchronize(st), "TP4 broadcast source ready");
    }
    barrier(rank);
    if (rank != 0) {
        ck(hipMemcpyPeerAsync(data, rank, root_, 0, n*sizeof(float), st), "TP4 broadcast");
        ck(hipStreamSynchronize(st), "TP4 broadcast ready");
    }
    barrier(rank);
}

void Tp4Comm::gather(int rank, float* root, const float* src, int offset, int n, void* stream) {
    auto st = cs(stream);
    if (rank == 0) root_ = root;
    barrier(rank);
    if (rank != 0) ck(hipMemcpyPeerAsync(root_ + offset, 0, src, rank, n*sizeof(float), st), "TP4 logits gather");
    ck(hipStreamSynchronize(st), "TP4 logits ready");
    barrier(rank);
}

} // namespace strata::poly
