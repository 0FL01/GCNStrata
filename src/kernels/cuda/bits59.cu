// Bits59: laboratory-only in-place routed-weight requantization screen. See bits59.hpp.
#include "strata/kernels/bits59.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::kernels {
namespace {
constexpr size_t kMatrix = 2048 * 512 / 32 * 34;  // one Q8_0 GU half or Down
constexpr size_t kPayload = 3 * kMatrix;
constexpr int kRows = 1024 + 2048;                  // gate+up rows of 2048, down rows of 512
enum Mode : int { G32 = 0, W8 = 1, W6 = 2, W4 = 3, A32 = 4 };
constexpr int kLimit[5] = {127, 127, 31, 7, 119};

__host__ __device__ inline float h2f(const uint8_t* p) {
    const unsigned short u = (unsigned short)(p[0] | (p[1] << 8));
    _Float16 h; __builtin_memcpy(&h, &u, 2); return (float)h;
}
__host__ __device__ inline unsigned short f2h(float x) {
    _Float16 h = (_Float16)x; unsigned short u; __builtin_memcpy(&u, &h, 2); return u;
}
__host__ __device__ inline void row_of(int r, size_t& off, int& K) {
    if (r < 1024) { off = size_t(r) * 2176; K = 2048; }
    else { off = 2 * kMatrix + size_t(r - 1024) * 544; K = 512; }
}

template <bool Max> __device__ float reduce(float x) {
    __shared__ float part[4];
    const int t = threadIdx.x;
    for (int s = 32; s; s /= 2) { const float y = __shfl_xor(x, s, 64); x = Max ? fmaxf(x, y) : x + y; }
    if (!(t & 63)) part[t >> 6] = x;
    __syncthreads();
    x = part[0];
    for (int i = 1; i < 4; ++i) x = Max ? fmaxf(x, part[i]) : x + part[i];
    __syncthreads();
    return x;
}
__device__ inline int code(float v, float d, int limit) {
    const int a = d > 0 ? (int)rintf(v / d) : 0;
    return min(limit, max(-limit, a));
}

__global__ __launch_bounds__(256) void requant(uint8_t* const* src, int mode, unsigned long long* changed) {
    const int t = threadIdx.x, r = blockIdx.x;
    size_t off; int K; row_of(r, off, K);
    uint8_t* row = src[blockIdx.y] + off;
    const int nv = K / 256;
    float v[8]; int old[8]; unsigned short oldd[8];
    float a = 0;
    for (int j = 0; j < nv; ++j) {
        const int i = t + 256 * j, b = i >> 5;
        const int q = (int8_t) row[b * 34 + 2 + (i & 31)];
        const float d = h2f(row + b * 34);
        v[j] = d * (float) q; old[j] = q; oldd[j] = (unsigned short)(row[b * 34] | (row[b * 34 + 1] << 8));
        a = fmaxf(a, fabsf(v[j]));
    }
    __syncthreads();  // every read of this row precedes any write to it
    unsigned long long n = 0;
    if (mode == G32 || mode == A32) {
        const int L = kLimit[mode];
        for (int j = 0; j < nv; ++j) {
            const int i = t + 256 * j, b = i >> 5;
            float m = fabsf(v[j]);
            for (int s = 16; s; s /= 2) m = fmaxf(m, __shfl_xor(m, s, 32));
            const float d = m / (float) L, id = d ? 1.f / d : 0.f;  // ggml quantize_row_q8_0 at L=127
            const int q = min(L, max(-L, (int) roundf(v[j] * id)));
            row[b * 34 + 2 + (i & 31)] = (uint8_t)(int8_t) q;
            n += q != old[j];
            if (!(i & 31)) {
                const unsigned short h = f2h(d);
                row[b * 34] = h & 255; row[b * 34 + 1] = h >> 8;
                n += h != oldd[j];
            }
        }
    } else {
        const int L = kLimit[mode];
        float d = reduce<true>(a) * (mode == W8 ? 1.f : .8f) / L;
        if (mode != W8)
            for (int it = 0; it < 4; ++it) {
                float xy = 0, xx = 0;
                for (int j = 0; j < nv; ++j) { const float q = code(v[j], d, L); xy += q * v[j]; xx += q * q; }
                const float u = reduce<false>(xy);
                d = u / fmaxf(1.f, reduce<false>(xx));
            }
        const unsigned short h = f2h(d);
        for (int j = 0; j < nv; ++j) {
            const int i = t + 256 * j, b = i >> 5, q = code(v[j], d, L);
            row[b * 34 + 2 + (i & 31)] = (uint8_t)(int8_t) q;
            n += q != old[j];
            if (!(i & 31)) { row[b * 34] = h & 255; row[b * 34 + 1] = h >> 8; n += h != oldd[j]; }
        }
    }
    if (n) atomicAdd(changed, n);
}

// Host reference in double: same recipe, used to check sampled slots after the rewrite.
int reference_row(const uint8_t* orig, int K, int mode, std::vector<int>& q, unsigned short& h) {
    std::vector<double> v(K); double a = 0;
    for (int i = 0; i < K; ++i) {
        const int b = i >> 5;
        v[i] = double(h2f(orig + b * 34)) * (int8_t) orig[b * 34 + 2 + (i & 31)];
        a = std::max(a, std::fabs(v[i]));
    }
    const int L = kLimit[mode];
    auto cq = [&](double x, double d) { int c = d > 0 ? (int) std::nearbyint(x / d) : 0; return std::min(L, std::max(-L, c)); };
    double d = a * (mode == W8 ? 1. : .8) / L;
    if (mode != W8)
        for (int it = 0; it < 4; ++it) {
            double xy = 0, xx = 0;
            for (int i = 0; i < K; ++i) { const int c = cq(v[i], d); xy += c * v[i]; xx += double(c) * c; }
            d = xy / std::max(1., xx);
        }
    q.resize(K);
    for (int i = 0; i < K; ++i) q[i] = cq(v[i], d);
    h = f2h(float(d));
    return L;
}
}  // namespace

void bits59_digest(const char* who, int owner, const uint8_t* const* sources, int n) {
    if (!std::getenv("STRATA_BITS59")) return;
    unsigned long long sum = 0, x = 0;
    for (int i = 0; i < n; ++i) { sum += uintptr_t(sources[i]); x ^= uintptr_t(sources[i]); }
    std::fprintf(stderr, "BITS59_MAP who=%s owner=%d n=%d sum=%llx xor=%llx\n", who, owner, n, sum, x);
}

bool bits59_apply(int owner, const std::vector<const uint8_t*>& sources, void* stream, std::string& err) {
    auto cs = (cudaStream_t) stream;
    const char* env = std::getenv("STRATA_BITS59");
    if (!env) return true;
    const char* names[5] = {"g32", "w8", "w6", "w4", "a32"};
    int mode = -1;
    for (int i = 0; i < 5; ++i) if (!std::strcmp(env, names[i])) mode = i;
    if (mode < 0) { err = "bits59: STRATA_BITS59 must be g32, w8, w6, w4 or a32"; return false; }
    if (sources.size() != 2560) { err = "bits59: requires 2560 owner slots"; return false; }
    for (auto* p : sources)
        if (!p || uintptr_t(p) % 16) { err = "bits59: invalid source"; return false; }
    // One sampled slot per owner-local layer, kept on the host for the post-check.
    std::vector<int> sample;
    for (int i = 0; i < 10; ++i) sample.push_back(i * 256 + (37 * i + 11) % 256);
    std::vector<std::vector<uint8_t>> before(sample.size(), std::vector<uint8_t>(kPayload)), after = before;
    uint8_t** d_src = nullptr; unsigned long long* d_n = nullptr; unsigned long long changed = 0;
    auto fail = [&](const char* why) {
        cudaGetLastError(); if (d_src) cudaFree(d_src); if (d_n) cudaFree(d_n);
        err = std::string("bits59: ") + why; return false;
    };
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone ||
        cudaStreamSynchronize(cs) != cudaSuccess) return fail("prefill stream not idle");
    for (size_t k = 0; k < sample.size(); ++k)
        if (cudaMemcpyAsync(before[k].data(), sources[sample[k]], kPayload, cudaMemcpyDeviceToHost, cs) != cudaSuccess)
            return fail("sample read");
    if (cudaMalloc((void**) &d_src, 2560 * sizeof(void*)) != cudaSuccess ||
        cudaMalloc((void**) &d_n, sizeof changed) != cudaSuccess ||
        cudaMemcpyAsync(d_src, sources.data(), 2560 * sizeof(void*), cudaMemcpyHostToDevice, cs) != cudaSuccess ||
        cudaMemsetAsync(d_n, 0, sizeof changed, cs) != cudaSuccess) return fail("setup");
    requant<<<dim3(kRows, 2560), 256, 0, cs>>>(d_src, mode, d_n);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&changed, d_n, sizeof changed, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
        cudaStreamSynchronize(cs) != cudaSuccess) return fail("launch");
    cudaFree(d_src); cudaFree(d_n); d_src = nullptr; d_n = nullptr;
    for (size_t k = 0; k < sample.size(); ++k)
        if (cudaMemcpyAsync(after[k].data(), sources[sample[k]], kPayload, cudaMemcpyDeviceToHost, cs) != cudaSuccess)
            return fail("sample readback");
    if (cudaStreamSynchronize(cs) != cudaSuccess) return fail("sample readback sync");
    // Post-check: identity must be byte-exact; row modes must share one FP16 scale per
    // row, respect the limit and agree with the double reference on nearly every code.
    unsigned long long mismatch = 0, scale_off = 0, limit_bad = 0, sample_changed = 0, elems = 0;
    double e2[2] = {}, w2[2] = {};
    std::vector<int> ref; unsigned short href = 0;
    for (size_t k = 0; k < sample.size(); ++k) {
        for (size_t i = 0; i < kPayload; ++i) sample_changed += before[k][i] != after[k][i];
        for (int r = 0; r < kRows; ++r) {
            size_t off; int K; row_of(r, off, K);
            const uint8_t *o = before[k].data() + off, *nw = after[k].data() + off;
            const int L = mode == G32 || mode == A32 ? kLimit[mode] : reference_row(o, K, mode, ref, href);
            const unsigned short h0 = (unsigned short)(nw[0] | (nw[1] << 8));
            for (int i = 0; i < K; ++i) {
                const int b = i >> 5, q = (int8_t) nw[b * 34 + 2 + (i & 31)];
                const double w = double(h2f(o + b * 34)) * (int8_t) o[b * 34 + 2 + (i & 31)];
                const double y = double(h2f(nw + b * 34)) * q;
                e2[r >= 1024] += (y - w) * (y - w); w2[r >= 1024] += w * w; ++elems;
                if (mode == G32) continue;
                if (mode == A32) { limit_bad += q < -L || q > L; continue; }
                if (!(i & 31) && (unsigned short)(nw[b * 34] | (nw[b * 34 + 1] << 8)) != h0) ++scale_off;
                if (q < -L || q > L) ++limit_bad;
                mismatch += q != ref[i];
            }
        }
    }
    std::fprintf(stderr, "BITS59 owner=%d mode=%s slots=2560 changed=%llu sample_slots=%zu sample_changed=%llu "
                 "elems=%llu code_mismatch=%llu scale_off=%llu limit_bad=%llu rel_l2_gu=%.6f rel_l2_down=%.6f\n",
                 owner, env, changed, sample.size(), sample_changed, elems, mismatch, scale_off, limit_bad,
                 std::sqrt(e2[0] / std::max(1e-300, w2[0])), std::sqrt(e2[1] / std::max(1e-300, w2[1])));
    if (mode == G32 && (changed || sample_changed)) return fail("identity re-encode changed the bank");
    if (mode == A32 && (limit_bad || !changed)) return fail("alternate grid post-check");
    if (mode != G32 && mode != A32 && (scale_off || limit_bad || mismatch * 10000 > elems || !changed))
        return fail("row requantization post-check");
    return true;
}
}  // namespace strata::kernels
