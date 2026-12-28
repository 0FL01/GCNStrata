// D21: one projection per launch, unchanged half-wave ownership and arithmetic.
#include "../../src/nemo/graph.hpp"
#include <cstdio>
#include <cstring>

namespace {
using nemo::check;
using namespace nemo::q8i;
using Up = nemo::moe_detail::Activated;

// Hot repeats 64 weight rows (204/816 KiB) without shrinking grid or output.
template<int K, bool Pair, bool Hot>
__device__ __forceinline__ int index_of(int row, int k) {
    if constexpr (Hot) row &= 63;
    if constexpr (Pair) return (row & ~1) * K + (k / 32) * 64 + (row & 1) * 32 + k % 32;
    return row * K + k;
}

// q8i::prefetch with just the two weight indices changed.
template<int K, int W, int P, class Op, bool Pair, bool Hot>
__global__ void __launch_bounds__(64 * W)
probe_prefetch(const I* __restrict__ w, const F* __restrict__ x, float* __restrict__ y, int M) {
    constexpr int N = 64 * W, H = (8 * K + N - 1) / N;
    __shared__ I a[2 * K];
    __shared__ float sc[K];
    const int id = threadIdx.x, l = id % 32, row = blockIdx.x * 2 * W + id / 32, S = M * K;
    F v[H];
    I lo[P + 1], hi[P + 1];
    __half ds[P + 1];
#pragma unroll
    for (int h = 0; h < H; ++h) { const int i = id + h * N; if (i < 8 * K) v[h] = x[i]; }
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int j = index_of<K, Pair, Hot>(row, l + p * 32);
        if (l + p * 32 < K) { lo[p] = w[j]; hi[p] = w[S + j]; ds[p] = reinterpret_cast<const __half*>(w + 2 * S)[j]; }
    }
#pragma unroll
    for (int h = 0; h < H; ++h) {
        const int i = id + h * N;
        if (i < 8 * K) {
            unsigned q; float sv;
            byte_digits(v[h], q, sv);
            reinterpret_cast<unsigned*>(a)[i] = q;
            if (!(i % 8)) sc[i / 8] = sv;
        }
    }
    __syncthreads();
    float z = 0;
#pragma unroll
    for (int p = 0; p < (K + 31) / 32; ++p) {
        const int k = l + 32 * p;
        if (k < K) {
            const int j = index_of<K, Pair, Hot>(row, k);
            const I u = p < P ? lo[p] : w[j], b = p < P ? hi[p] : w[S + j];
            const float dw = __half2float(p < P ? ds[p] : reinterpret_cast<const __half*>(w + 2 * S)[j]);
            z = update(u, b, dw, a[2 * k], a[2 * k + 1], sc[k], z);
        }
    }
    z = leader_sum<true>(z);
    if (!l) y[row] = Op::out(z);
}

// GDP fused K projection (one matrix, no selector) and dense down are
// panel_rows<1>, NOT prefetch. Keep the barrier before the weight loop.
template<int K, int W, bool Pair, bool Hot>
__global__ void __launch_bounds__(64 * W)
probe_panel(const I* __restrict__ w, const F* __restrict__ x, float* __restrict__ y, int M, int n) {
    constexpr bool packed = K == 96;
    const int base = blockIdx.x * (2 * W);
    if constexpr (!Pair && !Hot) {
        panel_rows<1, K, W, packed>(w, x, y, M, n, base);
        return;
    }
    __shared__ I a[2 * K];
    __shared__ float sc[K];
    const int id = threadIdx.x, l = id % 32, row = base + id / 32, S = M * K;
    const int token = blockIdx.y;
    for (int i = id; i < 8 * K; i += 64 * W) {
        unsigned h; float s; F v = {};
        if (token < n) v = x[token * 8 * K + i];
        if constexpr (packed) byte_digits(v, h, s);
        else digits(v, h, s);
        reinterpret_cast<unsigned*>(a)[i] = h;
        if (!(i % 8)) sc[i / 8] = s;
    }
    __syncthreads();
    if (row >= M) return;
    float z = 0;
#pragma unroll 4
    for (int k = l; k < K; k += 32) {
        const int j = index_of<K, Pair, Hot>(row, k);
        const I lo = w[j], hi = w[j + S];
        const float dw = __half2float(reinterpret_cast<const __half*>(w + 2 * S)[j]);
        z = update(lo, hi, dw, a[2 * k], a[2 * k + 1], sc[k], z);
    }
    z = leader_sum<packed>(z);
    if (!l && token < n) y[token * M + row] = z;
}

// Independent packing by wave and lane, once outside the measured path.
template<int K>
__global__ void synth(I* stock, I* pair, float* x, int S) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int row = i / K, k = i % K;
    const int j = ((row / 2) * (K / 32) + k / 32) * 64 + (row % 2) * 32 + k % 32;
    unsigned u = (i + 1u) * 2654435761u;
    if (i < K * 32) x[i] = float(int(u >> 16) - 32768) / 32768.f;
    for (int p = 0; p < 2; ++p) {
        I v;
        for (int t = 0; t < 4; ++t) {
            u ^= u << 13; u ^= u >> 17; u ^= u << 5;
            v[t] = int(u);
        }
        stock[p * S + i] = pair[p * S + j] = v;
    }
    const __half d = __float2half(float(1 + (u & 1023)) / 131072.f);
    reinterpret_cast<__half*>(stock + 2 * S)[i] = d;
    reinterpret_cast<__half*>(pair + 2 * S)[j] = d;
}

template<int K, int W, int P, bool Pair, bool Hot>
void launch(const I* w, const float* x, float* y, int M) {
    const auto* v = reinterpret_cast<const F*>(x);
    if constexpr (!P) {
        probe_panel<K,W,Pair,Hot><<<M/(2*W),64*W>>>(w,v,y,M,1);
    } else if constexpr (!Pair && !Hot) {
        prefetch<K,W,P,Up><<<M/(2*W),64*W>>>(w,v,y,M);
    } else {
        probe_prefetch<K,W,P,Up,Pair,Hot><<<M/(2*W),64*W>>>(w,v,y,M);
    }
}

template<int K, int W, int P, int M>
void run(const char* name) {
    constexpr int S = M*K, bytes = 34*S, rounds = 10, reps = 64;
    static_assert(M % (2*W) == 0 && S % 256 == 0);
    I* w[2]; float *x, *y;
    for (auto& p : w) HIP_OK(hipMalloc(&p, bytes));
    HIP_OK(hipMalloc(&x, K*32*sizeof(float)));
    HIP_OK(hipMalloc(&y, M*sizeof(float)));
    synth<K><<<S/256,256>>>(w[0],w[1],x,S);
    HIP_OK(hipGetLastError());
    hipEvent_t start, stop;
    HIP_OK(hipEventCreate(&start));
    HIP_OK(hipEventCreate(&stop));
    std::vector<float> ref(M), got(M);
    using Fn = void (*)(const I*, const float*, float*, int);
    const Fn fn[2][2] = {{launch<K,W,P,false,false>, launch<K,W,P,true,false>},
                         {launch<K,W,P,false,true>,  launch<K,W,P,true,true>}};
    for (int hot = 0; hot < 2; ++hot) {
        for (int b = 0; b < 2; ++b) {
            HIP_OK(hipMemset(y, 0xff, M*sizeof(float)));
            fn[hot][b](w[b],x,y,M);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpy(got.data(),y,M*sizeof(float),hipMemcpyDeviceToHost));
            if (!hot && !b) ref = got;
            for (int i = 0; i < M; ++i) {
                const float expected = ref[hot ? i%64 : i];
                if (!std::isfinite(got[i]) || std::memcmp(&got[i], &expected, sizeof(float))) {
                    std::fprintf(stderr,"%s hot=%d pair=%d row=%d expected=%a got=%a\n",
                                 name,hot,b,i,expected,got[i]);
                    std::exit(1);
                }
            }
        }
        double us[2] = {};
        for (int r = -2; r < rounds; ++r) {
            for (int a = 0; a < 2; ++a) {
                const int b = a ^ (r & 1);
                HIP_OK(hipEventRecord(start));
                for (int i = 0; i < reps; ++i) fn[hot][b](w[b],x,y,M);
                HIP_OK(hipGetLastError());
                HIP_OK(hipEventRecord(stop));
                HIP_OK(hipEventSynchronize(stop));
                float ms;
                HIP_OK(hipEventElapsedTime(&ms,start,stop));
                if (r >= 0) us[b] += ms * 1000. / (rounds * reps);
            }
        }
        std::printf("%s K=%d M=%d W=%d P=%d %s exact=%d groups=%dx%d stock_us=%.3f pair_us=%.3f "
                    "stock_logical_GBs=%.2f pair_logical_GBs=%.2f speedup=%.4f\n",
                    name,K,M,W,P,hot ? "reuse64" : "full",M,rounds,reps,us[0],us[1],
                    bytes/(1000*us[0]),bytes/(1000*us[1]),us[0]/us[1]);
    }
    HIP_OK(hipEventDestroy(start));
    HIP_OK(hipEventDestroy(stop));
    for (auto p : w) HIP_OK(hipFree(p));
    HIP_OK(hipFree(x));
    HIP_OK(hipFree(y));
}
} // namespace

int main() {
    run<96,4,3,4096>("shared_up");
    run<96,8,3,12288>("dense_up");
    run<96,8,0,9216>("gdp_k_panel");
    run<384,16,0,3072>("dense_down");
}
