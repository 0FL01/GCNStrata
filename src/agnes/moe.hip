#include "moe.hpp"
#include <type_traits>
#include <algorithm>

namespace agnes {
namespace {
using U = uint32_t;
using I4 = int __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));

// One CTA per input vector. Each thread owns consecutive channels, so the
// low-order butterflies are local and even H512 never crosses a wave.
template<bool Down, int Rotation>
__global__ void encode(const F4* x, const F4* multiplier, const int* routes,
                       int* packed, float* scale) {
    constexpr int Width = Down ? FF : H, Vals = Down ? 4 : 8;
    constexpr int Threads = Width / Vals, Waves = (Threads + 63) / 64;
    const int t = threadIdx.x, b = blockIdx.x;
    const int base = t * Vals / 4;
    const int offset = Down ? routes[b] * (FF / 4) : 0;
    float v[Vals];
#pragma unroll
    for (int i = 0; i < Vals / 4; ++i) {
        const int j = b * ((Down ? 2 : 1) * Width / 4) + base + i;
        F4 a = x[j];
        if constexpr (Down) {
            F4 up = x[j + FF / 4];
#pragma unroll
            for (int k = 0; k < 4; ++k) a[k] = (a[k] / (1.f + expf(-a[k]))) * up[k];
        }
        F4 m = multiplier[base + i + offset];
#pragma unroll
        for (int k = 0; k < 4; ++k) v[i * 4 + k] = a[k] * m[k];
    }
    if constexpr (Rotation > 1) {
#pragma unroll
        for (int d = 1; d < Vals; d *= 2) {
#pragma unroll
            for (int k = 0; k < Vals; ++k) if (!(k & d)) {
                float lo = v[k], hi = v[k + d];
                v[k] = lo + hi;
                v[k + d] = lo - hi;
            }
        }
#pragma unroll
        for (int d = 1; d < Rotation / Vals; d *= 2) {
#pragma unroll
            for (int k = 0; k < Vals; ++k) {
                float other = __shfl_xor(v[k], d, 64);
                v[k] = (t & d) ? other - v[k] : v[k] + other;
            }
        }
    }
    constexpr float norm = Rotation == 512 ? 0.04419417382415922f :
                           Rotation == 128 ? 0.08838834764831845f : 1.f;
    float peak = 0;
#pragma unroll
    for (int k = 0; k < Vals; ++k) {
        v[k] *= norm;
        peak = fmaxf(peak, fabsf(v[k]));
    }
    // Down has 160 threads; its final half-wave must not read inactive lanes.
    constexpr int Group = Down ? 32 : 64;
    __shared__ float maxima[Down ? Threads / 32 : Waves];
#pragma unroll
    for (int d = Group / 2; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 64));
    if (!(t % Group)) maxima[t / Group] = peak;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Threads / Group; ++i) peak = fmaxf(peak, maxima[i]);
    if (!t) scale[b] = peak / 127.f;
    const float inv = peak > 0 ? 127.f / peak : 0.f;
#pragma unroll
    for (int i = 0; i < Vals / 4; ++i) {
        U word = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float z = v[4*i+k] * inv;
            asm("" : "+v"(z)); // round the product before ties-to-even
            word |= (U(__float_as_int(z + 12582912.f)) & 255) << (8*k);
        }
        packed[b * (Width / 4) + base + i] = word;
    }
}

// Groups may be issued in any order: every route owns a separate output,
// and only mix() adds across routes, in the original top-k order.
constexpr int Experts = 512, Tile = 2, Slots = MAX_BATCH * K;
struct Groups {
    int count, size[Experts];
    int key[Slots];
    int slot[Experts][Slots]; // also tolerate duplicate expert ids per token
};
template<int Width>
__global__ void group_routes(Groups* g, const int* routes, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int e = routes[i], j = atomicAdd(g->size + e, 1);
    g->slot[e][j] = i;
    if (!(j % Width)) g->key[atomicAdd(&g->count, 1)] = j * Experts + e;
}

// Base q in the high three bits of each signed byte. q6 and q7 each
// take two low bits from one plane and one high bit from plane 2.
struct Codes { U q[8]; };
__device__ __forceinline__ Codes unpack(U a, U b, U c) {
    constexpr U top = 0xe0e0e0e0u, low = 0x60606060u, high = 0x80808080u;
    return {{a & top, (a << 3) & top, b & top, (b << 3) & top,
             c & top, (c << 3) & top, ((a << 5) & low) | ((c << 7) & high),
             ((b << 5) & low) | ((c << 6) & high)}};
}

__device__ __forceinline__ Codes unpack4(U a,U b,U c,U d) {
    constexpr U top=0xf0f0f0f0u;
    return {{a&top,(a<<4)&top,b&top,(b<<4)&top,c&top,(c<<4)&top,d&top,(d<<4)&top}};
}

// Register path: sign-extend after a byte-local shift of 1-s. At least
// three bits start clear; the mask removes all inter-byte bleed.
__device__ __forceinline__ U operand8(U q, int s) {
    return ((q >> (1-s)) & 0xfcfcfcfcu) | (q & 0x80808080u);
}

enum Mode { PostDot, RegisterDot };
template<Mode M, bool Four,int T>
__device__ __forceinline__ void accumulate(Codes w, U state, const I4 (&a)[T][2], int (&sum)[T]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        U append = ((state >> (2*j)) & 1) * (Four?0x08080808u:0x10101010u);
        int s = (state >> (2*j+1)) & 1;
        U lo = w.q[2*j] | append, hi = w.q[2*j+1] | append;
        if constexpr (M==RegisterDot) {
            lo = operand8(lo, s);
            hi = operand8(hi, s);
        }
#pragma unroll
        for (int i = 0; i < T; ++i) {
            // Post-dot operands are (2*q+a) times 16 (SQ3) or 8 (SQ4).
            // The final shift is exact even for negative dots.
            int z = __builtin_amdgcn_sdot4(lo, a[i][j/2][(2*j)%4], M==RegisterDot ? sum[i] : 0, false);
            z = __builtin_amdgcn_sdot4(hi, a[i][j/2][(2*j)%4+1], z, false);
            if constexpr (M==RegisterDot) sum[i] = z;
            else sum[i] += z >> ((Four?3:4)-s);
        }
    }
}

// Five stripes per row in either projection. A wave computes four GU or
// sixteen down rows. DPP reductions stay inside one 16-lane hardware row.
template<bool Down, Mode M, int T>
__global__ void __launch_bounds__(128) project(Bank bank, const I4* act, const float* scale,
        const int* routes, const Groups* groups, float* y) {
    constexpr int Rows = Down ? H : 2*FF, Blocks = (Down ? FF : H) / 32;
    constexpr int Lanes = Blocks / 5;
    int slot[T], expert, valid = 1;
    if constexpr (T == 1) {
        slot[0] = blockIdx.y;
        expert = routes[slot[0]];
    } else {
        if (int(blockIdx.y) >= groups->count) return;
        const int key = groups->key[blockIdx.y];
        expert = key % Experts;
        const int start = key / Experts;
        valid = groups->size[expert] - start;
#pragma unroll
        for (int i = 0; i < T; ++i) slot[i] = groups->slot[expert][start + (i < valid ? i : 0)];
    }
    const int row = blockIdx.x * (128/Lanes) + threadIdx.x / Lanes;
    const int lane = threadIdx.x % Lanes, r = expert * Rows + row;
    int sum[T] = {};
    int extra=bank.slot?bank.slot[expert]:-1;
    auto compute=[&](auto mode) {
        constexpr bool four=decltype(mode)::value;
#pragma unroll
        for(int k=lane;k<Blocks;k+=Lanes) {
            int p=r*Blocks+k;
            U a=bank.p0[p],b=bank.p1[p],c=bank.p2[p];
            Codes w;
            if constexpr(four) w=unpack4(a,b,c,bank.p3[(extra*Rows+row)*Blocks+k]);
            else w=unpack(a,b,c);
            U state=bank.state[p];
            I4 input[T][2];
#pragma unroll
            for(int i=0;i<T;++i) {
                int off=(Down?slot[i]:slot[i]/K)*Blocks+k;
                input[i][0]=act[2*off];
                input[i][1]=act[2*off+1];
            }
            accumulate<M,four>(w,state,input,sum);
        }
    };
    if(extra>=0) compute(std::true_type{});
    else compute(std::false_type{});
    const float ws = __uint_as_float(U(bank.scale[r]) << 16);
#pragma unroll
    for (int i = 0; i < T; ++i) {
        int z = sum[i];
        z += __builtin_amdgcn_mov_dpp(z, 0xb1, 15, 15, false);
        z += __builtin_amdgcn_mov_dpp(z, 0x4e, 15, 15, false);
        if constexpr (Lanes == 16) {
            z += __builtin_amdgcn_mov_dpp(z, 0x141, 15, 15, false);
            z += __builtin_amdgcn_mov_dpp(z, 0x140, 15, 15, false);
        }
        // Largest register-path dot <= 2560*127*16*8 < 2^31.
        if constexpr (M==RegisterDot) z >>= extra>=0?2:3;
        if (!lane && i < valid) y[slot[i]*Rows + row] = float(z) * (ws * scale[Down ? slot[i] : slot[i]/K]);
    }
}

// Calls f with the exact tile width; n is uniform across the workgroup.
template<int V, int T, class F>
__device__ __forceinline__ void with_width(int n, F& f) {
    if constexpr (V < T) {
        if (n > V) { with_width<V+1,T>(n, f); return; }
    }
    f(std::integral_constant<int,V>{});
}

template<bool Down> struct Striped {
    static constexpr int Rows = Down ? H : 2*FF;
    static constexpr int Blocks = (Down ? FF : H) / 32;
    static constexpr int Stripes = 5, Lanes = Blocks / Stripes;
    static constexpr int WaveRows = 64 / Lanes;       // GU 4, down 16
    static constexpr int Chunks = Down ? 8 : 16;
    static constexpr int GroupRows = Chunks * WaveRows; // GU 64, down 128
    static constexpr int Grid = Rows / GroupRows;       // 20 for both
    static_assert(Blocks % Stripes == 0 && Rows % GroupRows == 0);
};

// One wave per stripe. Activations stay in VGPRs across all row chunks.
template<bool Down, int T>
__global__ void __launch_bounds__(320) project_striped(
        Bank bank, const I4* act, const float* scale,
        const Groups* groups, float* y) {
    using S = Striped<Down>;
    constexpr int Rows = S::Rows, Blocks = S::Blocks, Lanes = S::Lanes;
    constexpr int WaveRows = S::WaveRows, GroupRows = S::GroupRows;
    __shared__ int part[S::Stripes][GroupRows][T];

    if (int(blockIdx.y) >= groups->count) return; // whole group exits
    const int key = groups->key[blockIdx.y];
    const int expert = key % Experts, start = key / Experts;
    const int left = groups->size[expert] - start;
    const int valid = left < T ? left : T;
    const int extra = bank.slot ? bank.slot[expert] : -1;

    const int t = threadIdx.x, stripe = t / 64, wt = t % 64;
    const int lane = wt % Lanes, wave_row = wt / Lanes;
    const int k = stripe * Lanes + lane;
    const int base = blockIdx.x * GroupRows;

    auto compute = [&](auto width, auto mode) {
        constexpr int V = decltype(width)::value;
        constexpr bool four = decltype(mode)::value;
        I4 input[V][2];
#pragma unroll
        for (int i = 0; i < V; ++i) {
            const int s = groups->slot[expert][start + i];
            const int off = (Down ? s : s / K) * Blocks + k;
            input[i][0] = act[2*off];
            input[i][1] = act[2*off + 1];
        }
#pragma clang loop unroll(disable)
        for (int c = 0; c < S::Chunks; ++c) {
            const int local = c * WaveRows + wave_row, row = base + local;
            const int p = (expert * Rows + row) * Blocks + k;
            const U a = bank.p0[p], b = bank.p1[p], d = bank.p2[p];
            const U state = bank.state[p];
            Codes w;
            if constexpr (four)
                w = unpack4(a, b, d, bank.p3[(extra * Rows + row) * Blocks + k]);
            else
                w = unpack(a, b, d);
            int sum[V] = {};
            accumulate<RegisterDot, four>(w, state, input, sum);
#pragma unroll
            for (int i = 0; i < V; ++i) {
                int z = sum[i];
                z += __builtin_amdgcn_mov_dpp(z, 0xb1, 15, 15, false);
                z += __builtin_amdgcn_mov_dpp(z, 0x4e, 15, 15, false);
                if constexpr (Lanes == 16) {
                    z += __builtin_amdgcn_mov_dpp(z, 0x141, 15, 15, false);
                    z += __builtin_amdgcn_mov_dpp(z, 0x140, 15, 15, false);
                }
                if (!lane) part[stripe][local][i] = z;
            }
        }
    };
    auto sq4 = [&](auto width) { compute(width, std::true_type{}); };
    auto sq3 = [&](auto width) { compute(width, std::false_type{}); };
    if (extra >= 0) with_width<1,T>(valid, sq4);
    else            with_width<1,T>(valid, sq3);

    __syncthreads();
    if (t >= GroupRows) return;
    const int row = base + t;
    const float ws = __uint_as_float(U(bank.scale[expert * Rows + row]) << 16);
#pragma unroll
    for (int i = 0; i < T; ++i) if (i < valid) {
        int z = 0;
#pragma unroll
        for (int q = 0; q < S::Stripes; ++q) z += part[q][t][i];
        z >>= extra >= 0 ? 2 : 3;
        const int s = groups->slot[expert][start + i];
        y[s * Rows + row] = float(z) * (ws * scale[Down ? s : s / K]);
    }
}

__global__ void mix(const float* scores, const float* y, float* out) {
    const int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    float sum = 0;
#pragma unroll
    for (int i = 0; i < K; ++i) sum = fmaf(scores[t*K+i], y[(t*K+i)*H+j], sum);
    out[t*H+j] = sum;
}

template<bool Down>
void stage(Run r, Bank bank, const float* x, const int* routes, Groups* groups,
           int* a, float* scales, float* y, int plan) {
    auto encode_as = [&](auto rotation) {
        encode<Down, decltype(rotation)::value><<<Down ? r.n*K : r.n, Down ? 160 : 320, 0, r.stream>>>(
            reinterpret_cast<const F4*>(x), reinterpret_cast<const F4*>(bank.transform), routes, a, scales);
    };
    if (bank.rotation == 1) encode_as(std::integral_constant<int,1>{});
    else if (bank.rotation == 128) encode_as(std::integral_constant<int,128>{});
    else if constexpr (!Down) {
        if (bank.rotation != 512) throw std::invalid_argument("invalid GU rotation");
        encode_as(std::integral_constant<int,512>{});
    } else throw std::invalid_argument("invalid down rotation");
    check(hipGetLastError());
    const int slots=r.n*K;
    if(groups && (plan==2 || plan==4)) {
        dim3 grid(Striped<Down>::Grid,std::min(slots,(slots+(plan-1)*Experts)/plan));
        if(plan==4) project_striped<Down,4><<<grid,320,0,r.stream>>>(bank,reinterpret_cast<const I4*>(a),scales,groups,y);
        else project_striped<Down,2><<<grid,320,0,r.stream>>>(bank,reinterpret_cast<const I4*>(a),scales,groups,y);
    } else if(groups) {
        dim3 grid(Down?H/32:(2*FF)/8,std::min(slots,(slots+Experts)/2));
        project<Down,RegisterDot,2><<<grid,128,0,r.stream>>>(bank,reinterpret_cast<const I4*>(a),
                                                            scales,routes,groups,y);
    } else {
        dim3 grid(Down?H/32:(2*FF)/8,slots);
        project<Down,PostDot,1><<<grid,128,0,r.stream>>>(bank,reinterpret_cast<const I4*>(a),
                                                        scales,routes,nullptr,y);
    }
    check(hipGetLastError());
}
} // namespace

void routed_probe(Run r, Bank gu, Bank down, const float* x, const int* routes, const float* scores, float* out,int plan) {
    if (r.n < 1 || r.n > MAX_BATCH) throw std::invalid_argument("invalid MoE batch");
    const int slots=r.n*K;
    Groups* groups=nullptr;
    if(r.n>=96 && plan>=0) {
        groups = r.tmp.take<Groups>(1);
        check(hipMemsetAsync(groups, 0, offsetof(Groups, key), r.stream));
        if(plan==4) group_routes<4><<<(slots+255)/256,256,0,r.stream>>>(groups,routes,slots);
        else group_routes<Tile><<<(slots+255)/256, 256, 0, r.stream>>>(groups,routes,slots);
        check(hipGetLastError());
    }
    // Reuse activation storage on the same stream. Peak < 45 MiB at n=256.
    int* a = r.tmp.take<int>(slots*FF/4);
    float* scales = r.tmp.take(slots);
    float* hidden = r.tmp.take(slots*2*FF);
    float* result = r.tmp.take(slots*H);
    stage<false>(r, gu, x, routes, groups, a, scales, hidden,plan);
    stage<true>(r, down, hidden, routes, groups, a, scales, result,plan);
    mix<<<dim3(H/256,r.n), 256, 0, r.stream>>>(scores, result, out);
    check(hipGetLastError());
}
void routed(Run r, Bank gu, Bank down, const float* x, const int* routes, const float* scores, float* out) {
    routed_probe(r,gu,down,x,routes,scores,out,0);
}
} // namespace agnes
