#include "moe.hpp"
#include <type_traits>
#include <cstdlib>
#include <algorithm>
#include <cstring>

namespace agnes {
namespace {
using U = uint32_t;
using I4 = int __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));

// One CTA per input vector. Each thread owns consecutive channels, so the
// low-order butterflies are local and even H512 never crosses a wave.
template<bool Down, int Rotation>
__global__ void encode(const F4* x, const F4* multiplier, const int* routes,
                       int* packed, float* scale, bool nibble, U* reset=nullptr) {
    constexpr int Width = Down ? FF : H, Vals = Down ? 4 : 8;
    constexpr int Threads = Width / Vals, Waves = (Threads + 63) / 64;
    const int t = threadIdx.x, b = blockIdx.x;
    if constexpr(!Down) if(reset) for(int j=0;j<3;j++) reset[t+Threads*j]=0;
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
    U saved=0;
#pragma unroll
    for (int i = 0; i < Vals / 4; ++i) {
        U word = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float z = v[4*i+k] * inv;
            asm("" : "+v"(z)); // round the product before ties-to-even
            word |= (U(__float_as_int(z + 12582912.f)) & 255) << (8*k);
        }
        if (!nibble) packed[b * (Width / 4) + base + i] = word;
        else {
            // Exact A8 decomposition, no A4 clipping. Pair two quartets
            // into signed low/high SDOT8 words at EVEN/ODD slots.
            int k=b*(Width/4)+base+i;
            U a=word, other=0;
            if constexpr(Down) other=__shfl_xor(word,1,64);
            else {
                if(!i) { saved=word; continue; }
                other=saved;
            }
            if(k&1) {
                constexpr U lo=0x0f0f0f0fu, hi=~lo;
                packed[k-1]=((other&lo)|((a&lo)<<4))^0x88888888u;
                packed[k]=((other>>4)&lo)|(a&hi);
            }
        }
    }
}

// Groups may be issued in any order: every route owns a separate output,
// and only mix() adds across routes, in the original top-k order.
constexpr int Experts = 512, Tile = 4, Slots = MAX_BATCH * K;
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

enum Mode { PostDot, RegisterDot, Nibble };
__device__ __forceinline__ int dot8(U a, U b) {
    int z=0;
    asm("v_dot8_i32_i4 %0, %1, %2, %0" : "+v"(z) : "v"(a),"v"(b));
    return z;
}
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
            if constexpr (M==Nibble) {
                U q=(lo>>4)|hi;
                int low=dot8(q,a[i][j/2][(2*j)%4]);
                int high=dot8(q,a[i][j/2][(2*j)%4+1]);
                // x=16*hi+lo+8 per activation. The constant correction
                // depends only on the group, not on the token.
                sum[i]+=(low + 8*(2*high + dot8(q,0x11111111u)))*(1<<s);
                continue;
            }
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
template<bool Down, Mode M, int T,bool Unrolled=false>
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
        constexpr int Unroll = T == 1 || Unrolled ? 5 : 1;
#pragma unroll Unroll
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

__global__ void mix(const float* scores, const float* y, float* out) {
    const int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    float sum = 0;
#pragma unroll
    for (int i = 0; i < K; ++i) sum = fmaf(scores[t*K+i], y[(t*K+i)*H+j], sum);
    out[t*H+j] = sum;
}

template<bool Down>
void stage(Run r, Bank bank, const float* x, const int* routes, Groups* groups,
           int* a, float* scales, float* y, Mode variant, int width,bool tune) {
    auto encode_as = [&](auto rotation) {
        encode<Down, decltype(rotation)::value><<<Down ? r.n*K : r.n, Down ? 160 : 320, 0, r.stream>>>(
            reinterpret_cast<const F4*>(x), reinterpret_cast<const F4*>(bank.transform), routes, a, scales, variant==Nibble);
    };
    if (bank.rotation == 1) encode_as(std::integral_constant<int,1>{});
    else if (bank.rotation == 128) encode_as(std::integral_constant<int,128>{});
    else if constexpr (!Down) {
        if (bank.rotation != 512) throw std::invalid_argument("invalid GU rotation");
        encode_as(std::integral_constant<int,512>{});
    } else throw std::invalid_argument("invalid down rotation");
    check(hipGetLastError());
    auto launch = [&](auto count, auto mode) {
        constexpr int T = decltype(count)::value;
        // An upper bound, not an actual group count. For short windows
        // at most one CTA per route is necessary even if no IDs coincide.
        int slots=r.n*K, limit=(slots+Experts*(T-1))/T;
        dim3 grid(Down ? H/32 : (2*FF)/8, std::min(slots,limit));
        if constexpr (T>1 && decltype(mode)::value!=Nibble) {
            if(tune) {
                project<Down,decltype(mode)::value,T,true><<<grid,128,0,r.stream>>>(
                    bank,reinterpret_cast<const I4*>(a),scales,routes,groups,y);
                return;
            }
        }
        project<Down, decltype(mode)::value, T><<<grid, 128, 0, r.stream>>>(
            bank, reinterpret_cast<const I4*>(a), scales, routes, groups, y);
    };
    auto dispatch = [&](auto mode) {
        if (width==2) launch(std::integral_constant<int,2>{}, mode);
        else if (groups) launch(std::integral_constant<int,Tile>{}, mode);
        else launch(std::integral_constant<int,1>{}, mode);
    };
    if (variant==RegisterDot) dispatch(std::integral_constant<Mode,RegisterDot>{});
    else if (variant==Nibble) dispatch(std::integral_constant<Mode,Nibble>{});
    else dispatch(std::integral_constant<Mode,PostDot>{});
    check(hipGetLastError());
}
constexpr int GuTiles = 2*FF/4, DownTiles = H/16;      // waves per expert
constexpr int GuWaves = K*GuTiles, DownWaves = K*DownTiles;
constexpr int FlowWords = 960, Mixed = 704;            // padded, zeroed during GU encoding
static_assert(H == 2560 && FF == 640 && K == 10);
static_assert(Mixed + DownTiles <= FlowWords);
__device__ __forceinline__ U* gate_left(U* f, int slot) { return f + 64*(slot+1); }


// Every lane releases its stores; lane 0 counts for the whole wave.
__device__ __forceinline__ bool last_arrival(U* counter, U total) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    U old = 0;
    if (!threadIdx.x)
        old = __scoped_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
    old = __builtin_amdgcn_readfirstlane(old);
    if (old != total - 1) return false;
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    return true;
}

struct Stripes { U p[5][4], state[5]; };

template<bool Down>
__device__ __forceinline__ Stripes fetch(const Bank& bank, int expert, int row, int lane, int extra) {
    constexpr int Rows = Down ? H : 2*FF, Blocks = (Down ? FF : H)/32, Lanes = Blocks/5;
    Stripes w;
#pragma unroll
    for (int s = 0; s < 5; ++s) {
        const int q = (expert*Rows + row)*Blocks + lane + s*Lanes;
        w.p[s][0] = bank.p0[q];
        w.p[s][1] = bank.p1[q];
        w.p[s][2] = bank.p2[q];
        w.state[s] = bank.state[q];
    }
    if (extra >= 0) {
#pragma unroll
        for (int s = 0; s < 5; ++s)
            w.p[s][3] = bank.p3[(extra*Rows + row)*Blocks + lane + s*Lanes];
    }
    return w;
}

template<bool Down, bool Four>
__device__ __forceinline__ int dot_stripes(const Stripes& w, const I4* act, int lane) {
    constexpr int Lanes = (Down ? FF : H)/32/5;
    int sum[1] = {};
#pragma unroll
    for (int s = 0; s < 5; ++s) {
        Codes c;
        if constexpr (Four) c = unpack4(w.p[s][0], w.p[s][1], w.p[s][2], w.p[s][3]);
        else c = unpack(w.p[s][0], w.p[s][1], w.p[s][2]);
        const int k = lane + s*Lanes;
        I4 input[1][2];
        input[0][0] = act[2*k];
        input[0][1] = act[2*k+1];
        accumulate<PostDot, Four>(c, w.state[s], input, sum);
    }
    return sum[0];
}

template<bool Down>
__device__ __forceinline__ int row_dot(const Stripes& w, const I4* act, int lane, int extra) {
    int z;
    if (extra >= 0) z = dot_stripes<Down, true>(w, act, lane);
    else z = dot_stripes<Down, false>(w, act, lane);
    z += __builtin_amdgcn_mov_dpp(z, 0xb1, 15, 15, false);
    z += __builtin_amdgcn_mov_dpp(z, 0x4e, 15, 15, false);
    if constexpr (!Down) {
        z += __builtin_amdgcn_mov_dpp(z, 0x141, 15, 15, false);
        z += __builtin_amdgcn_mov_dpp(z, 0x140, 15, 15, false);
    }
    return z;
}

// encode<true> on one wave: lane t owns channels 2t,2t+1 of five H128 blocks.
// Butterfly stride order (1,2,4,...,64) and lo-hi orientation are unchanged.
template<int Rotation>
__device__ __forceinline__ void encode_gate(const float* hidden, const float* multiplier,
                                            uint16_t* packed, float* scale) {
    const int t = threadIdx.x;
    float v[5][2];
#pragma unroll
    for (int b = 0; b < 5; ++b) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int c = b*128 + 2*t + k;
            float a = hidden[c];
            const float up = hidden[c + FF];
            a = (a / (1.f + expf(-a))) * up;
            v[b][k] = a * multiplier[c];
        }
    }
    if constexpr (Rotation == 128) {
#pragma unroll
        for (int b = 0; b < 5; ++b) {
            float lo = v[b][0], hi = v[b][1];
            v[b][0] = lo + hi;
            v[b][1] = lo - hi;
        }
#pragma unroll
        for (int d = 1; d < 64; d *= 2) {
#pragma unroll
            for (int i = 0; i < 10; ++i) {
                float& value = v[i/2][i%2];
                const float other = __shfl_xor(value, d, 64);
                value = (t & d) ? other - value : value + other;
            }
        }
    }
    constexpr float norm = Rotation == 128 ? 0.08838834764831845f : 1.f;
    float peak = 0;
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        v[i/2][i%2] *= norm;
        peak = fmaxf(peak, fabsf(v[i/2][i%2]));
    }
#pragma unroll
    for (int d = 32; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 64));
    if (!t) *scale = peak / 127.f;
    const float inv = peak > 0 ? 127.f / peak : 0.f;
#pragma unroll
    for (int b = 0; b < 5; ++b) {
        U half = 0;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            float z = v[b][k] * inv;
            asm("" : "+v"(z));
            half |= (U(__float_as_int(z + 12582912.f)) & 255) << (8*k);
        }
        packed[b*64 + t] = uint16_t(half);
    }
}

template<int Rotation>
__global__ void __launch_bounds__(64) route_flow(Bank gu, Bank down, const I4* input,
        const float* input_scale, const int* routes, const float* scores, float* hidden,
        int* act, float* scale, float* y, float* out, U* flow, int first) {
    const int t = threadIdx.x;
    int id = first + blockIdx.x;
    if (id < GuWaves) {
        const int slot = id / GuTiles, row = (id % GuTiles)*4 + t/16, lane = t%16;
        const int e = __builtin_amdgcn_readfirstlane(routes[slot]);
        const int extra = gu.slot ? __builtin_amdgcn_readfirstlane(gu.slot[e]) : -1;
        const Stripes w = fetch<false>(gu, e, row, lane, extra);
        const float ws = __uint_as_float(U(gu.scale[e*2*FF + row]) << 16);
        const int z = row_dot<false>(w, input, lane, extra);
        if (!lane) hidden[slot*2*FF + row] = float(z) * (ws * input_scale[0]);
        if (!last_arrival(gate_left(flow, slot), GuTiles)) return;
        encode_gate<Rotation>(hidden + slot*2*FF, down.transform + e*FF,
                              reinterpret_cast<uint16_t*>(act + slot*(FF/4)), scale + slot);
        return;
    }
    id -= GuWaves;
    const int slot = id / DownTiles, tile = id % DownTiles;
    const int row = tile*16 + t/4, lane = t%4;
    const int e = __builtin_amdgcn_readfirstlane(routes[slot]);
    const int extra = down.slot ? __builtin_amdgcn_readfirstlane(down.slot[e]) : -1;
    // A separate launch guarantees visibility; no device-side spin.
    const Stripes w = fetch<true>(down, e, row, lane, extra);
    const float ws = __uint_as_float(U(down.scale[e*H + row]) << 16);
    const int z = row_dot<true>(w, reinterpret_cast<const I4*>(act) + slot*(FF/16), lane, extra);
    if (!lane) y[slot*H + row] = float(z) * (ws * scale[slot]);
    if (!last_arrival(flow + Mixed + tile, K)) return;
    if (!lane) {
        float sum = 0;
#pragma unroll
        for (int i = 0; i < K; ++i) sum = fmaf(scores[i], y[i*H + row], sum);
        out[row] = sum;
    }
}

void routed_flow(Run r, Bank gu, Bank down, const float* x, const int* routes,
                 const float* scores, float* out) {
    // GU and down activations are live together: no buffer reuse here.
    int* input = r.tmp.take<int>(H/4);
    float* input_scale = r.tmp.take<float>(1);
    int* act = r.tmp.take<int>(K*FF/4);
    float* scale = r.tmp.take<float>(K);
    float* hidden = r.tmp.take<float>(K*2*FF);
    float* y = r.tmp.take<float>(K*H);
    U* flow = r.tmp.take<U>(FlowWords);
    auto begin = [&](auto rotation) {
        encode<false, decltype(rotation)::value><<<1, 320, 0, r.stream>>>(
            reinterpret_cast<const F4*>(x), reinterpret_cast<const F4*>(gu.transform),
            routes, input, input_scale, false, flow);
    };
    if (gu.rotation == 1) begin(std::integral_constant<int,1>{});
    else if (gu.rotation == 128) begin(std::integral_constant<int,128>{});
    else if (gu.rotation == 512) begin(std::integral_constant<int,512>{});
    else throw std::invalid_argument("invalid GU rotation");
    check(hipGetLastError());
    auto run = [&](auto rotation) {
        auto launch = [&](int first, int count) {
            route_flow<decltype(rotation)::value><<<count, 64, 0, r.stream>>>(
                gu, down, reinterpret_cast<const I4*>(input), input_scale, routes, scores,
                hidden, act, scale, y, out, flow, first);
            check(hipGetLastError());
        };
        launch(0, GuWaves);
        launch(GuWaves, DownWaves);
    };
    if (down.rotation == 1) run(std::integral_constant<int,1>{});
    else if (down.rotation == 128) run(std::integral_constant<int,128>{});
    else throw std::invalid_argument("invalid down rotation");
}

} // namespace

void routed(Run r, Bank gu, Bank down, const float* x, const int* routes, const float* scores, float* out) {
    if (r.n < 1 || r.n > MAX_BATCH) throw std::invalid_argument("invalid MoE batch");
    const char* mode = std::getenv("AGNES_MOE");
    Mode reg=PostDot;
    if (mode && !std::strcmp(mode, "register")) reg=RegisterDot;
    else if (mode && !std::strcmp(mode, "sdot8")) reg=Nibble;
    else if (mode && std::strcmp(mode, "postdot")) throw std::invalid_argument("AGNES_MOE: postdot, register or sdot8");
    if(reg==Nibble && (gu.slot || down.slot)) throw std::invalid_argument("SDOT8 needs uniform U3");
    if(reg==PostDot && r.n==1 && std::getenv("AGNES_CHAIN"))
        return routed_flow(r,gu,down,x,routes,scores,out);
    const int slots = r.n*K;
    Groups* groups = nullptr;
    int width=r.n>=96 ? Tile : (r.n>1 && std::getenv("AGNES_PAIRS") ? 2 : 1);
    bool tune=false;
    if(r.n>=32) if(auto* k=std::getenv("AGNES_TILE")) {
        width=std::atoi(k);
        if(width!=1 && width!=2 && width!=4) throw std::invalid_argument("tile");
        tune=k[1]=='u';
        if(k[1]=='r' || (tune && k[2]=='r')) reg=RegisterDot;
    }
    if (width>1) {
        groups = r.tmp.take<Groups>(1);
        check(hipMemsetAsync(groups, 0, offsetof(Groups, key), r.stream));
        if (width==2) group_routes<2><<<(slots+255)/256, 256, 0, r.stream>>>(groups,routes,slots);
        else group_routes<Tile><<<(slots+255)/256, 256, 0, r.stream>>>(groups,routes,slots);
        check(hipGetLastError());
    }
    // Reuse activation storage on the same stream. Peak < 45 MiB at n=256.
    int* a = r.tmp.take<int>(slots*FF/4);
    float* scales = r.tmp.take(slots);
    float* hidden = r.tmp.take(slots*2*FF);
    float* result = r.tmp.take(slots*H);
    stage<false>(r, gu, x, routes, groups, a, scales, hidden, reg,width,tune);
    stage<true>(r, down, hidden, routes, groups, a, scales, result, reg,width,tune);
    mix<<<dim3(H/256,r.n), 256, 0, r.stream>>>(scores, result, out);
    check(hipGetLastError());
}
} // namespace agnes
