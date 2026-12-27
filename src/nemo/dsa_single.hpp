#pragma once
// Included inside nemo::dsa_detail after dsa_mqa.hpp. Full sparse rows on MI50.
//
// attend_mqa and merge are shaped for prefill, where many rows keep every
// SIMD busy. For one row they are latency bound beside the expert route:
// 256 lone waves each run eight K gathers, the softmax and four dependent V
// gathers, then merge waits for 64 partials one after the other.
//
// Here the same tile and head group is split over four waves, every K/V
// request is issued before the first dot product, and all partials are
// requested before the first one is folded. Each FP32 chain keeps its terms,
// their order and its reduction tree, so the outputs must be bitwise those
// of attend_mqa + merge. The partial layout is private to this pair.
namespace single_attend {
constexpr int group = 4, rounds = tile/4, parts = top/tile;
constexpr int pitch = parts*heads*stride;
constexpr int data = heads*parts*dim; // floats ahead of the (peak, mass) pairs
static_assert(dim==256 && tile==32 && heads%group==0 && top%tile==0 && parts==64);
static_assert(data+2*heads*parts <= heads*parts*stride);
struct Head { float peak, mass; };
using Q4 = float __attribute__((ext_vector_type(4)));

// Four adjacent channels as stored; widen yields exactly the read_kv floats.
template<bool compressed> struct Raw;
template<> struct Raw<true> {
    unsigned word;
    __device__ __forceinline__ void load(const float* row, int channel) {
        __builtin_memcpy(&word, row+channel/4, sizeof(word));
    }
    // The binary16 patterns of read_kv, two E4M3 bytes at a time.
    __device__ __forceinline__ KV4 widen(float scale) const {
        using H2 = Element __attribute__((ext_vector_type(2)));
        const unsigned even = ((word & 0x007f007fu) << 7) | ((word & 0x00800080u) << 8);
        const unsigned odd = ((word & 0x7f007f00u) >> 1) | (word & 0x80008000u);
        H2 a, b;
        __builtin_memcpy(&a, &even, sizeof(a));
        __builtin_memcpy(&b, &odd, sizeof(b));
        const float s = 256.f*scale;
        KV4 out;
        out[0] = float(a[0])*s;
        out[1] = float(b[0])*s;
        out[2] = float(a[1])*s;
        out[3] = float(b[1])*s;
        return out;
    }
};
template<> struct Raw<false> {
    H4 half;
    __device__ __forceinline__ void load(const float* row, int channel) {
        half = load4(row+channel/2*pair_slots);
    }
    __device__ __forceinline__ KV4 widen(float) const { return __builtin_convertvector(half, KV4); }
};
template<bool compressed>
__device__ __forceinline__ float row_scale(const float* row, int channel) {
    if constexpr (compressed) return row[128+channel/128];
    else return 1.f;
}

// sum<16> for lane zero of each 16-lane row: XOR 8, then XOR 4, 2, 1 of the
// octet leader. The rotation by eight is XOR 8 on every lane.
__device__ __forceinline__ float sum_row_leader(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 15, 15, false));
    return sum_octet_leader(v);
}

// merge computes this product in its own basic block, so it is rounded
// before the wave sum. Never let the first addition contract it here.
__device__ __forceinline__ float rounded_product(float a, float b) {
#pragma clang fp contract(off)
    return a*b;
}

// One CTA per (four heads, 32 selected rows). Lanes keep their attend_mqa
// roles: lane/16 is the row residue mod 4, lane%16 the channel quad in 64.
//   K: wave w owns rounds w and w+4, all four 64-channel blocks.
//   V: wave w owns 64-channel block w, all eight rounds.
template<bool compressed, bool Batched = false>
__global__ __launch_bounds__(256) void gather(const float* __restrict__ q, const float* __restrict__ cache,
                                              const int* __restrict__ ids, float* __restrict__ out) {
    __shared__ Q4 panel[group*dim/4], score[tile], prob[tile];
    const int t = threadIdx.x, wave = t>>6, lane = t&63, g = lane>>4, quad = lane&15;
    const int h0 = blockIdx.x*group, part = blockIdx.y;
    if constexpr (Batched) {
        ids += blockIdx.z*top;
        q += blockIdx.z*heads*dim;
        out += blockIdx.z*pitch;
    }
    ids += part*tile;

    // Every global operand is requested before any payload is consumed.
    Q4 mine;
    __builtin_memcpy(&mine, q+h0*dim+4*t, sizeof(mine));
    int krow[2], vrow[rounds];
#pragma unroll
    for (int i=0; i<2; ++i) krow[i] = ids[4*(wave+4*i)+g];
#pragma unroll
    for (int r=0; r<rounds; ++r) vrow[r] = ids[4*r+g];
    Raw<compressed> kraw[2][4], vraw[rounds];
    float kscale[2][2], vscale[rounds];
    // K owners already fetch the first two consecutive scales. Read all four
    // and share V scales between waves through the existing query barrier.
    __shared__ float shared_v[Batched ? 2*tile : 1];
    Q4 all[2];
#pragma unroll
    for (int i=0; i<2; ++i) {
        const float* row = cache+krow[i]*row_slots<compressed>;
#pragma unroll
        for (int j=0; j<4; ++j) kraw[i][j].load(row, 4*quad+64*j);
        if constexpr (Batched) {
            static_assert(compressed && row_slots<true> == 132);
            __builtin_memcpy(&all[i],row+128,sizeof(Q4));
            kscale[i][0] = all[i][0];
            kscale[i][1] = all[i][1];
        } else {
#pragma unroll
            for (int j=0; j<2; ++j) kscale[i][j] = row_scale<compressed>(row, 128*j);
        }
    }
#pragma unroll
    for (int r=0; r<rounds; ++r) {
        const float* row = cache+vrow[r]*row_slots<compressed>;
        const int channel = dim+64*wave+4*quad;
        vraw[r].load(row, channel);
        if constexpr (!Batched) vscale[r] = row_scale<compressed>(row, channel);
    }
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (Batched) {
        if (!quad) {
#pragma unroll
            for (int i=0; i<2; ++i) {
                const int p = 4*(wave+4*i)+g;
                shared_v[p] = all[i][2];
                shared_v[tile+p] = all[i][3];
            }
        }
    }
    panel[t] = mine;
    __syncthreads();

    // Two rows per lane, 16 ordered channels per dot product.
    float dot[2][group] = {};
#pragma unroll
    for (int j=0; j<4; ++j) {
        // Prevent all four 16-register query panels from being live at once.
        int column = quad;
        if constexpr (Batched) {
            if (j) asm("" : "+v"(column) : "v"(dot[0][0]), "v"(dot[0][1]), "v"(dot[0][2]), "v"(dot[0][3]),
                                            "v"(dot[1][0]), "v"(dot[1][1]), "v"(dot[1][2]), "v"(dot[1][3]));
        }
        Q4 a[group];
#pragma unroll
        for (int h=0; h<group; ++h) a[h] = panel[h*(dim/4)+16*j+column];
#pragma unroll
        for (int i=0; i<2; ++i) {
            const KV4 k = kraw[i][j].widen(kscale[i][j/2]);
#pragma unroll
            for (int z=0; z<4; ++z) {
#pragma unroll
                for (int h=0; h<group; ++h) dot[i][h] += a[h][z]*k[z];
            }
        }
    }
#pragma unroll
    for (int i=0; i<2; ++i) {
        Q4 s;
#pragma unroll
        for (int h=0; h<group; ++h) s[h] = sum_row_leader(dot[i][h])*0.0625f;
        if (!quad) score[4*(wave+4*i)+g] = s;
    }
    __syncthreads();

    // Each exponential once per CTA: 32 lanes per head, two heads per wave.
    auto* head = reinterpret_cast<Head*>(out+data)+h0*parts+part;
    if (t<group*tile) {
        const int h = t/tile, i = (t%tile)*group+h;
        const float s = reinterpret_cast<const float*>(score)[i];
        float peak = fmaxf(-3.402823466e38f, s);
#pragma unroll
        for (int d=tile/2; d; d>>=1) peak = fmaxf(peak, __shfl_xor(peak,d,64));
        reinterpret_cast<float*>(prob)[i] = expf(s-peak);
        if (!(t%tile)) head[h*parts].peak = peak;
    }
    __syncthreads();
    // Eight ordered terms per residue, then residues (0+1)+(2+3).
    if (t<group*4) {
        const float* p = reinterpret_cast<const float*>(prob)+(t&3)*group+t/4;
        float mass = 0;
#pragma unroll
        for (int r=0; r<rounds; ++r) mass += p[4*r*group];
        mass += __shfl_xor(mass,1,64);
        mass += __shfl_xor(mass,2,64);
        if (!(t&3)) head[t/4*parts].mass = mass;
    }

    float acc[4*group] = {};
#pragma unroll
    for (int r=0; r<rounds; ++r) {
        const Q4 p = prob[4*r+g];
        if constexpr (Batched) vscale[r] = shared_v[(wave>>1)*tile+4*r+g];
        const KV4 v = vraw[r].widen(vscale[r]);
#pragma unroll
        for (int z=0; z<4; ++z) {
#pragma unroll
            for (int h=0; h<group; ++h) acc[4*h+z] += p[h]*v[z];
        }
    }
    // Same XOR 16, XOR 32 tree, scattered: each residue finishes one head.
    const bool b0 = g&1, b1 = g&2;
    float half[8], result[4];
#pragma unroll
    for (int i=0; i<8; ++i) {
        const float keep = b0 ? acc[i+8] : acc[i], send = b0 ? acc[i] : acc[i+8];
        half[i] = keep+__int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(send), (16<<10)|31));
    }
#pragma unroll
    for (int i=0; i<4; ++i) {
        const float keep = b1 ? half[i+4] : half[i], send = b1 ? half[i] : half[i+4];
        result[i] = keep+__shfl_xor(send,32,64);
    }
    const int h = h0+2*int(b0)+int(b1);
    __builtin_memcpy(out+(h*parts+part)*dim+64*wave+4*quad, result, sizeof(result));
}

// One CTA per head, one lane per channel: the ordered fold of merge, with a
// single round trip for all 64 partials (16 CTAs, so registers are cheap).
template<bool Batched>
__global__ __launch_bounds__(256) void fold(const float* __restrict__ in, float* __restrict__ out) {
    if constexpr (Batched) {
        in += blockIdx.y*pitch;
        out += blockIdx.y*heads*dim;
    }
    __shared__ Q4 scale[parts/4];
    __shared__ float denom;
    const int t = threadIdx.x, h = blockIdx.x;
    Head mine = {};
    if (t<parts) mine = reinterpret_cast<const Head*>(in+data)[h*parts+t];
    const float* src = in+h*parts*dim+t;
    float v[parts];
#pragma unroll
    for (int i=0; i<parts; ++i) v[i] = src[i*dim];
    __builtin_amdgcn_sched_barrier(0);
    if (t<parts) {
        float peak = mine.peak;
#pragma unroll
        for (int d=32; d; d>>=1) peak = fmaxf(peak, __shfl_xor(peak,d,64));
        const float p = expf(mine.peak-peak);
        reinterpret_cast<float*>(scale)[t] = p;
        const float mass = sum<64>(rounded_product(p, mine.mass));
        if (!t) denom = mass;
    }
    __syncthreads();
    float a = 0;
#pragma unroll
    for (int i=0; i<parts/4; ++i) {
        const Q4 p = scale[i];
#pragma unroll
        for (int j=0; j<4; ++j) a += p[j]*v[4*i+j];
    }
    out[h*dim+t] = a/denom;
}

// Decode-only: distribute the 64 waves over 64 CTAs instead of 16. Each
// wave pays for its own 512 B of headers, but owns a complete 64-channel
// stripe without LDS or a rendezvous. Lane i holds the scale of part i;
// the same lane accumulates channel i of the stripe, in original part order.
// A tied index score is NOT padding: all 64 parts contain real values.
__global__ __launch_bounds__(64) void fan(const float* __restrict__ in, float* __restrict__ out) {
    static_assert(parts==64 && dim==4*64);
    const int lane = threadIdx.x, h = blockIdx.x/4;
    const int channel = (blockIdx.x%4)*64+lane;
    const Head mine = reinterpret_cast<const Head*>(in+data)[h*parts+lane];
    const float* src = in+h*parts*dim+channel;
    // Give the header a lead over the long VMEM train. Overlap the
    // independent wave trees with the next loads.
    float v[parts];
#pragma unroll
    for (int i=0; i<16; ++i) v[i] = src[i*dim];
    __builtin_amdgcn_sched_barrier(0);
    float peak = mine.peak;
#pragma unroll
    for (int d=32; d; d>>=1) peak = fmaxf(peak, __shfl_xor(peak,d,64));
    const float p = expf(mine.peak-peak);
#pragma unroll
    for (int i=16; i<40; ++i) v[i] = src[i*dim];
    __builtin_amdgcn_sched_barrier(0);
    const float mass = sum<64>(rounded_product(p, mine.mass));
    const float denom = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(mass), 0));
    // Free 16 VGPRs before requesting the tail (all 64 live at once
    // spilled on gfx906). The middle 24 FMAs hide the final requests.
    float a = 0;
#pragma unroll
    for (int i=0; i<parts; ++i) {
        if (i==16) {
            int tail = channel;
            asm("" : "+v"(tail) : "v"(a));
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int j=40; j<parts; ++j) v[j] = in[(h*parts+j)*dim+tail];
            __builtin_amdgcn_sched_barrier(0);
        }
        const float scale = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(p), i));
        a += scale*v[i];
    }
    out[h*dim+channel] = a/denom;
}

inline bool fan_enabled() {
    static const bool enabled = [] {
        const char* p = std::getenv("NEMO_D19_FAN");
        return p && std::string_view(p)=="1";
    }();
    return enabled;
}

inline void fold_decode(const float* partial, float* out, hipStream_t s) {
    if (fan_enabled()) fan<<<heads*(dim/64),64,0,s>>>(partial, out);
    else fold<false><<<heads,256,0,s>>>(partial, out);
    HIP_OK(hipGetLastError());
}

template<bool compressed>
inline void launch(const float* q, const float* cache, const int* ids, float* partial, float* out, hipStream_t s) {
    gather<compressed><<<dim3(heads/group,parts),256,0,s>>>(q, cache, ids, partial);
    HIP_OK(hipGetLastError());
    fold_decode(partial, out, s);
}

// Full sparse batches reuse the low-occupancy-pressure gather. The row pitch
// is unchanged: one partial buffer contains all queries in this group.
inline void rows(const float* q, const float* cache, const int* ids, float* partial,
                 float* out, int n, hipStream_t s) {
    gather<true,true><<<dim3(heads/group,parts,n),256,0,s>>>(q, cache, ids, partial);
    HIP_OK(hipGetLastError());
    fold<true><<<dim3(heads,n),256,0,s>>>(partial, out);
    HIP_OK(hipGetLastError());
}
} // namespace single_attend
