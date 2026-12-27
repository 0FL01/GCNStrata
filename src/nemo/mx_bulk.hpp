#pragma once

// Included in moe_detail by mx_batch.hpp. H5MX1 grouped prefill: decode
// weights once per tile and reduce eight outputs together. Up stages four
// picks for 16 row pairs; Down reuses two picks across four rows per wave.
constexpr int bulk_values = 8;

// Even allowing -128 in either signed byte plane, |hi|, |lo| <= 32*12*128.
// Every prefix of hi*254 + lo fits int32 (<= 12,533,760 in magnitude).
// Sign-extend the high sum from 24 bits for gfx906 v_mul_i32_i24.
__device__ __forceinline__ int times254(int v) { return (int(unsigned(v) << 8) >> 8) * 254; }

template<int D>
__device__ __forceinline__ float lane_xor(float v) {
    if constexpr (D == 32) return __shfl_xor(v, 32, 64);
    else if constexpr (D == 8) return gate_detail::row_move<0x128>(v);
    else if constexpr (D == 2) return gate_detail::row_move<0x4e>(v);
    else if constexpr (D == 1) return gate_detail::row_move<0xb1>(v);
    else {
        static_assert(D == 16 || D == 4);
        return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (D << 10) | 31));
    }
}

// mx_single::reduce for H values on G lanes: partners G/2, ..., 1 in the same
// order, but each half of the group continues with half of the values. Lane l
// ends with value l*H/G (Down: valid on every eighth lane only).
template<int G, int H>
__device__ __forceinline__ float bulk_scatter(float* v, int lane) {
    if constexpr (G == 1) return v[0];
    else if constexpr (H == 1) {
        static_assert(G == 8);
        return mx_single::reduce<8>(v[0]);
    } else {
        const bool upper = lane & (G/2);
#pragma unroll
        for (int i = 0; i < H/2; ++i) {
            const float keep = upper ? v[i+H/2] : v[i], send = upper ? v[i] : v[i+H/2];
            v[i] = keep + lane_xor<G/2>(send);
        }
        return bulk_scatter<G/2, H/2>(v, lane);
    }
}

// One pick against R decoded rows. The high-digit chain times 254 seeds the
// low-digit chain: the same int32 as hi*254 + lo. Digits load just before use
// to leave the scheduler room below the next VGPR step.
template<int Lanes, bool Cross = false, int J, int R, int Blocks>
__device__ __forceinline__ void bulk_pick(const ActivationRow<Blocks>& a, int lane, const unsigned (&q)[J][R][8],
                                          const float (&scale)[J][R], float* v) {
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int b = lane + j*Lanes;
        int sum[R] = {};
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const Words digit = a.digit[d][b];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (d == 2) sum[r] = times254(sum[r]);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    sum[r] = __builtin_amdgcn_sdot4(q[j][r][4*(d&1)+k], digit[k], sum[r], false);
            }
        }
        const float factor = a.scale[b];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float dot = float(sum[r]) * factor;
            v[r] += scale[j][r] * (0.5f * dot);
        }
        if constexpr (Cross) {
            // Anchor the dots before the next panel write. Otherwise LLVM
            // can sink the first pick past the second barrier, keeping all
            // its LDS reads live across the next pick (158 VGPR on clang 19).
            static_assert(R == 4);
            asm volatile("" :: "v"(v[0]), "v"(v[1]), "v"(v[2]), "v"(v[3]));
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

template<int J, int R>
__device__ __forceinline__ void bulk_unpack(const Words (&w)[J][R], unsigned (&q)[J][R][8]) {
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int k = 0; k < 8; ++k) q[j][r][k] = mx_single::unpack(w[j][r][k&3] >> (k >= 4 ? 4 : 0));
}

template<int N>
__device__ __forceinline__ void bulk_slots(const int* list, int start, int live, int (&slot)[N]) {
    // Clamp unused lookahead slots to the last live pick, not the next
    // tile (or past group_order for the final tile of a full batch).
#pragma unroll
    for (int i = 0; i < N; ++i) slot[i] = uniform_load(list + min(start + i, live - 1));
}
// Lane-dependent choice from a wave-uniform bundle, without a waterfall loop.
template<int N>
__device__ __forceinline__ int bulk_slot(const int (&slot)[N], int i) {
    int v = slot[0];
#pragma unroll
    for (int k = 1; k < N; ++k) v = i == k ? slot[k] : v;
    return v;
}

// Thread t moves 16-byte word t of each activation row: one coalesced read per
// pick and wave where direct reads return every word to eight lanes.
// Copy through a temporary, not &next[i]. Taking the address of a bundle
// element makes the gfx906 compiler lower it to 80 bytes of private scratch
// and scalar byte copies on subsequent trips around the pick loop.
template<int N, class Panel>
__device__ __forceinline__ void bulk_fetch(const Panel* x, const int (&slot)[N], int left, int t, Words (&next)[N]) {
    if (t < int(sizeof(Panel)/sizeof(Words))) {
#pragma unroll
        for (int i = 0; i < N; ++i)
            if (i < left) {
                Words w;
                __builtin_memcpy(&w, reinterpret_cast<const char*>(x + slot[i]/picks) + t*sizeof(Words), sizeof(Words));
                next[i] = w;
            }
    }
}
template<int N, class Panel>
__device__ __forceinline__ void bulk_stage(const Words (&next)[N], int left, int t, Panel (&panel)[N]) {
    if (t < int(sizeof(Panel)/sizeof(Words))) {
#pragma unroll
        for (int i = 0; i < N; ++i)
            if (i < left) {
                Words w = next[i];
                __builtin_memcpy(reinterpret_cast<char*>(panel + i) + t*sizeof(Words), &w, sizeof(Words));
            }
    }
}

__global__ void __launch_bounds__(128)
bulk_up(const Words* __restrict__ bank, const unsigned* __restrict__ tiles, const int* __restrict__ counts,
        const int* __restrict__ order, const Packed* __restrict__ packed, float* __restrict__ y) {
    constexpr int rows = hidden, lanes = 8, blocks = latent/32, J = blocks/lanes, R = 2, bundle = bulk_values/R;
    using Panel = ActivationRow<blocks>;
    static_assert(hidden % 32 == 0 && mx_planes::Shape<true>::wave_rows == 16);
    static_assert(sizeof(Panel) % sizeof(Words) == 0 && sizeof(Panel) <= 128*sizeof(Words));
    __shared__ Panel panel[bundle]; // 6,528 bytes
    const unsigned tile = uniform_load(tiles + blockIdx.y);
    if (tile == ~0u) return;
    const int live = uniform_load(counts + blockIdx.y);
    const int* list = order + (tile & ((1u << offset_bits)-1));
    const int expert = tile >> offset_bits;
    const int t = threadIdx.x, lane = threadIdx.x % lanes;
    const int row = blockIdx.x*32 + R*(threadIdx.x / lanes);
    const int base = (expert*rows + row)*blocks + lane;
    const int wave = blockIdx.x*2 + __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const Panel* x = reinterpret_cast<const Panel*>(packed);

    int slot[bundle];
    bulk_slots(list, 0, live, slot);
    Words next[bundle];
    bulk_fetch(x, slot, live, t, next);
    const auto pairs = wave_planes<true>(bank, expert*mx_planes::Shape<true>::waves + wave);
    Words w[J][R];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r) w[j][r] = bank[base + j*lanes + r*blocks];
    // Weight reads are in flight before the first wait on activations.
    __builtin_amdgcn_sched_barrier(0);
    bulk_stage(next, live, t, panel);
    __builtin_amdgcn_sched_barrier(0);
    float scale[J][R];
    wave_scales<true>(pairs, nullptr, threadIdx.x % 64, 0, scale);
    unsigned q[J][R][8];
    bulk_unpack(w, q);
    __syncthreads();
#pragma unroll 1
    for (int p = 0;;) {
        int ahead[bundle];
        bulk_slots(list, p + bundle, live, ahead);
        float v[bulk_values] = {};
#pragma unroll
        for (int i = 0; i < bundle; ++i)
            if (p + i < live) bulk_pick<lanes>(panel[i], lane, q, scale, v + R*i);
        // Lane l owns row l%2 of pick l/2.
        const float out = activate(bulk_scatter<lanes, bulk_values>(v, lane));
        if (p + lane/R < live) y[bulk_slot(slot, lane/R)*rows + row + lane%R] = out;
        p += bundle;
        if (p >= live) break;
#pragma unroll
        for (int i = 0; i < bundle; ++i) slot[i] = ahead[i];
        bulk_fetch(x, slot, live - p, t, next);
        __syncthreads(); // both waves have consumed the previous bundle
        bulk_stage(next, live - p, t, panel);
        __syncthreads();
    }
}

// Four waves cooperatively move one Down pick (8,704 bytes) for 16 rows.
// Two 16-byte reads per lane, plus one scale for the first two waves.
struct DownTransfer {
    using Panel = ActivationRow<hidden/32>;
    Words hi, lo;
    float factor;

    __device__ __forceinline__ void fetch(const Panel& src, int t) {
        hi = src.digit[t/128][t%128];
        lo = src.digit[2+t/128][t%128];
        if (t < 128) factor = src.scale[t];
    }
    __device__ __forceinline__ void stage(Panel& dst, int t) const {
        dst.digit[t/128][t%128] = hi;
        dst.digit[2+t/128][t%128] = lo;
        if (t < 128) dst.scale[t] = factor;
    }
};

// Four rows halve activation reads per row but use 64 VGPRs for q alone.
template<bool Cross>
__global__ void __launch_bounds__(256)
bulk_down(const Words* __restrict__ bank, const unsigned char* __restrict__ raw, const unsigned* __restrict__ tiles,
          const int* __restrict__ counts, const int* __restrict__ order, const Packed* __restrict__ packed,
          float* __restrict__ y, unsigned bias) {
    using Shape = mx_planes::Shape<false>;
    constexpr int R = 4, rows = latent, lanes = 64, blocks = hidden/32, J = blocks/lanes, bundle = bulk_values/R;
    static_assert(Shape::wave_rows == 2 && Shape::steps == J && rows % (4*R) == 0);
    const unsigned tile = uniform_load(tiles + blockIdx.y);
    if (tile == ~0u) return;
    const int live = uniform_load(counts + blockIdx.y);
    const int* list = order + (tile & ((1u << offset_bits)-1));
    const int expert = tile >> offset_bits;
    const int lane = threadIdx.x % lanes;
    const int row = blockIdx.x*(4*R) + R*__builtin_amdgcn_readfirstlane(threadIdx.x / lanes);
    const int base = (expert*rows + row)*blocks + lane;
    const auto* x = reinterpret_cast<const ActivationRow<blocks>*>(packed);

    int slot[bundle];
    bulk_slots(list, 0, live, slot);
    static_assert(bundle == 2 && blocks == 128);
    __shared__ DownTransfer::Panel panel[Cross ? bundle : 1];
    DownTransfer next;
    if constexpr (Cross) next.fetch(x[slot[0]], threadIdx.x);
    // A mask record covers two rows; its escape stays independent.
    WavePlanes<false> planes[R/2];
#pragma unroll
    for (int m = 0; m < R/2; ++m) planes[m] = wave_planes<false>(bank, expert*Shape::waves + row/2 + m);
    Words w[J][R];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r) w[j][r] = bank[base + j*lanes + r*blocks];
    if constexpr (Cross) {
        __builtin_amdgcn_sched_barrier(0);
        next.stage(panel[0], threadIdx.x);
        __builtin_amdgcn_sched_barrier(0);
    }
    float scale[J][R];
#pragma unroll
    for (int m = 0; m < R/2; ++m) {
        float part[J][2];
        wave_scales<false>(planes[m], raw, lane, bias, part);
#pragma unroll
        for (int j = 0; j < J; ++j) {
            scale[j][2*m] = part[j][0];
            scale[j][2*m+1] = part[j][1];
        }
    }
    unsigned q[J][R][8];
    bulk_unpack(w, q);
#pragma unroll 1
    for (int p = 0;;) {
        int ahead[bundle];
        bulk_slots(list, p + bundle, live, ahead);
        float v[bulk_values] = {};
        if constexpr (Cross) {
            // Ping-pong: the barrier publishes this pick and retires all
            // reads of the other panel. Issue the next VMEM before the
            // current dot; only the panel being filled needs a write.
#pragma unroll
            for (int i = 0; i < bundle; ++i) {
                if (i && p+i >= live) break;
                __syncthreads();
                const bool more = p+i+1 < live;
                if (more) next.fetch(x[i == 0 ? slot[1] : ahead[0]], threadIdx.x);
                __builtin_amdgcn_sched_barrier(0);
                bulk_pick<lanes, true>(panel[i], lane, q, scale, v + R*i);
                if (more) next.stage(panel[1-i], threadIdx.x);
            }
        } else {
#pragma unroll
            for (int i = 0; i < bundle; ++i)
                if (p + i < live) bulk_pick<lanes>(x[slot[i]], lane, q, scale, v + R*i);
        }
        const float out = bulk_scatter<lanes, bulk_values>(v, lane);
        // Lane 8*k owns row k%R of pick k/R.
        const int k = lane/8;
        if (!(lane%8) && p + k/R < live) y[bulk_slot(slot, k/R)*rows + row + k%R] = out;
        p += bundle;
        if (p >= live) break;
#pragma unroll
        for (int i = 0; i < bundle; ++i) slot[i] = ahead[i];
    }
}
