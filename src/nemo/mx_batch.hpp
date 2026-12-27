#pragma once

// Included inside nemo::moe_detail after BatchScratch, packed path only.
// Each tile encodes the expert and the offset in group_order.
constexpr unsigned offset_bits = 23;
static_assert(batch_capacity*picks < (1u << offset_bits));
static_assert(experts <= (1u << (32-offset_bits)));
constexpr int mx_down_threads = 4*(hidden/32);
constexpr int mx_down_rows = 2*(mx_down_threads/64);

// Expert-major tiles of up to group_tokens picks. Slot order inside an expert
// is arbitrary: each pick's outputs are computed independently.
constexpr int group_tokens = 64;
constexpr int group_bound(int count) { return (count + group_tokens - 1) / group_tokens + experts; }

template<bool Longest>
__global__ void mx_group_tiles(const int* ids, int* order, unsigned* tiles, int* counts, int count, int limit) {
    __shared__ int cursor[experts], used, slots;
    __shared__ int bins[group_tokens];
    int t = threadIdx.x;
    if constexpr (Longest) if (t < group_tokens) bins[t] = 0;
    cursor[t] = 0;
    if (!t) used = slots = 0;
    __syncthreads();
    for (int k = t; k < count; k += experts) atomicAdd(cursor + ids[k], 1);
    __syncthreads();
    int size = cursor[t], ntiles = (size + group_tokens - 1) / group_tokens;
    // Reserve all full tiles together and at most one partial per expert.
    // The rank returned by each LDS atomic remains valid across the scan.
    const int full = size / group_tokens, tail = size % group_tokens;
    int base = 0, rank = 0;
    if constexpr (Longest) {
        if (full) base = atomicAdd(&bins[0], full);
        if (tail) rank = atomicAdd(&bins[group_tokens-tail], 1);
    } else if (ntiles) base = atomicAdd(&used, ntiles);
    int offset = size ? atomicAdd(&slots, size) : 0;
    __syncthreads();
    cursor[t] = offset;
    if constexpr (Longest) {
        // One wave publishes exclusive starts, longest first, for all waves.
        static_assert(group_tokens == 64 && experts >= group_tokens);
        if (t < group_tokens) {
            const int n = bins[t];
            int end = n;
#pragma unroll
            for (int d = 1; d < group_tokens; d *= 2) {
                const int prev = __shfl_up(end, d, 64);
                if (t >= d) end += prev;
            }
            bins[t] = end - n;
            if (t == group_tokens-1) used = end;
        }
        __syncthreads();
        if (tail) rank += bins[group_tokens-tail];
    }
    for (int j = 0; j < ntiles; ++j) {
        const int dst = Longest && j == full ? rank : base+j;
        tiles[dst] = (unsigned(t) << offset_bits) | unsigned(offset + j*group_tokens);
        counts[dst] = min(group_tokens, size - j*group_tokens);
    }
    for (int j = used + t; j < limit; j += experts) tiles[j] = ~0u;
    __syncthreads();
    for (int k = t; k < count; k += experts) order[atomicAdd(cursor + ids[k], 1)] = k;
}

// Up projection, weight-stationary: a lane decodes its 2 rows x 3 blocks once
// per tile, then streams the tile's picks one at a time. Per pick the int32
// sdot4 chains, float conversion, block order per lane and 8-lane xor tree
// match the small-batch projection.
__global__ void __launch_bounds__(128)
mx_ws_up(const void* __restrict__ weights, const unsigned* __restrict__ tiles, const int* __restrict__ counts,
         const int* __restrict__ order, const Packed* __restrict__ packed, float* __restrict__ y) {
    constexpr int rows = hidden, lanes = 8, blocks = latent/32, J = blocks/lanes, tile_rows = 32;
    unsigned tile = tiles[blockIdx.y];
    if (tile == ~0u) return;
    const int live = counts[blockIdx.y];
    const int first = tile & ((1u << offset_bits)-1);
    const int expert = tile >> offset_bits;
    const int lane = threadIdx.x % lanes;
    const int row = blockIdx.x*tile_rows + 2*(threadIdx.x/lanes);
    const int base = (expert*rows + row)*blocks;
    using Panel = ActivationRow<blocks>;
    auto* raw = static_cast<const unsigned char*>(weights);
    unsigned q[J][2][8];
    float scale[J][2];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int index = base + lane + j*lanes + r*blocks;
            Words payload = static_cast<const Words*>(weights)[index];
            unsigned e = raw[16*bank_blocks + index];
            scale[j][r] = __uint_as_float(e ? e << 23 : 0x00400000u);
#pragma unroll
            for (int k = 0; k < 8; ++k) q[j][r][k] = mx_single::unpack(payload[k&3] >> (k >= 4 ? 4 : 0));
        }
    const Panel* x = reinterpret_cast<const Panel*>(packed);
#pragma unroll 1
    for (int p = 0; p < live; ++p) {
        const int slot = order[first+p];
        const Panel& a = x[slot/picks];
        float v[2] = {};
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const int b = lane + j*lanes;
            Words digit[4];
#pragma unroll
            for (int d = 0; d < 4; ++d) digit[d] = a.digit[d][b];
            const float factor = a.scale[b];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int hi = 0, lo = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    hi = __builtin_amdgcn_sdot4(q[j][r][k], digit[k/4][k&3], hi, false);
                    lo = __builtin_amdgcn_sdot4(q[j][r][k], digit[2+k/4][k&3], lo, false);
                }
                float dot = float(hi*254 + lo) * factor;
                v[r] += scale[j][r] * (0.5f * dot);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float sum = mx_single::reduce<lanes>(v[r]);
            if (!lane) y[slot*rows + row+r] = activate(sum);
        }
    }
}

// Down projection, weight-stationary: each lane decodes its 2 rows x 2 blocks
// once per tile; picks stream from the packed hidden rows (8 waves share them
// through L1). Keep the 64-lane xor tree.
__global__ void __launch_bounds__(mx_down_threads)
mx_ws_down(const void* __restrict__ weights, const unsigned* __restrict__ tiles, const int* __restrict__ counts,
           const int* __restrict__ order, const Packed* __restrict__ packed, float* __restrict__ y) {
    constexpr int rows = latent, lanes = 64, blocks = hidden/32, J = blocks/lanes, tile_rows = mx_down_rows;
    unsigned tile = tiles[blockIdx.y];
    if (tile == ~0u) return;
    const int live = counts[blockIdx.y];
    const int first = tile & ((1u << offset_bits)-1);
    const int expert = tile >> offset_bits;
    const int lane = threadIdx.x % lanes;
    const int row = blockIdx.x*tile_rows + 2*(threadIdx.x/lanes);
    const int base = (expert*rows + row)*blocks;
    using Panel = ActivationRow<blocks>;
    auto* raw = static_cast<const unsigned char*>(weights);
    unsigned q[J][2][8];
    float scale[J][2];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int index = base + lane + j*lanes + r*blocks;
            Words payload = static_cast<const Words*>(weights)[index];
            unsigned e = raw[16*bank_blocks + index];
            scale[j][r] = __uint_as_float(e ? e << 23 : 0x00400000u);
#pragma unroll
            for (int k = 0; k < 8; ++k) q[j][r][k] = mx_single::unpack(payload[k&3] >> (k >= 4 ? 4 : 0));
        }
    const Panel* x = reinterpret_cast<const Panel*>(packed);
#pragma unroll 1
    for (int p = 0; p < live; ++p) {
        const int slot = order[first+p];
        const Panel& a = x[slot];
        float v[2] = {};
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const int b = lane + j*lanes;
            Words digit[4];
#pragma unroll
            for (int d = 0; d < 4; ++d) digit[d] = a.digit[d][b];
            const float factor = a.scale[b];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int hi = 0, lo = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    hi = __builtin_amdgcn_sdot4(q[j][r][k], digit[k/4][k&3], hi, false);
                    lo = __builtin_amdgcn_sdot4(q[j][r][k], digit[2+k/4][k&3], lo, false);
                }
                float dot = float(hi*254 + lo) * factor;
                v[r] += scale[j][r] * (0.5f * dot);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float sum = mx_single::reduce<lanes>(v[r]);
            if (!lane) y[slot*rows + row+r] = sum;
        }
    }
}

#include "mx_bulk.hpp"

inline bool mx_longest() {
    static const bool enabled = [] {
        const char* flag = std::getenv("NEMO_D19_LONGEST");
        return flag && flag[0] == '1' && !flag[1];
    }();
    return enabled;
}

void mx_batch_pair(const MxBank& up, const MxBank& down, BatchScratch& b, int n, hipStream_t s) {
    const int count = n*picks;
    pack<latent/32><<<n*latent/64, 64, 0, s>>>(b.z, b.packed);
    HIP_OK(hipGetLastError());
    const int glimit = group_bound(count);
    if (mx_longest())
        mx_group_tiles<true><<<1, experts, 0, s>>>(b.ids, b.group_order, b.group_tiles, b.group_counts, count, glimit);
    else
        mx_group_tiles<false><<<1, experts, 0, s>>>(b.ids, b.group_order, b.group_tiles, b.group_counts, count, glimit);
    HIP_OK(hipGetLastError());
    if (up.raw) bulk_up<<<dim3(hidden/32, glimit), 128, 0, s>>>(
        static_cast<const Words*>(up.data), b.group_tiles, b.group_counts, b.group_order, b.packed, b.h);
    else mx_ws_up<<<dim3(hidden/32, glimit), 128, 0, s>>>(up.data, b.group_tiles, b.group_counts, b.group_order, b.packed, b.h);
    HIP_OK(hipGetLastError());
    pack<hidden/32><<<count*hidden/64, 64, 0, s>>>(b.h, b.packed);
    HIP_OK(hipGetLastError());
    if (down.raw) bulk_down<<<dim3(latent/16, glimit), 256, 0, s>>>(
        static_cast<const Words*>(down.data), down.raw, b.group_tiles, b.group_counts, b.group_order, b.packed, b.rows, down.bias);
    else mx_ws_down<<<dim3(latent/mx_down_rows, glimit), mx_down_threads, 0, s>>>(
        down.data, b.group_tiles, b.group_counts, b.group_order, b.packed, b.rows);
    HIP_OK(hipGetLastError());
}
