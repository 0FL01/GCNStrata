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

__global__ void mx_group_tiles(const int* ids, int* order, unsigned* tiles, int* counts, int count, int limit) {
    __shared__ int cursor[experts], used, slots;
    int t = threadIdx.x;
    cursor[t] = 0;
    if (!t) used = slots = 0;
    __syncthreads();
    for (int k = t; k < count; k += experts) atomicAdd(cursor + ids[k], 1);
    __syncthreads();
    int size = cursor[t], ntiles = (size + group_tokens - 1) / group_tokens;
    int base = ntiles ? atomicAdd(&used, ntiles) : 0;
    int offset = size ? atomicAdd(&slots, size) : 0;
    __syncthreads();
    cursor[t] = offset;
    for (int j = 0; j < ntiles; ++j) {
        tiles[base+j] = (unsigned(t) << offset_bits) | unsigned(offset + j*group_tokens);
        counts[base+j] = min(group_tokens, size - j*group_tokens);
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

// mx_ws_up / mx_ws_down with plane exponents (mx_planes.hpp). Same tiles,
// workgroups and token loop; Stripe=true reads 64x16B wave-contiguous Up payloads.
template<bool Up, bool Stripe = false>
__global__ void __launch_bounds__(Up ? 128 : mx_down_threads)
mx_ws_planes(const Words* __restrict__ bank, const unsigned char* __restrict__ raw, const unsigned* __restrict__ tiles,
             const int* __restrict__ counts, const int* __restrict__ order, const Packed* __restrict__ packed,
             float* __restrict__ y, unsigned bias) {
    static_assert(!Stripe || Up);
    constexpr int threads = Up ? 128 : mx_down_threads;
    constexpr int rows = Up ? hidden : latent, lanes = Up ? 8 : 64, blocks = (Up ? latent : hidden)/32;
    constexpr int J = blocks/lanes, tile_rows = 2*threads/lanes;
    const unsigned tile = uniform_load(&tiles[blockIdx.y]);
    if (tile == ~0u) return;
    const int live = counts[blockIdx.y];
    const int first = tile & ((1u << offset_bits)-1);
    const int expert = tile >> offset_bits;
    const int lane = threadIdx.x % lanes;
    const int row = blockIdx.x*tile_rows + 2*(threadIdx.x/lanes);
    const int wave = blockIdx.x*(threads/64) + __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int gwave = expert*mx_planes::Shape<Up>::waves + wave;
    using Panel = ActivationRow<blocks>;
    const auto planes = wave_planes<Up>(bank, gwave);
    Words w[J][2];
    if constexpr (Up && Stripe) {
        static_assert(mx_planes::up_stripe_word(1, 0, 0, 0) == 384 &&
                      mx_planes::up_stripe_word(0, 1, 0, 0) == 128 &&
                      mx_planes::up_stripe_word(0, 0, 1, 0) == 64);
        const Words* wbase = bank + size_t(unsigned(gwave) * 384u);
        const unsigned k64 = unsigned(threadIdx.x) & 63u;
#pragma unroll
        for (int j = 0; j < J; ++j)
#pragma unroll
            for (int r = 0; r < 2; ++r) w[j][r] = (wbase + (2*j + r)*64)[k64];
    } else {
        const int base = (expert*rows + row)*blocks;
#pragma unroll
        for (int j = 0; j < J; ++j)
#pragma unroll
            for (int r = 0; r < 2; ++r) w[j][r] = bank[base + lane + j*lanes + r*blocks];
    }
    float scale[J][2];
    wave_scales<Up>(planes, raw, threadIdx.x % 64, bias, scale);
    unsigned q[J][2][8];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int k = 0; k < 8; ++k) q[j][r][k] = mx_single::unpack(w[j][r][k&3] >> (k >= 4 ? 4 : 0));
    const Panel* x = reinterpret_cast<const Panel*>(packed);
#pragma unroll 1
    for (int p = 0; p < live; ++p) {
        const int slot = order[first+p];
        const Panel& a = x[Up ? slot/picks : slot];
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
            if (!lane) y[slot*rows + row+r] = Up ? activate(sum) : sum;
        }
    }
}

template<bool Up>
void launch_ws_planes(const MxBank& w, BatchScratch& b, float* y, int glimit, hipStream_t s) {
    constexpr int threads = Up ? 128 : mx_down_threads;
    constexpr int tiles = Up ? hidden/32 : latent/mx_down_rows;
    if constexpr (Up) {
        if (w.striped) {
            mx_ws_planes<true, true><<<dim3(tiles, glimit), threads, 0, s>>>(static_cast<const Words*>(w.data), w.raw,
                b.group_tiles, b.group_counts, b.group_order, b.packed, y, w.bias);
            return;
        }
    }
    mx_ws_planes<Up, false><<<dim3(tiles, glimit), threads, 0, s>>>(static_cast<const Words*>(w.data), w.raw,
        b.group_tiles, b.group_counts, b.group_order, b.packed, y, w.bias);
}

void mx_batch_pair(const MxBank& up, const MxBank& down, BatchScratch& b, int n, hipStream_t s) {
    const int count = n*picks;
    pack<latent/32><<<n*latent/64, 64, 0, s>>>(b.z, b.packed);
    HIP_OK(hipGetLastError());
    const int glimit = group_bound(count);
    mx_group_tiles<<<1, experts, 0, s>>>(b.ids, b.group_order, b.group_tiles, b.group_counts, count, glimit);
    HIP_OK(hipGetLastError());
    if (up.raw) launch_ws_planes<true>(up, b, b.h, glimit, s);
    else mx_ws_up<<<dim3(hidden/32, glimit), 128, 0, s>>>(up.data, b.group_tiles, b.group_counts, b.group_order, b.packed, b.h);
    HIP_OK(hipGetLastError());
    pack<hidden/32><<<count*hidden/64, 64, 0, s>>>(b.h, b.packed);
    HIP_OK(hipGetLastError());
    if (down.raw) launch_ws_planes<false>(down, b, b.rows, glimit, s);
    else mx_ws_down<<<dim3(latent/mx_down_rows, glimit), mx_down_threads, 0, s>>>(
        down.data, b.group_tiles, b.group_counts, b.group_order, b.packed, b.rows);
    HIP_OK(hipGetLastError());
}
