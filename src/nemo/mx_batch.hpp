#pragma once

// Included inside nemo::moe_detail after BatchScratch, packed path only.
const bool mx_batch = [] {
    const char* mode = std::getenv("NEMO_MX_BATCH");
    return mode && std::string(mode) == "1";
}();

// Two independent 12-bit slots plus a 9-bit expert would need 33 bits.
// A radix-2560 pair fits in 23 bits, leaving all ones unused even for
// expert 511. Use unsigned shifts: the high bit belongs to the expert.
constexpr unsigned pair_radix = batch_capacity*picks, pair_bits = 23;
static_assert(pair_radix*pair_radix < (1u << pair_bits));
static_assert(experts <= (1u << (32-pair_bits)));
constexpr int mx_tile_bound(int count) {
    // sum ceil(hits/2) = (count + number of odd experts)/2.
    return count < experts ? count : (count + experts)/2;
}

__global__ void mx_make_tiles(const int* ids, unsigned* tiles, int count, int limit) {
    __shared__ int cursor[experts], slots[batch_capacity*picks + experts], used;
    int t = threadIdx.x;
    cursor[t] = 0;
    if (!t) used = 0;
    __syncthreads();
    for (int k = t; k < count; k += experts) atomicAdd(cursor + ids[k], 1);
    __syncthreads();
    int size = cursor[t];
    // Reserve adjacent pairs per expert, padding odd ranges by one slot.
    int base = size ? atomicAdd(&used, (size+1)/2) : 0;
    cursor[t] = 2*base;
    __syncthreads();
    for (int k = t; k < count; k += experts)
        slots[atomicAdd(cursor + ids[k], 1)] = k;
    __syncthreads();
    for (int j = 0; j < size; j += 2) {
        int a = slots[2*base+j];
        int b = j+1 < size ? slots[2*base+j+1] : a;
        tiles[base+j/2] = (unsigned(t) << pair_bits) | (b*pair_radix + a);
    }
    for (int j = used+t; j < limit; j += experts) tiles[j] = ~0u;
}

// A lane contracts a 2-row x 2-pick microtile at ONE K block at a time.
// Don't unroll K: the previous paired projection exposed 2*3 full sets
// of activation digits on up, and down fetched 68 B per 17 B of weights
// per pick. Here two rows share each 68 B load and two picks share each
// decode. Keep the two integer chains independent until the block ends.
template<int Blocks, int Tokens, bool Plane>
__device__ __forceinline__ void mx_step(const void* weights, int wi,
        const ActivationRow<Blocks>* x, const int (&input)[2], int b, float (&v)[2][2]) {
    Words digit[Tokens][4];
    float factor[Tokens];
#pragma unroll
    for (int i = 0; i < Tokens; ++i) {
        const auto& a = x[input[i]];
#pragma unroll
        for (int j = 0; j < 4; ++j) digit[i][j] = a.digit[j][b];
        factor[i] = a.scale[b];
    }
    auto* raw = static_cast<const unsigned char*>(weights);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        int index = wi + r*Blocks;
        Words payload;
        unsigned e;
        if constexpr (Plane) {
            payload = static_cast<const Words*>(weights)[index];
            e = raw[16*bank_blocks + index];
        } else {
            __builtin_memcpy(&payload, raw + 17*index + 1, 16);
            e = raw[17*index];
        }
        float scale = __uint_as_float(e ? e << 23 : 0x00400000u);
        int hi[Tokens] = {}, lo[Tokens] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned q = decode4(payload[j&3] >> (j >= 4 ? 4 : 0));
#pragma unroll
            for (int i = 0; i < Tokens; ++i) {
                hi[i] = __builtin_amdgcn_sdot4(q, digit[i][j/4][j&3], hi[i], false);
                lo[i] = __builtin_amdgcn_sdot4(q, digit[i][2+j/4][j&3], lo[i], false);
            }
        }
#pragma unroll
        for (int i = 0; i < Tokens; ++i) {
            float dot = float(hi[i]*254 + lo[i]) * factor[i];
            float contribution = scale * (0.5f * dot);
            v[i][r] += contribution;
        }
    }
}

// Only change the tail of the batch contraction, not pack, routing or dot4.
// A linear lane permutation turns physical DPP mirrors (xor 7 and 15)
// into logical xor 4 and 8. Keep the 8-lane up groups independent.
const bool mx_dpp = [] {
    const char* mode = std::getenv("NEMO_MX_DPP");
    return mode && std::string(mode) == "1";
}();

template<bool Up>
__device__ __forceinline__ int mx_column(int lane) {
    return lane ^ ((lane & 4) ? 3 : 0) ^ (Up ? 0 : ((lane & 8) >> 1));
}

#if defined(__gfx906__)
template<bool Up>
__device__ __forceinline__ float mx_butterfly(float x) {
    if constexpr (!Up) {
        x += __shfl_xor(x, 32, 64);
        x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), (16 << 10) | 31));
        x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x140, 15, 15, false));
    }
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x141, 15, 15, false));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4e, 15, 15, false));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xb1, 15, 15, false));
    return x;
}
#endif

template<bool Up, bool Plane, bool Dpp = false>
__global__ void mx_project_batch(const void* __restrict__ weights, const unsigned* __restrict__ tiles,
                                 const Packed* __restrict__ packed, float* __restrict__ y) {
    constexpr int rows = Up ? hidden : latent, lanes = Up ? 8 : 64;
    constexpr int blocks = (Up ? latent : hidden)/32;
    static_assert(blocks % lanes == 0 && rows % (256/lanes) == 0);
    unsigned tile = tiles[blockIdx.y];
    if (tile == ~0u) return;
    unsigned pair = tile & ((1u << pair_bits)-1);
    int slot[2] = {int(pair % pair_radix), int(pair / pair_radix)};
    int input[2] = {Up ? slot[0]/picks : slot[0], Up ? slot[1]/picks : slot[1]};
    int expert = tile >> pair_bits;
    int lane = threadIdx.x % lanes;
#if defined(__gfx906__)
    if constexpr (Dpp) lane = mx_column<Up>(lane);
#endif
    int row = 2*((blockIdx.x*128 + threadIdx.x)/lanes);
    int base = (expert*rows + row)*blocks;
    auto* x = reinterpret_cast<const ActivationRow<blocks>*>(packed);
    float v[2][2] = {};
#pragma unroll 1
    for (int j = 0; j < blocks/lanes; ++j) {
        int b = lane + j*lanes;
        if (slot[0] == slot[1]) mx_step<blocks, 1, Plane>(weights, base+b, x, input, b, v);
        else mx_step<blocks, 2, Plane>(weights, base+b, x, input, b, v);
    }
#if defined(__gfx906__)
    if constexpr (Dpp) {
        // Every lane gets the same finite sum. Assign lanes 0,1 to the
        // first pick's adjacent rows, 2,3 to the second: one activation
        // and store instruction per wave, even on a full pair.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (i && slot[0] == slot[1]) continue;
#pragma unroll
            for (int r = 0; r < 2; ++r) v[i][r] = mx_butterfly<Up>(v[i][r]);
        }
        if (lane < (slot[0] == slot[1] ? 2 : 4)) {
            float a = (lane & 1) ? v[0][1] : v[0][0];
            float b = (lane & 1) ? v[1][1] : v[1][0];
            float sum = (lane & 2) ? b : a;
            int out = (lane & 2) ? slot[1] : slot[0];
            y[out*rows + row + (lane & 1)] = Up ? activate(sum) : sum;
        }
        return;
    }
#endif
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (i && slot[0] == slot[1]) continue;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float sum = v[i][r];
#pragma unroll
            for (int d = lanes/2; d; d >>= 1) sum += __shfl_xor(sum, d, 64);
            if (!lane) y[slot[i]*rows + row+r] = Up ? activate(sum) : sum;
        }
    }
}

template<bool Plane>
void mx_batch_pair(const void* up, const void* down, BatchScratch& b, int n, hipStream_t s) {
    int count = n*picks, limit = mx_tile_bound(count);
    mx_make_tiles<<<1, experts, 0, s>>>(b.ids, b.tiles, count, limit);
    HIP_OK(hipGetLastError());
    // Always pack scratch in planes; Plane selects only the resident bank format.
    dim3 ug(hidden/32, limit), dg(latent/4, limit);
    pack<latent/32, true><<<n*latent/64, 64, 0, s>>>(b.z, b.packed);
    HIP_OK(hipGetLastError());
    if (mx_dpp)
        mx_project_batch<true, Plane, true><<<ug, 128, 0, s>>>(up, b.tiles, b.packed, b.h);
    else
        mx_project_batch<true, Plane><<<ug, 128, 0, s>>>(up, b.tiles, b.packed, b.h);
    HIP_OK(hipGetLastError());
    pack<hidden/32, true><<<count*hidden/64, 64, 0, s>>>(b.h, b.packed);
    HIP_OK(hipGetLastError());
    if (mx_dpp)
        mx_project_batch<false, Plane, true><<<dg, 128, 0, s>>>(down, b.tiles, b.packed, b.rows);
    else
        mx_project_batch<false, Plane><<<dg, 128, 0, s>>>(down, b.tiles, b.packed, b.rows);
    HIP_OK(hipGetLastError());
}
