#pragma once

// Included inside nemo::moe_detail after BatchScratch, packed path only.
const bool mx_batch = [] {
    const char* mode = std::getenv("NEMO_MX_BATCH");
    return mode && std::string(mode) == "1";
}();

// One int per tile: [expert | second slot | first slot]. Duplicate the
// first slot for singletons; -1 denotes an unused grid slice. Reuse order[].
static_assert(experts <= (1 << (31 - 2*slot_bits)));
constexpr int mx_tile_bound(int count) {
    // sum ceil(hits/2) = (count + number of odd experts)/2.
    return count < experts ? count : (count + experts)/2;
}

__global__ void mx_make_tiles(const int* ids, int* tiles, int count, int limit) {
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
        tiles[base+j/2] = (t << (2*slot_bits)) | (b << slot_bits) | a;
    }
    for (int j = used+t; j < limit; j += experts) tiles[j] = -1;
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

template<bool Up, bool Plane>
__global__ void mx_project_batch(const void* __restrict__ weights, const int* __restrict__ tiles,
                                 const Packed* __restrict__ packed, float* __restrict__ y) {
    constexpr int rows = Up ? hidden : latent, lanes = Up ? 8 : 64;
    constexpr int blocks = (Up ? latent : hidden)/32;
    static_assert(blocks % lanes == 0 && rows % (256/lanes) == 0);
    int tile = tiles[blockIdx.y];
    if (tile < 0) return;
    constexpr int mask = (1 << slot_bits)-1;
    int slot[2] = {tile & mask, (tile >> slot_bits) & mask};
    int input[2] = {Up ? slot[0]/picks : slot[0], Up ? slot[1]/picks : slot[1]};
    int expert = tile >> (2*slot_bits);
    int lane = threadIdx.x % lanes;
    int block = blockIdx.z*gridDim.x + blockIdx.x;
    int row = 2*((block*128 + threadIdx.x)/lanes);
    int base = (expert*rows + row)*blocks;
    auto* x = reinterpret_cast<const ActivationRow<blocks>*>(packed);
    float v[2][2] = {};
#pragma unroll 1
    for (int j = 0; j < blocks/lanes; ++j) {
        int b = lane + j*lanes;
        if (slot[0] == slot[1]) mx_step<blocks, 1, Plane>(weights, base+b, x, input, b, v);
        else mx_step<blocks, 2, Plane>(weights, base+b, x, input, b, v);
    }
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
    mx_make_tiles<<<1, experts, 0, s>>>(b.ids, b.order, count, limit);
    // Always pack scratch in planes; Plane selects only the resident bank
    // format. GROUP additionally stripes adjacent tiles of hot experts.
    static_assert(hidden % (32*16) == 0 && latent % (4*32) == 0);
    dim3 ug = mx_group ? dim3(16, limit, hidden/(32*16)) : dim3(hidden/32, limit);
    dim3 dg = mx_group ? dim3(32, limit, latent/(4*32)) : dim3(latent/4, limit);
    pack<latent/32, true><<<n*latent/64, 64, 0, s>>>(b.z, b.packed);
    mx_project_batch<true, Plane><<<ug, 128, 0, s>>>(up, b.order, b.packed, b.h);
    pack<hidden/32, true><<<count*hidden/64, 64, 0, s>>>(b.h, b.packed);
    mx_project_batch<false, Plane><<<dg, 128, 0, s>>>(down, b.order, b.packed, b.rows);
}
