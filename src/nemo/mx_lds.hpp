#pragma once

// Included inside nemo::moe_detail after BatchScratch, packed path only.
const bool mx_lds = [] {
    const char* mode = std::getenv("NEMO_MX_LDS");
    return mode && std::string(mode) == "1";
}();

// Grow complete quartets from the front and leftovers from the back.
// One entry per pick, no padding, host readback or empty hot/cold grids.
constexpr int lds_hot = 1 << (slot_bits + 9);
static_assert(experts <= 512);
__global__ void mx_lds_order(const int* ids, int* order, int count) {
    __shared__ int cursor[experts], slots[batch_capacity*picks], used, front, back;
    int t = threadIdx.x;
    cursor[t] = 0;
    if (!t) { used = front = 0; back = count; }
    __syncthreads();
    for (int k = t; k < count; k += experts) atomicAdd(cursor + ids[k], 1);
    __syncthreads();
    int size = cursor[t], full = size & ~3;
    int base = size ? atomicAdd(&used, size) : 0;
    int hot = full ? atomicAdd(&front, full) : 0;
    int cold = size > full ? atomicAdd(&back, full-size) + full-size : 0;
    cursor[t] = base;
    __syncthreads();
    for (int k = t; k < count; k += experts)
        slots[atomicAdd(cursor + ids[k], 1)] = k;
    __syncthreads();
    for (int j = 0; j < size; ++j) {
        int id = (t << slot_bits) | slots[base+j];
        if (j < full) order[hot+j] = lds_hot | id;
        else order[cold+j-full] = id;
    }
}

// Four waves process the same eight up rows or two down rows. Stripe
// decoded dwords by component so adjacent consumer lanes read adjacent banks.
template<bool Up, bool Plane>
__global__ void mx_project_lds(const void* __restrict__ weights, const int* __restrict__ order,
                              const Packed* __restrict__ packed, float* __restrict__ y, int count) {
    constexpr int rows = Up ? hidden : latent, lanes = Up ? 8 : 64;
    constexpr int blocks = (Up ? latent : hidden)/32, repeat = Up ? 1 : 2;
    constexpr int tile = (64/lanes)*repeat, stripe = tile*blocks;
    static_assert(stripe <= 256 && rows % tile == 0 && blocks % lanes == 0);
    __shared__ unsigned q[8][stripe];
    __shared__ float scale[stripe];
    int t = threadIdx.x, wave = t/64, lane = t%lanes;
    int first = blockIdx.y*4;
    int leader = order[first];
    bool hot = leader & lds_hot;
    int expert = (leader & (lds_hot-1)) >> slot_bits;
    int start = (blockIdx.z*gridDim.x + blockIdx.x)*tile;
    // CTA-uniform: only full quartets use a barrier. Cold waves can exit
    // independently in the last CTA and never stage weights.
    if (hot) {
        if (t < stripe) {
            int wi = (expert*rows + start)*blocks + t;
            auto* raw = static_cast<const unsigned char*>(weights);
            Words payload;
            unsigned e;
            if constexpr (Plane) {
                payload = static_cast<const Words*>(weights)[wi];
                e = raw[16*bank_blocks + wi];
            } else {
                __builtin_memcpy(&payload, raw + 17*wi + 1, 16);
                e = raw[17*wi];
            }
            scale[t] = __uint_as_float(e ? e << 23 : 0x00400000u);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                q[j][t] = decode4(payload[j&3] >> (j >= 4 ? 4 : 0));
        }
        __syncthreads();
    }
    if (first+wave >= count) return;
    int id = order[first+wave];
    int k = id & ((1 << slot_bits)-1), input = Up ? k/picks : k;
    int local_row = ((t & 63)/lanes)*repeat, row = start + local_row;
    float v[repeat] = {};
#pragma unroll 1
    for (int step = 0; step < blocks/lanes; ++step) {
        int b = lane + step*lanes;
        if (!hot) {
#pragma unroll
            for (int r = 0; r < repeat; ++r) {
                int wi = ((id >> slot_bits)*rows + row+r)*blocks + b;
                v[r] += block_dot<blocks, Plane>(weights, wi, nullptr, packed, input, b);
            }
            continue;
        }
#pragma unroll
        for (int r = 0; r < repeat; ++r) {
            int i = (local_row+r)*blocks + b;
            int hi = 0, lo = 0;
            float factor;
            const auto& a = reinterpret_cast<const ActivationRow<blocks>*>(packed)[input];
            const auto& p = packed[input*blocks+b];
            if constexpr (Plane) factor = a.scale[b];
            else factor = p.scale;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned w = q[j][i];
                unsigned h = Plane ? a.digit[j/4][b][j&3] : p.hi[j];
                unsigned l = Plane ? a.digit[2+j/4][b][j&3] : p.lo[j];
                hi = __builtin_amdgcn_sdot4(w, h, hi, false);
                lo = __builtin_amdgcn_sdot4(w, l, lo, false);
            }
            float dot = float(hi * 254 + lo) * factor;
            v[r] += scale[i] * (0.5f * dot);
        }
    }
#pragma unroll
    for (int r = 0; r < repeat; ++r) {
        float sum = v[r];
#pragma unroll
        for (int d = lanes/2; d; d >>= 1) sum += __shfl_xor(sum, d, 64);
        if (!lane) y[k*rows + row+r] = Up ? activate(sum) : sum;
    }
}

template<bool Plane>
void mx_lds_pair(const void* up, const void* down, BatchScratch& b, int n, hipStream_t s) {
    int count = n*picks, groups = (count+3)/4;
    mx_lds_order<<<1, experts, 0, s>>>(b.ids, b.order, count);
    static_assert(hidden % (8*64) == 0 && latent % (2*64) == 0);
    dim3 ug(64, groups, hidden/(8*64)), dg(64, groups, latent/(2*64));
    pack<latent/32, Plane><<<n*latent/64, 64, 0, s>>>(b.z, b.packed);
    mx_project_lds<true, Plane><<<ug, 256, 0, s>>>(up, b.order, b.packed, b.h, count);
    pack<hidden/32, Plane><<<count*hidden/64, 64, 0, s>>>(b.h, b.packed);
    mx_project_lds<false, Plane><<<dg, 256, 0, s>>>(down, b.order, b.packed, b.rows, count);
}
