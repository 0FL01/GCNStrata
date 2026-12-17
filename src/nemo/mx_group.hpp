#pragma once

// Included inside nemo::moe_detail. Change workgroup order only. A second
// pick in the same thread would double the live activation digits on Vega.
const bool mx_group = mx_plane && std::getenv("NEMO_MX_GROUP") != nullptr;

// One CTA for the entire batch. Each nonempty expert gets one contiguous
// range. Neither range nor scatter order is observable: k is the original
// pick slot and only mix_norm combines slots, in the original order.
constexpr int slot_bits = 11;
static_assert(batch_capacity * picks <= (1 << slot_bits));
__global__ void group_picks(const int* ids, int* order, int count) {
    __shared__ int cursor[experts], used;
    int t = threadIdx.x;
    cursor[t] = 0;
    if (!t) used = 0;
    __syncthreads();
    for (int k = t; k < count; k += experts) atomicAdd(cursor + ids[k], 1);
    __syncthreads();
    int size = cursor[t];
    if (size) cursor[t] = atomicAdd(&used, size);
    __syncthreads();
    for (int k = t; k < count; k += experts) {
        int e = ids[k];
        order[atomicAdd(cursor + e, 1)] = (e << slot_bits) | k;
    }
}

// x runs fastest: repeat a ~200-270 KiB stripe across nearby picks before
// moving on, rather than revisiting the start of a 1.59 MiB expert. This
// targets L2 reuse, not fewer VMEM instructions. No padded or empty CTAs.
template<bool up, int Rows = 1>
struct GroupGrid {
    static constexpr int stripe = up ? 32 : 64 / Rows;
    static constexpr int blocks = up ? hidden / 16 : latent / (2 * Rows);
    static_assert(blocks % stripe == 0);
    static dim3 grid(int n) { return dim3(stripe, n*picks, blocks/stripe); }
    __device__ static __forceinline__ int block() { return blockIdx.z * stripe + blockIdx.x; }
};

struct Pick { int expert, slot; };
template<bool grouped>
__device__ __forceinline__ Pick resolve_pick(const int* ids, int index) {
    int id = ids[index];
    if constexpr (grouped) return {id >> slot_bits, id & ((1 << slot_bits) - 1)};
    return {id, index};
}
