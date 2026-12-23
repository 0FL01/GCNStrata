#pragma once
// Included inside nemo::dsa_detail. Profile t2-broad (broad.hpp): the pieces around a second
// pass of the stock selection and attention kernels. The next top rows by the same scores,
// and both reads weighed as one, are what a cut at 2*top would return, up to rounding.
static_assert(top == broad::reads);

// Between scoring and selection, one CTA per query: spent holds its first selection. Every
// finite score maps to a key above zero, so with at least top other rows none of these can
// be selected again.
__global__ __launch_bounds__(256) void exhaust(const int* spent, unsigned* keys, int pitch) {
    spent += blockIdx.x*top;
    keys += blockIdx.x*pitch;
#pragma unroll
    for (int i = threadIdx.x; i < top; i += 256) keys[spent[i]] = 0;
}

// What merge divides by, per head of a sparse query: the largest logit and the sum of
// exp(logit - largest). partial is as attend_mqa left it.
__global__ __launch_bounds__(64) void weigh(const float* partial, float* mass) {
    static_assert(top/tile == 64);
    const int head = blockIdx.y*heads + blockIdx.x;
    partial += (head*64 + threadIdx.x)*stride + dim;
    float peak = partial[0];
#pragma unroll
    for (int i = 32; i; i >>= 1) peak = fmaxf(peak,__shfl_xor(peak,i,64));
    const float total = sum<64>(expf(partial[0]-peak)*partial[1]);
    if (!threadIdx.x) {
        mass[2*head] = peak;
        mass[2*head+1] = total;
    }
}

// Join the two reads. The reference materializes the correction before
// addition; keep its rounding independent of compiler contraction.
__global__ __launch_bounds__(256) void widen(float* out, const float* again,
                                             const float* first, const float* second) {
    static_assert(dim == 256);
    const int row = blockIdx.x;
#pragma unroll 1
    for (int h = 0; h < heads; ++h) {
        const int head = row*heads+h;
        const float share = broad::left_out(first[2*head], first[2*head+1], second[2*head], second[2*head+1]);
        const int i = head*dim+threadIdx.x;
        const float x = out[i];
        if (share != 0.f) out[i] = x + __fmul_rn(share, again[i]-x);
    }
}
