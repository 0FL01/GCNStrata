#pragma once
// Included inside nemo::dsa_detail. Profile t2-renew (renew.hpp): the pieces around a
// second pass of the stock selection and attention kernels. Every launch covers rows of
// one thought; age is the first one's and first its causal length.
static_assert(top == renew::reads);

// Between scoring and selection. Every finite score maps to a key above zero, so
// with at least top other rows none of these can be selected.
__global__ void withhold(const int* known, unsigned* keys, int first, int pitch, int age) {
    const int i = blockIdx.x*256 + threadIdx.x, row = blockIdx.y;
    if (renew::past(i,first+row,age+row) && renew::withheld(known,i)) keys[row*pitch + i] = 0;
}

// Votes of the first selection's private rows. One wave per query.
__global__ __launch_bounds__(64) void crowding(const int* known, const int* selected, int* crowd, int first, int age) {
    const int row = blockIdx.x;
    selected += row*top;
    int votes = 0;
    for (int i = threadIdx.x; i < top; i += 64) {
        const int key = selected[i];
        if (renew::withheld(known,key)) votes += renew::past(key,first+row,age+row) ? 1 : renew::current_vote;
    }
#pragma unroll
    for (int i = 32; i; i >>= 1) votes += __shfl_xor(votes,i,64);
    if (!threadIdx.x) crowd[row] = renew::leading(votes);
}

// Mixture of both reads over all heads of one query, before the output projection.
// known and fired start at the first query's own position. A closed gate writes nothing.
__global__ __launch_bounds__(256) void take_evidence(const int* known, float* out, const float* again,
        const int* crowd, int* fired, int first, int age, int bit) {
    const int t = threadIdx.x, row = blockIdx.x;
    if (!renew::opens(known[row],age+row,first+row,crowd[row])) return;
    out += row*heads*dim;
    again += row*heads*dim;
#pragma unroll
    for (int j = 0; j < heads*dim/256; ++j) {
        const float x = out[j*256+t], d = again[j*256+t] - x;
        out[j*256+t] = fmaf(renew::gain,d,x);
    }
    if (!t) fired[row] |= bit;
}
