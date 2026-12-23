#pragma once
// Included inside nemo::dsa_detail. NEMO_LOOP=reread, ground and renew (loop.hpp): the
// pieces around a second pass of the stock selection and attention kernels.
static_assert(top == loop::reads);

// Between scoring and selection. Every finite score maps to a key above zero, so
// with at least top other rows none of these can be selected.
__global__ void withhold(const int* known, unsigned* keys, int first, int pitch, const loop::Visit* renew) {
    const int i = blockIdx.x*256 + threadIdx.x, row = blockIdx.y;
    if (i < first+row && (!renew || loop::past(i,first+row,renew[row].age)) && loop::withheld(known,i))
        keys[row*pitch + i] = 0;
}

// How many rows of the first selection were private. One wave per query.
__global__ __launch_bounds__(64) void crowding(const int* known, const int* selected, int* crowd,
                                                int first, const loop::Visit* renew) {
    selected += blockIdx.x*top;
    int count = 0;
    for (int i = threadIdx.x; i < top; i += 64) {
        const int key = selected[i];
        if (loop::withheld(known,key))
            count += (!renew || loop::past(key,first+blockIdx.x,renew[blockIdx.x].age)) ? 1 : loop::current_vote;
    }
#pragma unroll
    for (int i = 32; i; i >>= 1) count += __shfl_xor(count,i,64);
    if (!threadIdx.x) crowd[blockIdx.x] = renew ? loop::leading(count) : count;
}

// Mixture of both reads over all heads of one query, before the output projection:
// their mean, or for ground as much of the second as restores the balance.
// known and visits start at the first query's own position. A row without a full
// second read, or with nothing to restore, keeps its bits.
__global__ __launch_bounds__(256) void take_evidence(const int* known, float* out, const float* again,
                                                     const int* crowd, loop::Visit* visits, bool thinking, int first, bool renew) {
    constexpr int stripes = heads*dim/256;
    __shared__ float size[4], moved[4];
    const int t = threadIdx.x, row = blockIdx.x;
    const int kept = known[row] + (renew ? visits[row].age : 0);
    if (kept < top) return;
    const int n = first+row;
    const float share = renew ? (loop::renews(crowd[row],n,n-kept) ? loop::gain : 0.f)
                              : thinking ? loop::restored(crowd[row]) : loop::gain;
    out += row*heads*dim;
    again += row*heads*dim;
    float a = 0, b = 0;
#pragma unroll
    for (int j = 0; j < stripes; ++j) {
        const float x = out[j*256+t], d = again[j*256+t] - x;
        a += x*x;
        b += d*d;
        if (share != 0.f) out[j*256+t] = fmaf(share,d,x);
    }
    a = sum256(a,size);
    b = sum256(b,moved);
    if (t) return;
    loop::Visit& v = visits[row];
    const float rel = sqrtf(b/(a+1e-20f));
    const int before = v.flags>>2, count = crowd[row] > before ? crowd[row] : before;
    v.flags = count<<2;
    v.rel = fmaxf(v.rel,rel);
    v.dose = fmaxf(v.dose,share*rel);
}
