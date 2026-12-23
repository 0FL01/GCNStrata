#pragma once
// Included inside nemo::dsa_detail. NEMO_LOOP=reread, ground, renew and broad (loop.hpp):
// the pieces around a second pass of the stock selection and attention kernels.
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

// NEMO_LOOP=broad: the next top rows by the same scores, and both reads weighed as one.
// Between scoring and selection, one CTA per query: spent holds its first selection.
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

// Each head's softmax over both selections, from the two separate ones. The context of
// every row here holds more than two of them (loop::bulk).
__global__ __launch_bounds__(256) void widen(float* out, const float* again, const float* first,
                                             const float* second, loop::Visit* visits) {
    static_assert(dim == 256);
    __shared__ float size[4], moved[4];
    const int t = threadIdx.x, row = blockIdx.x;
    out += row*heads*dim;
    again += row*heads*dim;
    first += row*heads*2;
    second += row*heads*2;
    float a = 0, b = 0, added = 0;
    bool most = false;
#pragma unroll 1
    for (int h = 0; h < heads; ++h) {
        const float share = loop::left_out(first[2*h],first[2*h+1],second[2*h],second[2*h+1]);
        const float x = out[h*dim+t], d = share*(again[h*dim+t] - x);
        a += x*x;
        b += d*d;
        added += share;
        most |= share > .5f;
        if (share != 0.f) out[h*dim+t] = x+d;
    }
    a = sum256(a,size);
    b = sum256(b,moved);
    if (t) return;
    loop::Visit& v = visits[row];
    v.flags = (v.flags & loop::switched) | (most ? loop::switched : 0);
    v.rel = fmaxf(v.rel,added/heads);
    v.dose = fmaxf(v.dose,sqrtf(b/(a+1e-20f)));
}

// NEMO_LOOP=asked: one CTA per query replaces its first selection by the rows of the request
// that are not in it, each at its own slot; -1 is an empty seat. asked holds at most top rows.
__global__ __launch_bounds__(256) void outstanding(int* ids, loop::Asked asked) {
    __shared__ int read[top];
    ids += blockIdx.x*top;
    const int t = threadIdx.x;
    for (int i = t; i < top; i += 256) read[i] = 0;
    __syncthreads();
    for (int i = t; i < top; i += 256) {
        const int slot = asked.slot(ids[i]);
        if (slot >= 0) read[slot] = 1;
    }
    __syncthreads();
    for (int i = t; i < top; i += 256) ids[i] = read[i] ? -1 : asked.row(i);
}

// As widen, over those rows. A head with an empty second read has share 0 and keeps its bits.
__global__ __launch_bounds__(256) void recall(float* out, const float* again, const float* first,
                                              const float* second, const int* missing, loop::Visit* visits) {
    static_assert(dim == 256);
    __shared__ float size[4], moved[4], seats[4];
    const int t = threadIdx.x, row = blockIdx.x;
    out += row*heads*dim;
    again += row*heads*dim;
    first += row*heads*2;
    second += row*heads*2;
    missing += row*top;
    float a = 0, b = 0, added = 0, left = 0;
    for (int i = t; i < top; i += 256) left += missing[i] >= 0 ? 1.f : 0.f;
    bool most = false;
#pragma unroll 1
    for (int h = 0; h < heads; ++h) {
        const float share = loop::left_out(first[2*h],first[2*h+1],second[2*h],second[2*h+1]);
        const float x = out[h*dim+t];
        a += x*x;
        added += share;
        most |= share > .5f;
        if (share != 0.f) {
            const float d = share*(again[h*dim+t] - x);
            b += d*d;
            out[h*dim+t] = x+d;
        }
    }
    a = sum256(a,size);
    b = sum256(b,moved);
    left = sum256(left,seats);
    if (t) return;
    loop::Visit& v = visits[row];
    const int before = v.flags>>2, count = int(left) > before ? int(left) : before; // at most top: exact
    v.flags = (count<<2) | (v.flags & loop::switched) | (most ? loop::switched : 0);
    v.rel = fmaxf(v.rel,added/heads);
    v.dose = fmaxf(v.dose,sqrtf(b/(a+1e-20f)));
}
