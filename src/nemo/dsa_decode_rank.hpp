#pragma once

// Included inside nemo::dsa_detail. Single E4M3 decode query, 16K < n <= 128K.
// score_long already cleared hist[0..1024). No persistent counters or score
// atomics. Two byte histograms, exact boundary + CTA counts, stock scatter.
namespace decode_rank {
// hist[0:512] histograms; [512:516] coarse bin/rank/cardinality and
// refined cardinality (0: zero bypass, >64: overflow); [1280:1536] CTA counts.
constexpr int slots = 64, samples = 1536;
static_assert(samples + slots*256 <= 256*256 && top == 2048);

// Monotone buckets on sortable uint keys. Keep three mantissa bits near
// unit magnitude, collapse the tails and dedicate one bin to canonical zero.
__device__ __forceinline__ unsigned coarse(unsigned k) {
    const int p = int(k >> 20);
    if (k < 0x80000000u) return unsigned(min(127,max(0,p-960)));
    if (k == 0x80000000u) return 128;
    return unsigned(min(255,max(129,p-2880)));
}

__device__ __forceinline__ unsigned digit(unsigned k, unsigned c) {
    // Saturated bins span up to eleven high bits within one sign. In
    // those bins use the next eight bits after sign, not mantissa bits.
    const bool tail = c == 0 || c == 127 || c == 129 || c == 255;
    return (k >> (tail ? 23 : 12)) & 255;
}

// All lanes receive {descending rank within bin, bin ID, bin count}.
struct Boundary { unsigned rank, bin, size; };
__device__ __forceinline__ Boundary find_bin(unsigned count, unsigned rank) {
    __shared__ unsigned tmp[4];
    __shared__ Boundary winner;
    const unsigned end = scan(count,tmp), before = end-count;
    if (before < rank && rank <= end) winner = {rank-before,255u-threadIdx.x,count};
    __syncthreads();
    return winner;
}

__global__ __launch_bounds__(256) void bucket(const unsigned* keys, int n, unsigned* hist) {
    __shared__ unsigned bins[8*257];
    const int t = threadIdx.x, i = blockIdx.x*512+t;
    const unsigned a = i<n ? keys[i] : 0, b = i+256<n ? keys[i+256] : 0;
#pragma unroll
    for (int j=0; j<8; ++j) bins[j*257+t] = 0;
    __syncthreads();
    unsigned* stripe = bins+(t&7)*257;
    if (i<n) atomicAdd(stripe+coarse(a),1u);
    if (i+256<n) atomicAdd(stripe+coarse(b),1u);
    __syncthreads();
    unsigned count = 0;
#pragma unroll
    for (int j=0; j<8; ++j) count += bins[j*257+t];
    if (count) atomicAdd(hist+t,count);
}

__global__ __launch_bounds__(256) void split(const unsigned* keys, int n, unsigned* hist) {
    const int t = threadIdx.x, i = blockIdx.x*512+t;
    const unsigned a = i<n ? keys[i] : 0, b = i+256<n ? keys[i+256] : 0;
    const Boundary c = find_bin(hist[255-t],top);
    if (!blockIdx.x && !t) {
        hist[512] = c.bin;
        hist[513] = c.rank;
        hist[514] = c.size;
    }
    if (c.bin == 128) return; // even an all-zero row needs no reservations
#pragma unroll
    for (int j=0; j<2; ++j) {
        const unsigned k = j ? b : a;
        if (i+256*j<n && coarse(k)==c.bin) {
            const unsigned d = digit(k,c.bin);
            const unsigned slot = atomicAdd(hist+256+d,1u);
            if (slot<slots) hist[samples+d*slots+slot] = k;
        }
    }
}

// One full wave holds the boundary. Up to eight keys: compare every pair
// concurrently, breaking ties by reservation slot only to elect a value.
// The eventual scatter uses *position*, never that arbitrary slot order.
__device__ __forceinline__ unsigned wave_cut(unsigned k, unsigned size, unsigned rank) {
    const unsigned lane = threadIdx.x & 63;
    if (size == 1) return __shfl(k,0,64);
    if (size <= 8) {
        const unsigned i = lane>>3, j = lane&7;
        const unsigned x = __shfl(k,i,64), y = __shfl(k,j,64);
        const auto higher = __ballot(j<size && (y>x || (y==x && j<i)));
        const unsigned order = __popcll((higher>>(8*i))&255ull);
        const auto winners = __ballot(i<size && order+1==rank);
        return __shfl(k,(__ffsll(winners)-1) >> 3,64);
    }
    // Pivot on an active lane. Every iteration eliminates at least the
    // pivot, including all its ties; no fixed iteration or precision cap.
    bool active = lane<size;
#pragma unroll 1
    for (;;) {
        const unsigned pivot = __shfl(k,__ffsll(__ballot(active))-1,64);
        const unsigned high = __popcll(__ballot(active && k>pivot));
        const unsigned ge = __popcll(__ballot(active && k>=pivot));
        if (rank<=high) active = active && k>pivot;
        else if (rank>ge) {
            active = active && k<pivot;
            rank -= ge;
        } else return pivot;
    }
}

// A full bin is not a certificate. On overflow restart at the original
// rank over ALL keys, including competing saturated prefixes. No truncated
// list, stale slots or assumptions about score distribution on this path.
__device__ __forceinline__ unsigned overflow_cut(const unsigned* keys, int n, unsigned& rank) {
    __shared__ unsigned bins[8*257];
    const int t = threadIdx.x;
    unsigned prefix = 0;
    rank = top;
#pragma unroll 1
    for (int shift=24; shift>=0; shift-=8) {
#pragma unroll
        for (int j=0; j<8; ++j) bins[j*257+t] = 0;
        __syncthreads();
        for (int i=t; i<n; i+=256) {
            const unsigned k = keys[i];
            if ((k & (0xffffff00u<<shift)) == prefix)
                atomicAdd(bins+(t&7)*257+((k>>shift)&255),1u);
        }
        __syncthreads();
        unsigned count = 0;
#pragma unroll
        for (int j=0; j<8; ++j) count += bins[j*257+255-t];
        const Boundary next = find_bin(count,rank);
        prefix |= next.bin<<shift;
        rank = next.rank;
        __syncthreads();
    }
    return prefix;
}

__global__ __launch_bounds__(256) void count_rows(const unsigned* keys, int n,
                                                  unsigned* hist, unsigned* state) {
    __shared__ unsigned totals[4];
    const int t = threadIdx.x, b = blockIdx.x, i = b*512+t;
    const unsigned a = i<n ? keys[i] : 0, z = i+256<n ? keys[i+256] : 0;
    const unsigned coarse_bin = hist[512], rank = hist[513];
    unsigned cut = 0x80000000u, need = rank;
    if (coarse_bin != 128) {
        const Boundary edge = find_bin(hist[511-t],rank);
        if (!b && !t) hist[515] = edge.size;
        if (edge.size <= slots) {
            const unsigned* values = hist+samples+edge.bin*slots;
            const unsigned lane = t&63;
            const unsigned k = lane<edge.size ? values[lane] : 0;
            cut = wave_cut(k,edge.size,edge.rank);
            const auto higher = __ballot(lane<edge.size && k>cut);
            need = edge.rank-__popcll(higher);
        } else {
            __syncthreads();
            cut = overflow_cut(keys,n,need);
        }
    } else if (!b && !t) hist[515] = 0;
    if (!b && !t) {
        state[0] = cut;
        state[1] = need;
    }
    const unsigned gt = __popcll(__ballot(a>cut)) + __popcll(__ballot(z>cut));
    const unsigned eq = __popcll(__ballot(i<n && a==cut)) + __popcll(__ballot(i+256<n && z==cut));
    if (!(t&63)) totals[t>>6] = gt + (eq<<16);
    __syncthreads();
    if (!t) hist[1280+b] = totals[0]+totals[1]+totals[2]+totals[3];
}

inline void select(const unsigned* keys, int n, unsigned* hist, unsigned* state,
                   int* selected, hipStream_t s) {
    const int blocks = (n+511)/512;
    bucket<<<blocks,256,0,s>>>(keys,n,hist);
    split<<<blocks,256,0,s>>>(keys,n,hist);
    count_rows<<<blocks,256,0,s>>>(keys,n,hist,state);
    scatter_long<2><<<blocks,64,0,s>>>(keys,n,hist,state,selected);
}
} // namespace decode_rank
