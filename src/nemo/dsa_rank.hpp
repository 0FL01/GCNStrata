#pragma once
// Included inside nemo::dsa_detail. Lab NEMO_D13_RANK=1|4. Based on D12 7fe40cb9.
//
// Stock ranks the scores in one 1024-thread CTA up to 16384 rows (all the work on
// one compute unit) and in six dependent launches above. Here:
//   score_count: the stock scores, and each key is counted in a compressed histogram;
//   rank_gather: finds the bin that holds the last selected key and sets that
//                bin's keys apart. Every other key is already decided;
//   rank_place:  every CTA ranks the few keys set apart on its own, derives its
//                output offsets from them and emits its rows.
// CTAs of one launch never read each other's results, so there is nothing to wait
// for and no fence. The list is the stock one: rows above the threshold in
// position order, then the earliest rows equal to it.

inline int stripes_mode() {
    static const int mode=[] {
        const char* p=std::getenv("NEMO_D13_RANK");
        if (!p) return 0;
        if (std::string_view(p)=="1") return 1;
        if (std::string_view(p)=="4") return 4;
        throw std::runtime_error("invalid NEMO_D13_RANK");
    }();
    return mode;
}

// Monotone compression of the top 14 sortable bits. Each sign gets 1022
// exact central prefixes and two overflow bins. Only if the winning bin
// is saturated do we need to resolve the full 32 bits (four digits).
constexpr int low_bits = 9, coarse_shift = 2*low_bits, coarse_bins = 2048;
constexpr int select_blocks = 256, edge_slots = 16384, max_shards = 4;
constexpr unsigned wanted = top;
__host__ __device__ constexpr unsigned ordinal(unsigned u) {
    const unsigned p = u >> coarse_shift;
    const int d = int(p & 8191) - 3584;
    return ((p >> 13) << 10) | unsigned(d < 0 ? 0 : d > 1023 ? 1023 : d);
}
__host__ __device__ constexpr unsigned expand_bin(unsigned d) {
    return ((d >> 10) << 13) | (3584 + (d & 1023));
}
// Hash hot neighbouring bins across memory channels, but keep the replicas
// of a bin adjacent so that each thread can reduce four with one load.
__host__ __device__ constexpr unsigned bin_slot(unsigned d) { return ((d & 63) << 5) | (d >> 6); }
template<int shards>
__host__ __device__ constexpr unsigned slot(unsigned u, unsigned row) {
    return bin_slot(ordinal(u))*shards + (row & (shards-1));
}

template<int shards>
// score_long with the same lanes and order of sums, for every length.
__global__ __launch_bounds__(128) void score_count(const float* __restrict__ index,
        const float* __restrict__ q, const float* __restrict__ weights,
        unsigned* __restrict__ keys, unsigned* bins, unsigned* limit, int n) {
    using Q4 = float __attribute__((ext_vector_type(4)));
    __shared__ Q4 panel[128];
    const int t = threadIdx.x, lane = t & 7, row = blockIdx.x * 16 + t/8;
    __builtin_memcpy(panel+t, q+t*4, sizeof(Q4));
    if (!blockIdx.x && !t) limit[2] = 0;
    H4 packed[4];
    const float* k = index + (row < n ? row : n-1)*index_stride;
#pragma unroll
    for (int i=0; i<4; ++i) packed[i] = load4(k + (lane+8*i)*2*pair_slots);
    __syncthreads();
    float dot[ih] = {};
#pragma unroll
    for (int i=0; i<4; ++i) {
        const Q4 v = __builtin_convertvector(packed[i], Q4);
#pragma unroll
        for (int h=0; h<ih; ++h) {
            const Q4 a = panel[h*32+lane+8*i];
#pragma unroll
            for (int j=0; j<4; ++j) dot[h] += a[j]*v[j];
        }
    }
    float s = 0;
#pragma unroll
    for (int h=0; h<ih; ++h)
        s += fmaxf(sum_octet_leader(dot[h]), 0.f) * (weights[h]*0.04419417382415922f);
    if (!lane && row < n) {
        unsigned u = __float_as_uint(s);
        if ((u << 1) == 0) u = 0;
        u ^= (u >> 31) ? ~0u : 0x80000000u;
        keys[row] = u;
        atomicAdd(bins + slot<shards>(u,row), 1u);
    }
}

// limit: [0] the edge bin, [1] how many of its keys are selected, [2] its size.
// above: per CTA, keys in higher bins. edge: (key, row) pairs in any order.
template<int items, int shards>
__global__ __launch_bounds__(256) void rank_gather(const unsigned* __restrict__ keys, int n,
        const unsigned* __restrict__ bins, unsigned* limit, unsigned* above, unsigned* edge) {
    constexpr int own = coarse_bins / 256;
    __shared__ unsigned tmp[4], bin, need;
    const int t = threadIdx.x, lane = t & 63, b = blockIdx.x, first = b*items*256 + t;
    unsigned v[items], h[own], total = 0;
#pragma unroll
    for (int j=0; j<items; ++j) v[j] = first+j*256 < n ? keys[first+j*256] : 0;
    // Threads own consecutive bins from the top one down.
    const int high = coarse_bins-1 - own*t;
#pragma unroll
    for (int k=0; k<own; ++k) {
        const unsigned a = bin_slot(high-k)*shards;
        h[k] = 0;
#pragma unroll
        for (int j=0; j<shards; ++j) h[k] += bins[a+j];
    }
#pragma unroll
    for (int k=0; k<own; ++k) total += h[k];
    unsigned run = scan(total,tmp) - total;
#pragma unroll
    for (int k=0; k<own; ++k) {
        if (run < wanted && wanted <= run+h[k]) {
            bin = high-k;
            need = wanted-run;
        }
        run += h[k];
    }
    __syncthreads();
    const unsigned c = bin;
    if (!b && !t) {
        limit[0] = c;
        limit[1] = need;
    }

    unsigned higher = 0, same = 0;
#pragma unroll
    for (int j=0; j<items; ++j) {
        higher += __popcll(__ballot(ordinal(v[j]) > c));
        same += __popcll(__ballot(first+j*256 < n && ordinal(v[j]) == c));
    }
    if (!lane) tmp[t >> 6] = higher;
    unsigned at = 0;
    if (same) { // one reservation per wave
        if (!lane) at = atomicAdd(limit+2, same);
        at = __builtin_amdgcn_readfirstlane(at);
        const auto lower = (1ull << lane)-1;
#pragma unroll
        for (int j=0; j<items; ++j) {
            const int i = first+j*256;
            const bool mine = i < n && ordinal(v[j]) == c;
            const auto mask = __ballot(mine);
            const unsigned slot = at + __popcll(mask & lower);
            if (mine && slot < edge_slots) {
                edge[2*slot] = v[j];
                edge[2*slot+1] = i;
            }
            at += __popcll(mask);
        }
    }
    __syncthreads();
    if (!t) above[b] = tmp[0]+tmp[1]+tmp[2]+tmp[3];
}

// Up to four keys per thread at a time: 1024 of them need a single load.
struct EdgeKeys {
    static constexpr int held = 4, span = held*256;
    unsigned key[held], row[held];
    __device__ __forceinline__ void load(const unsigned* edge, const unsigned* keys, bool all, int from, int m) {
#pragma unroll
        for (int j=0; j<held; ++j) {
            const int i = from + j*256 + int(threadIdx.x);
            if (i < m) {
                key[j] = all ? keys[i] : edge[2*i];
                row[j] = all ? unsigned(i) : edge[2*i+1];
            }
        }
    }
};
static_assert(edge_slots >= EdgeKeys::span);

template<int items, int shards>
__global__ __launch_bounds__(256) void rank_place(const unsigned* __restrict__ keys, int n,
        const unsigned* __restrict__ limit, const unsigned* __restrict__ above,
        const unsigned* __restrict__ edge, unsigned* bins, int* selected) {
    constexpr int held = EdgeKeys::held, span = EdgeKeys::span;
    constexpr int radix = 1 << low_bits, step = radix+1, stripes = 2, own = radix/256;
    __shared__ unsigned hist[step*stripes], tmp[4], digit, need, part[3][4];
    const int t = threadIdx.x, lane = t & 63, wave = t >> 6, b = blockIdx.x;
    const int first = b*items*256, base = first + wave*64*items + lane;

    // One round trip: this CTA's keys and the first 1024 edge keys, valid or not.
    unsigned v[items];
#pragma unroll
    for (int j=0; j<items; ++j) v[j] = base+j*64 < n ? keys[base+j*64] : 0;
    EdgeKeys e;
    e.load(edge, keys, false, 0, span);
    unsigned before = t < b ? above[t] : 0, ties = 0;
    const unsigned coarse = limit[0], size = limit[2];
    const bool tail = (coarse & 1023) == 0 || (coarse & 1023) == 1023;
    unsigned prefix = tail ? 0 : expand_bin(coarse), rank = limit[1];
    // Thousands of equal scores: take the edge bin from the full list instead.
    const bool all = size > edge_slots;
    const int m = all ? n : int(size);
    // The counters are free again: leave them zero for the next token.
    for (int i = b*256+t; i < coarse_bins*shards; i += gridDim.x*256) bins[i] = 0;

    // Start at 14 known bits in the common case. Every tail pass
    // must filter by ordinal as well when the edge list overflowed.
#pragma unroll 1
    for (int shift = tail ? 27 : 9; shift >= 0; shift -= low_bits) {
        const int known = (shift + low_bits) & 31;
#pragma unroll
        for (int i=t; i<step*stripes; i+=256) hist[i] = 0;
        __syncthreads();
#pragma unroll 1
        for (int from = 0; from < m; from += span) {
            if (m > span) e.load(edge, keys, all, from, m);
#pragma unroll
            for (int j=0; j<held; ++j) {
                if (from+j*256+t < m && (shift==27 || (e.key[j] >> known)==prefix) &&
                    (!all || !tail || ordinal(e.key[j])==coarse))
                    atomicAdd(hist + (t%stripes)*step + ((e.key[j] >> shift) & (radix-1)), 1u);
            }
        }
        __syncthreads();
        const int high = radix-1 - own*t;
        unsigned h[own], total = 0;
#pragma unroll
        for (int k=0; k<own; ++k) {
            h[k] = hist[high-k] + hist[step+high-k];
            total += h[k];
        }
        unsigned run = scan(total,tmp) - total;
#pragma unroll
        for (int k=0; k<own; ++k) {
            if (run < rank && rank <= run+h[k]) {
                digit = high-k;
                need = rank-run;
            }
            run += h[k];
        }
        __syncthreads();
        prefix = (prefix << low_bits) | digit;
        rank = need;
    }

    // Exactly wanted-rank keys lie above the threshold, and the first rank keys
    // equal to it are selected too. Offsets of this CTA: earlier rows of each kind.
    const unsigned cut = prefix;
#pragma unroll 1
    for (int from = 0; from < m; from += span) {
        if (m > span) e.load(edge, keys, all, from, m);
#pragma unroll
        for (int j=0; j<held; ++j) {
            const bool earlier = from+j*256+t < m && int(e.row[j]) < first && ordinal(e.key[j]) == coarse;
            before += earlier && e.key[j] > cut;
            ties += earlier && e.key[j] == cut;
        }
    }
#pragma unroll
    for (int d=32; d; d>>=1) {
        before += __shfl_xor(before,d,64);
        ties += __shfl_xor(ties,d,64);
    }
    unsigned count = 0;
#pragma unroll
    for (int j=0; j<items; ++j) {
        count += __popcll(__ballot(v[j] > cut));
        count += __popcll(__ballot(base+j*64 < n && v[j] == cut)) << 16;
    }
    if (!lane) {
        part[0][wave] = before;
        part[1][wave] = ties;
        part[2][wave] = count;
    }
    __syncthreads();
    unsigned a = 0, q = wanted-rank;
#pragma unroll
    for (int w=0; w<4; ++w) {
        a += part[0][w];
        q += part[1][w];
        if (w < wave) {
            a += part[2][w] & 65535;
            q += part[2][w] >> 16;
        }
    }
    const auto lower = (1ull << lane)-1;
#pragma unroll
    for (int j=0; j<items; ++j) {
        const int i = base+j*64;
        const auto gt = __ballot(v[j] > cut), eq = __ballot(i < n && v[j] == cut);
        if (i < n && v[j] >= cut) {
            const unsigned pos = v[j] > cut ? a+__popcll(gt & lower) : q+__popcll(eq & lower);
            if (pos < wanted) selected[pos] = i;
        }
        a += __popcll(gt);
        q += __popcll(eq);
    }
}

struct Select {
    static constexpr size_t words = coarse_bins*max_shards + select_blocks + 16 + 2*edge_slots;
    unsigned *bins, *above, *limit, *edge;
    explicit Select(unsigned* zeroed): bins(zeroed), above(bins+coarse_bins*max_shards), limit(above+select_blocks), edge(limit+16) {}

    template<int shards>
    void run(const float* index, const float* iq, const float* iw, unsigned* keys, int* selected, int n, hipStream_t s) const {
        score_count<shards><<<(n+15)/16,128,0,s>>>(index, iq, iw, keys, bins, limit, n);
        rank<shards>(keys, selected, n, s);
    }
    template<int shards>
    void rank(const unsigned* keys, int* selected, int n, hipStream_t s) const {
        if (n <= 32768) launch<1,shards>(keys, selected, n, s);
        else if (n <= 131072) launch<4,shards>(keys, selected, n, s);
        else launch<8,shards>(keys, selected, n, s);
    }
    template<int items,int shards>
    void launch(const unsigned* keys, int* selected, int n, hipStream_t s) const {
        const int blocks = (n+256*items-1)/(256*items);
        if (blocks > select_blocks) throw std::runtime_error("DSA selection exceeds 524288 rows");
        rank_gather<items,shards><<<blocks,256,0,s>>>(keys, n, bins, limit, above, edge);
        rank_place<items,shards><<<blocks,256,0,s>>>(keys, n, limit, above, edge, bins, selected);
    }
};
