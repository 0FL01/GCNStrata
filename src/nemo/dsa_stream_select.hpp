#pragma once
// Included in nemo::dsa_detail. Three launches, no inter-CTA waits. Each
// DSA owns its counters; the edge list borrows its as-yet unused partials.
namespace stream_select {
constexpr int bins = 1024, min_n = 8192, max_n = 131072;
constexpr int groups = 256, span = 512;
static_assert(min_n >= 4*256 && max_n < (1<<20)); // clear all counters, no packed sum overflow
static_assert(max_n<=groups*span && 2*max_n<=heads*(top/tile)*stride);
static_assert(top==2048); // pack (#strict, #equal) as strict + (equal << 12)

// Sign and 5 mantissa bits in the central exponent range. Extreme bins
// remain ordered; resolve their full keys too. Stripe canonical zero over
// 64 counters, but treat the entire interval as one bin during selection.
__device__ __forceinline__ unsigned bucket(unsigned k) {
    const int p = k>>18;
    if (k<0x80000000u) return unsigned(min(479,max(0,p-3856)));
    if (k==0x80000000u) return 480;
    return unsigned(min(1023,max(544,p-11472)));
}
// Transpose four adjacent counters so the four reads in gather each
// cover consecutive words, while neighboring score atomics are separated.
__device__ __forceinline__ unsigned slot(unsigned b) { return ((b&3)<<8) | (b>>2); }

// Shared with the large-context path. Same DPP leader and FP32 order;
// when requested, count the coarse bins during the score write itself.
template<bool count>
__global__ __launch_bounds__(128) void score_long(const float* __restrict__ index,
        const float* __restrict__ q, const float* __restrict__ weights,
        unsigned* __restrict__ keys, unsigned* counters, unsigned* hist, int n) {
    using Q4 = float __attribute__((ext_vector_type(4)));
    __shared__ Q4 panel[128];
    const int t = threadIdx.x, lane = t & 7, row = blockIdx.x * 16 + t/8;
    __builtin_memcpy(panel+t, q+t*4, sizeof(Q4));
    if (blockIdx.x<(count ? 3 : 8)) hist[blockIdx.x*128+t] = 0;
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
        if constexpr (count) {
            const unsigned b = bucket(u);
            // Only octet leaders vote. Merge the first bin's peers, including
            // on a partial last wave. Keep the zero vote striped by wave.
            const unsigned first = __builtin_amdgcn_readfirstlane(b);
            const unsigned votes = __popcll(__ballot(b==first));
            if (!(t&63) || b!=first)
                atomicAdd(counters+slot(b==480 ? b+((row>>3)&63) : b), (t&63) ? 1u : votes);
        }
    }
}

// D19: keep the octet reduction local to this scheduling experiment.
// Issue K before staging Q, bind all four LDS heads before each stripe's
// FMAs and finish the reductions before the signed head accumulation.
__device__ __forceinline__ float score_octet_leader(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x104, 15, 15, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 15, 15, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 15, 15, true));
    return v;
}
template<bool count>
__global__ __launch_bounds__(128) void score_ready(const float* __restrict__ index,
        const float* __restrict__ q, const float* __restrict__ weights,
        unsigned* __restrict__ keys, unsigned* counters, unsigned* hist, int n) {
    using Q4 = float __attribute__((ext_vector_type(4)));
    __shared__ Q4 panel[128];
    const int t = threadIdx.x, lane = t & 7, row = blockIdx.x * 16 + t/8;
    if (blockIdx.x<(count ? 3 : 8)) hist[blockIdx.x*128+t] = 0;
    H4 packed[4];
    const unsigned offset = (unsigned(row < n ? row : n-1)*index_stride + unsigned(lane)*2*pair_slots)*sizeof(float);
    const auto* k = reinterpret_cast<const unsigned char*>(index)+offset;
#pragma unroll
    for (int i=0; i<4; ++i) __builtin_memcpy(&packed[i],k+8*i*sizeof(H4),sizeof(H4));
    __builtin_memcpy(panel+t, q+t*4, sizeof(Q4));
    Q4 w;
    __builtin_memcpy(&w, weights, sizeof(w));
    asm volatile("" : "+s"(w) : "s"(keys));
    __syncthreads();
    float dot[ih] = {};
#pragma unroll
    for (int i=0; i<4; ++i) {
        const Q4 v = __builtin_convertvector(packed[i], Q4);
        Q4 a0 = panel[lane+8*i], a1 = panel[32+lane+8*i];
        Q4 a2 = panel[64+lane+8*i], a3 = panel[96+lane+8*i];
        asm("" : "+v"(a0) : "v"(a1),"v"(a2),"v"(a3));
#pragma unroll
        for (int j=0; j<4; ++j) {
            dot[0] += a0[j]*v[j];
            dot[1] += a1[j]*v[j];
            dot[2] += a2[j]*v[j];
            dot[3] += a3[j]*v[j];
        }
        asm("" : "+v"(dot[0]),"+v"(dot[1]),"+v"(dot[2]),"+v"(dot[3]) : : "memory");
    }
#pragma unroll
    for (int h=0; h<ih; ++h) dot[h] = score_octet_leader(dot[h]);
    asm volatile("" : : "v"(dot[0]),"v"(dot[1]),"v"(dot[2]),"v"(dot[3]));
    float s = 0;
#pragma unroll
    for (int h=0; h<ih; ++h)
        s += fmaxf(dot[h], 0.f) * (w[h]*0.04419417382415922f);
    if (!lane && row < n) {
        unsigned u = __float_as_uint(s);
        if ((u << 1) == 0) u = 0;
        u ^= (u >> 31) ? ~0u : 0x80000000u;
        __builtin_memcpy(reinterpret_cast<unsigned char*>(keys) + unsigned(row*4), &u, sizeof(u));
        if constexpr (count) {
            const unsigned b = bucket(u);
            // Only octet leaders vote. Merge the first bin's peers, including
            // on a partial last wave. Keep the zero vote striped by wave.
            const unsigned first = __builtin_amdgcn_readfirstlane(b);
            const unsigned votes = __popcll(__ballot(b==first));
            if (!(t&63) || b!=first)
                atomicAdd(counters+slot(b==480 ? b+((row>>3)&63) : b), (t&63) ? 1u : votes);
        }
    }
}

// hist is the ordinary scratch, cleared only where needed in score_long.
// [0,256) refined counts, [256] reservations, [257,259) bin/rank,
// [259] final bin size, [260] edge maximum, [512,768) ordered CTA counts,
// [768,17152) samples OR CTA summaries for a large edge.
constexpr int large_edge = 4096, readers = 16;
constexpr int samples = 768, cap = 64;
static_assert(samples+cap*256<=65536);
struct Pair { unsigned key, row; };
static_assert(sizeof(Pair)==2*sizeof(unsigned));

__device__ __forceinline__ bool tail(unsigned b) {
    return b==0 || b==479 || b==544 || b==1023;
}
__device__ __forceinline__ unsigned fine(unsigned key, unsigned b) {
    return (key>>(tail(b) ? 23 : 10))&255u;
}

// Four counters per lane. Groups at 544 and 480 align to a lane, so the
// count before the first zero stripe gives the exact quota for ALL zeros.
template<int items>
__global__ __launch_bounds__(256) void gather(const unsigned* keys, int n, const unsigned* counters,
                                              unsigned* hist, Pair* edge) {
    __shared__ unsigned tmp[4], bin, need, zero_need, extent, peak, runner, fine_counts[4], second[4];
    const int t = threadIdx.x, b = blockIdx.x, start = b*items*256+t;
    unsigned v[items], h[4], total = 0;
#pragma unroll
    for (int j=0; j<items; ++j) v[j] = start+j*256<n ? keys[start+j*256] : 0;
#pragma unroll
    for (int j=0; j<4; ++j) {
        h[j] = counters[slot(1023-4*t-j)];
        total += h[j];
    }
    unsigned before = scan(total,tmp)-total;
    if (t==120) zero_need = top-before;
#pragma unroll
    for (int j=0; j<4; ++j) {
        if (before<top && top<=before+h[j]) {
            bin = 1023-4*t-j;
            need = top-before;
            extent = h[j];
            peak = runner = 0;
        }
        before += h[j];
    }
    __syncthreads();
    const bool zero = bin>=480 && bin<544;
    const unsigned c = zero ? 480 : bin;
    const bool large = !zero && extent>large_edge;
    if (!b && !t) {
        if (large) hist[256] = extent;
        hist[257] = c;
        hist[258] = zero ? zero_need : need;
    }
    const int lane = t&63;
    const auto lower = (1ull<<lane)-1;
    unsigned above = 0, same = 0;
    unsigned long long mask[items];
#pragma unroll
    for (int j=0; j<items; ++j) {
        const unsigned k = bucket(v[j]);
        above += __popcll(__ballot(k>c));
        mask[j] = __ballot(start+j*256<n && k==c);
        same += __popcll(mask[j]);
    }
    // Strictly higher bins are final. Only zero ties can be counted now.
    if (!lane) tmp[t>>6] = above + (zero ? same<<12 : 0);
    if (large) {
        // A large edge never needs a sample or per-key global fine atomic.
        // Original keys remain available if the maximum cannot fill the quota.
        unsigned high = 0;
#pragma unroll
        for (int j=0; j<items; ++j)
            if ((mask[j]>>lane)&1) high = max(high,v[j]);
#pragma unroll
        for (int d=32; d; d>>=1) high = max(high,__shfl_xor(high,d,64));
        if (!lane) atomicMax(&peak,high);
        __syncthreads();
        const unsigned m = peak;
        unsigned ties = 0, refined = 0, next = 0;
#pragma unroll
        for (int j=0; j<items; ++j) {
            if (((mask[j]>>lane)&1) && v[j]<m) next = max(next,v[j]);
            ties += __popcll(mask[j] & __ballot(v[j]==m));
            refined += __popcll(mask[j] & __ballot(fine(v[j],c)==fine(m,c)));
        }
        // The global runner-up is either a local maximum or the next
        // distinct key in a block containing the global maximum.
        if (ties<same) {
#pragma unroll
            for (int d=32; d; d>>=1) next = max(next,__shfl_xor(next,d,64));
            if (!lane) atomicMax(&runner,next);
        }
        __syncthreads();
        const unsigned r = runner;
        unsigned other = 0;
#pragma unroll
        for (int j=0; j<items; ++j) {
            other += __popcll(mask[j] & __ballot(v[j]==r));
            other += __popcll(mask[j] & __ballot(fine(v[j],c)==fine(r,c)))<<12;
        }
        if (!lane) {
            second[t>>6] = other;
            tmp[t>>6] = above + (ties<<12);
            fine_counts[t>>6] = refined;
        }
        if (!t) {
            hist[samples+b] = m;
            hist[samples+2*groups+b] = r;
            atomicMax(hist+260,m);
        }
    } else if (!zero && same) {
        unsigned offset = 0;
        if (!lane) offset = atomicAdd(hist+256,same);
        offset = __builtin_amdgcn_readfirstlane(offset);
#pragma unroll
        for (int j=0; j<items; ++j) {
            if ((mask[j]>>lane)&1) {
                const unsigned k = v[j], d = fine(k,c);
                const unsigned at = atomicAdd(hist+d,1u);
                edge[offset+__popcll(mask[j]&lower)] = {k,unsigned(start+j*256)};
                if (at<cap) hist[samples+d*cap+at] = k;
            }
            offset += __popcll(mask[j]);
        }
    }
    __syncthreads();
    if (!t) {
        hist[512+b] = tmp[0]+tmp[1]+tmp[2]+tmp[3];
        if (large) {
            hist[samples+groups+b] = fine_counts[0]+fine_counts[1]+fine_counts[2]+fine_counts[3];
            hist[samples+3*groups+b] = second[0]+second[1]+second[2]+second[3];
        }
    }
}

// Resolve a complete fine bin in registers. A pivot removes all its ties
// at once. The arbitrary reservation order never determines an output ID.
__device__ __forceinline__ unsigned resolve(unsigned key, unsigned size, unsigned& rank) {
    bool active = (threadIdx.x&63)<size;
    if (size==1) return __shfl(key,0,64);
#pragma unroll 1
    for (;;) {
        const unsigned pivot = __shfl(key,__ffsll(__ballot(active))-1,64);
        const unsigned gt = __popcll(__ballot(active && key>pivot));
        const unsigned ge = __popcll(__ballot(active && key>=pivot));
        if (rank<=gt) active = active && key>pivot;
        else if (rank>ge) {
            active = active && key<pivot;
            rank -= ge;
        } else {
            rank -= gt;
            return pivot;
        }
    }
}

// Keep the compact list's byte radix. For a large central bin the high
// 14 bits are known: two 9-bit passes suffice in the same LDS budget.
// Saturated bins instead start at the full key and global rank.
template<int bits>
__device__ __forceinline__ unsigned overflow(const Pair* edge, const unsigned* keys,
        unsigned size, unsigned& rank, unsigned* counts, unsigned* tmp,
        int shift = 24, unsigned prefix = 0) {
    constexpr int width = 1<<bits, stripes = 2048/width;
    static_assert(bits==8 || bits==9);
    __shared__ unsigned next, left;
    const unsigned t = threadIdx.x;
#pragma unroll 1
    for (; shift>=0; shift-=bits) {
#pragma unroll
        for (int j=0; j<stripes; ++j) {
            counts[(width+1)*j+t] = 0;
            if constexpr (bits==9) counts[(width+1)*j+256+t] = 0;
        }
        __syncthreads();
        const unsigned mask = shift+bits>=32 ? 0 : ~0u<<(shift+bits);
#pragma unroll 4
        for (unsigned j=t; j<size; j+=256) {
            const unsigned k = bits==8 ? edge[j].key : keys[j];
            if ((k & mask)==prefix)
                atomicAdd(counts+(width+1)*(t%stripes)+((k>>shift)&(width-1)),1u);
        }
        __syncthreads();
        const unsigned digit = width-1-(width/256)*t;
        unsigned count = 0, high = 0;
#pragma unroll
        for (int j=0; j<stripes; ++j) {
            high += counts[(width+1)*j+digit];
            if constexpr (bits==9) count += counts[(width+1)*j+digit-1];
        }
        count += high;
        const unsigned end = scan(count,tmp);
        if (end-count<rank && rank<=end) {
            const unsigned offset = rank-(end-count);
            const unsigned low = offset>high;
            next = prefix | ((digit-low)<<shift);
            left = offset-(low ? high : 0);
        }
        __syncthreads();
        prefix = next;
        rank = left;
        __syncthreads();
    }
    return prefix;
}

// A concentrated nonzero edge may contain every row. Do not have all
// 256 CTAs rescan it. Each of 16 CTAs then owns a contiguous interval,
// counting positions before it once and carrying both offsets forward.
static_assert(min_n >= readers*512);
__device__ __forceinline__ void crowded(const unsigned* keys, int n, unsigned cut,
                                         unsigned quota, int* selected, unsigned* tmp) {
    const int t = threadIdx.x;
    const int chunk = ((n+readers*256-1)/(readers*256))*256;
    const int begin = blockIdx.x*chunk, end = min(n,begin+chunk);
    if (begin>=end) return;
    unsigned prior = 0;
    for (int i=t; i<begin; i+=256)
        prior += unsigned(keys[i]>cut) + (unsigned(keys[i]==cut)<<12);
    const unsigned prefix = scan(prior,tmp);
    __shared__ unsigned base;
    if (t==255) base = prefix;
    __syncthreads();
    for (int i=begin; i<end; i+=256) {
        const unsigned k = i+t<n ? keys[i+t] : 0;
        const unsigned self = unsigned(k>cut) + (unsigned(i+t<n && k==cut)<<12);
        const unsigned upto = base+scan(self,tmp);
        const unsigned before = upto-self;
        const unsigned pos = k>cut ? before&4095 : top-quota+(before>>12);
        if (self && pos<top) selected[pos] = i+t;
        __syncthreads();
        if (t==255) base = upto;
        __syncthreads();
    }
}
// Resolve the same threshold in every CTA, correct the coarse prefix
// with earlier positions from the edge and scatter directly. The common
// case needs only one pair per thread. No full-row count/prefix launch.
template<int items>
__global__ __launch_bounds__(256) void emit(const unsigned* keys, int n, unsigned* counters,
        unsigned* hist, const Pair* edge, unsigned* state, int* selected) {
    __shared__ unsigned counts[8*257], tmp[4], digit, need, count, prior[4], local[4];
    const int t = threadIdx.x, b = blockIdx.x, lane = t&63, wave = t>>6;
    const int first = b*items*256, base = first+wave*items*64+lane;
    const unsigned size = hist[256], c = hist[257], rank = hist[258];
    const unsigned h = hist[255-t];
    unsigned before = t<b ? hist[512+t] : 0;
    const Pair first_pair = size<=large_edge && unsigned(t) < size ? edge[t] : Pair{};
    unsigned v[items];
#pragma unroll
    for (int j=0; j<items; ++j) v[j] = base+j*64<n ? keys[base+j*64] : 0;
    // score_long no longer owns these words; leave zero for next token.
    if (b<4) counters[256*b+t] = 0;
    unsigned cut = 0x80000000u, quota = rank;
    if (size>large_edge) {
        // Only CTAs whose local maximum is the global one contribute ties.
        // All strict winners are already in higher coarse bins on success.
        cut = hist[260];
        const unsigned peak = cut;
        const unsigned m = t<gridDim.x ? hist[samples+t] : 0;
        const unsigned packed = t<gridDim.x ? hist[512+t] : 0;
        const unsigned ties = m==cut ? packed>>12 : 0;
        before = t<b ? (packed&4095)+(ties<<12) : 0;
        const unsigned end = scan(ties,tmp);
        if (t==255) need = end;
        __syncthreads();
        unsigned r = 0, other = 0;
        if (need<rank) {
            quota -= need;
            r = t<gridDim.x ? hist[samples+2*groups+t] : 0;
            other = t<gridDim.x ? hist[samples+3*groups+t] : 0;
            const unsigned candidate = m==peak ? r : m;
            unsigned high = candidate;
#pragma unroll
            for (int d=32; d; d>>=1) high = max(high,__shfl_xor(high,d,64));
            if (!lane) prior[wave] = high;
            __syncthreads();
            cut = max(max(prior[0],prior[1]),max(prior[2],prior[3]));
            const unsigned equal = candidate!=cut ? 0 : (m==peak ? other&4095 : packed>>12);
            before = t<b ? (packed&4095)+ties+(equal<<12) : 0;
            const unsigned total = scan(equal,tmp);
            if (t==255) need = total;
            __syncthreads();
        }
        if (need<quota) {
            if (b>=readers) return;
            quota = tail(c) ? top : rank;
            cut = overflow<9>(nullptr,keys,n,quota,counts,tmp,tail(c) ? 27 : 9,
                              tail(c) ? 0 : peak & ~0x3ffffu);
            if (!b && !t) { state[0]=cut; state[1]=quota; }
            // Count the actual final digit, not the maximum's digit.
            if (!b) {
                unsigned hits = 0;
                for (int j=t; j<n; j+=256) hits += bucket(keys[j])==c && fine(keys[j],c)==fine(cut,c);
                const unsigned total = scan(hits,tmp);
                if (t==255) hist[259] = total;
            }
            return crowded(keys,n,cut,quota,selected,tmp);
        }
        if (!b) {
            const unsigned hits = t<gridDim.x && fine(m,c)==fine(cut,c) ? hist[samples+groups+t]
                                : m==peak && fine(r,c)==fine(cut,c) ? other>>12 : 0;
            const unsigned total = scan(hits,tmp);
            if (t==255) count = total;
            __syncthreads();
        }
    } else if (c!=480) {
        const unsigned end = scan(h,tmp);
        if (end-h<rank && rank<=end) {
            digit = 255-t;
            need = rank-(end-h);
            count = h;
        }
        __syncthreads();
        if (count<=cap) {
            const unsigned k = lane<count ? hist[samples+digit*cap+lane] : 0;
            quota = need;
            cut = resolve(k,count,quota);
        } else cut = overflow<8>(edge,nullptr,size,quota,counts,tmp);
        if (unsigned(t) < size && first_pair.row < unsigned(first))
            before += unsigned(first_pair.key>cut) + (unsigned(first_pair.key==cut)<<12);
        for (unsigned j=t+256; j<size; j+=256) {
            const Pair p = edge[j];
            if (p.row < unsigned(first)) before += unsigned(p.key>cut) + (unsigned(p.key==cut)<<12);
        }
    }
    if (!b && !t) {
        state[0] = cut;
        state[1] = quota;
        hist[259] = c==480 ? 0 : count;
    }
#pragma unroll
    for (int d=32; d; d>>=1) before += __shfl_xor(before,d,64);
    unsigned long long gt[items], eq[items];
    unsigned own = 0;
#pragma unroll
    for (int j=0; j<items; ++j) {
        gt[j] = __ballot(v[j]>cut);
        eq[j] = __ballot(base+j*64<n && v[j]==cut);
        own += __popcll(gt[j]) + (unsigned(__popcll(eq[j]))<<12);
    }
    if (!lane) {
        prior[wave] = before;
        local[wave] = own;
    }
    __syncthreads();
    unsigned offset = 0;
#pragma unroll
    for (int w=0; w<4; ++w) offset += prior[w] + (w<wave ? local[w] : 0);
    unsigned a = offset&4095, e = top-quota+(offset>>12);
    const auto lower = (1ull<<lane)-1;
#pragma unroll
    for (int j=0; j<items; ++j) {
        const int row = base+j*64;
        if (row<n && v[j]>=cut) {
            const unsigned pos = v[j]>cut ? a+__popcll(gt[j]&lower) : e+__popcll(eq[j]&lower);
            if (pos<top) selected[pos] = row;
        }
        a += __popcll(gt[j]);
        e += __popcll(eq[j]);
    }
}

template<int items>
inline void finish(const unsigned* keys, int n, unsigned* counters, unsigned* hist,
                   Pair* edge, unsigned* state, int* selected, hipStream_t s) {
    const int blocks = (n+items*256-1)/(items*256);
    gather<items><<<blocks,256,0,s>>>(keys,n,counters,hist,edge);
    emit<items><<<blocks,256,0,s>>>(keys,n,counters,hist,edge,state,selected);
}

inline void run(const float* index, const float* iq, const float* iw, unsigned* keys, int n,
                unsigned* counters, unsigned* hist, float* partial, unsigned* state,
                int* selected, hipStream_t s, bool ready = score_plan.ready) {
    (ready ? score_ready<true> : score_long<true>)<<<(n+15)/16,128,0,s>>>(index,iq,iw,keys,counters,hist,n);
    auto* edge = reinterpret_cast<Pair*>(partial);
    if (n<=65536) finish<1>(keys,n,counters,hist,edge,state,selected,s);
    else finish<2>(keys,n,counters,hist,edge,state,selected,s);
}
} // namespace stream_select
