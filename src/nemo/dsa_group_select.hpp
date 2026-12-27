#pragma once
// Included inside nemo::dsa_detail. Keep score_tiled and the final ordered
// scatter unchanged. Only the coarse boundary can change either offset.
namespace group_select {
constexpr int blocks = 16, words = blocks * stream_select::bins;
constexpr int segments = 256, data = 1024, capacity = 4096;
static_assert(words == 16384 && data + 2*capacity <= words);
static_assert(hist_words_per_row(16,16384)>=words && hist_words_per_row(16,65536)>=words);
static_assert(top < 4096); // pack strict + (equal << 12), up to 2^20-1 ties

inline bool enabled() {
    static const bool on = [] {
        const char* p = std::getenv("NEMO_D19_GROUP");
        return p && p[0]=='1' && !p[1];
    }();
    return on;
}

// Coarse monotone bins, with the reserved zero interval striped as in
// stream_select. Each CTA writes its own complete set, no global clear.
__global__ __launch_bounds__(256) void coarse(const unsigned* keys, int first, int pitch,
                                              unsigned* hist) {
    __shared__ unsigned bins[1024];
    const int t = threadIdx.x, r = blockIdx.y, b = blockIdx.x;
    keys += r*pitch;
    hist += r*words + b*1024;
#pragma unroll
    for (int j=0; j<4; ++j) bins[t+j*256] = 0;
    __syncthreads();
#pragma unroll 4
    for (int i=b*256+t; i<first+r; i+=blocks*256) {
        const unsigned c = stream_select::bucket(keys[i]);
        atomicAdd(bins+(c==480 ? c+(t&63) : c),1u);
    }
    __syncthreads();
#pragma unroll
    for (int j=0; j<4; ++j) hist[t+j*256] = bins[t+j*256];
}

// Recycle this row's histogram after the scan barrier. [0,512) holds
// compact offsets, [512,516) the boundary, quota, size and reservation.
__global__ __launch_bounds__(256) void boundary(unsigned* hist) {
    using Four = unsigned __attribute__((ext_vector_type(4)));
    __shared__ unsigned tmp[4], zero_need;
    const int t = threadIdx.x;
    hist += blockIdx.x*words;
    Four counts = {};
#pragma unroll
    for (int b=0; b<blocks; ++b) {
        Four v;
        __builtin_memcpy(&v,hist+b*1024+(255-t)*4,sizeof(v));
        counts += v;
    }
    const unsigned total = counts[0]+counts[1]+counts[2]+counts[3];
    unsigned before = scan(total,tmp)-total;
    if (t==120) zero_need = top-before; // immediately before bin 543
    __syncthreads();
#pragma unroll
    for (int j=3; j>=0; --j) {
        if (before<top && top<=before+counts[j]) {
            const unsigned c = (255-t)*4+j;
            const bool zero = c>=480 && c<544;
            hist[512] = zero ? 480 : c;
            hist[513] = zero ? zero_need : top-before;
            hist[514] = zero ? 0 : counts[j];
            hist[515] = 0;
        }
        before += counts[j];
    }
}

// One wave per original compact segment. Count known winners and keep
// (key,segment) only at the boundary. Reservation order is immaterial:
// these records are never emitted, only counted. Zero is already exact.
__global__ __launch_bounds__(64) void gather(const unsigned* keys, int first, int pitch,
                                             unsigned* hist) {
    const int lane = threadIdx.x, r = blockIdx.y, b = blockIdx.x;
    const int n = first+r, chunk = (n+255)/256, end = min(n,(b+1)*chunk);
    keys += r*pitch;
    hist += r*words;
    const unsigned c = hist[512];
    if (hist[514]>capacity) return;
    unsigned packed = 0;
    for (int base=b*chunk; base<end; base+=64) {
        const int i = base+lane;
        const unsigned k = i<end ? keys[i] : 0;
        const unsigned u = stream_select::bucket(k);
        packed += __popcll(__ballot(u>c));
        const auto mask = __ballot(i<end && u==c);
        if (c==480) packed += __popcll(mask)<<12;
        else if (mask) {
            unsigned start = 0;
            if (!lane) start = atomicAdd(hist+515,unsigned(__popcll(mask)));
            start = __shfl(start,0,64);
            if (i<end && u==c) {
                const unsigned pos = start+__popcll(mask & ((1ull<<lane)-1));
                hist[data+pos] = k;
                hist[data+capacity+pos] = b;
            }
        }
    }
    if (!lane) hist[b] = packed;
}

// One CTA per row. Resolve typical edges entirely in LDS. A saturated
// nonzero bin falls back to the original immutable keys, never truncation.
__global__ __launch_bounds__(256) void resolve(const unsigned* keys, int first, int pitch,
                                               unsigned* hist, unsigned* state) {
    __shared__ unsigned edge[capacity], bins[8*257], counts[256], tmp[4];
    const int t = threadIdx.x, r = blockIdx.x, n = first+r;
    hist += r*words;
    keys += r*pitch;
    const unsigned c = hist[512];
    const int size = hist[514];
    const bool large = size>capacity;
    unsigned rank = large ? top : hist[513], key = 0x80000000u;
    counts[t] = large ? 0 : hist[t];
    if (!large) for (int i=t; i<size; i+=256) edge[i] = hist[data+i];
    __syncthreads();
    if (c!=480) {
        if (size<=64) {
            const int lane = t&63;
            key = stream_select::resolve(lane<size ? edge[lane] : 0,size,rank);
        } else {
            // Interior bins fix 14 bits; clamped tails can span exponents.
            // A full-row fallback ranks globally, not within the coarse bin.
            const bool full = large || stream_select::tail(c);
            key = stream_select::overflow<9>(nullptr,large ? keys : edge,large ? n : size,
                rank,bins,tmp,full ? 27 : 9,full ? 0u : (edge[0]&~0x3ffffu));
        }
        if (large) {
            const int chunk = (n+255)/256, lane = t&63;
            for (int b=t>>6; b<256; b+=4) {
                unsigned packed = 0;
                const int end = min(n,(b+1)*chunk);
                for (int base=b*chunk; base<end; base+=64) {
                    const int i = base+lane;
                    const unsigned v = i<end ? keys[i] : 0;
                    packed += __popcll(__ballot(v>key));
                    packed += __popcll(__ballot(i<end && v==key))<<12;
                }
                if (!lane) counts[b] = packed;
            }
        } else {
            for (int i=t; i<size; i+=256) {
                const unsigned v = edge[i];
                if (v>=key) atomicAdd(counts+hist[data+capacity+i],v>key ? 1u : 4096u);
            }
        }
        __syncthreads();
    }
    const unsigned count = counts[t], prior = scan(count,tmp)-count;
    hist[t] = prior&4095;
    hist[256+t] = top-rank+(prior>>12);
    if (!t) {
        state[2*r] = key;
        state[2*r+1] = rank;
    }
}
} // namespace group_select
