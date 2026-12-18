#pragma once

// Included inside nemo::dsa_detail. Keep the two high-byte passes, then
// combine both low-byte decisions and the stable compaction offsets in LDS.
const bool tight_tail = [] {
    const char* s = std::getenv("NEMO_DSA_TIGHT");
    return s && s[0] == '1' && !s[1];
}();

// One wave owns exactly the position interval used by compact<true>. Only
// keys in the crossing high half can affect the two remaining digits. An
// interval with many identical hits needs just one key and a multiplicity.
// A mixed overflow is explicitly marked for exact replay, never truncated.
constexpr int tail_cap = 30, tail_words = 256*(2 + tail_cap);
__global__ __launch_bounds__(64) void gather_tail(const unsigned* keys, int first,
        const unsigned* state, unsigned* hist, int pitch) {
    const int row = blockIdx.y, b = blockIdx.x, lane = threadIdx.x;
    const int n = first + row, chunk = (n + 255)/256;
    keys += row*pitch;
    hist += row*tail_words;
    unsigned* list = hist + 768 + b*(tail_cap-1);
    const unsigned high = state[2*row];
    const unsigned long long lower = (1ull << lane) - 1;
    unsigned greater = 0, hits = 0, lo = ~0u, hi = 0;
    for (int base = b*chunk; base < (b+1)*chunk && base < n; base += 64) {
        const int i = base + lane;
        const bool valid = i < n && i < (b+1)*chunk;
        const unsigned k = valid ? keys[i] : 0;
        const bool match = valid && (k & 0xffff0000u) == high;
        greater += __popcll(__ballot(valid && (k & 0xffff0000u) > high));
        const auto mask = __ballot(match);
        if (match) {
            lo = k < lo ? k : lo;
            hi = k > hi ? k : hi;
            const unsigned j = hits + __popcll(mask & lower);
            if (!j) hist[512+b] = k;
            else if (j < tail_cap) list[j-1] = k;
        }
        hits += __popcll(mask);
    }
    if (hits > tail_cap) {
#pragma unroll
        for (int i = 32; i; i >>= 1) {
            const unsigned a = __shfl_xor(lo, i, 64), z = __shfl_xor(hi, i, 64);
            lo = a < lo ? a : lo;
            hi = z > hi ? z : hi;
        }
        if (lo != hi) hits = ~0u;
    }
    if (!lane) {
        hist[b] = greater;
        hist[256+b] = hits;
    }
}

// Each lane owns one compact interval. A rare mixed overflow replays the
// row cooperatively for the radix counts (not one serial scan per lane).
// When counting final offsets only overflowing intervals need replay.
__global__ __launch_bounds__(256) void resolve_tail(const unsigned* keys, int first,
        unsigned* state, unsigned* hist, int pitch) {
    __shared__ unsigned bins[256], tmp[4], cut, rank, replay;
    const int row = blockIdx.x, t = threadIdx.x;
    const int n = first + row, chunk = (n + 255)/256;
    keys += row*pitch;
    hist += row*tail_words;
    state += 2*row;
    const unsigned high = state[0];
    const unsigned hits = hist[256+t];
    unsigned greater = hist[t], equal = 0;
    // Keep the common singleton in a contiguous plane, live across both
    // digits and the final count. Only multi-hit intervals chase a list.
    const unsigned single = hits ? hist[512+t] : 0;
    const unsigned* list = hist + 768 + t*(tail_cap-1);
    if (!t) {
        cut = high;
        rank = state[1];
        replay = 0;
    }
    __syncthreads();
    if (hits == ~0u) atomicExch(&replay, 1u);
    __syncthreads();
    const unsigned count = hits > tail_cap ? 1u : hits;
    const unsigned weight = hits > tail_cap ? hits : 1u;
#pragma unroll
    for (int shift = 8; shift >= 0; shift -= 8) {
        bins[t] = 0;
        const unsigned prefix = cut, need = rank;
        const unsigned mask = 0xffffff00u << shift;
        __syncthreads();
        if (replay) {
            for (int i = t; i < n; i += 256) {
                const unsigned k = keys[i];
                if ((k & mask) == prefix) atomicAdd(bins + ((k >> shift) & 255), 1u);
            }
        } else {
            for (unsigned j = 0; j < count; ++j) {
                const unsigned k = j ? list[j-1] : single;
                if ((k & mask) == prefix) atomicAdd(bins + ((k >> shift) & 255), weight);
            }
        }
        __syncthreads();
        const unsigned bin = 255 - t, size = bins[bin];
        const unsigned end = scan(size, tmp);
        if (end - size < need && need <= end) {
            cut = prefix | (bin << shift);
            rank = need - (end - size);
        }
        __syncthreads();
    }
    const unsigned threshold = cut, ties = rank;
    if (hits == ~0u) {
        for (int i = t*chunk; i < (t+1)*chunk && i < n; ++i) {
            const unsigned k = keys[i];
            greater += (k & 0xffff0000u) == high && k > threshold;
            equal += k == threshold;
        }
    } else {
        for (unsigned j = 0; j < count; ++j) {
            const unsigned k = j ? list[j-1] : single;
            greater += k > threshold ? weight : 0;
            equal += k == threshold ? weight : 0;
        }
    }
    hist[t] = scan(greater, tmp) - greater;
    hist[256+t] = top - ties + scan(equal, tmp) - equal;
    if (!t) {
        state[0] = threshold;
        state[1] = ties;
    }
}
