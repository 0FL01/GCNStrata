#pragma once
// Included inside nemo::moe_detail. D13: the single-token expert route.
//
// The released route is eight dependent launches:
//     gate+select, compress, pack, up, pack, down, mix, expand
// gate and compress share only their input, and both packs and the mix are
// short passes between two bank reads. Here they are four, same arithmetic:
//     gate+select | compress (| K, V, Q)  ->  pack+up+pack  ->  down+mix  ->  expand
// Expression text is copied from the kernels it replaces; nemo-lane compares
// every intermediate bit for bit.

constexpr int lane_gate = experts / 8;                       // CTAs, eight router rows each
constexpr int lane_compress = latent / q8i::fused_rows;      // CTAs, sixteen rows each
constexpr int lane_attention = (2 + dsa_detail::heads) * dsa_detail::dim / q8i::fused_rows;

// Four BF16 weights stay in two registers until they are used.
using Half4 = unsigned __attribute__((ext_vector_type(2)));
__device__ __forceinline__ gate_detail::Quad widen(Half4 h) {
    return gate_detail::Quad{__uint_as_float(h[0] << 16), __uint_as_float(h[0] & 0xffff0000u),
                             __uint_as_float(h[1] << 16), __uint_as_float(h[1] & 0xffff0000u)};
}

// route_raw<true> with eight experts sharing one LDS copy of the input.
__device__ __forceinline__ void gate_select(const float* __restrict__ gate, const float* __restrict__ x,
                                            float* logits, const float* __restrict__ bias, int* ids,
                                            float* weights, unsigned* counter) {
    using gate_detail::Quad;
    constexpr int steps = embed / 512, inputs = embed / 4, threads = 512;
    static_assert(inputs > threads && inputs <= 2*threads);
    __shared__ Quad panel[inputs];
    __shared__ bool last;
    const int t = threadIdx.x, lane = t & 63, expert = blockIdx.x * 8 + (t >> 6);
    const auto* w = reinterpret_cast<const Half4*>(gate) + expert * inputs;
    const auto* v = reinterpret_cast<const Quad*>(x);
    Half4 raw[steps][2];
#pragma unroll
    for (int j = 0; j < steps; ++j) {
        raw[j][0] = w[j*128 + lane];
        raw[j][1] = w[j*128 + lane + 64];
    }
    Quad head = v[t], tail = {};
    if (t < inputs - threads) tail = v[threads + t];
    __builtin_amdgcn_sched_barrier(0);
    panel[t] = head;
    if (t < inputs - threads) panel[threads + t] = tail;
    __syncthreads();

    Quad a = {}, b = {};
#pragma unroll
    for (int j = 0; j < steps; ++j) {
        const int i = j * 128 + lane;
        Quad wa = widen(raw[j][0]), wb = widen(raw[j][1]), xa = panel[i], xb = panel[i+64];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            a[c] = fmaf(wa[c], xa[c], a[c]);
            b[c] = fmaf(wb[c], xb[c], b[c]);
        }
        // Bound live registers: the attention rows share this kernel.
        if (j + 1 < steps) __builtin_amdgcn_sched_barrier(0);
    }
    float result = gate_detail::reduce_quads(a + b);
    if (!lane) logits[expert] = result;
    __threadfence();
    __syncthreads();
    if (!t) last = atomicAdd(counter, 1u) == unsigned(lane_gate - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (t < 64) select_row<true>(logits, bias, ids, weights, t);
    if (!t) *counter = 0;
}

// Sixteen dense Q8 rows of a 3072-wide input: q8i::prefetch<96,8,1> per row,
// but with all three weight blocks requested before the first use.
__device__ __forceinline__ void dense_tile(const void* weights, const float* __restrict__ x,
                                           float* y, int count, int first) {
    using q8i::I;
    using q8i::F;
    constexpr int K = embed / 32, inputs = 8 * K, parts = K / 32, threads = 32 * q8i::fused_rows;
    static_assert(threads == 512 && K % 32 == 0 && inputs <= 2 * threads);
    __shared__ I code[2 * K];
    __shared__ float scale[K];
    const auto* w = static_cast<const I*>(weights);
    const int t = threadIdx.x, lane = t % 32, row = first + t / 32, S = count * K;
    F v[2] = {};
    I lo[parts], hi[parts];
    __half dw[parts];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int i = t + threads * h;
        if (i < inputs) v[h] = reinterpret_cast<const F*>(x)[i];
    }
#pragma unroll
    for (int p = 0; p < parts; ++p) {
        const int j = row * K + lane + 32 * p;
        lo[p] = w[j];
        hi[p] = w[S + j];
        dw[p] = reinterpret_cast<const __half*>(w + 2 * S)[j];
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int i = t + threads * h;
        if (i < inputs) {
            unsigned q;
            float s;
            q8i::digits(v[h], q, s);
            reinterpret_cast<unsigned*>(code)[i] = q;
            if (!(i % 8)) scale[i / 8] = s;
        }
    }
    __syncthreads();
    float z = 0;
#pragma unroll
    for (int p = 0; p < parts; ++p) {
        const int k = lane + 32 * p;
        z = q8i::update(lo[p], hi[p], __half2float(dw[p]), code[2 * k], code[2 * k + 1], scale[k], z);
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) z += __shfl_xor(z, d, 64);
    if (!lane) y[row] = z;
}

// Router first: its last CTA still has to select. The grid ends after the
// latent rows, or after K, V and Q of the attention running beside it.
__global__ void __launch_bounds__(512)
lane_front(const float* __restrict__ gate, const float* __restrict__ bias, const void* compress,
           const float* __restrict__ shortcut, float* logits, int* ids, float* weights,
           unsigned* counter, float* z, const void* wk, const void* wv, const void* wq,
           const float* __restrict__ x, float* kv, float* q) {
    using dsa_detail::dim;
    static_assert(latent % q8i::fused_rows == 0 && dim % q8i::fused_rows == 0);
    if (blockIdx.x < unsigned(lane_gate)) {
        gate_select(gate, shortcut, logits, bias, ids, weights, counter);
        return;
    }
    int row = (int(blockIdx.x) - lane_gate) * q8i::fused_rows, count = latent;
    const void* w = compress;
    const float* in = shortcut;
    float* y = z;
    if (row >= latent) {
        row -= latent;
        in = x;
        if (row < dim) { w = wk; y = kv; count = dim; }
        else if (row < 2*dim) { w = wv; y = kv + dim; count = dim; row -= dim; }
        else { w = wq; y = q; count = dsa_detail::heads * dim; row -= 2*dim; }
    }
    dense_tile(w, in, y, count, row);
}

namespace mx_single {
// One lane of pack<>: i is its position in the row, a and b the words of its
// group of four (valid on every lane), m the peak of its group of 32.
__device__ __forceinline__ void encode(float v, int i, unsigned& a, unsigned& b, float& m) {
    m = fabsf(v);
#pragma unroll
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor(m, d, 64));
    float z = m > 0.f ? v * (127.f / m) : 0.f;
    float h = nearbyintf(z);
    int l = int(nearbyintf((z - h) * 254.f));
    int shift = 8 * (i & 3);
    a = (unsigned(int(h)) & 255u) << shift;
    b = (unsigned(l) & 255u) << shift;
#pragma unroll
    for (int d = 2; d; d >>= 1) {
        a |= __shfl_xor(a, d, 64);
        b |= __shfl_xor(b, d, 64);
    }
}
template<int Blocks>
__device__ __forceinline__ void publish(ActivationRow<Blocks>& row, int col, int i, unsigned a, unsigned b, float m) {
    if (!(i & 3)) {
        int half = (i / 16) & 1, word = (i / 4) & 3;
        reinterpret_cast<unsigned*>(&row.digit[half][col])[word] = a;
        reinterpret_cast<unsigned*>(&row.digit[half+2][col])[word] = b;
    }
    if (!(i & 31)) row.scale[col] = m / (127.f * 254.f);
}

// The arithmetic half of project_rows: two output rows per lane group.
template<int Lanes, int Steps, int Blocks>
__device__ __forceinline__ void dot_rows(const ActivationRow<Blocks>& panel, const Words (&w)[Steps][2],
                                         const unsigned (&e)[Steps][2], int lane, float (&v)[2]) {
#pragma unroll
    for (int j = 0; j < Steps; ++j) {
        int b = lane + j*Lanes;
        Words digit[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) digit[p] = panel.digit[p][b];
        float factor = panel.scale[b];
        int hi[2] = {}, lo[2] = {};
#pragma unroll
        for (int q = 0; q < 8; ++q) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                unsigned a = unpack(w[j][r][q&3] >> (q >= 4 ? 4 : 0));
                hi[r] = __builtin_amdgcn_sdot4(a, digit[q/4][q&3], hi[r], false);
                lo[r] = __builtin_amdgcn_sdot4(a, digit[2+q/4][q&3], lo[r], false);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            unsigned exponent = e[j][r];
            float scale = __uint_as_float(exponent ? exponent << 23 : 0x00400000u);
            float dot = float(hi[r]*254 + lo[r]) * factor;
            v[r] += scale * (0.5f * dot);
        }
        if (j+1 < Steps) __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) v[r] = reduce<Lanes>(v[r]);
}

// pack<24>, project_rows<true>, pack<128>. The latent row is encoded straight
// into LDS while the bank reads are in flight. A CTA owns 32 hidden rows,
// exactly one packed block, so it can encode what it has just activated.
__global__ void __launch_bounds__(128)
up_pack(const Words* __restrict__ bank, const int* __restrict__ ids,
        const float* __restrict__ z, Packed* __restrict__ packed) {
    constexpr int blocks = latent/32, lanes = 8, steps = blocks/lanes, inputs = latent/threads<true>;
    static_assert(threads<true> == 128 && tile<true> == 32 && inputs*threads<true> == latent);
    __shared__ ActivationRow<blocks> panel;
    __shared__ float active[32];
    int t = threadIdx.x, k = blockIdx.y;
    int lane = t % lanes, row = blockIdx.x * tile<true> + 2*(t / lanes);
    int base = (ids[k]*hidden + row)*blocks + lane;
    const auto* scales = reinterpret_cast<const unsigned char*>(bank + bank_blocks);
    float x[inputs];
#pragma unroll
    for (int j = 0; j < inputs; ++j) x[j] = z[j*threads<true> + t];
    Words w[steps][2];
    unsigned e[steps][2];
#pragma unroll
    for (int j = 0; j < steps; ++j) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int i = base + r*blocks + j*lanes;
            w[j][r] = bank[i];
            e[j][r] = scales[i];
        }
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int j = 0; j < inputs; ++j) {
        const int i = j*threads<true> + t;
        unsigned a, b;
        float m;
        encode(x[j], i, a, b, m);
        publish(panel, i / 32, i, a, b, m);
    }
    __syncthreads();
    float v[2] = {};
    dot_rows<lanes>(panel, w, e, lane, v);
    if (!lane) {
#pragma unroll
        for (int r = 0; r < 2; ++r) active[2*(t / lanes) + r] = activate(v[r]);
    }
    __syncthreads();
    if (t < 32) {
        unsigned a, b;
        float m;
        encode(active[t], t, a, b, m);
        publish(reinterpret_cast<ActivationRow<hidden/32>*>(packed)[k], blockIdx.x, t, a, b, m);
    }
}

// project_rows<false>, then mix_norm in the last CTA to finish.
__global__ void __launch_bounds__(256)
down_mix(const Words* __restrict__ bank, const int* __restrict__ ids, const Packed* __restrict__ packed,
         float* rows, const float* __restrict__ weights, const float* __restrict__ norm, float* out,
         unsigned* counter) {
    constexpr int blocks = hidden/32, lanes = 64, steps = blocks/lanes;
    static_assert(threads<false> == 256 && threads<false> == 2*blocks && latent == 3*threads<false>);
    __shared__ ActivationRow<blocks> panel;
    __shared__ float partial[4];
    __shared__ bool last;
    int t = threadIdx.x, pick = blockIdx.y;
    int lane = t % lanes, row = blockIdx.x * tile<false> + 2*(t / lanes);
    int base = (ids[pick]*latent + row)*blocks + lane;
    const auto& src = reinterpret_cast<const ActivationRow<blocks>*>(packed)[pick];
    const auto* scales = reinterpret_cast<const unsigned char*>(bank + bank_blocks);
    int plane = t/blocks, col = t%blocks;
    Words first = src.digit[plane][col], second = src.digit[plane+2][col];
    float activation_scale;
    if (t < blocks) activation_scale = src.scale[t];
    Words w[steps][2];
    unsigned e[steps][2];
#pragma unroll
    for (int j = 0; j < steps; ++j) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int i = base + r*blocks + j*lanes;
            w[j][r] = bank[i];
            e[j][r] = scales[i];
        }
    }
    __builtin_amdgcn_sched_barrier(0);
    panel.digit[plane][col] = first;
    panel.digit[plane+2][col] = second;
    if (t < blocks) panel.scale[t] = activation_scale;
    __syncthreads();
    float y[2] = {};
    dot_rows<lanes>(panel, w, e, lane, y);
    if (!lane) {
#pragma unroll
        for (int r = 0; r < 2; ++r) rows[pick*latent + row+r] = y[r];
    }

    // Same publication order as route_raw.
    __threadfence();
    __syncthreads();
    if (!t) last = atomicAdd(counter, 1u) == gridDim.x*gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    float v[3] = {};
#pragma unroll
    for (int k = 0; k < picks; ++k) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
            v[j] = fmaf(weights[k], read_logit<true>(rows + k*latent + j*256 + t), v[j]);
    }
    float ss = sum_wave(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    if (!(t & 63)) partial[t >> 6] = ss;
    __syncthreads();
    ss = (partial[0]+partial[1]) + (partial[2]+partial[3]);
    float inv = rsqrtf(ss / latent + 1.e-5f);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        int i = t + j*256;
        out[i] = v[j] * inv * norm[i];
    }
    if (!t) *counter = 0;
}
} // namespace mx_single
