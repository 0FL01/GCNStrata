#pragma once
// Included inside nemo. D13 lab: column-sparse W8A8 G32 down projections.
//
// The down inputs are (16 tanh(relu(v)/16))^2, so many activation codes are
// exactly zero. A zero code contributes nothing to the int32 dot of its block:
// with input columns contiguous, one decode row reads only the live columns.
// Everything after the integer dot is q8i's arithmetic, unchanged: every block
// still applies fmaf(float(dot), w_scale * a_scale, acc) in ascending order in
// its canonical lane, then the 16, 8, 4, 2, 1 tree. More rows than one keep
// using the row-major copy.
namespace columns {
constexpr int rows = 3072, tile = 64, threads = 512;

enum class Mode { Off, Both, Shared, Ffn, Census };
// Strict and independent of the decode plan. Unset is the release path.
inline Mode mode() {
    static const Mode selected = [] {
        const char* p = std::getenv("NEMO_D13_DENSE");
        if (!p) return Mode::Off;
        const std::string_view name = p;
        if (name == "1") return Mode::Both;
        if (name == "shared") return Mode::Shared;
        if (name == "ffn") return Mode::Ffn;
        if (name == "census") return Mode::Census;
        throw std::runtime_error("invalid NEMO_D13_DENSE");
    }();
    return selected;
}

// Same bytes as Q8_0. Codes: [block][input 0..31][row], scales: [block][row].
// Wide keeps a whole 3072-row column contiguous; otherwise each 64-row tile
// (one CTA) owns a contiguous region holding its codes, then its scales.
template<int K, bool Wide> struct Layout {
    static constexpr size_t bytes = size_t(rows) * K * 34;
    static constexpr unsigned packed = K * tile * 34;
    static constexpr unsigned column = Wide ? rows : tile, block = 32 * column;
    static constexpr unsigned scales = K * block, scale_block = 2 * column;
    static constexpr unsigned code_tile = Wide ? tile : packed, scale_tile = Wide ? 2 * tile : packed;
};

// Host conversion from GGUF Q8_0 rows (34-byte blocks, row-major).
template<int K, bool Wide>
std::vector<unsigned char> convert(const void* raw, size_t bytes) {
    using L = Layout<K, Wide>;
    if (bytes != L::bytes) throw std::runtime_error("invalid Q8 extent for columns");
    std::vector<unsigned char> v(bytes);
    const auto* src = static_cast<const unsigned char*>(raw);
    for (size_t c = 0; c < rows / tile; ++c)
        for (size_t b = 0; b < K; ++b) {
            auto* code = &v[c * L::code_tile + b * L::block];
            auto* scale = &v[L::scales + c * L::scale_tile + b * L::scale_block];
            for (size_t i = 0; i < tile; ++i) {
                const unsigned char* q = src + 34 * ((c * tile + i) * K + b);
                std::memcpy(scale + 2 * i, q, 2);
                for (size_t j = 0; j < 32; ++j) code[j * L::column + i] = q[2 + j];
            }
        }
    return v;
}

// Bit j: input j of this 32-block has a nonzero code. Eight threads per block.
__device__ __forceinline__ unsigned live_inputs(unsigned q, int part) {
    unsigned live = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        if ((q >> (8 * j)) & 255u) live |= 1u << (4 * part + j);
#pragma unroll
    for (int d = 4; d; d >>= 1) live |= __shfl_xor(live, d, 64);
    return live;
}

// Ascending bytes of the live codes and of their input numbers. The owner of
// the last live input pads its group of four with zero codes on that same
// column, so padding neither changes a dot nor touches another cache line.
__device__ __forceinline__ int compact(unsigned q, int part, unsigned char* code, unsigned char* input) {
    const unsigned live = live_inputs(q, part);
    const int n = __builtin_popcount(live);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned v = (q >> (8 * j)) & 255u;
        if (v) {
            const int bit = 4 * part + j, at = __builtin_popcount(live & ((1u << bit) - 1u));
            code[at] = (unsigned char)v;
            input[at] = (unsigned char)bit;
            if (at == n - 1)
                for (int p = at + 1; p & 3; ++p) { code[p] = 0; input[p] = (unsigned char)bit; }
        }
    }
    return n;
}

using Shorts = unsigned short __attribute__((ext_vector_type(4)));
__device__ __forceinline__ float widen(unsigned short bits) {
    __half h;
    __builtin_memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

// One CTA per 64 output rows. Each 16-lane row of a wave is one canonical G32
// lane; its 16 lanes read four rows each, one cache line per live column. A
// round issues Depth groups of four columns for four blocks before using any.
template<int K, int Depth, bool Wide>
__global__ void __launch_bounds__(threads)
project(const unsigned char* __restrict__ w, const q8i::F* __restrict__ x, float* __restrict__ y) {
    using L = Layout<K, Wide>;
    constexpr int loads = 8 * K / threads;
    static_assert(K % 128 == 0 && loads * threads == 8 * K && threads == 32 * (tile / 4));
    __shared__ unsigned code[8 * K], input[8 * K];
    __shared__ float scale[K], part[32][tile];
    __shared__ int groups[K];
    const int t = threadIdx.x;
    q8i::F v[loads];
#pragma unroll
    for (int h = 0; h < loads; ++h) v[h] = x[t + h * threads];
#pragma unroll
    for (int h = 0; h < loads; ++h) {
        const int i = t + h * threads, b = i / 8;
        unsigned q;
        float s;
        q8i::digits(v[h], q, s);
        const int n = compact(q, i % 8, reinterpret_cast<unsigned char*>(code + 8 * b),
                              reinterpret_cast<unsigned char*>(input + 8 * b));
        if (!(i % 8)) { scale[b] = s; groups[b] = (n + 3) / 4; }
    }
    __syncthreads();

    const int g = t / 16, l = t % 16;
    const unsigned char* codes = w + size_t(blockIdx.x) * L::code_tile;
    const unsigned char* scales = w + L::scales + size_t(blockIdx.x) * L::scale_tile;
    float acc[4] = {};
#pragma unroll 1
    for (int m = 0; m < K; m += 128) {
        int left[4], dot[4][4] = {}, most = 0;
        float factor[4];
        Shorts dw[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int b = g + m + 32 * u;
            left[u] = groups[b];
            factor[u] = scale[b];
            dw[u] = *reinterpret_cast<const Shorts*>(scales + (unsigned(b) * L::scale_block + 8u * l));
            most = left[u] > most ? left[u] : most;
        }
#pragma unroll 1
        for (int i = 0; i < most; i += Depth) {
            unsigned q[Depth][4] = {}, c[Depth][4][4] = {};
#pragma unroll
            for (int d = 0; d < Depth; ++d) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (i + d < left[u]) {
                        const int b = g + m + 32 * u;
                        const unsigned from = input[8 * b + i + d];
                        q[d][u] = code[8 * b + i + d];
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            c[d][u][j] = *reinterpret_cast<const unsigned*>(codes +
                                (unsigned(b) * L::block + ((from >> (8 * j)) & 255u) * L::column + 4u * l));
                    }
                }
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int d = 0; d < Depth; ++d) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    // Four columns x four rows of bytes -> one word per row.
                    const unsigned* s = c[d][u];
                    const unsigned a0 = __builtin_amdgcn_perm(s[1], s[0], 0x05010400u);
                    const unsigned a1 = __builtin_amdgcn_perm(s[1], s[0], 0x07030602u);
                    const unsigned b0 = __builtin_amdgcn_perm(s[3], s[2], 0x05010400u);
                    const unsigned b1 = __builtin_amdgcn_perm(s[3], s[2], 0x07030602u);
                    dot[u][0] = __builtin_amdgcn_sdot4(__builtin_amdgcn_perm(b0, a0, 0x05040100u), q[d][u], dot[u][0], false);
                    dot[u][1] = __builtin_amdgcn_sdot4(__builtin_amdgcn_perm(b0, a0, 0x07060302u), q[d][u], dot[u][1], false);
                    dot[u][2] = __builtin_amdgcn_sdot4(__builtin_amdgcn_perm(b1, a1, 0x05040100u), q[d][u], dot[u][2], false);
                    dot[u][3] = __builtin_amdgcn_sdot4(__builtin_amdgcn_perm(b1, a1, 0x07060302u), q[d][u], dot[u][3], false);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[r] = fmaf(float(dot[u][r]), widen(dw[u][r]) * factor[u], acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) part[g][4 * l + r] = acc[r];
    __syncthreads();
    // Canonical partners 16 and 8 from LDS, then 4, 2, 1 across eight lanes.
    const int lane = t % 8, row = t / 8;
    float z = (part[lane][row] + part[lane + 16][row]) + (part[lane + 8][row] + part[lane + 24][row]);
#pragma unroll
    for (int d = 4; d; d >>= 1) z += __shfl_xor(z, d, 64);
    if (!lane) y[blockIdx.x * tile + row] = z;
}

template<int K, int Depth, bool Wide>
void launch(const void* w, const float* x, float* y, hipStream_t s) {
    project<K, Depth, Wide><<<rows / tile, threads, 0, s>>>(
        static_cast<const unsigned char*>(w), reinterpret_cast<const q8i::F*>(x), y);
}

// Totals over all launches: rows, live inputs, groups of four after padding.
template<int K>
__global__ void __launch_bounds__(256) census(const q8i::F* __restrict__ x, unsigned long long* __restrict__ seen) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    unsigned q;
    float s;
    q8i::digits(x[i], q, s);
    const int n = __builtin_popcount(live_inputs(q, i % 8));
    if (!(i % 8)) {
        atomicAdd(seen + 1, (unsigned long long)n);
        atomicAdd(seen + 2, (unsigned long long)((n + 3) / 4));
    }
    if (!i) atomicAdd(seen, 1ull);
}
template<int K>
void count(const float* x, unsigned long long* seen, hipStream_t s) {
    census<K><<<K / 32, 256, 0, s>>>(reinterpret_cast<const q8i::F*>(x), seen);
}

// The variant used by the engine; nemo-columns --bench times all of them.
constexpr int depth = 2;
constexpr bool wide_columns = false;

// Second, column-ordered copy of one down projection, only when selected.
template<int K> struct Down {
    const void* w = nullptr;
    unsigned long long* seen = nullptr;
    size_t runs = 0;
    Down(Layer& l, const char* name, Mode own) {
        const Mode m = mode();
        if (m == Mode::Census) seen = reinterpret_cast<unsigned long long*>(l.alloc(6));
        if (m != Mode::Both && m != own) return;
        const auto key = l.prefix + name;
        const auto& shape = l.model.shape(key);
        if (!l.model.is_q8(key) || shape.size() != 2 || shape[0] != 32 * K || shape[1] != rows)
            throw std::runtime_error("unexpected column projection: " + key);
        const auto v = convert<K, wide_columns>(l.model.data(key), l.model.bytes(key));
        void* p = l.reserve(v.size());
        HIP_OK(hipMemcpy(p, v.data(), v.size(), hipMemcpyHostToDevice));
        w = p;
    }
    // False: the caller runs the stock row projection.
    bool run(const float* x, float* y, hipStream_t s) {
        if (seen) {
            count<K>(x, seen, s);
            HIP_OK(hipGetLastError());
            return false;
        }
        if (!w) return false;
        launch<K, depth, wide_columns>(w, x, y, s);
        HIP_OK(hipGetLastError());
        ++runs;
        return true;
    }
    // Includes warmup. Call with the owning device selected and idle.
    void report(std::ostream& out, const std::string& name) const {
        if (seen) {
            unsigned long long v[3];
            HIP_OK(hipMemcpy(v, seen, sizeof(v), hipMemcpyDeviceToHost));
            const double n = double(std::max(v[0], 1ull));
            out << "d13 " << name << " census rows=" << v[0] << " live=" << v[1] / (n * 32 * K)
                << " groups=" << v[2] / (n * 8 * K) << '\n';
        } else if (w) out << "d13 " << name << " column runs=" << runs << '\n';
    }
};
} // namespace columns
