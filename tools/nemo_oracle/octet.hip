// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/octet.hip -o nemo-octet
// Synthetic differential and symmetric interleaved timing probe for D13 LM-head Q8 plane modes.
#include "../../src/nemo/graph.hpp"

namespace {
using nemo::check;
using nemo::QBlock;

template<class T> auto device(size_t count) {
    void* p = nullptr;
    HIP_OK(hipMalloc(&p, count * sizeof(T)));
    return std::unique_ptr<T, decltype(&hipFree)>(static_cast<T*>(p), &hipFree);
}
__half half_bits(uint16_t u) { __half h; std::memcpy(&h, &u, 2); return h; }

// Independent raw GGUF Q8_0 reference before in-place plane repacking.
__global__ void raw_head(const QBlock* __restrict__ w, const float* __restrict__ x,
                         float* __restrict__ out, int blocks, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 64;
    if (row >= rows) return;
    int lane = threadIdx.x % 64, off = (lane % 4) * 8;
    float acc = 0;
    for (int i = lane / 4; i < blocks; i += 16) {
        const QBlock& b = w[size_t(row) * blocks + i];
        float dot = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) dot = fmaf(float(b.q[off + j]), x[32 * i + off + j], dot);
        acc = fmaf(__half2float(b.d), dot, acc);
    }
    for (int d = 32; d; d >>= 1) acc += __shfl_down(acc, d, 64);
    if (!lane) out[row] = acc;
}

void fill_extrema(std::vector<QBlock>& weights, std::vector<float>& inputs, int in, int out) {
    const int blocks = in / 32;
    std::mt19937 rng(90613);
    for (auto& b : weights) {
        b.d = __float2half((int(rng() % 2049) - 1024) / 31001.f);
        for (auto& q : b.q) q = static_cast<signed char>(int(rng() >> 24) - 128);
    }
    constexpr uint16_t scales[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x7bff, 0xfbff};
    constexpr signed char alt[8] = {-128, 127, -1, 0, 1, -2, 64, -64};
    for (int r = 0; r < 16 && r < out; ++r) {
        for (int b = 0; b < blocks; ++b) {
            auto& blk = weights[size_t(r) * blocks + b];
            blk.d = half_bits(scales[(r * 3 + b) % 10]);
            for (int j = 0; j < 32; ++j) {
                if (r < 4) blk.q[j] = static_cast<signed char>(((b * 32 + j + r) & 255) - 128);
                else if (r < 7) blk.q[j] = r == 4 ? -128 : (r == 5 ? -1 : 127);
                else if (r == 7) blk.q[j] = alt[(j + b) & 7];
                else if (r < 12) blk.q[j] = (j == ((b + r) & 31)) ? static_cast<signed char>(-128 + 53 * (r - 8)) : 0;
                else blk.q[j] = (r & 1) ? -1 : 0;
            }
        }
    }
    if (out >= 32) {
        std::copy_n(weights.data(), size_t(8) * blocks, weights.data() + size_t(16) * blocks);
        std::copy_n(weights.data(), size_t(8) * blocks, weights.data() + size_t(out - 8) * blocks);
    }
    for (int i = 0; i < in; ++i) inputs[i] = (int(rng() >> 8) - 8388608) / 3700001.f;
    std::fill_n(inputs.data(), 32, 0.f);
    const float ext[] = {+0.f, -0.f, std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(),
                         1e-35f, -1e-35f, 1e20f, -1e20f, 1.f + 0x1p-23f, -1.f, 0x1p-24f, -0x1p-24f};
    for (int i = 0; i < in; ++i) inputs[in + i] = i < 64 ? ((i & 1) ? -0.f : +0.f) : ext[(i + (i / 32)) % 12];
}

void verify_and_time(int in, int out, bool bench, bool check_env) {
    const int blocks = in / 32;
    const size_t nblocks = size_t(out) * blocks, bytes = nblocks * sizeof(QBlock);
    std::vector<QBlock> weights(nblocks);
    std::vector<float> inputs(2 * in), expected(2 * out), got(out + 256);
    fill_extrema(weights, inputs, in, out);
    auto w = device<QBlock>(nblocks);
    auto x = device<float>(inputs.size());
    auto y = device<float>(out + 256);
    HIP_OK(hipMemcpy(w.get(), weights.data(), bytes, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(x.get(), inputs.data(), inputs.size() * sizeof(float), hipMemcpyHostToDevice));
    for (int v = 0; v < 2; ++v) {
        raw_head<<<(out + 3) / 4, 256>>>(w.get(), x.get() + v * in, y.get(), blocks, out);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(expected.data() + v * out, y.get(), size_t(out) * sizeof(float), hipMemcpyDeviceToHost));
    }
    nemo::repack_plane(w.get(), bytes, in, out);

    auto check_got = [&](int mode, int v) {
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(got.data(), y.get(), got.size() * sizeof(float), hipMemcpyDeviceToHost));
        for (int r = 0; r < out; ++r) {
            const float ref = expected[v * out + r];
            if (!std::isfinite(ref) || std::memcmp(&got[r], &ref, sizeof(float))) {
                std::fprintf(stderr, "mismatch in=%d out=%d mode=%d vec=%d row=%d raw=%a got=%a\n", in, out, mode, v, r, ref, got[r]);
                throw std::runtime_error("D13 octet differential mismatch");
            }
        }
        const auto* tail = reinterpret_cast<const unsigned char*>(got.data() + out);
        if (!std::all_of(tail, tail + 256 * sizeof(float), [](unsigned char b) { return b == 0xff; }))
            throw std::runtime_error("D13 octet OOB store");
    };
    if (check_env) {
        const int env_mode = nemo::plane_detail::d13_octet_mode();
        const uint64_t before = nemo::plane_detail::octet_stats.launches.load(std::memory_order_relaxed);
        HIP_OK(hipMemset(y.get(), 0xff, got.size() * sizeof(float)));
        nemo::q8_plane(w.get(), x.get(), y.get(), in, out, nullptr);
        check_got(env_mode, 0);
        const uint64_t delta = nemo::plane_detail::octet_stats.launches.load(std::memory_order_relaxed) - before;
        if ((env_mode == 0 && delta != 0) || (env_mode != 0 && delta != 1))
            throw std::runtime_error("D13 octet opt-in counter mismatch");
    }
    for (int mode = 0; mode <= 3; ++mode)
        for (int v = 0; v < 2; ++v) {
            HIP_OK(hipMemset(y.get(), 0xff, got.size() * sizeof(float)));
            nemo::q8_plane_mode(w.get(), x.get() + v * in, y.get(), in, out, nullptr, mode);
            check_got(mode, v);
        }
    if (!bench) return;

    constexpr int cycles = 20;
    const int reps = out >= 131072 ? 4 : 8;
    constexpr const char* names[4] = {"stock", "sdwa4", "sdwa8", "lds8w"};
    hipEvent_t t0{}, t1{};
    HIP_OK(hipEventCreate(&t0)); HIP_OK(hipEventCreate(&t1));
    for (int m = 0; m < 4; ++m) nemo::q8_plane_mode(w.get(), x.get(), y.get(), in, out, nullptr, m);
    HIP_OK(hipDeviceSynchronize());
    std::array<std::vector<double>, 4> samples;
    for (int c = 0; c < cycles; ++c)
        for (int step = 0; step < 4; ++step) {
            const int m = (c & 1) ? (3 - step) : step;
            HIP_OK(hipEventRecord(t0, nullptr));
            for (int r = 0; r < reps; ++r) nemo::q8_plane_mode(w.get(), x.get(), y.get(), in, out, nullptr, m);
            HIP_OK(hipEventRecord(t1, nullptr)); HIP_OK(hipGetLastError()); HIP_OK(hipEventSynchronize(t1));
            float ms = 0; HIP_OK(hipEventElapsedTime(&ms, t0, t1));
            samples[m].push_back(double(ms) * 1000.0 / reps);
        }
    HIP_OK(hipEventDestroy(t0)); HIP_OK(hipEventDestroy(t1));
    double stock_med = 0;
    for (int m = 0; m < 4; ++m) {
        auto& s = samples[m]; std::sort(s.begin(), s.end());
        const double med = 0.5 * (s[cycles / 2 - 1] + s[cycles / 2]);
        if (!m) stock_med = med;
        std::printf("octet in=%d out=%d mode=%d(%s) median_us=%.2f min_us=%.2f gbps=%.1f vs_stock=%+.2f%%\n",
                    in, out, m, names[m], med, s.front(), double(bytes) / (med * 1000.0), 100.0 * (med - stock_med) / stock_med);
    }
}
} // namespace

int main() try {
    verify_and_time(3072, 3088, false, false);
    verify_and_time(4096, 3072, false, false);
    verify_and_time(3072, 32768, true, true);
    verify_and_time(3072, 65536, true, false);
    verify_and_time(3072, 131072, true, false);
    std::puts("D13 octet differential exact (0..3 vs raw_head, original layout)");
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
