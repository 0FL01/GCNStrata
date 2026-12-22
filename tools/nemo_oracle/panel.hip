// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/panel.hip -o nemo-panel
#include "../../src/nemo/graph.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using nemo::check;
using nemo::QBlock;
using nemo::width;
using nemo::wide;
namespace gd = nemo::gdp_detail;

template<class T> auto device_alloc(size_t count) {
    void* p = nullptr;
    HIP_OK(hipMalloc(&p, count * sizeof(T)));
    return std::unique_ptr<T, decltype(&hipFree)>(static_cast<T*>(p), &hipFree);
}

struct Event {
    hipEvent_t e{};
    Event() { HIP_OK(hipEventCreate(&e)); }
    ~Event() { (void)hipEventDestroy(e); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

struct Stream {
    hipStream_t s{};
    Stream() { HIP_OK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking)); }
    ~Stream() { (void)hipStreamDestroy(s); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

// Independent raw GGUF Q8_0 G32 reference (same contract as plane.hip).
// Explicit fmaf matches q8i::update regardless of compiler FP contraction mode.
__global__ void raw_g32(const QBlock* __restrict__ w, const float* __restrict__ x,
                        float* __restrict__ y, int blocks, int rows) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows) return;
    float acc = 0.f;
    for (int i = lane; i < blocks; i += 32) {
        const auto& b = w[size_t(row) * blocks + i];
        float m = 0.f;
        for (int j = 0; j < 32; ++j) m = fmaxf(m, fabsf(x[32 * i + j]));
        const float inv = m > 0.f ? 127.f / m : 0.f;
        int dot = 0;
        for (int j = 0; j < 32; ++j) dot += int(b.q[j]) * int(nearbyintf(x[32 * i + j] * inv));
        acc = fmaf(float(dot), __half2float(b.d) * (m / 127.f), acc);
    }
    for (int d = 16; d; d >>= 1) acc += __shfl_xor(acc, d, 32);
    if (!lane) y[row] = acc;
}

void check_bitwise(const char* label, const float* expected, const float* got, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(expected[i]) || std::memcmp(expected + i, got + i, sizeof(float))) {
            std::fprintf(stderr, "MISMATCH %s[%zu]: expected=%a got=%a\n",
                         label, i, double(expected[i]), double(got[i]));
            throw std::runtime_error(std::string("bitwise mismatch: ") + label);
        }
    }
}

void check_guard(const char* label, const float* ptr, size_t count) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(ptr);
    for (size_t i = 0; i < count * sizeof(float); ++i) {
        if (bytes[i] != 0xffu) {
            std::fprintf(stderr, "GUARD OVERWRITE %s byte %zu = 0x%02x\n", label, i, bytes[i]);
            throw std::runtime_error(std::string("guard overwrite: ") + label);
        }
    }
}

struct StockBank {
    std::array<std::unique_ptr<unsigned char, decltype(&hipFree)>, 6> w;
    StockBank() : w{{
        {nullptr, &hipFree}, {nullptr, &hipFree}, {nullptr, &hipFree},
        {nullptr, &hipFree}, {nullptr, &hipFree}, {nullptr, &hipFree}
    }} {}
};

struct RawBank {
    std::array<std::unique_ptr<QBlock, decltype(&hipFree)>, 6> w;
    RawBank() : w{{
        {nullptr, &hipFree}, {nullptr, &hipFree}, {nullptr, &hipFree},
        {nullptr, &hipFree}, {nullptr, &hipFree}, {nullptr, &hipFree}
    }} {}
};

constexpr std::array<int, 6> kRows = {
    gd::nq, gd::nk, gd::steps * gd::nv, gd::heads, gd::steps * gd::heads, gd::nv
};

void run_raw_bank(const RawBank& raw, const float* d_x, float* d_y, hipStream_t s) {
    int row_off = 0;
    for (int m = 0; m < 6; ++m) {
        raw_g32<<<(kRows[m] + 7) / 8, 256, 0, s>>>(
            raw.w[m].get(), d_x, d_y + row_off, gd::panel_k, kRows[m]);
        row_off += kRows[m];
    }
}

void launch_stock_n1(const StockBank& b, const float* x, float* out, hipStream_t s) {
    float* qkv = out;
    float* decay = qkv + gd::channels;
    float* beta = decay + gd::heads;
    float* gate = beta + gd::steps * gd::heads;
    gd::project<<<gd::integer_rows / nemo::q8i::fused_rows, 512, 0, s>>>(
        b.w[0].get(), b.w[1].get(), b.w[2].get(),
        b.w[3].get(), b.w[4].get(), b.w[5].get(),
        x, qkv, decay, beta, gate);
}

void launch_stock_batch(const StockBank& b, const float* x,
                        float* raw, float* d, float* beta, float* g,
                        int n, hipStream_t s) {
    nemo::q8_batch(b.w[0].get(), x, raw, width, gd::nq, n, s);
    nemo::q8_batch(b.w[1].get(), x, raw + size_t(n) * gd::nq, width, gd::nk, n, s);
    nemo::q8_batch(b.w[2].get(), x, raw + size_t(n) * (gd::nq + gd::nk), width, gd::steps * gd::nv, n, s);
    nemo::q8_batch(b.w[3].get(), x, d, width, gd::heads, n, s);
    nemo::q8_batch(b.w[4].get(), x, beta, width, gd::steps * gd::heads, n, s);
    nemo::q8_batch(b.w[5].get(), x, g, width, gd::nv, n, s);
}

struct Stats {
    double median_us;
    double mean_us;
    double min_us;
};

Stats summarize(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    const size_t n = samples.size();
    const double med = (n & 1) ? samples[n / 2] : 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
    const double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / double(n);
    return {med, mean, samples.front()};
}

void verify_norm_fusion(const RawBank& raw_bank, const StockBank& stock_bank,
                        const gd::PanelTile* panel_bank, hipStream_t s) {
    std::mt19937 rng(1301);
    auto randf = [&] { return (int(rng() >> 8) - 8388608) / 4194304.f; };
    std::vector<float> h_r(wide), h_u(width), h_routed(width);
    std::vector<float> h_read(3), h_sc_read(3), h_write(3), h_retain(3);
    std::vector<float> h_gain(width), h_sc_gain(width);
    for (auto& v : h_r) v = randf();
    for (auto& v : h_u) v = randf() * 0.25f;
    for (auto& v : h_routed) v = randf() * 0.25f;
    for (auto& v : h_gain) v = randf();
    for (auto& v : h_sc_gain) v = randf();
    for (int k = 0; k < 3; ++k) {
        h_read[k] = 0.2f + 0.1f * k;
        h_sc_read[k] = 0.3f + 0.05f * k;
        h_write[k] = -1.f + 0.5f * k;
        h_retain[k] = 0.5f * k;
    }
    std::fill_n(h_gain.begin() + 64, 32, 0.f);

    auto d_r_ref = device_alloc<float>(wide);
    auto d_r_new = device_alloc<float>(wide);
    auto d_u = device_alloc<float>(width);
    auto d_routed = device_alloc<float>(width);
    auto d_read = device_alloc<float>(3);
    auto d_sc_read = device_alloc<float>(3);
    auto d_write = device_alloc<float>(3);
    auto d_retain = device_alloc<float>(3);
    auto d_gain = device_alloc<float>(width);
    auto d_sc_gain = device_alloc<float>(width);
    auto d_x_ref = device_alloc<float>(width);
    auto d_x_new = device_alloc<float>(width);
    auto d_sc_ref = device_alloc<float>(width);
    auto d_sc_new = device_alloc<float>(width);
    auto d_act_ref = device_alloc<nemo::q8i::ActQ8>(1);
    auto d_act_new = device_alloc<nemo::q8i::ActQ8>(1);
    auto d_y_raw = device_alloc<float>(gd::panel_rows);
    auto d_y_ref = device_alloc<float>(gd::panel_rows);
    auto d_y_new = device_alloc<float>(gd::panel_rows);

    HIP_OK(hipMemcpy(d_u.get(), h_u.data(), width * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_routed.get(), h_routed.data(), width * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_read.get(), h_read.data(), 3 * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_sc_read.get(), h_sc_read.data(), 3 * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_write.get(), h_write.data(), 3 * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_retain.get(), h_retain.data(), 3 * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gain.get(), h_gain.data(), width * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_sc_gain.get(), h_sc_gain.data(), width * sizeof(float), hipMemcpyHostToDevice));

    std::vector<float> got_r(wide), exp_r(wide), got_x(width), exp_x(width);
    std::vector<float> got_sc(width), exp_sc(width);
    std::vector<float> raw_y(gd::panel_rows), exp_y(gd::panel_rows), got_y(gd::panel_rows);
    nemo::q8i::ActQ8 act_ref{}, act_new{};

    for (int mode = 0; mode < 6; ++mode) {
        const bool is_update = mode >= 2;
        const bool dual = (mode == 1 || mode == 4 || mode == 5);
        const bool route = (mode == 3 || mode == 5);
        HIP_OK(hipMemcpy(d_r_ref.get(), h_r.data(), wide * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_r_new.get(), h_r.data(), wide * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemset(d_act_ref.get(), 0xaa, sizeof(nemo::q8i::ActQ8)));
        HIP_OK(hipMemset(d_act_new.get(), 0x55, sizeof(nemo::q8i::ActQ8)));
        HIP_OK(hipMemset(d_y_raw.get(), 0xfd, gd::panel_rows * sizeof(float)));
        HIP_OK(hipMemset(d_y_ref.get(), 0xff, gd::panel_rows * sizeof(float)));
        HIP_OK(hipMemset(d_y_new.get(), 0xfe, gd::panel_rows * sizeof(float)));

        nemo::Pending p_ref{}, p_new{};
        if (is_update) {
            p_ref = {d_u.get(), route ? d_routed.get() : nullptr, d_write.get(), d_retain.get()};
            p_new = p_ref;
        }
        nemo::pending_norm(d_r_ref.get(), p_ref, d_read.get(), d_gain.get(), d_x_ref.get(),
                           dual ? d_sc_read.get() : nullptr, dual ? d_sc_gain.get() : nullptr,
                           dual ? d_sc_ref.get() : nullptr, s, nullptr);
        gd::encode_act_q8<<<1, 256, 0, s>>>(reinterpret_cast<const nemo::q8i::F*>(d_x_ref.get()), d_act_ref.get());
        run_raw_bank(raw_bank, d_x_ref.get(), d_y_raw.get(), s);
        launch_stock_n1(stock_bank, d_x_ref.get(), d_y_ref.get(), s);

        nemo::pending_norm(d_r_new.get(), p_new, d_read.get(), d_gain.get(), d_x_new.get(),
                           dual ? d_sc_read.get() : nullptr, dual ? d_sc_gain.get() : nullptr,
                           dual ? d_sc_new.get() : nullptr, s, d_act_new.get());
        gd::launch_panel_pre(panel_bank, d_act_new.get(), d_y_new.get(), s);

        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(s));

        HIP_OK(hipMemcpy(exp_r.data(), d_r_ref.get(), wide * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(got_r.data(), d_r_new.get(), wide * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(exp_x.data(), d_x_ref.get(), width * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(got_x.data(), d_x_new.get(), width * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(&act_ref, d_act_ref.get(), sizeof(act_ref), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(&act_new, d_act_new.get(), sizeof(act_new), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(raw_y.data(), d_y_raw.get(), gd::panel_rows * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(exp_y.data(), d_y_ref.get(), gd::panel_rows * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(got_y.data(), d_y_new.get(), gd::panel_rows * sizeof(float), hipMemcpyDeviceToHost));

        const std::string tag = "norm_mode_" + std::to_string(mode);
        check_bitwise((tag + ".r").c_str(), exp_r.data(), got_r.data(), wide);
        check_bitwise((tag + ".x").c_str(), exp_x.data(), got_x.data(), width);
        if (dual) {
            HIP_OK(hipMemcpy(exp_sc.data(), d_sc_ref.get(), width * sizeof(float), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(got_sc.data(), d_sc_new.get(), width * sizeof(float), hipMemcpyDeviceToHost));
            check_bitwise((tag + ".shortcut").c_str(), exp_sc.data(), got_sc.data(), width);
        }
        if (std::memcmp(&act_ref, &act_new, sizeof(act_ref)))
            throw std::runtime_error("ActQ8 mismatch in " + tag);
        check_bitwise((tag + ".proj_vs_stock").c_str(), exp_y.data(), got_y.data(), gd::panel_rows);
        check_bitwise((tag + ".proj_vs_raw").c_str(), raw_y.data(), got_y.data(), gd::panel_rows);
    }
}

constexpr std::array<int, 17> kBatchSizes = {
    1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32, 64, 128, 129, 256, 260
};
constexpr std::array<int, 11> kRawBatchTokens = {
    0, 1, 4, 7, 8, 15, 16, 128, 255, 256, 259
};

void verify_batch(const RawBank& raw_bank, const StockBank& stock_bank,
                  const gd::PanelTile* panel_bank, hipStream_t s) {
    constexpr int max_n = kBatchSizes.back();
    constexpr size_t guard = 256;
    std::mt19937 rng(1302);
    std::vector<float> h_x(size_t(max_n) * width);
    for (auto& v : h_x) v = (int(rng() >> 8) - 8388608) / 3700001.f;
    std::fill_n(h_x.begin(), 32, 0.f);
    std::fill_n(h_x.begin() + 7 * width + 64, 32, 0.f);
    std::fill_n(h_x.begin() + 256 * width + 3040, 32, 0.f);

    auto d_x = device_alloc<float>(h_x.size());
    HIP_OK(hipMemcpy(d_x.get(), h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));

    // Precompute independent raw GGUF Q8_0 outputs on boundary tokens across T/chunk transitions.
    auto d_raw_tok = device_alloc<float>(gd::panel_rows);
    std::array<std::vector<float>, kRawBatchTokens.size()> raw_tok_out;
    for (size_t idx = 0; idx < kRawBatchTokens.size(); ++idx) {
        const int tok = kRawBatchTokens[idx];
        run_raw_bank(raw_bank, d_x.get() + size_t(tok) * width, d_raw_tok.get(), s);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(s));
        raw_tok_out[idx].resize(gd::panel_rows);
        HIP_OK(hipMemcpy(raw_tok_out[idx].data(), d_raw_tok.get(),
                         gd::panel_rows * sizeof(float), hipMemcpyDeviceToHost));
    }

    auto d_raw_ref = device_alloc<float>(size_t(max_n) * gd::channels + guard);
    auto d_d_ref   = device_alloc<float>(size_t(max_n) * gd::heads + guard);
    auto d_b_ref   = device_alloc<float>(size_t(max_n) * gd::steps * gd::heads + guard);
    auto d_g_ref   = device_alloc<float>(size_t(max_n) * gd::nv + guard);

    auto d_raw_new = device_alloc<float>(size_t(max_n) * gd::channels + guard);
    auto d_d_new   = device_alloc<float>(size_t(max_n) * gd::heads + guard);
    auto d_b_new   = device_alloc<float>(size_t(max_n) * gd::steps * gd::heads + guard);
    auto d_g_new   = device_alloc<float>(size_t(max_n) * gd::nv + guard);

    for (int n : kBatchSizes) {
        const size_t n_raw = size_t(n) * gd::channels;
        const size_t n_d   = size_t(n) * gd::heads;
        const size_t n_b   = size_t(n) * gd::steps * gd::heads;
        const size_t n_g   = size_t(n) * gd::nv;

        HIP_OK(hipMemset(d_raw_ref.get(), 0xff, (n_raw + guard) * sizeof(float)));
        HIP_OK(hipMemset(d_d_ref.get(),   0xff, (n_d + guard) * sizeof(float)));
        HIP_OK(hipMemset(d_b_ref.get(),   0xff, (n_b + guard) * sizeof(float)));
        HIP_OK(hipMemset(d_g_ref.get(),   0xff, (n_g + guard) * sizeof(float)));

        HIP_OK(hipMemset(d_raw_new.get(), 0xff, (n_raw + guard) * sizeof(float)));
        HIP_OK(hipMemset(d_d_new.get(),   0xff, (n_d + guard) * sizeof(float)));
        HIP_OK(hipMemset(d_b_new.get(),   0xff, (n_b + guard) * sizeof(float)));
        HIP_OK(hipMemset(d_g_new.get(),   0xff, (n_g + guard) * sizeof(float)));

        launch_stock_batch(stock_bank, d_x.get(), d_raw_ref.get(), d_d_ref.get(), d_b_ref.get(), d_g_ref.get(), n, s);
        gd::launch_panel_batch(panel_bank, d_x.get(), d_raw_new.get(), d_d_new.get(), d_b_new.get(), d_g_new.get(), n, s);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(s));

        auto copy_check = [&](const char* name, float* ref_p, float* new_p, size_t cnt, std::vector<float>& got_out) {
            std::vector<float> exp(cnt);
            got_out.resize(cnt + guard);
            HIP_OK(hipMemcpy(exp.data(), ref_p, cnt * sizeof(float), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(got_out.data(), new_p, (cnt + guard) * sizeof(float), hipMemcpyDeviceToHost));
            const std::string tag = std::string("batch_n") + std::to_string(n) + "." + name;
            check_bitwise(tag.c_str(), exp.data(), got_out.data(), cnt);
            check_guard(tag.c_str(), got_out.data() + cnt, guard);
        };
        std::vector<float> got_raw, got_d, got_b, got_g;
        copy_check("raw", d_raw_ref.get(), d_raw_new.get(), n_raw, got_raw);
        copy_check("d",   d_d_ref.get(),   d_d_new.get(),   n_d,   got_d);
        copy_check("b",   d_b_ref.get(),   d_b_new.get(),   n_b,   got_b);
        copy_check("g",   d_g_ref.get(),   d_g_new.get(),   n_g,   got_g);

        for (size_t idx = 0; idx < kRawBatchTokens.size(); ++idx) {
            const int tok = kRawBatchTokens[idx];
            if (tok >= n) continue;
            const float* ref = raw_tok_out[idx].data();
            const std::string pfx = "batch_n" + std::to_string(n) + "_t" + std::to_string(tok) + "_raw.";
            check_bitwise((pfx + "q").c_str(), ref, got_raw.data() + size_t(tok) * gd::nq, gd::nq);
            check_bitwise((pfx + "k").c_str(), ref + gd::nq,
                          got_raw.data() + size_t(n) * gd::nq + size_t(tok) * gd::nk, gd::nk);
            check_bitwise((pfx + "v").c_str(), ref + gd::nq + gd::nk,
                          got_raw.data() + size_t(n) * (gd::nq + gd::nk) + size_t(tok) * (gd::steps * gd::nv),
                          gd::steps * gd::nv);
            check_bitwise((pfx + "d").c_str(), ref + gd::channels,
                          got_d.data() + size_t(tok) * gd::heads, gd::heads);
            check_bitwise((pfx + "b").c_str(), ref + gd::channels + gd::heads,
                          got_b.data() + size_t(tok) * (gd::steps * gd::heads), gd::steps * gd::heads);
            check_bitwise((pfx + "g").c_str(), ref + gd::channels + gd::heads + gd::steps * gd::heads,
                          got_g.data() + size_t(tok) * gd::nv, gd::nv);
        }
    }
}

} // namespace

int main() try {
    hipDeviceProp_t prop{};
    HIP_OK(hipGetDeviceProperties(&prop, 0));
    std::printf("device=%s arch=%s cu=%d\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);

    Stream stream;
    nemo::q8i::workspace(stream.s);

    // Build 1 full-size synthetic GDP block on host (all 6 Q8_0 matrices = 60,475,392 bytes).
    std::array<std::vector<QBlock>, 6> raw_mats;
    std::array<const void*, 6> raw_ptrs{};
    std::array<size_t, 6> raw_bytes{};
    uint32_t state = 0x13579bdfu;
    auto next_u32 = [&]() -> uint32_t {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };
    for (int m = 0; m < 6; ++m) {
        const size_t blocks = size_t(kRows[m]) * gd::panel_k;
        raw_mats[m].resize(blocks);
        for (size_t i = 0; i < blocks; ++i) {
            auto& blk = raw_mats[m][i];
            const uint32_t r = next_u32();
            const float scale = (i % 1021 == 0) ? 0.f : (int(r % 2049) - 1024) / 31001.f;
            blk.d = __float2half(scale);
            for (int w = 0; w < 8; ++w) {
                const uint32_t q4 = next_u32();
                blk.q[4 * w + 0] = static_cast<signed char>(q4 & 0xffu);
                blk.q[4 * w + 1] = static_cast<signed char>((q4 >> 8) & 0xffu);
                blk.q[4 * w + 2] = static_cast<signed char>((q4 >> 16) & 0xffu);
                blk.q[4 * w + 3] = static_cast<signed char>((q4 >> 24) & 0xffu);
            }
        }
        raw_ptrs[m] = raw_mats[m].data();
        raw_bytes[m] = blocks * sizeof(QBlock);
    }

    // Allocate 8 realistic GDP banks per layout (461.39 MiB stock + 461.39 MiB panel,
    // matching the 8 GDP blocks per MI50 stage -> cold L2 across banks).
    constexpr int kBanks = 8;
    std::array<StockBank, kBanks> stock_banks;
    std::vector<std::unique_ptr<gd::PanelTile, decltype(&hipFree)>> panel_banks;
    panel_banks.reserve(kBanks);

    // Bank 0: exact host q8i::convert and gd::pack_gdp_panel.
    for (int m = 0; m < 6; ++m) {
        auto conv = nemo::q8i::convert(raw_ptrs[m], raw_bytes[m], width, kRows[m]);
        stock_banks[0].w[m] = device_alloc<unsigned char>(conv.size());
        HIP_OK(hipMemcpy(stock_banks[0].w[m].get(), conv.data(), conv.size(), hipMemcpyHostToDevice));
    }
    const auto packed0 = gd::pack_gdp_panel(raw_ptrs, raw_bytes);
    const size_t panel_bytes = packed0.size() * sizeof(gd::PanelTile);
    panel_banks.push_back(device_alloc<gd::PanelTile>(packed0.size()));
    HIP_OK(hipMemcpy(panel_banks[0].get(), packed0.data(), panel_bytes, hipMemcpyHostToDevice));

    // Replicate to banks 1..7 at distinct device allocations.
    for (int b = 1; b < kBanks; ++b) {
        for (int m = 0; m < 6; ++m) {
            stock_banks[b].w[m] = device_alloc<unsigned char>(raw_bytes[m]);
            HIP_OK(hipMemcpy(stock_banks[b].w[m].get(), stock_banks[0].w[m].get(),
                             raw_bytes[m], hipMemcpyDeviceToDevice));
        }
        panel_banks.push_back(device_alloc<gd::PanelTile>(packed0.size()));
        HIP_OK(hipMemcpy(panel_banks[b].get(), panel_banks[0].get(), panel_bytes, hipMemcpyDeviceToDevice));
    }

    constexpr size_t kGuard = 256;
    auto d_x = device_alloc<float>(width);
    auto d_act = device_alloc<nemo::q8i::ActQ8>(1);
    auto d_out = device_alloc<float>(gd::panel_rows + kGuard);

    // --- Part 1: Bitwise differential vs independent raw GGUF Q8_0 oracle and stock ---
    {
        RawBank raw_bank;
        for (int m = 0; m < 6; ++m) {
            raw_bank.w[m] = device_alloc<QBlock>(raw_mats[m].size());
            HIP_OK(hipMemcpy(raw_bank.w[m].get(), raw_mats[m].data(), raw_bytes[m], hipMemcpyHostToDevice));
        }
        auto d_raw_y = device_alloc<float>(gd::panel_rows);
        std::mt19937 rng(906);
        for (int tc = 0; tc < 3; ++tc) {
            std::vector<float> h_x(width);
            for (int i = 0; i < width; ++i) {
                float v = (int(rng() >> 8) - 8388608) / 3700001.f;
                if (tc == 1) v = -fabsf(v) * 4.f;
                if (tc == 2) v *= 1e-3f;
                h_x[i] = v;
            }
            if (tc == 0) {
                std::fill_n(h_x.begin(), 32, 0.f);
                std::fill_n(h_x.begin() + 95 * 32, 32, -0.f);
                h_x[47 * 32] = 1024.f;
                h_x[47 * 32 + 1] = -1e-4f;
            }
            HIP_OK(hipMemcpy(d_x.get(), h_x.data(), width * sizeof(float), hipMemcpyHostToDevice));

            std::vector<float> expected(gd::panel_rows);
            run_raw_bank(raw_bank, d_x.get(), d_raw_y.get(), stream.s);
            HIP_OK(hipGetLastError());
            HIP_OK(hipStreamSynchronize(stream.s));
            HIP_OK(hipMemcpy(expected.data(), d_raw_y.get(), gd::panel_rows * sizeof(float), hipMemcpyDeviceToHost));

            gd::encode_act_q8<<<1, 256, 0, stream.s>>>(reinterpret_cast<const nemo::q8i::F*>(d_x.get()), d_act.get());
            HIP_OK(hipGetLastError());

            auto verify_variant = [&](const char* name, auto&& fn) {
                std::vector<float> got(gd::panel_rows + kGuard);
                HIP_OK(hipMemset(d_out.get(), 0xff, got.size() * sizeof(float)));
                fn();
                HIP_OK(hipGetLastError());
                HIP_OK(hipStreamSynchronize(stream.s));
                HIP_OK(hipMemcpy(got.data(), d_out.get(), got.size() * sizeof(float), hipMemcpyDeviceToHost));
                const std::string tag = std::string(name) + "_tc" + std::to_string(tc);
                check_bitwise(tag.c_str(), expected.data(), got.data(), gd::panel_rows);
                check_guard(tag.c_str(), got.data() + gd::panel_rows, kGuard);
            };

            verify_variant("stock", [&] { launch_stock_n1(stock_banks[0], d_x.get(), d_out.get(), stream.s); });
            verify_variant("panel_pre", [&] { gd::launch_panel_pre(panel_banks[0].get(), d_act.get(), d_out.get(), stream.s); });
            verify_variant("panel_pre_nt", [&] {
                gd::project_panel_pre<true><<<gd::panel_tiles / 4, 256, 0, stream.s>>>(
                    panel_banks[0].get(), d_act.get(), d_out.get());
            });
            verify_variant("panel_pre_l1_nt", [&] {
                gd::project_panel_pre_l1<true><<<gd::panel_tiles / 4, 256, 0, stream.s>>>(
                    panel_banks[0].get(), d_act.get(), d_out.get());
            });
            verify_variant("panel_inline", [&] {
                gd::project_panel_inline<false><<<gd::panel_tiles / 4, 256, 0, stream.s>>>(
                    panel_banks[0].get(), reinterpret_cast<const nemo::q8i::F*>(d_x.get()), d_out.get());
            });
            verify_variant("panel_pre_w2", [&] {
                gd::project_panel_pre_w2<false><<<(gd::panel_tiles + 7) / 8, 256, 0, stream.s>>>(
                    panel_banks[0].get(), d_act.get(), d_out.get());
            });
            verify_variant("panel_bank7", [&] { gd::launch_panel_pre(panel_banks[7].get(), d_act.get(), d_out.get(), stream.s); });
        }

        verify_norm_fusion(raw_bank, stock_banks[0], panel_banks[0].get(), stream.s);
        verify_batch(raw_bank, stock_banks[0], panel_banks[0].get(), stream.s);
    }

    std::puts("PASS: bitwise exact (n=1: 3 inputs x 7 arms vs raw GGUF; "
              "fused norm: 6 modes vs unfused+stock & raw GGUF; "
              "batch: 17 sizes [1,2,3,4,5,7,8,9,15,16,17,32,64,128,129,256,260] vs stock + 11 boundary tokens vs raw GGUF)");

    // --- Part 2A: Realistic 8-bank alternating single-token projection-only timing ---
    constexpr int kWarmup = 4;
    constexpr int kRounds = 16; // 16 * 8 = 128 timed calls/arm, mirrored order
    const double kWeightMB = double(panel_bytes) / 1e6; // 60.475392 MB
    Event t0, t1;

    struct Arm {
        const char* name;
        std::vector<double> samples;
    };
    std::array<Arm, 6> arms = {{
        {"stock", {}},
        {"panel_pre*", {}},
        {"panel_pre_nt*", {}},
        {"panel_pre_l1_nt*", {}},
        {"panel_inline", {}},
        {"panel_pre_w2*", {}},
    }};
    auto run_arm = [&](int idx, int bank) {
        switch (idx) {
        case 0: launch_stock_n1(stock_banks[bank], d_x.get(), d_out.get(), stream.s); break;
        case 1: gd::launch_panel_pre(panel_banks[bank].get(), d_act.get(), d_out.get(), stream.s); break;
        case 2: gd::project_panel_pre<true><<<gd::panel_tiles / 4, 256, 0, stream.s>>>(
                    panel_banks[bank].get(), d_act.get(), d_out.get()); break;
        case 3: gd::project_panel_pre_l1<true><<<gd::panel_tiles / 4, 256, 0, stream.s>>>(
                    panel_banks[bank].get(), d_act.get(), d_out.get()); break;
        case 4: gd::project_panel_inline<false><<<gd::panel_tiles / 4, 256, 0, stream.s>>>(
                    panel_banks[bank].get(), reinterpret_cast<const nemo::q8i::F*>(d_x.get()), d_out.get()); break;
        case 5: gd::project_panel_pre_w2<false><<<(gd::panel_tiles + 7) / 8, 256, 0, stream.s>>>(
                    panel_banks[bank].get(), d_act.get(), d_out.get()); break;
        }
    };
    for (int r = 0; r < kWarmup; ++r) {
        for (int b = 0; b < kBanks; ++b)
            for (int a = 0; a < int(arms.size()); ++a) run_arm(a, b);
    }
    HIP_OK(hipGetLastError());
    HIP_OK(hipStreamSynchronize(stream.s));

    for (int r = 0; r < kRounds; ++r) {
        const bool rev = (r & 1) != 0;
        for (int step = 0; step < int(arms.size()); ++step) {
            const int a = rev ? (int(arms.size()) - 1 - step) : step;
            for (int b = 0; b < kBanks; ++b) {
                HIP_OK(hipEventRecord(t0.e, stream.s));
                run_arm(a, b);
                HIP_OK(hipEventRecord(t1.e, stream.s));
                HIP_OK(hipEventSynchronize(t1.e));
                float ms = 0.f;
                HIP_OK(hipEventElapsedTime(&ms, t0.e, t1.e));
                arms[a].samples.push_back(double(ms) * 1e3);
            }
        }
    }
    HIP_OK(hipGetLastError());

    std::printf("\n--- Single-token projection kernel only (8 banks = %.2f MiB/layout, %d alternating calls/arm; * = pre-encoded ActQ8) ---\n",
                double(kBanks * panel_bytes) / double(1 << 20), kRounds * kBanks);
    const Stats stock_s = summarize(arms[0].samples);
    for (int a = 0; a < int(arms.size()); ++a) {
        const Stats st = summarize(arms[a].samples);
        const double gbps = kWeightMB * 1e3 / st.median_us;
        std::printf("%-16s median=%6.2f us  mean=%6.2f us  min=%6.2f us  BW=%6.1f GB/s  delta=%+6.2f us  speedup=%.3fx\n",
                    arms[a].name, st.median_us, st.mean_us, st.min_us, gbps,
                    st.median_us - stock_s.median_us, stock_s.median_us / st.median_us);
    }

    // --- Part 2B: Fair end-to-end single-token critical path (update_norm<true,true> + projection) ---
    auto d_r = device_alloc<float>(wide);
    auto d_u = device_alloc<float>(width);
    auto d_routed = device_alloc<float>(width);
    auto d_read = device_alloc<float>(3);
    auto d_sc_read = device_alloc<float>(3);
    auto d_write = device_alloc<float>(3);
    auto d_retain = device_alloc<float>(3);
    auto d_gain = device_alloc<float>(width);
    auto d_sc_gain = device_alloc<float>(width);
    auto d_sc = device_alloc<float>(width);
    {
        std::vector<float> z(wide, 0.1f), small(width, 1e-4f), one(width, 1.f);
        std::array<float, 3> rd = {0.33f, 0.33f, 0.33f}, wr = {-4.f, -4.f, -4.f}, rt = {4.f, 4.f, 4.f};
        HIP_OK(hipMemcpy(d_r.get(), z.data(), wide * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_u.get(), small.data(), width * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_routed.get(), small.data(), width * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_read.get(), rd.data(), 12, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_sc_read.get(), rd.data(), 12, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_write.get(), wr.data(), 12, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_retain.get(), rt.data(), 12, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_gain.get(), one.data(), width * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_sc_gain.get(), one.data(), width * sizeof(float), hipMemcpyHostToDevice));
    }

    std::array<Arm, 4> e2e = {{
        {"stock_e2e", {}},
        {"panel_e2e", {}},
        {"panel_nt_e2e", {}},
        {"panel_l1_nt_e2e", {}},
    }};
    auto run_e2e = [&](int idx, int bank) {
        if (idx == 0) {
            nemo::update_norm<true, true, false><<<1, 256, 0, stream.s>>>(
                d_r.get(), d_u.get(), d_routed.get(), d_write.get(), d_retain.get(),
                d_read.get(), d_gain.get(), d_x.get(), d_sc_read.get(), d_sc_gain.get(), d_sc.get(), nullptr);
            launch_stock_n1(stock_banks[bank], d_x.get(), d_out.get(), stream.s);
        } else {
            nemo::update_norm<true, true, true><<<1, 256, 0, stream.s>>>(
                d_r.get(), d_u.get(), d_routed.get(), d_write.get(), d_retain.get(),
                d_read.get(), d_gain.get(), d_x.get(), d_sc_read.get(), d_sc_gain.get(), d_sc.get(), d_act.get());
            if (idx == 1) gd::launch_panel_pre(panel_banks[bank].get(), d_act.get(), d_out.get(), stream.s);
            else if (idx == 2) gd::project_panel_pre<true><<<gd::panel_tiles / 4, 256, 0, stream.s>>>(
                panel_banks[bank].get(), d_act.get(), d_out.get());
            else gd::project_panel_pre_l1<true><<<gd::panel_tiles / 4, 256, 0, stream.s>>>(
                panel_banks[bank].get(), d_act.get(), d_out.get());
        }
    };
    for (int r = 0; r < kWarmup; ++r)
        for (int b = 0; b < kBanks; ++b)
            for (int a = 0; a < int(e2e.size()); ++a) run_e2e(a, b);
    HIP_OK(hipStreamSynchronize(stream.s));

    for (int r = 0; r < kRounds; ++r) {
        const bool rev = (r & 1) != 0;
        for (int step = 0; step < int(e2e.size()); ++step) {
            const int a = rev ? (int(e2e.size()) - 1 - step) : step;
            for (int b = 0; b < kBanks; ++b) {
                HIP_OK(hipEventRecord(t0.e, stream.s));
                run_e2e(a, b);
                HIP_OK(hipEventRecord(t1.e, stream.s));
                HIP_OK(hipEventSynchronize(t1.e));
                float ms = 0.f;
                HIP_OK(hipEventElapsedTime(&ms, t0.e, t1.e));
                e2e[a].samples.push_back(double(ms) * 1e3);
            }
        }
    }
    HIP_OK(hipGetLastError());

    std::printf("\n--- End-to-end single-token (update_norm<dual,route> + projection, 8 banks alternating) ---\n");
    const Stats stock_e2e_s = summarize(e2e[0].samples);
    for (int a = 0; a < int(e2e.size()); ++a) {
        const Stats st = summarize(e2e[a].samples);
        std::printf("%-16s median=%6.2f us  mean=%6.2f us  min=%6.2f us  delta=%+6.2f us  speedup=%.3fx\n",
                    e2e[a].name, st.median_us, st.mean_us, st.min_us,
                    st.median_us - stock_e2e_s.median_us, stock_e2e_s.median_us / st.median_us);
    }

    // --- Part 2C: Multi-token prefill alternating check (n=32 and n=256) ---
    auto d_bx = device_alloc<float>(256ull * width);
    auto d_braw = device_alloc<float>(256ull * gd::channels);
    auto d_bd = device_alloc<float>(256ull * gd::heads);
    auto d_bb = device_alloc<float>(256ull * gd::steps * gd::heads);
    auto d_bg = device_alloc<float>(256ull * gd::nv);
    {
        std::vector<float> h_bx(256ull * width);
        std::mt19937 brng(1303);
        for (auto& v : h_bx) v = (int(brng() >> 8) - 8388608) / 3700001.f;
        HIP_OK(hipMemcpy(d_bx.get(), h_bx.data(), h_bx.size() * sizeof(float), hipMemcpyHostToDevice));
    }

    std::printf("\n--- Multi-token prefill (8 banks alternating) ---\n");
    for (int n : {32, 256}) {
        std::vector<double> s_old, s_new;
        for (int b = 0; b < kBanks; ++b) {
            launch_stock_batch(stock_banks[b], d_bx.get(), d_braw.get(), d_bd.get(), d_bb.get(), d_bg.get(), n, stream.s);
            gd::launch_panel_batch(panel_banks[b].get(), d_bx.get(), d_braw.get(), d_bd.get(), d_bb.get(), d_bg.get(), n, stream.s);
        }
        HIP_OK(hipStreamSynchronize(stream.s));
        for (int r = 0; r < 4; ++r) {
            const bool rev = (r & 1) != 0;
            for (int arm = 0; arm < 2; ++arm) {
                const int which = rev ? (1 - arm) : arm;
                for (int b = 0; b < kBanks; ++b) {
                    HIP_OK(hipEventRecord(t0.e, stream.s));
                    if (which == 0)
                        launch_stock_batch(stock_banks[b], d_bx.get(), d_braw.get(), d_bd.get(), d_bb.get(), d_bg.get(), n, stream.s);
                    else
                        gd::launch_panel_batch(panel_banks[b].get(), d_bx.get(), d_braw.get(), d_bd.get(), d_bb.get(), d_bg.get(), n, stream.s);
                    HIP_OK(hipEventRecord(t1.e, stream.s));
                    HIP_OK(hipEventSynchronize(t1.e));
                    float ms = 0.f;
                    HIP_OK(hipEventElapsedTime(&ms, t0.e, t1.e));
                    (which == 0 ? s_old : s_new).push_back(double(ms) * 1e3);
                }
            }
        }
        const Stats st_old = summarize(s_old), st_new = summarize(s_new);
        std::printf("n=%-3d stock=%7.2f us  panel=%7.2f us  delta=%+7.2f us  speedup=%.3fx\n",
                    n, st_old.median_us, st_new.median_us,
                    st_new.median_us - st_old.median_us, st_old.median_us / st_new.median_us);
    }

    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "nemo-panel: %s\n", e.what());
    return 1;
}
