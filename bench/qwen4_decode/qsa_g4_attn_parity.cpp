// gfx906 QSA4's two local G4 halves vs one G8 attention on the same INT8 KV head.
// Compare to the scalar G8 merge (not the G4 batched v2 merge), with all
// output words and scratch/output guard extents checked. No model or timing.
#include "strata/kernels/qsa_decode_attn.hpp"
#include <cuda_runtime.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace K = strata::kernels;
constexpr int Dim = 256, Page = 4, Cells = 8192, G8 = 8, G4 = 4;
constexpr size_t Guard = 64;
constexpr uint32_t Canary = 0x3e3e3e3eu, Poison = 0xffffffffu;

void need(bool pass, const char* message) {
    if (!pass) throw std::runtime_error(message);
}
void ck(cudaError_t e, const char* message) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(e));
}

template <class T> struct Device {
    T* p = nullptr;
    size_t n;
    explicit Device(size_t count) : n(count) {
        ck(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)), "allocate");
    }
    ~Device() { (void)cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void put(const std::vector<T>& v) const {
        need(v.size() == n, "upload extent");
        ck(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
};

struct Stream {
    cudaStream_t s = nullptr;
    Stream() { ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "create stream"); }
    ~Stream() { (void)cudaStreamDestroy(s); }
};

struct Guarded {
    Device<float> storage;
    const size_t n;
    explicit Guarded(size_t count) : storage(count + 2 * Guard), n(count) {}
    float* data() const { return storage.p + Guard; }
    void poison(cudaStream_t s) const {
        ck(cudaMemsetAsync(storage.p, 0x3e, Guard * sizeof(float), s), "head guard");
        ck(cudaMemsetAsync(data() + n, 0x3e, Guard * sizeof(float), s), "tail guard");
        ck(cudaMemsetAsync(data(), 0xff, n * sizeof(float), s), "poison payload");
    }
    void check_guards() const {
        for (const float* p : {storage.p, data() + n}) {
            std::array<uint32_t, Guard> words{};
            ck(cudaMemcpy(words.data(), p, sizeof(words), cudaMemcpyDeviceToHost), "read guard");
            for (auto v : words) need(v == Canary, "scratch/output guard overwritten");
        }
    }
    std::vector<uint32_t> read() const {
        std::vector<uint32_t> bytes(n);
        ck(cudaMemcpy(bytes.data(), data(), n * sizeof(float), cudaMemcpyDeviceToHost), "read output");
        for (auto x : bytes) need((x & 0x7f800000u) != 0x7f800000u, "nonfinite or unwritten output");
        return bytes;
    }
    void check_row_pad(int rows, size_t stride, size_t used) const {
        const size_t pad = stride - used;
        need(stride * rows == n && stride > used && pad == 64, "scratch stride/row padding");
        std::vector<uint32_t> bytes(size_t(rows) * pad);
        ck(cudaMemcpy2D(bytes.data(), pad * sizeof(float), data() + used, stride * sizeof(float),
                        pad * sizeof(float), rows, cudaMemcpyDeviceToHost), "read scratch row pads");
        for (auto v : bytes) need(v == Poison, "scratch row pad overwritten");
    }
};

struct Pool {
    Device<int8_t> key{Cells * Dim}, value{Cells * Dim};
    Device<uint16_t> key_scale{Cells * Dim / 64}, value_scale{Cells * Dim / 64};
    Device<int32_t> pages{Cells / Page};
    explicit Pool(std::mt19937& rng) {
        std::vector<int8_t> codes(key.n);
        for (auto* p : {&key, &value}) {
            for (auto& x : codes) x = static_cast<int8_t>(int(rng() % 255) - 127);
            p->put(codes);
        }
        std::vector<uint16_t> scales(key_scale.n);
        for (auto* p : {&key_scale, &value_scale}) {
            for (auto& x : scales) x = uint16_t((9u << 10) | (rng() & 1023u));
            p->put(scales);
        }
        std::vector<int32_t> table(pages.n);
        for (size_t i = 0; i < table.size(); ++i)
            table[i] = i < 64 / Page ? -1 : int((i * 13 + 19) % table.size());
        pages.put(table);
    }
    K::QsaAttnPools view() const {
        K::QsaAttnPools p;
        p.k_q = key.p; p.v_q = value.p; p.k_scale = key_scale.p; p.v_scale = value_scale.p;
        p.page_table = pages.p;
        return p;
    }
};

void compare(const std::vector<uint32_t>& ref, const std::vector<uint32_t>& actual,
             const std::vector<int>& widths, int heads, int first_head) {
    for (size_t row = 0; row < widths.size(); ++row)
        for (int h = 0; h < heads; ++h)
            for (int d = 0; d < Dim; ++d) {
                const auto a = ref[(row * G8 + first_head + h) * Dim + d];
                const auto b = actual[(row * heads + h) * Dim + d];
                if (a != b) {
                    std::fprintf(stderr, "mismatch: width=%d row=%zu head=%d dim=%d g8=%08x actual=%08x\n",
                                 widths[row], row, first_head + h, d, a, b);
                    throw std::runtime_error("attention output not bit-identical");
                }
            }
}

void run(const Pool& pool, int cap, const std::vector<int>& widths, std::mt19937& rng) {
    const int rows = int(widths.size());
    std::vector<int32_t> ids(size_t(rows) * cap, -1), steps(size_t(rows) * K::kStepCount);
    std::vector<float> q(size_t(rows) * G8 * Dim);
    for (auto& x : q) x = float(int(rng() % 4097) - 2048) / 4096.0f;
    for (int row = 0; row < rows; ++row) {
        const int width = widths[row];
        need(width >= 0 && width <= cap, "test width/cap");
        steps[size_t(row) * K::kStepCount + K::kStepWidth] = width;
        int32_t* sel = ids.data() + size_t(row) * cap;
        const int start = int(rng() % (Cells - 64));
        for (int j = 0; j < width; ++j) {
            // Some rows have a wholly masked chunk between live data. Some
            // have no live cells even though their width spans many chunks.
            const bool hole = row % 7 == 4 || (row % 7 == 3 && j >= 64 && j < 128);
            sel[j] = hole ? j % 64 : 64 + (start + 3 * j) % (Cells - 64);
        }
    }
    Device<int32_t> di(ids.size()), ds(steps.size()); di.put(ids); ds.put(steps);
    Device<float> q8(q.size()); q8.put(q);
    Device<float> q4(size_t(rows) * G4 * Dim);
    auto s8 = K::qsa_real_shapes(); s8.n_head = G8; s8.n_head_kv = 1;
    auto s4 = s8; s4.n_head = G4;
    const size_t stride8 = K::qsa_decode_attn_scratch_floats(cap, s8);
    const size_t stride4 = K::qsa_decode_attn_scratch_floats(cap, s4);
    const size_t chunks = (cap + 63) / 64;
    Guarded sc8(size_t(rows) * stride8), sc4(size_t(rows) * stride4), o8(q.size()), o4(q4.n);
    Stream stream;
    const auto st = stream.s;
    sc8.poison(st); o8.poison(st);
    K::qsa_decode_attn_chunks_only(q8.p, pool.view(), di.p, ds.p, cap, s8, sc8.data(), rows, 0, st);
    K::qsa_decode_attn_merge_only(ds.p, cap, s8, sc8.data(), o8.data(), rows, 0, st);
    ck(cudaStreamSynchronize(st), "G8 scalar drain");
    const auto ref = o8.read();
    for (int row = 0; row < rows; ++row) {
        const auto first = ref.begin() + size_t(row) * G8 * Dim;
        const bool zero = std::all_of(first, first + G8 * Dim, [](uint32_t x) { return x == 0; });
        need(zero == (widths[row] == 0 || row % 7 == 4), "G8 empty/fully masked/nontrivial discriminator");
    }
    o8.poison(st);
    K::qsa_decode_attn_merge_only(ds.p, cap, s8, sc8.data(), o8.data(), rows, 1, st);
    ck(cudaStreamSynchronize(st), "G8 v2 drain");
    compare(ref, o8.read(), widths, G8, 0);
    sc8.check_guards(); o8.check_guards(); sc8.check_row_pad(rows, stride8, chunks * G8 * (Dim + 2));

    std::vector<float> half(q4.n);
    for (int first_head : {0, 4}) {
        for (int row = 0; row < rows; ++row)
            std::copy_n(q.data() + (size_t(row) * G8 + first_head) * Dim, G4 * Dim,
                        half.data() + size_t(row) * G4 * Dim);
        q4.put(half);
        sc4.poison(st); o4.poison(st);
        need(K::qsa_decode_attn_local_g4(q4.p, pool.view(), di.p, ds.p, cap, s4, sc4.data(), o4.data(), rows, st),
             "G4 rejected attention launch");
        ck(cudaStreamSynchronize(st), "G4 drain");
        compare(ref, o4.read(), widths, G4, first_head);
        sc4.check_guards(); o4.check_guards(); sc4.check_row_pad(rows, stride4, chunks * G4 * (Dim + 2));
    }
    std::printf("{\"kind\":\"g4_g8_case\",\"cap\":%d,\"rows\":%d,\"max_width\":%d,\"bit_exact\":true,\"finite\":true,\"guards\":true}\n",
                cap, rows, *std::max_element(widths.begin(), widths.end()));
}
} // namespace

int main(int argc, char** argv) {
    try {
        need(argc <= 2, "usage: qsa_g4_attn_parity [device ordinal]");
        const int device = argc == 2 ? std::stoi(argv[1]) : 0;
        ck(cudaSetDevice(device), "select device");
        hipDeviceProp_t prop{};
        ck(hipGetDeviceProperties(&prop, device), "get device properties");
        const std::string arch = prop.gcnArchName;
        need((arch == "gfx906" || arch.starts_with("gfx906:")) && prop.warpSize == 64, "requires actual gfx906 wave64");
        std::mt19937 rng(0x410864u);
        const Pool pool(rng);
        run(pool, 65, {65}, rng); // Isolate the first wrong chunk stride.
        run(pool, 129, {63, 64, 65, 127, 128, 129, 1, 0}, rng);
        run(pool, 2051, {2051}, rng);
        const std::vector<int> widths = {0, 1, 63, 64, 65, 127, 128, 129, 1023, 1024, 1025, 2047, 2048, 2049, 2050, 2051, 2051};
        run(pool, 2051, widths, rng);
        std::vector<int> bulk(512);
        for (size_t row = 0; row < bulk.size(); ++row) bulk[row] = row % 11 == 0 ? 2051 : int(row % 130);
        run(pool, 2051, bulk, rng);
        std::printf("{\"status\":\"PASS_QSA_G4_G8_ATTN_PARITY\",\"arch\":\"%s\",\"cases\":5}\n", arch.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qsa_g4_attn_parity: %s\n", e.what());
        return 1;
    }
}
