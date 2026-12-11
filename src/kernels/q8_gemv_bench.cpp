// src/kernels/q8_gemv_bench.cpp - MODEL-UPDATE: the dense Q8_0 GEMVs of Unsloth's files (attention, SSM, shared expert,
// hyper-connections, head: all Q8_0 there) at the engine's shapes, 1..6 columns (a verify window's tokens), through
// native_mmvq - the call the engine makes - against the card's memory bandwidth.  Enough copies of each matrix are
// cycled to miss the GPU's last-level cache, as a layer's call does.
//
//     build/q8_gemv_bench [--cols 1,2,3,4,6] [--iters 50] [--bw GB/s]
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;

namespace {
struct Shape { const char* what; int n_in, n_out; };
const Shape SHAPES[] = {
    {"GDN qkv 2560->10240", 2560, 10240},  {"GDN gate 2560->6144", 2560, 6144}, {"GDN/QSA out 6144->2560", 6144, 2560},
    {"QSA q 2560->12288", 2560, 12288},    {"QSA k/v 2560->512", 2560, 512},    {"HC down 10240->320", 10240, 320},
    {"HC up 320->10240", 320, 10240},      {"shared gate/up 2560->640", 2560, 640}, {"shared down 640->2560", 640, 2560},
    {"head 2560->248320", 2560, 248320},
};
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}
std::vector<int> ints(const std::string& s) {
    std::vector<int> v;
    size_t from = 0;
    for (;;) {
        const size_t c = s.find(',', from);
        v.push_back(std::atoi(s.substr(from, c == std::string::npos ? std::string::npos : c - from).c_str()));
        if (c == std::string::npos) break;
        from = c + 1;
    }
    return v;
}
// --gdn-short: use exactly the verifier's two calls as the front reference.
// Time graph replay over the same rotating weight addresses for A and B.
void gdn_short(bool front, int cols, int iters, std::mt19937& rng) {
    constexpr int copies = 4;
    const int k = front ? 2048 : 4096, rows = front ? 8192 : 2048;
    const size_t stride = k / 32 * 34, bytes = stride * (front ? 12288 : rows);
    const size_t count = (front ? 12288 : rows) * cols;
    std::vector<uint8_t> host(bytes);
    uint8_t* weights = nullptr;
    ck(cudaMalloc(&weights, bytes * copies), "weights");
    for (int i = 0; i < copies; ++i) {
        for (size_t j = 0; j < bytes; j += 34) {
            const uint16_t scale = 0x1400 + rng() % 0x2000;
            std::memcpy(&host[j], &scale, 2);
            for (int q = 2; q < 34; ++q) host[j + q] = uint8_t(rng());
        }
        ck(cudaMemcpy(weights + i * bytes, host.data(), bytes, cudaMemcpyHostToDevice), "weight copy");
    }
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    float *x = nullptr, *y[2]{};
    void* xq = nullptr;
    std::vector<float> input(k * cols);
    for (auto& f : input) f = std::normal_distribution<float>()(rng);
    ck(cudaMalloc(&x, input.size() * 4), "input");
    ck(cudaMemcpy(x, input.data(), input.size() * 4, cudaMemcpyHostToDevice), "input copy");
    ck(cudaMalloc(&xq, K::native_q8_1_bytes(k, cols)), "xq");
    K::native_quantize_q8_1(x, xq, k, cols, st);
    cudaGraph_t graph[2];
    cudaGraphExec_t exec[2];
    std::vector<uint32_t> result[2];
    for (int b : {0, 1}) {
        const size_t size = count * copies * 4;
        ck(cudaMalloc(&y[b], size), "y");
        ck(cudaMemset(y[b], b ? 0xff : 0, size), "poison");
        auto launch = [&](int i) {
            auto* w = weights + i * bytes;
            auto* wz = front ? w + rows * stride : nullptr;
            float* dst = y[b] + i * count;
            float* z = front ? dst + rows * cols : nullptr;
            if (!b) {
                K::native_mmvq(8, w, xq, dst, k, rows, cols, st);
                if (front) K::native_mmvq(8, wz, xq, z, k, 4096, cols, st);
            } else if (!K::native_gdn_short(w, wz, xq, dst, z, cols, st)) {
                std::fprintf(stderr, "GDN short path not selected\n");
                std::exit(2);
            }
        };
        launch(0);
        ck(cudaStreamSynchronize(st), "warm");
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
        for (int i = 0; i < copies; ++i) launch(i);
        ck(cudaStreamEndCapture(st, &graph[b]), "end");
        ck(cudaGraphInstantiate(&exec[b], graph[b], 0), "instantiate");
        ck(cudaGraphLaunch(exec[b], st), "parity");
        ck(cudaStreamSynchronize(st), "sync");
        result[b].resize(count * copies);
        ck(cudaMemcpy(result[b].data(), y[b], size, cudaMemcpyDeviceToHost), "result");
    }
    if (result[0] != result[1]) {
        const auto m = std::mismatch(result[0].begin(), result[0].end(), result[1].begin());
        std::fprintf(stderr, "GDN front=%d T=%d mismatch at %td: %08x vs %08x\n",
                     front, cols, m.first - result[0].begin(), *m.first, *m.second);
        std::exit(1);
    }
    cudaEvent_t start, stop;
    ck(cudaEventCreate(&start), "start");
    ck(cudaEventCreate(&stop), "stop");
    std::printf("GDN %s T=%d parity=%zu words ABBA us/projection-group:",
                front ? "QKV+Z" : "out", cols, count * copies);
    for (int b : {0, 1, 1, 0}) {
        ck(cudaEventRecord(start, st), "begin timing");
        for (int i = 0; i < iters; ++i) ck(cudaGraphLaunch(exec[b], st), "replay");
        ck(cudaEventRecord(stop, st), "end timing");
        ck(cudaEventSynchronize(stop), "sync timing");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, start, stop), "elapsed");
        std::printf(" %c=%.3f", 'A' + b, 1000. * ms / copies / iters);
    }
    std::puts("");
    for (int b : {0, 1}) {
        cudaGraphExecDestroy(exec[b]); cudaGraphDestroy(graph[b]); cudaFree(y[b]);
    }
    cudaEventDestroy(start); cudaEventDestroy(stop); cudaStreamDestroy(st);
    cudaFree(xq); cudaFree(x); cudaFree(weights);
}
}  // namespace

int main(int argc, char** argv) {
    std::vector<int> cols = {1, 2, 3, 4, 6};
    bool gdn = false, explicit_cols = false;
    int iters = 50;
    double bw = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--cols" && i + 1 < argc) { cols = ints(argv[++i]); explicit_cols = true; }
        else if (a == "--gdn-short") gdn = true;
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--bw" && i + 1 < argc) bw = std::atof(argv[++i]);
    }
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    std::printf("q8_gemv_bench: %s\n", prop.name);
    std::mt19937 rng(7);
    if (gdn) {
        if (!explicit_cols) cols = {1, 2, 3, 4};
        for (int c : cols) {
            if (c < 1 || c > 4 || iters <= 0) return 2;
            for (bool front : {true, false}) gdn_short(front, c, iters, rng);
        }
        return 0;
    }
    for (const Shape& s : SHAPES) {
        const size_t bytes = (size_t) s.n_out * (s.n_in / 32) * 34;
        const int copies = (int) std::max<size_t>(1, std::min<size_t>(16, ((size_t) 512 << 20) / bytes));
        std::vector<uint8_t> host(bytes);
        for (size_t b = 0; b < bytes; b += 34) {   // fp16 scale 0.01 (0x211f), then random int8 weights
            host[b] = 0x1f;
            host[b + 1] = 0x21;
            for (int k = 0; k < 32; ++k) host[b + 2 + k] = (uint8_t) (rng() & 0xff);
        }
        std::vector<void*> w(copies);
        for (auto& p : w) {
            ck(cudaMalloc(&p, bytes), "malloc w");
            ck(cudaMemcpy(p, host.data(), bytes, cudaMemcpyHostToDevice), "copy w");
        }
        const int maxc = *std::max_element(cols.begin(), cols.end());
        std::vector<float> xh((size_t) s.n_in * maxc);
        for (auto& v : xh) v = std::normal_distribution<float>(0.f, 1.f)(rng);
        float *x = nullptr, *y = nullptr;
        void* xq = nullptr;
        ck(cudaMalloc(&x, xh.size() * 4), "x");
        ck(cudaMemcpy(x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice), "x copy");
        ck(cudaMalloc(&xq, K::native_q8_1_bytes(s.n_in, maxc)), "xq");
        ck(cudaMalloc(&y, (size_t) s.n_out * maxc * 4), "y");
        cudaStream_t st;
        ck(cudaStreamCreate(&st), "stream");
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        std::printf("\n%s: %.2f MB, %d copies\n", s.what, bytes / 1e6, copies);
        for (int c : cols) {
            K::native_quantize_q8_1(x, xq, s.n_in, c, st);
            for (int i = 0; i < 3; ++i) K::native_mmvq(8, w[i % copies], xq, y, s.n_in, s.n_out, c, st);
            cudaEventRecord(e0, st);
            for (int i = 0; i < iters; ++i) K::native_mmvq(8, w[i % copies], xq, y, s.n_in, s.n_out, c, st);
            cudaEventRecord(e1, st);
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            const double us = 1000.0 * ms / iters, gbs = bytes / (us * 1e3);
            std::printf("  %d col%s: %8.1f us  %7.1f GB/s%s\n", c, c == 1 ? " " : "s", us, gbs,
                        bw > 0 ? (" = " + std::to_string((int) (100 * gbs / bw + 0.5)) + "% of bw").c_str() : "");
        }
        for (auto p : w) cudaFree(p);
        cudaFree(x);
        cudaFree(xq);
        cudaFree(y);
        cudaStreamDestroy(st);
    }
    return 0;
}
