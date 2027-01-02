// hipcc -O3 -std=c++17 --offload-arch=gfx906 src/agnes/linear.hip tools/agnes/linear_test.hip -o linear_test
#include "../../src/agnes/agnes.hpp"
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace agnes;
struct Buffer {
    void* ptr = nullptr;
    explicit Buffer(size_t bytes) { check(hipMalloc(&ptr, bytes)); }
    ~Buffer() { (void)hipFree(ptr); }
    void upload(const void* data, size_t bytes) { check(hipMemcpy(ptr, data, bytes, hipMemcpyHostToDevice)); }
};

void test(int bits, int in, int out) {
    constexpr int N = MAX_BATCH;
    const int size = in * out;
    std::mt19937 gen(1234);
    std::vector<float> x(in * N), y(out * N), scales(size / 64);
    std::vector<int8_t> codes(size);
    std::vector<uint16_t> bf(size);
    for (auto& v : codes) v = int(gen() % 255) - 127;
    for (auto& v : scales) v = (1 + gen() % 511) / 32768.f;
    for (auto& v : bf) v = (gen() % 2 ? 0x3c00 : 0xbc00) + gen() % 512;
    for (auto& v : x) v = (int(gen() % 20001) - 10000) / 4096.f;
    // Pin G64 maxima for the independent CPU sample, avoiding ambiguity
    // from approximate reciprocal instructions right at digit boundaries.
    if (bits == 8) for (int t : {0,1,7,16,255})
        for (int k = 0; k < in; k += 64) x[t * in + k + gen() % 64] = 127.f / 32.f;
    // Distinct rows, duplicate inputs in every tile, all-zero G64, exact RNE ties.
    for (int i = 0; i < 64; ++i) x[i] = 0;
    x[64] = 127; x[65] = 2.5f; x[66] = -3.5f;
    for (int t = 2; t < N; t += 3) std::memcpy(&x[t * in], x.data(), in * sizeof(float));
    Buffer w(size * 2), a(x.size() * sizeof(float)), b(y.size() * sizeof(float)), tmp(24 << 20);
    a.upload(x.data(), x.size() * sizeof(float));
    if (bits == 8) {
        w.upload(codes.data(), size);
        check(hipMemcpy(static_cast<char*>(w.ptr) + size, scales.data(), scales.size() * sizeof(float), hipMemcpyHostToDevice));
    } else w.upload(bf.data(), size * 2);
    std::vector<float> singles(y.size());
    auto run = [&](int start, int n, float* dst) {
        linear({nullptr, {static_cast<char*>(tmp.ptr), 24 << 20}, 0, n, n <= 8},
               {w.ptr, out, in, bits}, static_cast<float*>(a.ptr) + start * in, static_cast<float*>(b.ptr));
        check(hipGetLastError());
        check(hipMemcpy(dst, b.ptr, n * out * sizeof(float), hipMemcpyDeviceToHost));
    };
    for (int t = 0; t < N; ++t) run(t, 1, &singles[t * out]);
    for (int n : {2,3,4,5,6,7,8,9,15,16,17,31,128,255,256}) {
        run(0, n, y.data());
        if (std::memcmp(y.data(), singles.data(), n * out * sizeof(float)))
            throw std::runtime_error("batch differs from singles: n=" + std::to_string(n));
    }
    // Independent arithmetic on selected rows.
    for (int t : {0,1,7,16,255}) {
        const float* v = x.data() + t * in;
        for (int o = 0; o < out; ++o) {
            float z[64] = {};
            if (bits == 8) {
                for (int k = 0; k < in; k += 64) {
                    float m = 0;
                    for (int i = 0; i < 64; ++i) m = std::fmax(m, std::fabs(v[k+i]));
                    const float inv = m ? 127.f / m : 0.f;
                    int dot = 0;
                    for (int i = 0; i < 64; ++i)
                        dot += codes[o*in+k+i] * int(std::nearbyint(v[k+i] * inv));
                    float& acc = z[k/64 % 8];
                    acc = std::fma(float(dot), scales[(o*in+k)/64] * (m / 127.f), acc);
                }
            } else {
                for (int k = 0; k < in; ++k) {
                    uint32_t u = uint32_t(bf[o*in+k]) << 16;
                    float f;
                    std::memcpy(&f, &u, sizeof(f));
                    float& acc = z[k/2 % 64];
                    acc = std::fma(f, v[k], acc);
                }
            }
            for (int d = bits == 8 ? 4 : 32; d; d >>= 1)
                for (int i = 0; i < d; ++i) z[i] += z[i+d];
            const float actual = y[t*out+o];
            if (!(std::fabs(actual - z[0]) <= 0.0002f * (1 + std::fabs(z[0])))) {
                std::fprintf(stderr, "t=%d o=%d actual=%g expected=%g\n", t, o, actual, z[0]);
                throw std::runtime_error("CPU mismatch");
            }
        }
    }
    std::printf("PASS bits=%d in=%d out=%d\n", bits, in, out);
}

// Run once with AGNES_LINEAR unset and once with AGNES_LINEAR=fast.
// Time complete projections (including encoding), not just the dot kernel.
void bench(int in, int out) {
    constexpr int N = 16, reps = 100;
    std::mt19937 gen(4321);
    const int size = in * out;
    std::vector<int8_t> codes(size);
    std::vector<float> scales(size / 64), x(N * in), ref(N * out), y(N * out);
    for (auto& v : codes) v = int(gen() % 255) - 127;
    for (auto& v : scales) v = (1 + gen() % 511) / 32768.f;
    for (auto& v : x) v = (int(gen() % 20001) - 10000) / 4096.f;
    Buffer w(size + scales.size() * sizeof(float)), a(x.size() * sizeof(float)),
           b(y.size() * sizeof(float)), tmp(1 << 20);
    w.upload(codes.data(), size);
    check(hipMemcpy(static_cast<char*>(w.ptr) + size, scales.data(), scales.size() * sizeof(float),
                    hipMemcpyHostToDevice));
    a.upload(x.data(), x.size() * sizeof(float));
    auto run = [&](int n) {
        linear({nullptr, {static_cast<char*>(tmp.ptr), 1 << 20}, 0, n, n <= 8},
               {w.ptr, out, in, 8}, static_cast<float*>(a.ptr), static_cast<float*>(b.ptr));
    };
    run(N); // unchanged bulk oracle
    check(hipMemcpy(ref.data(), b.ptr, ref.size() * sizeof(float), hipMemcpyDeviceToHost));
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    for (int n = 1; n <= (out>65536?1:8); ++n) {
        const size_t bytes = n * out * sizeof(float);
        check(hipMemset(b.ptr, 0xff, bytes));
        run(n);
        check(hipMemcpy(y.data(), b.ptr, bytes, hipMemcpyDeviceToHost));
        if (std::memcmp(y.data(), ref.data(), bytes))
            throw std::runtime_error("bulk mismatch: in=" + std::to_string(in) + " out=" +
                                     std::to_string(out) + " n=" + std::to_string(n));
        for (int i = 0; i < 5; ++i) run(n);
        check(hipEventRecord(start, nullptr));
        for (int i = 0; i < reps; ++i) run(n);
        check(hipEventRecord(stop, nullptr));
        check(hipGetLastError());
        check(hipEventSynchronize(stop));
        float ms;
        check(hipEventElapsedTime(&ms, start, stop));
        std::printf("PASS in=%d out=%d n=%d us=%.3f\n", in, out, n, ms * 1000 / reps);
    }
    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
}
} // namespace
int main(int argc, char** argv) {
    if (argc==2 && !std::strcmp(argv[1],"--resident")) {
        for(int i:{0,1}) {
            if(i) setenv("AGNES_RESIDENT","1",1); else unsetenv("AGNES_RESIDENT");
            std::printf("resident=%d\n",i);
            bench(HC,320); bench(320,HC); bench(FF,H); bench(6144,H); bench(H,V);
        }
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--bench")) {
        const char* mode = std::getenv("AGNES_LINEAR");
        std::printf("AGNES_LINEAR=%s\n", mode ? mode : "unset");
        bench(HC, 320);
        bench(320, HC);
        bench(H, FF);
        bench(FF, H);
        bench(H, HC);
        bench(6144, H);
        return 0;
    }
    test(8, 320, 32);
    test(8, 10240, 320);
    test(8, 320, 4);
    test(8, 640, 37);
    test(8, 2560, 64);
    test(8, 10240, 35);
    test(8, 12800, 32);
    test(16, 2560, 1);
    test(16, 10240, 65);
}
