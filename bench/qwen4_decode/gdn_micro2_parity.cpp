// gfx906 q4_lite: compare both MICRO2 paths to the unpaired kernel sequence
// after identical projections. Run as a separate lab executable, not at startup.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace {
void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(2); }
}
std::mt19937 rng(711);
template<class T = float> struct Buffer {
    std::vector<T> host;
    T* p = nullptr;
    explicit Buffer(size_t n, float scale = 0) : host(n) {
        std::normal_distribution<float> normal;
        for (auto& x : host) {
            float f = scale * normal(rng);
            if constexpr (sizeof(T) == 2) {
                uint32_t bits;
                std::memcpy(&bits, &f, 4);
                x = bits >> 16;
            } else x = f;
        }
        ck(cudaMalloc(&p, bytes()));
        ck(cudaMemcpy(p, host.data(), bytes(), cudaMemcpyHostToDevice));
    }
    ~Buffer() { ck(cudaFree(p)); }
    size_t bytes() const { return host.size() * sizeof(T); }
    void compare(const char* label, bool record = false) {
        std::vector<T> got(host.size());
        ck(cudaMemcpy(got.data(), p, bytes(), cudaMemcpyDeviceToHost));
        if (record) host.swap(got);
        else if (std::memcmp(got.data(), host.data(), bytes())) {
            std::fprintf(stderr, "FAIL GDN_MICRO2 %s\n", label); std::exit(1);
        }
    }
};
}
int main() {
    constexpr int C = 8192, V = 4096, N = 2048, H = 32, T = 8;
    constexpr float eps = 1e-6f;
    cudaStream_t s;
    ck(cudaStreamCreate(&s));
    Buffer state(128*V,.1f), hist(3*C,.2f), qkv(T*C,.4f), w(4*C,.4f), x(T*N,.5f), dt(H,.2f), a(H,.1f);
    Buffer z(T*V,.3f), gamma(128,.7f), h(T*C), gate(T*H), beta(T*H), y(T*V);
    Buffer<uint16_t> wa(H*N,.05f), wb(H*N,.05f);
    Buffer<uint8_t> q8(k::native_q8_1_bytes(V,T));
    for (int mode : {0, 1, 2}) {
        for (auto* buf : {&h, &gate, &beta, &y}) ck(cudaMemsetAsync(buf->p, 0xff, buf->bytes(), s));
        ck(cudaMemsetAsync(q8.p, 0xff, q8.bytes(), s));
        for (int tb = 0; tb < T; tb += 2) {
            auto* q = q8.p + tb * k::native_q8_1_bytes(V);
            if (!mode) {
                k::gdn_conv_l2_multi(hist.p,qkv.p,w.p,h.p,C,32,eps,2,s,tb);
                k::gdn_ab_multi(x.p+tb*N,wa.p,wb.p,dt.p,a.p,gate.p+tb*H,beta.p+tb*H,N,H,2,s);
            } else {
                k::gdn_conv_ab_multi(hist.p,qkv.p,w.p,h.p,C,32,eps,2,tb,false,x.p+tb*N,wa.p,wb.p,
                                     dt.p,a.p,gate.p+tb*H,beta.p+tb*H,N,H,s,true);
            }
            k::gdn_step_norm_multi(state.p,h.p,C,gate.p,beta.p,z.p,gamma.p,eps,y.p,16,H,tb+2,
                                   nullptr,s,tb,mode ? q : nullptr,mode == 2);
            if (!mode) k::native_quantize_q8_1(y.p+tb*V,q,V,2,s);
        }
        ck(cudaStreamSynchronize(s));
        state.compare("state"); hist.compare("history");
        h.compare("h",!mode); gate.compare("gate",!mode); beta.compare("beta",!mode);
        y.compare("y",!mode); q8.compare("Q8_1",!mode);
        std::printf("PASS GDN_MICRO2 mode=%d tb=0,2,4,6\n", mode);
    }
    ck(cudaStreamDestroy(s));
}
