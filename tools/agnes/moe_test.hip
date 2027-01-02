// Pass --bench to also time all modes on 512 synthetic expert addresses.
// hipcc -O3 -std=c++17 --offload-arch=gfx906 src/agnes/moe.hip tools/agnes/moe_test.hip -o moe_test
#include "../../src/agnes/moe.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace agnes;
constexpr int E = 32;
std::mt19937 rng(823);
template<class T> struct Array : std::vector<T> {
    T* gpu = nullptr;
    explicit Array(size_t n) : std::vector<T>(n) { check(hipMalloc((void**)&gpu, n*sizeof(T))); }
    ~Array() { (void)hipFree(gpu); }
    void repeat(int copies) {
        T* expanded = nullptr;
        size_t bytes = this->size()*sizeof(T);
        check(hipMalloc((void**)&expanded, copies*bytes));
        for (int i = 0; i < copies; ++i)
            check(hipMemcpy(expanded + i*this->size(),gpu,bytes,hipMemcpyDeviceToDevice));
        check(hipFree(gpu));
        gpu = expanded;
    }
    void upload() { check(hipMemcpy(gpu, this->data(), this->size()*sizeof(T), hipMemcpyHostToDevice)); }
};

// Generate planes from independent scalar codes. For the first token's
// experts leave exactly one active up row, so down receives an impulse.
// This keeps A8 independent of CPU vs GPU exp/reciprocal rounding.
struct Fixture {
    int rows, width;
    Array<uint32_t> p0, p1, p2, p3;
    Array<int> slot;
    bool mixed;
    Array<uint8_t> state;
    Array<uint16_t> scale;
    Array<float> transform;
    std::vector<int8_t> decoded;
    static int active(int e) { return (e*111+13) % FF; }
    Fixture(int r, int w, bool hot) : rows(r), width(w), p0(E*r*w/32), p1(p0.size()), p2(p0.size()),p3(p0.size()/2),slot(512),mixed(hot),
        state(p0.size()), scale(E*r), transform(w == H ? H : E*FF), decoded(K*r*w) {
        for(int e=0;e<512;e++) slot[e]=hot && e%2==int(w==FF)?e/2:-1;
        for (auto& m : transform) m = rng() & 1 ? -1.f : 1.f;
        for (int i = 0; i < E*r; ++i) {
            int e = i/r, row = i%r;
            bool off = w == H && e < K && row >= FF && row != FF + active(e);
            scale[i] = off ? 0 : (rng() & 1 ? 0x3900 : 0xb900); // +/- 2^-13
            for (int k = 0; k < w; k += 32) {
                int b = (i*w+k)/32;
                state[b] = rng();
                for (int l = 0; l < 4; ++l) {
                    unsigned q[8];
                    for (int j = 0; j < 8; ++j) {
                        int nc=slot[e]>=0?16:8;
                        q[j] = rng() % nc;
                        int d = (state[b] >> (2*(j/2))) & 3;
                        int base = int(q[j]) < nc/2 ? int(q[j]) : int(q[j])-nc;
                        if (e < K) decoded[i*w+k+4*j+l] = (2*base+(d&1))*(1<<(d/2));
                    }
                    if(slot[e]>=0) {
                        p0[b]|=(q[0]<<4|q[1])<<(8*l);
                        p1[b]|=(q[2]<<4|q[3])<<(8*l);
                        p2[b]|=(q[4]<<4|q[5])<<(8*l);
                        p3[((slot[e]*r+row)*w+k)/32]|=(q[6]<<4|q[7])<<(8*l);
                        continue;
                    }
                    p0[b] |= ((q[0]<<5) | (q[1]<<2) | (q[6]&3)) << (8*l);
                    p1[b] |= ((q[2]<<5) | (q[3]<<2) | (q[7]&3)) << (8*l);
                    p2[b] |= ((q[4]<<5) | (q[5]<<2) | ((q[7]>>2)<<1) | (q[6]>>2)) << (8*l);
                }
            }
        }
        p0.upload(); p1.upload(); p2.upload(); p3.upload(); slot.upload(); state.upload(); scale.upload(); transform.upload();
    }
    void expand() {
        constexpr int copies = 512 / E;
        p0.repeat(copies); p1.repeat(copies); p2.repeat(copies); p3.repeat(copies);
        state.repeat(copies); scale.repeat(copies);
        if (width == FF) transform.repeat(copies);
    }
    Bank bank(int rot) { return {p0.gpu,p1.gpu,p2.gpu,state.gpu,scale.gpu,transform.gpu,rot,mixed?slot.gpu:nullptr,mixed?p3.gpu:nullptr}; }
    float dot(int e, int row, const std::vector<int>& a, float step) const {
        int i = e*rows + row, z = 0;
        for (int j = 0; j < width; ++j) z += a[j] * decoded[i*width+j];
        return z * (step * (scale[i] == 0x3900 ? 0x1p-13f : -0x1p-13f));
    }
};

// Independent matrix definition for an impulse, not another butterfly.
void impulse(std::vector<int>& a, int j, int rot, float sign) {
    for (int k = j/rot*rot; k < j/rot*rot + rot; ++k) {
        bool neg = __builtin_parity((k%rot) & (j%rot));
        a[k] = (neg != (sign < 0)) ? -127 : 127;
    }
}
void oracle(const Fixture& gu, const Fixture& down, int gr, int dr, const float* scores, const float* got) {
    std::vector<int> x(H);
    for (int j = 29; j < H; j += 512) impulse(x, j, gr, gu.transform[j]);
    std::vector<float> out(H);
    for (int i = 0; i < K; ++i) {
        int e = K-1-i, row = Fixture::active(e);
        float step = 1.f / std::sqrt(float(gr));
        float gate = gu.dot(e,row,x,step), up = gu.dot(e,FF+row,x,step);
        float mid = (gate / (1.f + std::exp(-gate))) * up * down.transform[e*FF+row];
        std::vector<int> a(FF);
        impulse(a,row,dr,mid);
        step = std::fabs(mid) / std::sqrt(float(dr)) / 127.f;
        for (int k = 0; k < H; ++k) out[k] = std::fma(scores[i],down.dot(e,k,a,step),out[k]);
    }
    float peak = 0, err = 0;
    for (int k = 0; k < H; ++k) {
        if (!std::isfinite(got[k])) throw std::runtime_error("nonfinite output");
        peak = std::fmax(peak,std::fabs(out[k]));
        err = std::fmax(err,std::fabs(out[k]-got[k]));
    }
    std::printf("H%d/H%d oracle peak %.8g max_err %.8g\n",gr,dr,peak,err);
    if (!peak || err > peak*2e-5f) throw std::runtime_error("routed oracle mismatch");
}
} // namespace

int main(int argc, char** argv) {
    using namespace agnes;
    const bool chains=argc==2 && !std::strcmp(argv[1],"--chain");
    const bool mixed=chains || (argc==2 && !std::strcmp(argv[1],"--mixed"));
    if(chains) setenv("AGNES_CHAIN","1",1);
    Fixture gu(2*FF,H,mixed), down(H,FF,mixed);
    Array<float> x(MAX_BATCH*H), scores(MAX_BATCH*K), out(MAX_BATCH*H);
    Array<int> routes(MAX_BATCH*K);
    for (int j = 29; j < H; j += 512) x[j] = 127.f;
    for (int t = 0; t < MAX_BATCH; ++t) {
        if (t > 1) for (int k = 0; k < H; ++k) x[t*H+k] = (int(rng()%2049)-1024)/512.f;
        for (int i = 0; i < K; ++i) {
            routes[t*K+i] = t ? (13*t+i)%E : K-1-i;
            scores[t*K+i] = float(i+1)/55;
        }
    }
    routes.upload(); scores.upload(); x.upload();
    constexpr size_t bytes = 45u << 20;
    char* tmp = nullptr;
    check(hipMalloc((void**)&tmp,bytes));
    std::vector<float> ref(out.size());
    for (int gr : {1,128,512}) for (int dr : {1,128}) {
        auto run = [&](int start, int n, float* dst) {
            routed({nullptr,{tmp,bytes},0,n,n<=8},gu.bank(gr),down.bank(dr),x.gpu+start*H,
                   routes.gpu+start*K,scores.gpu+start*K,out.gpu);
            check(hipMemcpy(dst,out.gpu,n*H*sizeof(float),hipMemcpyDeviceToHost));
        };
        setenv("AGNES_MOE","postdot",1);
        for (int t = 0; t < MAX_BATCH; t += 8) run(t,8,ref.data()+t*H);
        oracle(gu,down,gr,dr,scores.data(),ref.data());
        for (int j = H; j < 2*H; ++j) if (ref[j] != 0) throw std::runtime_error("zero input");
        for (auto v : ref) if (!std::isfinite(v)) throw std::runtime_error("nonfinite output");
        for (auto mode : {"postdot","register","sdot8"}) {
            if(mixed && !std::strcmp(mode,"sdot8")) continue;
            setenv("AGNES_MOE",mode,1);
            for (int n : {1,2,3,4,5,6,7,8,9,95,96,127,255,256}) {
                run(0,n,out.data());
                if (std::memcmp(ref.data(),out.data(),n*H*sizeof(float)))
                    throw std::runtime_error(std::string(mode)+" differs at n="+std::to_string(n));
            }
        }
    }
    std::puts("routed oracle and batch parity passed");
    const bool tiles=mixed || (argc==2 && !std::strcmp(argv[1],"--tiles"));
    if (tiles || (argc == 2 && !std::strcmp(argv[1],"--bench"))) {
        // Repeat data, not addresses: exercise realistic HBM footprint and
        // random reuse. Times include transform, grouping and top-k mixing.
        gu.expand(); down.expand();
        for (auto& v : x) v = (int(rng()%2049)-1024)/512.f;
        for (int t = 0; t < MAX_BATCH; ++t) {
            for (int i = 0; i < K; ++i) {
                int e;
                bool seen;
                do {
                    e = rng()%512;
                    seen = false;
                    for (int j = 0; j < i; ++j) seen |= routes[t*K+j] == e;
                } while (seen);
                routes[t*K+i] = e;
            }
        }
        x.upload(); routes.upload();
        hipEvent_t begin, end;
        check(hipEventCreate(&begin)); check(hipEventCreate(&end));
        if(chains) {
            setenv("AGNES_MOE","postdot",1);
            auto dispatch=[&](int i){
                routed({nullptr,{tmp,bytes},0,1,true},gu.bank(512),down.bank(128),x.gpu+H*i,
                       routes.gpu+K*i,scores.gpu+K*i,out.gpu+H*i);
            };
            for(int trial=0;trial<8;trial++) {
                if(trial%4==0 || trial%4==3) unsetenv("AGNES_CHAIN");
                else setenv("AGNES_CHAIN","1",1);
                check(hipEventRecord(begin));
                for(int t=0;t<MAX_BATCH;++t) dispatch(t);
                check(hipEventRecord(end)); check(hipEventSynchronize(end));
                float ms; check(hipEventElapsedTime(&ms,begin,end));
                check(hipMemcpy(out.data(),out.gpu,out.size()*4,hipMemcpyDeviceToHost));
                if(!trial) std::copy(out.begin(),out.end(),ref.begin());
                else if(std::memcmp(out.data(),ref.data(),out.size()*4)) throw std::runtime_error("chain differs");
                std::printf("chain=%d mixed n=1 random=%d %.3f us/call\n",int(std::getenv("AGNES_CHAIN")!=nullptr),MAX_BATCH,ms*1000/MAX_BATCH);
            }
        }
        for (int n : {1,2,4,8,32,95,96,128,192,256}) {
            if(chains) break;
            if(tiles && n<32) continue;
            auto launch = [&] {
                routed({nullptr,{tmp,bytes},0,n,n<=8},gu.bank(512),down.bank(128),x.gpu,
                       routes.gpu,scores.gpu,out.gpu);
            };
            auto modes=tiles ? std::vector<const char*>{"1","2","4","4r","2r","2u","2ur","4u","4ur"} :
                               std::vector<const char*>{"postdot","register","sdot8"};
            if(tiles) setenv("AGNES_MOE","postdot",1);
            for (auto mode : modes) {
                setenv(tiles?"AGNES_TILE":"AGNES_MOE",mode,1);
                for (int i = 0; i < 3; ++i) launch();
                int iters = 8 + 128/n;
                check(hipEventRecord(begin,nullptr));
                for (int i = 0; i < iters; ++i) launch();
                check(hipEventRecord(end,nullptr));
                check(hipEventSynchronize(end));
                float ms;
                check(hipEventElapsedTime(&ms,begin,end));
                std::printf("%s H512/H128 n=%d %.2f us/call\n",mode,n,ms*1000/iters);
                size_t size = n*H*sizeof(float);
                check(hipMemcpy(out.data(),out.gpu,size,hipMemcpyDeviceToHost));
                if (mode==modes.front()) std::memcpy(ref.data(),out.data(),size);
                else if (std::memcmp(ref.data(),out.data(),size)) throw std::runtime_error("benchmark mismatch");
            }
        }
        check(hipEventDestroy(begin)); check(hipEventDestroy(end));
    }
    check(hipFree(tmp));
}
