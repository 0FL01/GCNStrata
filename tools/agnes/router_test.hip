// hipcc -O3 -std=c++17 --offload-arch=gfx906 src/agnes/linear.hip tools/agnes/router_test.hip -o router_test
#include "../../src/agnes/router.hpp"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace agnes;
struct Buffer {
    void* ptr=nullptr;
    explicit Buffer(size_t bytes) { check(hipMalloc(&ptr,bytes)); }
    ~Buffer() { (void)hipFree(ptr); }
};
}

int main() {
    constexpr int rows=512;
    std::mt19937 rng(906);
    std::vector<uint16_t> bf(rows*H);
    std::vector<float> x(MAX_BATCH*H);
    for(auto& u:bf) u=(rng()%2 ? 0x3a00 : 0xba00)+rng()%1024;
    for(auto& v:x) v=(int(rng()%33554432)-16777216)*0x1p-23f;
    Buffer weights(bf.size()*2), input(x.size()*4), output((MAX_BATCH+1)*rows*4);
    check(hipMemcpy(weights.ptr,bf.data(),bf.size()*2,hipMemcpyHostToDevice));
    check(hipMemcpy(input.ptr,x.data(),x.size()*4,hipMemcpyHostToDevice));
    Mat w{weights.ptr,rows,H,16};
    auto* a=static_cast<float*>(input.ptr);
    auto* y=static_cast<float*>(output.ptr);
    std::vector<uint32_t> ref((MAX_BATCH+1)*rows), got(ref.size());
    for(int n=1;n<=MAX_BATCH;n++) {
        Run r{nullptr,{},0,n,n<=8};
        size_t bytes=(n+1)*rows*4;
        check(hipMemset(y,0xa5,bytes));
        linear(r,w,a,y);
        check(hipGetLastError());
        check(hipMemcpy(ref.data(),y,bytes,hipMemcpyDeviceToHost));
        check(hipMemset(y,0x5a,n*rows*4));
        router_fast(r,w,a,y);
        check(hipGetLastError());
        check(hipMemcpy(got.data(),y,bytes,hipMemcpyDeviceToHost));
        for(int i=0;i<(n+1)*rows;i++) if(ref[i]!=got[i]) {
            std::fprintf(stderr,"n=%d token=%d row=%d linear=%08x fast=%08x\n",
                         n,i/rows,i%rows,ref[i],got[i]);
            return 1;
        }
    }
    std::puts("PASS router logits and guard n=1..256");
    hipEvent_t start,stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    for(int n:{1,2,3,4,5,6,7,8,16,32,64,128,256}) {
        Run r{nullptr,{},0,n,n<=8};
        auto time_us=[&](auto fn) {
            for(int i=0;i<10;i++) fn(r,w,a,y);
            check(hipEventRecord(start,r.stream));
            for(int i=0;i<100;i++) fn(r,w,a,y);
            check(hipEventRecord(stop,r.stream));
            check(hipGetLastError());
            check(hipEventSynchronize(stop));
            float ms;
            check(hipEventElapsedTime(&ms,start,stop));
            return ms*10.f;
        };
        float base=time_us(linear), fast=time_us(router_fast);
        std::printf("n=%d linear_us=%.3f fast_us=%.3f speedup=%.3f\n",n,base,fast,base/fast);
    }
    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
}
