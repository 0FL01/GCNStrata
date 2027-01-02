// hipcc -O3 -std=c++17 --offload-arch=gfx906 src/agnes/linear.hip tools/agnes/router_test.hip -o router_test
#include "../../src/agnes/router.hpp"
#include "../../src/agnes/select.hpp"
#include <cstdio>
#include <algorithm>
#include <numeric>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace agnes;
constexpr int Experts=512;
// Renormalized top-k softmax only needs the selected logits. One wave
// keeps all 512 candidates in registers. Break exact ties by lower ID.
__global__ void select_routes_ref(const float* logits, int* routes, float* scores) {
    constexpr float floor=-INFINITY;
    int row=blockIdx.x, lane=threadIdx.x;
    float a[Experts/64];
#pragma unroll
    for(int i=0;i<Experts/64;i++) a[i]=logits[row*Experts+64*i+lane];
    float peak=0, total=0, mine=0;
    for(int k=0;k<K;k++) {
        float best=a[0];
        int id=lane;
#pragma unroll
        for(int i=1;i<Experts/64;i++) {
            if(a[i]>best) { best=a[i]; id=64*i+lane; }
        }
        float top=best;
#pragma unroll
        for(int d=32;d;d>>=1) top=fmaxf(top,__shfl_xor(top,d,64));
        int winner=best==top?id:Experts;
#pragma unroll
        for(int d=32;d;d>>=1) winner=min(winner,__shfl_xor(winner,d,64));
#pragma unroll
        for(int i=0;i<Experts/64;i++) if(64*i+lane==winner) a[i]=floor;
        if(!k) peak=top;
        float p=__expf(top-peak);
        total+=p;
        if(lane==k) { routes[row*K+k]=winner; mine=p; }
    }
    if(lane<K) scores[row*K+lane]=mine/total;
}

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
    constexpr int size=(MAX_BATCH+1)*K;
    Buffer out(2*size*4);
    auto* route=static_cast<int*>(out.ptr);
    auto* score=reinterpret_cast<float*>(route+size);
    auto launch=[&](int arm,int n) {
        switch(arm) {
        case 0: select_routes_ref<<<n,64>>>(y,route,score); break;
        case 1: select_routes_dpp<false><<<n,64>>>(y,route,score); break;
        case 2: select_routes_dpp<true><<<n,64>>>(y,route,score); break;
        }
        check(hipGetLastError());
    };
    std::vector<float> logits(rows*MAX_BATCH);
    std::vector<int> order(rows),answer(MAX_BATCH*K);
    for(int i=0;i<MAX_BATCH;++i) {
        float* v=logits.data()+i*rows;
        for(int j=0;j<rows;++j) {
            v[j]=(int(rng()%65537)-32768)/4096.f;
            switch(i%10) {
            case 0: v[j]=j%2?-0.f:0.f; break;
            case 1: v[j]=float(rng()%6); break;
            case 2: v[j]=float(j%64==63); break;
            case 3: v[j]=j; break;
            case 4: v[j]=-j; break;
            case 5: v[j]=(int(rng()%32)-16)*0x1p-149f; break;
            case 6: v[j]=(j==25?1.f:-1.f)*0x1.fffffep+127f; break;
            }
        }
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return v[a]>v[b];});
        std::copy_n(order.begin(),K,answer.begin()+i*K);
    }
    check(hipMemcpy(y,logits.data(),logits.size()*4,hipMemcpyHostToDevice));
    std::vector<int> truth(2*size),actual(2*size);
    for(int n=1;n<=MAX_BATCH;++n) {
        for(int arm=0;arm<3;++arm) {
            check(hipMemset(out.ptr,0xa5,2*size*4));
            launch(arm,n);
            check(hipMemcpy(actual.data(),out.ptr,2*size*4,hipMemcpyDeviceToHost));
            if(!arm) truth=actual;
            for(int j=0;j<size*2;j++) if(actual[j]!=truth[j] || (j<n*K && actual[j]!=answer[j]) ||
                    (j%size>=n*K && unsigned(actual[j])!=0xa5a5a5a5u)) {
                std::fprintf(stderr,"selector n=%d arm=%d i=%d got=%x ref=%x expected=%x\n",
                             n,arm,j,actual[j],truth[j],j<n*K?answer[j]:0);
                return 1;
            }
        }
    }
    std::puts("PASS exact top10 ids, weights and guards n=1..256 incl signed zero, subnormal and tie cases");
    for(int n:{1,4,8,128,256}) {
        Run r{nullptr,{},0,n,n<=8};
        auto measure=[&](int arm,bool full) {
            auto fn=[&]{
                if(full) {
                    if(n>1 && (n<=6 || n>8)) router_fast(r,w,a,y);
                    else linear(r,w,a,y);
                }
                launch(arm,n);
            };
            for(int i=0;i<5;i++) fn();
            int runs=n<16?100:20;
            check(hipEventRecord(start,r.stream));
            for(int i=0;i<runs;i++) fn();
            check(hipEventRecord(stop,r.stream));
            check(hipEventSynchronize(stop));
            float ms;
            check(hipEventElapsedTime(&ms,start,stop));
            return ms*1000.f/runs;
        };
        for(bool full:{false,true}) {
            std::vector<float> times[3];
            for(int i=0;i<21;i++) for(int j=0;j<3;j++) {
                int arm=(i+j)%3;
                times[arm].push_back(measure(arm,full));
            }
            for(auto& values:times) std::sort(values.begin(),values.end());
            std::printf("n=%d full=%d ref_us=%.3f dpp_us=%.3f grouped_us=%.3f\n",n,int(full),
                        times[0][10],times[1][10],times[2][10]);
        }
    }
    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
}
