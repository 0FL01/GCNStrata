// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h. See docs/native-mmvq.md for exact scope.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Standalone matched synthetic component test; no GGUF, device service or HTTP.
// Original body and Q8 trait embed the pinned GCNStrata arithmetic verbatim.
// hipcc -x hip -O3 -std=c++17 --offload-arch=gfx906 q8-r2u2.hip -o q8-r2u2
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <string>
constexpr int Q8K=32,WARPS=4,WARP=32;
struct Q80Block { __half d; int8_t qs[32]; };
struct Q81Block { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q80Block)==34 && alignof(Q80Block)==2 && sizeof(Q81Block)==36 && alignof(Q81Block)==4);
__device__ __forceinline__ int q8_dot4(int a,int b,int c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    return __builtin_amdgcn_sdot4(a,b,c,false);
#else
    // Host parsing only; runner refuses any ISA except gfx906.
    for(int i=0;i<4;i++) c+=int(int8_t(uint32_t(a)>>(8*i)))*int(int8_t(uint32_t(b)>>(8*i)));
    return c;
#endif
}
#define STRATA_DP4A(a,b,c) q8_dot4((a),(b),(c))
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}
template<class F,int Q> struct SmallTraits;
template<> struct SmallTraits<Q80Block, 8> {
    using Block = Q80Block;
    static constexpr int DIV = 32, T = 4, KBY = 1, BPI = 2 * WARPS * WARP / 8;
    __device__ static int kqs(int tid) { return 2 * (tid % 4); }
    struct W { int v[2]; float d0; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = load_int_b2(w->qs, iqs + i);
        r.d0 = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
            sumi = STRATA_DP4A(r.v[i], u, sumi);
        }
        const float d1 = __low2float(x->ds);
        return r.d0 * d1 * float(sumi);
    }
};
template<typename F, int NCOLS, int R>
__launch_bounds__(256)
__global__ void native_mmvq_wave_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out, int ldy) {
    constexpr int BPIW = 64 / F::T;
    static_assert(64 % F::T == 0, "a block's threads must tile the wavefront");
    const int lane = int(threadIdx.x) & 63;
    const int row0 = (int(blockIdx.x) * 4 + (int(threadIdx.x) >> 6)) * R;
    if (row0 >= n_out) return;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(lane);
    float tmp[NCOLS][R] = {};
    for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += BPIW) {
        const int kby = kbx * F::KBY;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (row0 + i < n_out) {
                const typename F::W wv = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < R; ++i) {
            float v = tmp[j][i];
#pragma unroll
            for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
            if (lane == 0 && row0 + i < n_out) y[std::size_t(j) * ldy + row0 + i] = v;
        }
}
// Q8_0 verify-window experiment, gfx906 only. Schedule donor: VlDubr/strata-mi50
// a95a9095b2c499a94d3979593b9c7aa67be6fcb2, engine/src/kernels/cuda/native_mmvq.cu.
// Copyright (c) 2026 Niko1221 and the Strata contributors; MIT. Arithmetic and
// row-major output stride are GCNStrata's. No change to weights, scale or reduction.
template<class F, int NC>
__launch_bounds__(256)
__global__ void native_q8_r2u2_probe_kernel(const typename F::Block* __restrict__ weights,
        const Q81Block* __restrict__ inputs, float* __restrict__ output, int ni, int no, int ld) {
    static_assert(F::T == 4 && F::DIV == 32 && F::KBY == 1, "requires Q8_0");
    const int lane = int(threadIdx.x) & 63, row = 2 * (4 * int(blockIdx.x) + int(threadIdx.x) / 64);
    if (row >= no) return;
    const int nb = ni / 32, q = F::kqs(lane);
    constexpr int stride = 64 / F::T;
    int b = lane / F::T;
    float sum[2][NC] = {};
    for (; b + stride < nb; b += 2 * stride) {
        typename F::W values[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (row + r >= no) break;
            const auto* w = weights + std::size_t(row + r) * nb + b;
            values[0][r] = F::load(w, q);
            values[1][r] = F::load(w + stride, q);
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (row + r >= no) break;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81Block* x = inputs + std::size_t(c) * nb + b;
                sum[r][c] += F::apply(values[0][r], x, q);
                sum[r][c] += F::apply(values[1][r], x + stride, q);
            }
        }
    }
    if (b < nb) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (row + r >= no) break;
            const auto last = F::load(weights + std::size_t(row + r) * nb + b, q);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                sum[r][c] += F::apply(last, inputs + std::size_t(c) * nb + b, q);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (row + r >= no) break;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float v = sum[r][c];
#pragma unroll
            for (int bit = 32; bit; bit >>= 1) v += __shfl_xor(v, bit, 64);
            if (!lane) output[std::size_t(c) * ld + row + r] = v;
        }
    }
}

#define CHECK(call) do { auto e=(call); if (e!=hipSuccess) { std::fprintf(stderr,"%s:%d: %s: %s\n",__FILE__,__LINE__,#call,hipGetErrorString(e)); std::exit(2); } } while(0)
struct RawW { uint16_t d; int8_t q[32]; };
struct RawX { uint16_t d,s; int8_t q[32]; };
static_assert(sizeof(RawW)==sizeof(Q80Block) && sizeof(RawX)==sizeof(Q81Block));
using Trait=SmallTraits<Q80Block,8>;
template<int NC> void launch(int arm,const Q80Block* w,const Q81Block* x,float* y,int ni,int no,int ld,hipStream_t stream) {
    if(arm==0) native_mmvq_wave_kernel<Trait,NC,1><<<(no+3)/4,256,0,stream>>>(w,x,y,ni,no,ld);
    else if(arm==1) native_mmvq_wave_kernel<Trait,NC,2><<<(no+7)/8,256,0,stream>>>(w,x,y,ni,no,ld);
    else native_q8_r2u2_probe_kernel<Trait,NC><<<(no+7)/8,256,0,stream>>>(w,x,y,ni,no,ld);
}
struct Shape {const char* label; int ni,no; };
uint64_t hash_bits(const std::vector<uint32_t>& a) { uint64_t v=14695981039346656037ULL;for(auto n:a){v^=n;v*=1099511628211ULL;} return v;}
static int parityfail=0;
template<int NC> void test_shape(const Shape& sh,const Q80Block* w,const Q81Block* x,float* y,size_t plane,int copies,int iterations,int rounds,hipStream_t st) {
    int ld=sh.no+7; // Write bounds and nontrivial scratch stride are part of the check.
    size_t outwords=size_t(ld)*NC;
    uint64_t checksum=0; size_t diff=0,invalid=0;
    std::vector<uint32_t>a(outwords),b(outwords);
    for(int set=0;set<std::min(2,copies);++set) {
        const Q80Block* w0=w+size_t(set)*plane;
        for(int arm=0;arm<3;++arm) {
            CHECK(hipMemsetAsync(y,0xa5,outwords*4,st));
            launch<NC>(arm,w0,x,y,sh.ni,sh.no,ld,st);
            CHECK(hipGetLastError());
            CHECK(hipStreamSynchronize(st));
            CHECK(hipMemcpy(b.data(),y,outwords*4,hipMemcpyDeviceToHost));
            if(arm==0){
                a=b; checksum^=hash_bits(a);
                for(int c=0;c<NC;++c)for(int r=0;r<sh.no;++r){uint32_t v=a[size_t(c)*ld+r]; invalid+=((v&0x7f800000u)==0x7f800000u||v==0xa5a5a5a5u);}
            } else for(size_t k=0;k<outwords;++k) diff+=(a[k]!=b[k]);
            for(int c=0;c<NC;++c)for(int r=sh.no;r<ld;++r)invalid+=(b[size_t(c)*ld+r]!=0xa5a5a5a5u);
        }
    }
    std::printf("parity,%s,%d,%d,%d,inputs=%d,words_per_input=%zu,diff=%zu,invalid=%zu,hash=%016llx\n",sh.label,sh.ni,sh.no,NC,std::min(2,copies),size_t(sh.no)*NC,diff,invalid,(unsigned long long)checksum);
    if(diff||invalid){parityfail=1;return;}
    if(!iterations) return;
    hipEvent_t e1,e2;CHECK(hipEventCreate(&e1)); CHECK(hipEventCreate(&e2));
    // Six counterbalanced permutations at default rounds=6: disambiguates R2 from the extra stride.
    const int order[][3]={{0,1,2},{2,1,0},{1,2,0},{0,2,1},{2,0,1},{1,0,2}};
    std::vector<double> samples[3];
    for(int arm=0;arm<3;++arm) for(int k=0;k<4;++k)launch<NC>(arm,w+size_t(k%copies)*plane,x,y,sh.ni,sh.no,ld,st);
    CHECK(hipGetLastError());CHECK(hipStreamSynchronize(st));
    for(int round=0;round<rounds;++round) {
        double vals[3]={};
        for(int oi=0;oi<3;++oi){
            int arm=order[round%6][oi];CHECK(hipEventRecord(e1,st));
            for(int k=0;k<iterations;++k)launch<NC>(arm,w+size_t((k+round)%copies)*plane,x,y,sh.ni,sh.no,ld,st);
            CHECK(hipGetLastError());CHECK(hipEventRecord(e2,st));CHECK(hipEventSynchronize(e2));
            float ms=0;CHECK(hipEventElapsedTime(&ms,e1,e2));vals[arm]=double(ms)*1000/iterations;samples[arm].push_back(vals[arm]);
        }
        std::printf("round,%s,%d,%d,%d,%d,%.4f,%.4f,%.4f\n",sh.label,sh.ni,sh.no,NC,round,vals[0],vals[1],vals[2]);
    }
    double med[3];for(int a=0;a<3;++a){auto& v=samples[a];std::sort(v.begin(),v.end());med[a]=0.5*(v[(v.size()-1)/2]+v[v.size()/2]);}
    std::printf("median,%s,%d,%d,%d,-,%.4f,%.4f,%.4f\n",sh.label,sh.ni,sh.no,NC,med[0],med[1],med[2]);
    CHECK(hipEventDestroy(e1));CHECK(hipEventDestroy(e2));
}
int main(int argc,char** argv){
    setvbuf(stdout,nullptr,_IOLBF,0);
    int device=argc>1?std::atoi(argv[1]):0,iterations=argc>2?std::atoi(argv[2]):40,rounds=argc>3?std::atoi(argv[3]):6;
    if(device<0||iterations<1||iterations>100000||rounds<1||rounds>99){std::fputs("usage: q8-r2u2 [device=0] [iterations=40] [rounds=6]\n",stderr);return 2;}
    CHECK(hipSetDevice(device));hipDeviceProp_t props{};CHECK(hipGetDeviceProperties(&props,device));
    std::printf("device,%s,%s,wave=%d,iterations=%d,rounds=%d\n",props.name,props.gcnArchName,props.warpSize,iterations,rounds);
    std::string arch(props.gcnArchName);if(props.warpSize!=64||!(arch=="gfx906"||arch.rfind("gfx906:",0)==0)){std::fputs("not gfx906; refusing to time\n",stderr);return 3;}
    hipStream_t st;CHECK(hipStreamCreate(&st));std::mt19937 rng(20261201u);
    // Includes B3 Q8_0 paths as well as donor-only and odd/tail negative controls.
    const Shape shapes[]={{"edge",1056,127},{"kv-B3",2560,512},{"shared-up",2560,640},{"shared-down",640,2560},{"wide-out",6144,2560},{"donor-only",2560,10240}};
    std::printf("timings,label,in,out,T,round,R1U1_us,R2U1_us,R2U2_us\n");
    for(const auto& sh:shapes){
        size_t nb=size_t(sh.ni)/32,plane=nb*sh.no;int copies=sh.no==127?2:std::max(2,std::min(24,int((16*1024*1024+plane*34-1)/(plane*34))));
        Q80Block* w=nullptr;Q81Block* x=nullptr;float* y=nullptr;
        CHECK(hipMalloc((void**)&w,plane*copies*sizeof(*w)));CHECK(hipMalloc((void**)&x,5*nb*sizeof(*x)));CHECK(hipMalloc((void**)&y,size_t(sh.no+7)*5*4));
        auto fill=[&](auto& block){for(auto& q:block.q)q=int8_t(int(rng()&255)-128);};
        auto finite_scale=[&](){uint32_t n=rng();return uint16_t((n&0x8000u)|((8+(n>>24)%9)<<10)|(n&1023));};
        std::vector<RawW> hw(plane);
        for(int i=0;i<copies;++i){for(auto& v:hw){v.d=finite_scale();fill(v);} CHECK(hipMemcpy(w+size_t(i)*plane,hw.data(),plane*sizeof(RawW),hipMemcpyHostToDevice));}
        std::vector<RawX> hx(5*nb);for(auto& v:hx){v.d=finite_scale();v.s=0;fill(v);}CHECK(hipMemcpy(x,hx.data(),hx.size()*sizeof(RawX),hipMemcpyHostToDevice));
        int it=sh.no==127?0:iterations;
        test_shape<1>(sh,w,x,y,plane,copies,0,rounds,st); // production NC=1 is untouched
        test_shape<2>(sh,w,x,y,plane,copies,it,rounds,st);
        test_shape<3>(sh,w,x,y,plane,copies,it,rounds,st);
        test_shape<4>(sh,w,x,y,plane,copies,it,rounds,st);
        test_shape<5>(sh,w,x,y,plane,copies,0,rounds,st);
        CHECK(hipFree(w));CHECK(hipFree(x));CHECK(hipFree(y));
    }
    CHECK(hipStreamDestroy(st));std::printf("result,%s\n",parityfail?"FAIL":"PASS");return parityfail;
}
