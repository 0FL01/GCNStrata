#pragma once
#include "strata/kernels/qwen4_split32_layout.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/qwen4_phase_trace.hpp"
#include <cuda_runtime.h>
#include <algorithm>

namespace strata::kernels::qwen4_split32 {
struct alignas(4) Q8 {half2 ds;int8_t qs[32];};
static_assert(sizeof(Q8)==36&&offsetof(Q8,qs)==4);
constexpr int MaxBulk=512;
struct BulkPlan {int start[Experts+1],slots[MaxBulk*Top];};
struct Scratch {
    Q8 *xq=nullptr,*hidden=nullptr;
    float* parts=nullptr;
    int32_t* status=nullptr;
    BulkPlan* bulk=nullptr;
};
// All scratch is exclusive with the native EP4 scratch for that layer; both
// descriptors may refer to the same arena, but never execute concurrently.
inline size_t scratch(void* base,int capacity,Scratch* out){
    const auto aligned=[](size_t n){return (n+255)&~size_t(255);};
    const size_t xs=aligned(size_t(capacity)*N/32*sizeof(Q8));
    const size_t hs=aligned(size_t(capacity)*Top*(Neurons/32)*sizeof(Q8));
    const size_t ps=aligned(size_t(capacity)*Top*N*sizeof(float));
    const size_t bs=capacity>8?aligned(sizeof(BulkPlan)):0;
    auto* p=static_cast<uint8_t*>(base);
    if(p&&out)*out={reinterpret_cast<Q8*>(p),reinterpret_cast<Q8*>(p+xs),
        reinterpret_cast<float*>(p+xs+hs),reinterpret_cast<int32_t*>(p+xs+hs+ps),
        bs?reinterpret_cast<BulkPlan*>(p+xs+hs+ps+256):nullptr};
    return xs+hs+ps+256+bs;
}

namespace {
__device__ __forceinline__ float half_value(uint16_t h){return __half2float(__ushort_as_half(h));}
__device__ __forceinline__ float q4_term(const uint8_t* row,const Q8* x,int k) {
    const int block=k/16,part=k%16,group=2*(part/4),lane4=part%4;
    const uint8_t* b=row+block*144;const auto* sc=reinterpret_cast<const uint16_t*>(b+4);
    const int j=group/2,jm=j&1;
    const uint32_t s0=sc[jm],s2=sc[jm+2],s4=sc[jm+4],hi=uint32_t(-int(j>=2));
    const uint32_t scales=((s0&0x3f3f)&~hi)|(((s4&0x0f0f)|((s0&0xc0c0)>>2))&hi);
    const uint32_t mins=((s2&0x3f3f)&~hi)|((((s4>>4)&0x0f0f)|((s2&0xc0c0)>>2))&hi);
    const auto* q4=reinterpret_cast<const int*>(b+16+16*group+4*lane4);
    const int v0=q4[0],v1=q4[4];float sd=0,sm=0;
#pragma unroll
    for(int h=0;h<2;++h){const Q8& ax=x[block*8+group+h];
        const auto* q8=reinterpret_cast<const int*>(ax.qs)+lane4;
        const int u0=q8[0],u1=q8[4];
        const int dot=__dp4a((v1>>(4*h))&0x0f0f0f0f,u1,__dp4a((v0>>(4*h))&0x0f0f0f0f,u0,0));
        const int sum=__dp4a(0x01010101,u1,__dp4a(0x01010101,u0,0));
        const float dx=__low2float(ax.ds);
        sd+=dx*(dot*int((scales>>(8*h))&255));sm+=dx*(sum*int((mins>>(8*h))&255));
    }
    return half_value(*reinterpret_cast<const uint16_t*>(b))*sd-half_value(*reinterpret_cast<const uint16_t*>(b+2))*sm;
}
__device__ __forceinline__ float sum32(float x) {
#pragma unroll
    for(int offset=16;offset;offset>>=1)x+=__shfl_xor_sync(0xffffffffu,x,offset,32);
    return x;
}


__device__ __forceinline__ int invalid_route_row(const int32_t* ids){
    int bad=0;
#pragma unroll
    for(int k=0;k<Top;++k){const int e=ids[k];bad|=unsigned(e)>=Experts;
        for(int j=0;j<k;++j)bad|=ids[j]==e;}
    return bad;
}

// Bulk only: group all ranks by the same expert IDs. Every slot appears once
// in its group, in original order. Invalid slots are omitted and veto commit.
__global__ void split32_bulk_plan(const int32_t* ids,int tokens,BulkPlan* p,int32_t* status){
    __shared__ int counts[Experts],prefix[Experts];
    __shared__ int bad;
    const int e=threadIdx.x,entries=tokens*Top;
    if(!e)bad=0;
    __syncthreads();int local=0,n=0;
    for(int t=e;t<tokens;t+=Experts)local|=invalid_route_row(ids+t*Top);
    if(local)atomicOr(&bad,local);
    for(int i=0;i<entries;++i)n+=ids[i]==e;
    counts[e]=n;
    __syncthreads();
    if(!e){int at=0;for(int g=0;g<Experts;++g){prefix[g]=at;at+=counts[g];}
        p->start[Experts]=at;*status=bad;}
    __syncthreads();
    int at=prefix[e];p->start[e]=at;
    if(n)for(int i=0;i<entries;++i)if(ids[i]==e)p->slots[at++]=i;
}

// Narrow is exactly the component's plan-free 32-neuron GU shape. Bulk
// groups by expert for GU and reuses Down row factors and symbols in registers
// across that expert's entries. Both write original token/top8 slot order.
template<bool Bulk>
__global__ void __launch_bounds__(256) split32_gu_quant(const uint8_t* bank,const int32_t* ids,
        const BulkPlan* plan,const Q8* input_q,Q8* hidden){
    __shared__ __align__(16) uint32_t sx[N/32*9];
    __shared__ float gate[32],up[32];
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
    const int group=blockIdx.y,first=blockIdx.x*32;
    const int expert=Bulk?group:ids[group];
    if(unsigned(expert)>=Experts)return;
    const int begin=Bulk?plan->start[group]:group,end=Bulk?plan->start[group+1]:group+1;
    const auto* blob=bank+size_t(expert)*ExpertBytes;
    for(int i=begin;i<end;++i){
        const int entry=Bulk?plan->slots[i]:i;
        const auto* x=reinterpret_cast<const uint32_t*>(input_q)+(size_t(entry/Top)*(N/32)*9);
        for(int w=tid;w<N/32*9;w+=256)sx[w]=x[w];
        __syncthreads();
        const auto gu_pair=[&](int base){
            const int neuron=first+base+warp;
            const auto* grow=blob+size_t(neuron)*GuRow;
            const auto* urow=blob+UpOff+size_t(neuron)*GuRow;
            const auto* staged=reinterpret_cast<const Q8*>(sx);
            float g=0,u=0;
            if constexpr(Bulk){
                // Keep one dot-pair live when this CTA loops over an entire
                // expert's entries. Fully unrolled bulk spilled on gfx906.
#pragma unroll 1
                for(int k=lane;k<128;k+=32){g+=q4_term(grow,staged,k);u+=q4_term(urow,staged,k);}
            }else{
#pragma unroll
                for(int k=lane;k<128;k+=32){g+=q4_term(grow,staged,k);u+=q4_term(urow,staged,k);}
            }
            g=sum32(g);u=sum32(u);
            if(!lane){gate[base+warp]=g;up[base+warp]=u;}
        };
        if constexpr(Bulk){
#pragma unroll 1
            for(int base=0;base<32;base+=8)gu_pair(base);
        }else{
#pragma unroll
            for(int base=0;base<32;base+=8)gu_pair(base);
        }
        __syncthreads();
        if(tid<32){const float g=gate[tid],h=(g/(1.f+__expf(-g)))*up[tid];float amax=fabsf(h),sum=h;
#pragma unroll
            for(int o=16;o;o>>=1){amax=fmaxf(amax,__shfl_xor_sync(0xffffffffu,amax,o,32));
                sum+=__shfl_xor_sync(0xffffffffu,sum,o,32);}
            auto& out=hidden[size_t(entry)*4+first/32];
            const float d=q8_1_finite(amax/127.f);
            out.qs[tid]=q8_1_quant(h,d,amax);if(!tid)out.ds=q8_1_ds(d,sum);
        }
        // Next entry may overwrite both shared arrays, including while the
        // previous entry's first logical warp still consumes gate and up.
        if constexpr(Bulk)__syncthreads();
    }
}

template<bool Bulk>
__global__ void __launch_bounds__(256) split32_down(const uint8_t* bank,const int32_t* ids,
        const BulkPlan* plan,const Q8* hidden,float* parts){
    const int lane=threadIdx.x&7,row=blockIdx.x*32+threadIdx.x/8,group=blockIdx.y;
    const int expert=Bulk?group:ids[group];
    if(unsigned(expert)>=Experts){if(!lane)parts[size_t(group)*N+row]=0;return;}
    const int begin=Bulk?plan->start[group]:group,end=Bulk?plan->start[group+1]:group+1;
    if(begin==end)return;
    const auto& b=reinterpret_cast<const Down128*>(bank+size_t(expert)*ExpertBytes+DownOff)[row];
    const auto* lo=reinterpret_cast<const uint32_t*>(b.low)+lane;
    const auto hi=reinterpret_cast<const uint32_t*>(b.high)[lane&3];
    const uint32_t lo0=lo[0],lo1=lo[8];
    const float d=half_value(b.d),m=half_value(b.minimum);
    int q[4];float ds[4],ms[4];
#pragma unroll
    for(int g=0;g<4;++g){
        const auto low=((g<2?lo0:lo1)>>(4*(g&1)))&0x0f0f0f0fu;
        const auto high=((hi>>(4*(lane/4)+g))&0x01010101u)<<4;
        q[g]=int(low|high);ds[g]=__fmul_rn(d,float(b.scale[g]));ms[g]=__fmul_rn(m,float(b.mins[g]));
    }
    for(int i=begin;i<end;++i){
        const int entry=Bulk?plan->slots[i]:i;float sum=0;
#pragma unroll
        for(int g=0;g<4;++g){const auto& x=hidden[size_t(entry)*4+g];
            const int ax=reinterpret_cast<const int*>(x.qs)[lane];
            const int dot=__dp4a(q[g],ax,0),as=__dp4a(0x01010101,ax,0);
            const float dx=__low2float(x.ds);
            sum=__fadd_rn(sum,__fsub_rn(__fmul_rn(__fmul_rn(ds[g],dx),float(dot)),__fmul_rn(__fmul_rn(ms[g],dx),float(as))));
        }
#pragma unroll
        for(int o=4;o;o>>=1)sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,o,8));
        if(!lane)parts[size_t(entry)*N+row]=sum;
    }
}

template<bool Bulk>
__global__ void split32_weighted(const float* parts,const float* weights,const int32_t* ids,
        float* output,int tokens,int32_t* status){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=tokens*N)return;
    if constexpr(!Bulk)if(!i){int bad=0;for(int t=0;t<tokens;++t)bad|=invalid_route_row(ids+t*Top);*status=bad;}
    const int token=i/N,row=i%N;float sum=0;
#pragma unroll
    for(int k=0;k<Top;++k){const int at=token*Top+k;
        float value=0;
        if(!Bulk||unsigned(ids[at])<Experts)value=parts[size_t(at)*N+row];
        sum=k?__fmaf_rn(value,weights[at],sum):__fmul_rn(value,weights[at]);
    }
    output[i]=sum;
}
}

inline cudaError_t produce(const uint8_t* bank,const Scratch& s,const float* input,const int32_t* ids,
        const float* probabilities,float* partial,int t,cudaStream_t stream){
    quantize_q8_1_rows(input,t,N,s.xq,stream);
    const bool bulk=t>8;
    if(bulk)split32_bulk_plan<<<1,Experts,0,stream>>>(ids,t,s.bulk,s.status);
    const int groups=bulk?Experts:t*Top;
    if(bulk)split32_gu_quant<true><<<dim3(Neurons/32,groups),256,0,stream>>>(bank,ids,s.bulk,s.xq,s.hidden);
    else split32_gu_quant<false><<<dim3(Neurons/32,groups),256,0,stream>>>(bank,ids,nullptr,s.xq,s.hidden);
    qwen4_phase_trace_expert_mark(Q4Phase::RoutedGuDone,stream);
    // GU and hidden are physically one dispatch in this profile. Preserve
    // both existing observer boundaries; their interval is marker overhead.
    qwen4_phase_trace_expert_mark(Q4Phase::RoutedHqDone,stream);
    if(bulk){split32_down<true><<<dim3(N/32,groups),256,0,stream>>>(bank,ids,s.bulk,s.hidden,s.parts);
        split32_weighted<true><<<(t*N+255)/256,256,0,stream>>>(s.parts,probabilities,ids,partial,t,s.status);}
    else{split32_down<false><<<dim3(N/32,groups),256,0,stream>>>(bank,ids,nullptr,s.hidden,s.parts);
        split32_weighted<false><<<(t*N+255)/256,256,0,stream>>>(s.parts,probabilities,ids,partial,t,s.status);}
    return cudaGetLastError();
}
}
