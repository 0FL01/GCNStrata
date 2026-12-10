#include "strata/kernels/qwen4_affine_gu.hpp"

#if defined(STRATA_HIP_GFX906)
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <climits>

namespace strata::kernels {
namespace {
struct Q81 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q81)==36);
constexpr int Threads=256, Warp=32, RowsPerBlock=Threads/Warp;

bool valid_dot(Qwen4AffineDot d) {
    return d==Qwen4AffineDot::Dot4 || d==Qwen4AffineDot::Dot8;
}
bool valid_output(Qwen4AffineGuOutput o,int entries) {
    return o.gate && o.up && o.column_stride>0 && o.column_stride<=2 &&
        o.row_stride>=int64_t(511)*o.column_stride+1 &&
        o.row_stride<=INT64_MAX/(int64_t(entries)+1);
}

// Every lane owns one original activation. Packing within four/eight-lane
// subgroups preserves consecutive K order in both representations.
template<bool FromF32,bool Dot8>
__global__ void __launch_bounds__(Threads) prepare_kernel(
        const void* input,Qwen4AffineActivationView out,int rows) {
    const int i=int(blockIdx.x)*Threads+int(threadIdx.x);
    if(i>=rows*2048)return; // whole logical warps only
    const int lane=threadIdx.x&31, group=i/32;
    int q; float dx;
    if constexpr(FromF32) {
        const float xi=static_cast<const float*>(input)[i];
        float amax=fabsf(xi);
#pragma unroll
        for(int o=16;o;o>>=1)amax=fmaxf(amax,__shfl_xor_sync(0xffffffffu,amax,o,32));
        const float d=q8_1_finite(amax/127.0f);
        q=int(q8_1_quant(xi,d,amax));
        dx=__half2float(__float2half(d));
    }else{
        const auto* blocks=static_cast<const Q81*>(input);
        q=int(blocks[group].qs[lane]);
        dx=__half2float(__low2half(blocks[group].ds));
    }
    int sum=q;
#pragma unroll
    for(int o=16;o;o>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,o,32);
    if constexpr(Dot8) {
        uint32_t high=uint32_t((q>>4)&15)<<(4*(lane&7));
        uint32_t low=uint32_t(((q&15)-8)&15)<<(4*(lane&7));
#pragma unroll
        for(int o=1;o<8;o<<=1){
            high|=__shfl_xor_sync(0xffffffffu,high,o,32);
            low|=__shfl_xor_sync(0xffffffffu,low,o,32);
        }
        if(!(lane&7)){
            out.codes[size_t(group)*8+lane/8]=high;
            out.codes[size_t(group)*8+4+lane/8]=low;
        }
    }else{
        uint32_t word=uint32_t(q&255)<<(8*(lane&3));
        word|=__shfl_xor_sync(0xffffffffu,word,1,32);
        word|=__shfl_xor_sync(0xffffffffu,word,2,32);
        if(!(lane&3))out.codes[size_t(group)*8+lane/4]=word;
    }
    if(!lane){out.scale[group]=dx;out.sum[group]=int16_t(sum);}
}

__device__ __forceinline__ int dot8(uint32_t a,uint32_t b,int acc) {
    asm("v_dot8_i32_i4 %0, %1, %2, %0"
                 : "+v"(acc) : "v"(a),"v"(b));
    return acc;
}
__device__ __forceinline__ uint32_t spread4(uint32_t x) {
    return (x&15u)|((x&240u)<<4)|((x&3840u)<<8)|((x&61440u)<<12);
}

template<bool Dot8>struct WeightGroup {
    uint32_t words[Dot8?4:8];
    float a,b;
    int sum;
    __device__ void load(const uint8_t* bank,size_t index) {
        const auto* p=reinterpret_cast<const uint32_t*>(bank)+index*4;
#pragma unroll
        for(int j=0;j<4;++j){
            const uint32_t c=p[j];
            if constexpr(Dot8)words[j]=c;
            else{
                // q=c+8 is unsigned 0..15 and therefore also a valid signed
                // byte. The affine correction subtracts 8*sum_x exactly.
                const uint32_t q=c^0x88888888u;
                words[2*j]=spread4(q);words[2*j+1]=spread4(q>>16);
            }
        }
        a=reinterpret_cast<const float*>(bank+kQwen4AffineAOffset)[index];
        b=reinterpret_cast<const float*>(bank+kQwen4AffineBOffset)[index];
        if constexpr(Dot8)sum=reinterpret_cast<const int16_t*>(bank+kQwen4AffineSumOffset)[index];
    }
    __device__ __forceinline__ float apply(Qwen4AffineActivationView x,size_t group) const {
#pragma clang fp contract(off)
        const auto* q=x.codes+group*8;
        const int sx=x.sum[group];
        int dot;
        if constexpr(Dot8){
            // The input plane is immutable and 32-byte aligned. Materialize
            // both halves before arithmetic so the compiler can issue vector
            // loads without a volatile-asm scheduling barrier per packed word.
            const uint4 high_words = *reinterpret_cast<const uint4*>(q);
            const uint4 low_words = *reinterpret_cast<const uint4*>(q + 4);
            int high=dot8(words[0],high_words.x,0);
            int low=dot8(words[0],low_words.x,0);
            high=dot8(words[1],high_words.y,high); low=dot8(words[1],low_words.y,low);
            high=dot8(words[2],high_words.z,high); low=dot8(words[2],low_words.z,low);
            high=dot8(words[3],high_words.w,high); low=dot8(words[3],low_words.w,low);
            dot=16*high+low+8*sum;
        }else{
            int total=0;
#pragma unroll
            for(int j=0;j<8;++j)total=STRATA_DP4A(int(words[j]),int(q[j]),total);
            dot=total-8*sx;
        }
        const float correction=__fmul_rn(b,float(sx));
        const float affine=__fmaf_rn(a,float(dot),correction);
        return __fmul_rn(x.scale[group],affine);
    }
    __device__ __forceinline__ float apply_shared(const uint32_t* code,
                                                 float dx,int sx) const {
#pragma clang fp contract(off)
        int dot;
        if constexpr(Dot8){
            int high=0,low=0;
#pragma unroll
            for(int j=0;j<4;++j){
                high=dot8(words[j],code[j*64],high);
                low=dot8(words[j],code[(4+j)*64],low);
            }
            dot=16*high+low+8*sum;
        }else{
            int total=0;
#pragma unroll
            for(int j=0;j<8;++j)total=STRATA_DP4A(int(words[j]),int(code[j*64]),total);
            dot=total-8*sx;
        }
        const float correction=__fmul_rn(b,float(sx));
        const float affine=__fmaf_rn(a,float(dot),correction);
        return __fmul_rn(dx,affine);
    }
};

// One logical32-lane warp owns one complete output row. Both group halves
// stay in registers across the expert's entries, including bulk prefill.
template<bool Dot8>
__global__ void __launch_bounds__(Threads) gu_kernel(
        const unsigned long long* group_ptr,const int32_t* starts,const int32_t* ng,
        const int32_t* tok,int cap_groups,int cap_entries,
        Qwen4AffineActivationView x,Qwen4AffineGuOutput out) {
#pragma clang fp contract(off)
    const int g=blockIdx.y,count=*ng;
    if(count<0 || count>cap_groups || g>=count)return;
    const int lo=starts[g],hi=starts[g+1];
    if(lo<0 || hi<lo || hi>cap_entries)return;
    const int lane=threadIdx.x&31,row=int(blockIdx.x)*RowsPerBlock+(threadIdx.x>>5);
    const auto* bank=reinterpret_cast<const uint8_t*>(group_ptr[g]);
    if(!bank)return;
    WeightGroup<Dot8> first,second;
    first.load(bank,size_t(row)*64+lane);
    second.load(bank,size_t(row)*64+lane+32);
    for(int e=lo;e<hi;++e){
        const int t=tok?tok[e]:e;
        if(t<0 || t>=x.capacity)continue; // admitted plans never take this branch
        float v=__fadd_rn(first.apply(x,size_t(t)*64+lane),second.apply(x,size_t(t)*64+lane+32));
#pragma unroll
        for(int o=16;o;o>>=1)v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,o,32));
        if(!lane){
            float* dst=row<512?out.gate:out.up;
            dst[int64_t(e)*out.row_stride+int64_t(row&511)*out.column_stride]=v;
        }
    }
}

// The retained GU holds weights across the expert's entries but reloads each
// activation independently in every output-row warp. This discriminator keeps
// those weights and arithmetic, and cooperatively shares four original entry
// rows among all eight output-row warps. Word-major LDS avoids the stride-eight
// read bank conflicts that a direct copy of the group-major layout would cause.
template<bool Dot8>
__global__ void __launch_bounds__(Threads) gu_tile4_kernel(
        const unsigned long long* group_ptr,const int32_t* starts,const int32_t* ng,
        const int32_t* tok,int cap_groups,int cap_entries,
        Qwen4AffineActivationView x,Qwen4AffineGuOutput out) {
#pragma clang fp contract(off)
    constexpr int Tile=4;
    __shared__ uint32_t codes[Tile][8][64];
    __shared__ float scales[Tile][64];
    __shared__ int sums[Tile][64];
    const int g=blockIdx.y,count=*ng;
    if(count<0 || count>cap_groups || g>=count)return;
    const int lo=starts[g],hi=starts[g+1];
    if(lo<0 || hi<lo || hi>cap_entries)return;
    const auto* bank=reinterpret_cast<const uint8_t*>(group_ptr[g]);
    if(!bank)return;
    const int tid=threadIdx.x,lane=tid&31;
    const int row=int(blockIdx.x)*RowsPerBlock+(tid>>5);
    WeightGroup<Dot8> first,second;
    first.load(bank,size_t(row)*64+lane);
    second.load(bank,size_t(row)*64+lane+32);
    for(int base=lo;base<hi;base+=Tile){
        const int rows=min(Tile,hi-base);
        // Adjacent threads read the two contiguous uint4 halves of one group.
        // Each stored LDS word has one producer; subsequent row warps share it.
        for(int j=tid;j<rows*128;j+=Threads){
            const int e=j/128,group=(j%128)/2,half=j&1;
            const int t=tok?tok[base+e]:base+e;
            if(t>=0 && t<x.capacity){
                const auto* src=x.codes+size_t(t)*512+group*8+half*4;
                const uint4 v=*reinterpret_cast<const uint4*>(src);
                codes[e][half*4][group]=v.x;
                codes[e][half*4+1][group]=v.y;
                codes[e][half*4+2][group]=v.z;
                codes[e][half*4+3][group]=v.w;
            }
        }
        for(int j=tid;j<rows*64;j+=Threads){
            const int e=j/64,group=j%64,t=tok?tok[base+e]:base+e;
            if(t>=0 && t<x.capacity){
                scales[e][group]=x.scale[size_t(t)*64+group];
                sums[e][group]=x.sum[size_t(t)*64+group];
            }
        }
        __syncthreads();
#pragma unroll
        for(int e=0;e<Tile;++e)if(e<rows){
            const int t=tok?tok[base+e]:base+e;
            if(t>=0 && t<x.capacity){
                float v=__fadd_rn(first.apply_shared(&codes[e][0][lane],scales[e][lane],sums[e][lane]),
                                 second.apply_shared(&codes[e][0][lane+32],scales[e][lane+32],sums[e][lane+32]));
#pragma unroll
                for(int o=16;o;o>>=1)v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,o,32));
                if(!lane){
                    float* dst=row<512?out.gate:out.up;
                    dst[int64_t(base+e)*out.row_stride+int64_t(row&511)*out.column_stride]=v;
                }
            }
        }
        // No producer may overwrite this tile until every row warp is done.
        __syncthreads();
    }
}

__global__ void __launch_bounds__(Threads) swiglu_kernel(
        Qwen4AffineGuOutput gu,const int32_t* starts,const int32_t* ng,int cap,Q81* hq) {
#pragma clang fp contract(off)
    const int groups=*ng;
    if(groups<0 || groups>256)return;
    const int lo=starts[0],hi=starts[groups];
    if(lo<0 || hi<lo || hi>cap)return;
    const int64_t end=int64_t(hi)*512;
    for(int64_t i=int64_t(lo)*512+int64_t(blockIdx.x)*Threads+threadIdx.x;i<end;
        i+=int64_t(gridDim.x)*Threads){
        const int64_t off=(i/512)*gu.row_stride+(i%512)*gu.column_stride;
        const float g=gu.gate[off];
        const float h=(g/(1.0f+__expf(-g)))*gu.up[off];
        float amax=fabsf(h),sum=h;
#pragma unroll
        for(int o=16;o;o>>=1){
            amax=fmaxf(amax,__shfl_xor_sync(0xffffffffu,amax,o,32));
            sum+=__shfl_xor_sync(0xffffffffu,sum,o,32);
        }
        const float d=q8_1_finite(amax/127.0f);
        hq[i/32].qs[i%32]=q8_1_quant(h,d,amax);
        if(!(i&31))hq[i/32].ds=q8_1_ds(d,sum);
    }
}

template<bool FromF32>
bool prepare(const void* input,int rows,void* out,int capacity,Qwen4AffineDot dot,void* stream){
    if(!input || !out || rows<1 || rows>capacity || !qwen4_affine_activation_bytes(capacity) || !valid_dot(dot))return false;
    auto view=qwen4_affine_activation_view(out,capacity);
    const unsigned blocks=unsigned(rows)*8;
    if(dot==Qwen4AffineDot::Dot8)prepare_kernel<FromF32,true><<<blocks,Threads,0,static_cast<cudaStream_t>(stream)>>>(input,view,rows);
    else prepare_kernel<FromF32,false><<<blocks,Threads,0,static_cast<cudaStream_t>(stream)>>>(input,view,rows);
    return cudaGetLastError()==cudaSuccess;
}
} // namespace

bool qwen4_affine_prepare_f32(const float* x,int rows,void* out,int cap,Qwen4AffineDot dot,void* s){return prepare<true>(x,rows,out,cap,dot,s);}
bool qwen4_affine_prepare_q81(const void* x,int rows,void* out,int cap,Qwen4AffineDot dot,void* s){return prepare<false>(x,rows,out,cap,dot,s);}

bool qwen4_affine_gu_grouped(const unsigned long long* gp,const int32_t* starts,const int32_t* ng,
        const int32_t* tok,int cap_groups,int cap_entries,const void* prepared,int capacity,
        Qwen4AffineGuOutput output,Qwen4AffineDot dot,void* stream){
    if(!gp || !starts || !ng || !prepared || (reinterpret_cast<uintptr_t>(prepared)&15u) ||
       cap_groups<1 || cap_groups>256 || cap_entries<1 ||
       cap_entries>65535 || !qwen4_affine_activation_bytes(capacity) || !valid_dot(dot) ||
       !valid_output(output,cap_entries))return false;
    const auto view=qwen4_affine_activation_view(const_cast<void*>(prepared),capacity);
    const dim3 grid(1024/RowsPerBlock,cap_groups);
    if(dot==Qwen4AffineDot::Dot8)gu_kernel<true><<<grid,Threads,0,static_cast<cudaStream_t>(stream)>>>(gp,starts,ng,tok,cap_groups,cap_entries,view,output);
    else gu_kernel<false><<<grid,Threads,0,static_cast<cudaStream_t>(stream)>>>(gp,starts,ng,tok,cap_groups,cap_entries,view,output);
    return cudaGetLastError()==cudaSuccess;
}
bool qwen4_affine_swiglu_q81_grouped(Qwen4AffineGuOutput gu,const int32_t* starts,const int32_t* ng,
        int cap_entries,void* hq,void* stream){
    if(!starts || !ng || !hq || cap_entries<1 || cap_entries>65535 || !valid_output(gu,cap_entries))return false;
    const unsigned blocks=unsigned(cap_entries)*2;
    swiglu_kernel<<<blocks,Threads,0,static_cast<cudaStream_t>(stream)>>>(gu,starts,ng,cap_entries,static_cast<Q81*>(hq));
    return cudaGetLastError()==cudaSuccess;
}
bool qwen4_affine_gu_grouped_tile4(const unsigned long long* gp,const int32_t* starts,const int32_t* ng,
        const int32_t* tok,int cap_groups,int cap_entries,const void* prepared,int capacity,
        Qwen4AffineGuOutput output,Qwen4AffineDot dot,void* stream){
    if(!gp || !starts || !ng || !prepared || (reinterpret_cast<uintptr_t>(prepared)&15u) ||
       cap_groups<1 || cap_groups>256 || cap_entries<1 || cap_entries>65535 ||
       !qwen4_affine_activation_bytes(capacity) || !valid_dot(dot) || !valid_output(output,cap_entries))return false;
    const auto view=qwen4_affine_activation_view(const_cast<void*>(prepared),capacity);
    const dim3 grid(1024/RowsPerBlock,cap_groups);
    if(dot==Qwen4AffineDot::Dot8)gu_tile4_kernel<true><<<grid,Threads,0,static_cast<cudaStream_t>(stream)>>>(gp,starts,ng,tok,cap_groups,cap_entries,view,output);
    else gu_tile4_kernel<false><<<grid,Threads,0,static_cast<cudaStream_t>(stream)>>>(gp,starts,ng,tok,cap_groups,cap_entries,view,output);
    return cudaGetLastError()==cudaSuccess;
}
} // namespace strata::kernels
#else
namespace strata::kernels {
bool qwen4_affine_prepare_f32(const float*,int,void*,int,Qwen4AffineDot,void*){return false;}
bool qwen4_affine_prepare_q81(const void*,int,void*,int,Qwen4AffineDot,void*){return false;}
bool qwen4_affine_gu_grouped(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,int,int,const void*,int,Qwen4AffineGuOutput,Qwen4AffineDot,void*){return false;}
bool qwen4_affine_gu_grouped_tile4(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,int,int,const void*,int,Qwen4AffineGuOutput,Qwen4AffineDot,void*){return false;}
bool qwen4_affine_swiglu_q81_grouped(Qwen4AffineGuOutput,const int32_t*,const int32_t*,int,void*,void*){return false;}
} // namespace strata::kernels
#endif
