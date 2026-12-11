#include "mmq_expanded_probe.hpp"
#include "qwen4_expanded_mmq.cuh"
#include <climits>

namespace strata::prefill::mmq::probe {
namespace {
namespace ex = expanded;

__launch_bounds__(256)
__global__ void expand_codes(Q4KExpandedLayer layer) {
    const int expert = blockIdx.y;
    if(!(layer.active[expert/64] & (std::uint64_t(1) << (expert%64)))) return;
    const auto* native = static_cast<const char*>(layer.original) + std::size_t(expert)*layer.expert_stride;
    auto* out = static_cast<std::uint32_t*>(layer.codes) + std::size_t(expert)*ex::bytes_per_expert/4;
    constexpr int words_per_cta = 256*4;
    constexpr int words_per_expert = ex::rows*ex::blocks_per_row*ex::packed_words;
    const int first = blockIdx.x*words_per_cta + threadIdx.x;
#pragma unroll
    for(int step=0;step<4;++step) {
        const int at=first+step*256;
        if(at < words_per_expert) {
            const int block=at/ex::packed_words, word=at%ex::packed_words;
            const auto* src=reinterpret_cast<const std::uint32_t*>(native+std::size_t(block)*ex::native_block_bytes+ex::metadata_bytes);
            const auto packed=src[word];
            const int lo=16*(word/8)+word%8;
            out[std::size_t(block)*64+lo] = packed & 0x0f0f0f0fu;
            out[std::size_t(block)*64+lo+8] = (packed >> 4) & 0x0f0f0f0fu;
        }
    }
}

template<int J>
static __device__ __forceinline__ void load_half(const std::uint32_t* codes, int* tile,
                                                int row0, int block, int phase) {
    constexpr int I=ggml_cuda_mmq_get_I(GGML_TYPE_Q4_K,J,false);
    const int lane=threadIdx.y*64+threadIdx.x;
#pragma unroll
    for(int at=lane;at<I*32;at+=256) {
        const int row=at/32, word=at%32;
        tile[row*33+word]=codes[((row0+row)*8+block)*64+phase*32+word];
    }
}

template<int J>
static __device__ __forceinline__ void load_half_packed(const char* native, int* tile,
                                                       int row0, int block, int phase) {
    constexpr int I=ggml_cuda_mmq_get_I(GGML_TYPE_Q4_K,J,false);
    const int lane=threadIdx.y*64+threadIdx.x;
#pragma unroll
    for(int at=lane;at<I*16;at+=256) {
        const int row=at/16,word=at%16;
        const auto* bx=reinterpret_cast<const block_q4_K*>(native)+(row0+row)*8+block;
        const std::uint32_t packed=get_int_b4(bx->qs,phase*16+word);
        const int lo=16*(word/8)+word%8;
        tile[row*33+lo]=packed & 0x0f0f0f0fu;
        tile[row*33+lo+8]=(packed >> 4) & 0x0f0f0f0fu;
    }
}

template<int J>
static __device__ __forceinline__ void load_metadata(const char* native, int* tile, int row0, int block) {
    constexpr int I=ggml_cuda_mmq_get_I(GGML_TYPE_Q4_K,J,false);
    constexpr auto txs=mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q4_K,I);
    auto* dm=reinterpret_cast<half2*>(tile+txs.qs);
    auto* sc=reinterpret_cast<int*>(dm+txs.dm);
    // Preserve the original Q4_K metadata loads and duplicate-identical writers.
#pragma unroll
    for(int i0=0;i0<I;i0+=256) {
        const int i=(i0+threadIdx.y*64+threadIdx.x)%I;
        const auto* bx=reinterpret_cast<const block_q4_K*>(native)+(row0+i)*8+block;
        dm[i]=bx->dm;
    }
#pragma unroll
    for(int i0=0;i0<I;i0+=4*16) {
        const int i=(i0+threadIdx.y*16+threadIdx.x/4)%I;
        const auto* bx=reinterpret_cast<const block_q4_K*>(native)+(row0+i)*8+block;
        const int ksc=threadIdx.x%4;
        sc[i*4+i/8+ksc]=unpack_scales_q45_K(reinterpret_cast<const int*>(bx->scales),ksc);
    }
}

template<int J>
static __device__ __forceinline__ void dot_half(const int* x, const int* y, float* sums, int phase) {
    constexpr int I=ggml_cuda_mmq_get_I(GGML_TYPE_Q4_K,J,false);
    constexpr auto txs=mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q4_K,I);
    const auto* dm=reinterpret_cast<const half2*>(x+txs.qs);
    const auto* scales=reinterpret_cast<const int*>(dm+txs.dm);
    const int* yq=y+4;
    const auto* yds=reinterpret_cast<const half2*>(y);
    // Same phase/pair/output ordering as Q4_K. The original Q5_K helper has
    // the identical integer reduction and FP32 fold, but reads byte codes.
    for(int k01=0;k01<32;k01+=16) {
#pragma unroll
        for(int j0=0;j0<J;j0+=4) {
            const int j=j0+threadIdx.y;
#pragma unroll
            for(int i0=0;i0<I;i0+=64) {
                const int i=i0+threadIdx.x;
                const auto* sc=reinterpret_cast<const std::uint8_t*>(&scales[i*4+i/8+phase])+2*(k01/16);
                sums[j0/4*I/64+i0/64] += vec_dot_q5_K_q8_1_impl_mmq(
                    x+i*33+k01,yq+j*MMQ_TILE_Y_K+k01,sc,sc+8,dm[i],yds+j*MMQ_TILE_Y_K+k01/QI8_1);
            }
        }
    }
}

template<int J,bool FromGlobal>
__launch_bounds__(256,2)
__global__ void expanded_gu(WeightTab native, WeightTab codes, const int* xq,
    const int32_t* bounds, const int32_t* ids, float* dst, int total, int ld) {
    constexpr auto c=ggml_cuda_mmq_get_config(GGML_TYPE_Q4_K,J,false);
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    static_assert(c.nthreads==256 && c.K_vram==256 && !c.stream_k && !c.fallback);
    static_assert(c.sram_layout==GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1 && !c.use_mma_data_layout());
    static_assert(ggml_cuda_get_physical_warp_size()==64 && QR4_K==2 && QR5_K==2);
    static_assert(VDR_Q4_K_Q8_1_MMQ==8 && VDR_Q5_K_Q8_1_MMQ==8 && QI8_1==8);
    static_assert(QI4_K==32);
#endif
    (void)codes; // The LDS-only specialization does not read the staging table.
    const int z=blockIdx.z,row0=blockIdx.x*c.I;
    const int start=bounds[z]+blockIdx.y*J,left=bounds[z+1]-start;
    if(left<=0) return;
    extern __shared__ int shared[];
    const int lane=threadIdx.y*64+threadIdx.x;
    if(lane<J) shared[lane]=lane<left?ids[start+lane]:0;
    __syncthreads();
    int* y=shared+J;
    int* x=y+GGML_PAD(J*MMQ_TILE_Y_K,256);
    float sums[J*c.I/256]={0.0f};
    constexpr int sz=sizeof(block_q8_1_mmq)/sizeof(int);
    const int* input=xq+start*sz;
    for(int block=0;block<8;++block) {
        if constexpr(FromGlobal) load_half<J>(reinterpret_cast<const std::uint32_t*>(codes.p[z]),x,row0,block,0);
        else load_half_packed<J>(reinterpret_cast<const char*>(native.p[z]),x,row0,block,0);
        load_metadata<J>(reinterpret_cast<const char*>(native.p[z]),x,row0,block);
        const int* y0=input+total*(block*2)*sz;
#pragma unroll
        for(int off=0;off<J*MMQ_TILE_Y_K;off+=256) y[off+lane]=y0[off+lane];
        __syncthreads();
        dot_half<J>(x,y,sums,0);
        __syncthreads();
        if constexpr(FromGlobal) load_half<J>(reinterpret_cast<const std::uint32_t*>(codes.p[z]),x,row0,block,1);
        else load_half_packed<J>(reinterpret_cast<const char*>(native.p[z]),x,row0,block,1);
        const int* y1=input+total*(block*2+1)*sz;
#pragma unroll
        for(int off=0;off<J*MMQ_TILE_Y_K;off+=256) y[off+lane]=y1[off+lane];
        __syncthreads();
        dot_half<J>(x,y,sums,1);
        __syncthreads();
    }
    ggml_cuda_mmq_write_back_dp4a<GGML_TYPE_Q4_K,J,false>(sums,shared,dst+row0,nullptr,ld,ex::rows-row0-1,left-1);
}

int selected_j(const Product& p,int cc,std::size_t shared_limit) {
    int best=0,tiles=INT_MAX;
    const int64_t hint=p.tile_hint>0?p.tile_hint:p.max_rows;
    for(int j=8;j<=128 && tiles>1;j+=8) {
        const auto c=ggml_cuda_mmq_get_config(GGML_TYPE_Q4_K,j,false,cc);
        if(c.type==GGML_TYPE_COUNT) continue;
        const int n=(hint+c.J-1)/c.J;
        if(mmq_get_nbytes_shared(c,cc)<=shared_limit && n<tiles) {best=j;tiles=n;}
    }
    return best;
}

void check_stage(const Q4KExpandedLayer& s) {
    GGML_ASSERT(s.codes && s.original && s.capacity==ex::layer_bytes && s.expert_stride>=ex::native_gu_bytes);
    GGML_ASSERT(s.expert_stride<=SIZE_MAX/ex::experts && s.original_bytes>=s.expert_stride*ex::experts);
    GGML_ASSERT(reinterpret_cast<std::uintptr_t>(s.codes)%16==0 && reinterpret_cast<std::uintptr_t>(s.original)%16==0 && s.expert_stride%16==0);
}

template<int J,bool FromGlobal> void launch(const Product& p,const WeightTab& codes,int cc,void* stream) {
    const auto c=ggml_cuda_mmq_get_config(GGML_TYPE_Q4_K,J,false,cc);
    const auto shared=mmq_get_nbytes_shared(c,cc);
    GGML_ASSERT(c.nthreads==256 && c.K_vram==256 && !c.stream_k && !c.fallback);
    const dim3 grid(p.w_rows/c.I,(p.max_rows+J-1)/J,p.n),threads(64,4);
    expanded_gu<J,FromGlobal><<<grid,threads,shared,(cudaStream_t)stream>>>(*p.tab,codes,(const int*)p.xq,p.bounds,p.ids,p.dst,p.total_rows,p.ld_dst);
    const auto error=cudaGetLastError();
    if(error!=cudaSuccess) GGML_ABORT("expanded Q4_K GU launch: %s",cudaGetErrorString(error));
    if(p.launch_receipt) {
        auto& r=*p.launch_receipt;r=LaunchReceipt{};
        r.i=c.I;r.j=J;r.threads=256;r.shared_bytes=shared;
        r.ctas=r.rectangular_ctas=std::uint64_t(grid.x)*grid.y*grid.z;
        for(int z=0;z<p.n;++z) r.useful_ctas+=std::uint64_t(grid.x)*((p.host_bounds[z+1]-p.host_bounds[z]+J-1)/J);
    }
}
} // namespace

void expand_q4k_gu(const Q4KExpandedLayer& layer,void* stream) {
    check_stage(layer);
    const auto& d=ggml_cuda_info().devices[ggml_cuda_get_device()];
    GGML_ASSERT(d.cc==GGML_CUDA_CC_VEGA20 && d.warp_size==64);
    constexpr int blocks=(ex::rows*ex::blocks_per_row*ex::packed_words)/(256*4);
    expand_codes<<<dim3(blocks,256),256,0,(cudaStream_t)stream>>>(layer);
    const auto error=cudaGetLastError();
    if(error!=cudaSuccess) GGML_ABORT("ephemeral Q4_K expansion launch: %s",cudaGetErrorString(error));
}

static bool run_codes(const Product& p,const Q4KExpandedLayer& layer,void* stream,bool from_global) {
    if(p.type!=GGML_TYPE_Q4_K || !p.qwen4_resident || !p.tab || p.w_rows!=ex::rows || p.w_cols!=ex::cols) return false;
    check_stage(layer);
    const auto& d=ggml_cuda_info().devices[ggml_cuda_get_device()];
    GGML_ASSERT(d.cc==GGML_CUDA_CC_VEGA20 && d.warp_size==64 && p.n>0 && p.n<=kGatherGroupMax && p.max_rows>0 &&
        p.ld_dst==ex::rows && !p.y_scale && !p.last_tile && p.bounds && p.ids && p.xq && p.dst && p.host_bounds &&
        p.total_rows>0 && p.total_rows<=INT_MAX && p.max_rows<=p.total_rows && p.host_bounds[0]>=0 &&
        p.host_bounds[p.n]<=p.total_rows && !qwen4_compact_requested());
    WeightTab codes;
    for(int z=0;z<p.n;++z) {
        const auto ptr=reinterpret_cast<std::uintptr_t>(p.tab->p[z]);
        const auto base=reinterpret_cast<std::uintptr_t>(layer.original);
        GGML_ASSERT(ptr>=base && (ptr-base)%layer.expert_stride==0);
        const auto expert=(ptr-base)/layer.expert_stride;
        GGML_ASSERT(expert<256 && (layer.active[expert/64] & (std::uint64_t(1)<<(expert%64))) &&
            p.host_bounds[z+1]>p.host_bounds[z] && p.host_bounds[z+1]-p.host_bounds[z]<=p.max_rows);
        codes.p[z]=static_cast<const std::uint8_t*>(layer.codes)+expert*ex::bytes_per_expert;
    }
    switch(selected_j(p,d.cc,d.smpbo)) {
#define EXPANDED_CASE(J) case J: if(from_global) launch<J,true>(p,codes,d.cc,stream); else launch<J,false>(p,codes,d.cc,stream); return true
        EXPANDED_CASE(8); EXPANDED_CASE(16); EXPANDED_CASE(24); EXPANDED_CASE(32);
        EXPANDED_CASE(40); EXPANDED_CASE(48); EXPANDED_CASE(64);
#undef EXPANDED_CASE
        default: GGML_ABORT("unsupported original Q4_K tile for expanded probe");
    }
}
bool try_run_q4k_expanded(const Product& p,const Q4KExpandedLayer& layer,void* stream) {
    return run_codes(p,layer,stream,true);
}
bool try_run_q4k_lds_unpack(const Product& p,const Q4KExpandedLayer& layer,void* stream) {
    return run_codes(p,layer,stream,false);
}
} // namespace strata::prefill::mmq::probe
