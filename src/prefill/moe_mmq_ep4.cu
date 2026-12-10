// Isolated component TU: the selected production MMQ object is unchanged.
#include "strata/prefill/moe_mmq_ep4.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "common.cuh"
#include "mmq.cuh"
#include <exception>
namespace strata::prefill::mmq {
namespace {
bool reject(const char* why,std::string& e){e=std::string("EP4 count buckets: ")+why;return false;}
bool check(cudaError_t v,std::string& e){if(v==cudaSuccess)return true;e=std::string("EP4 count buckets: ")+cudaGetErrorString(v);return false;}
bool pair(int gu,int down){return(gu==12&&down==13)||(gu==23&&down==13)||(gu==13&&down==14);}
__global__ void make_buckets(const int32_t* bounds,int32_t* route_counts,int tokens,EP4CountSelector selector,EP4CountBuckets* result){
    __shared__ int counts[64],invalid;
    const int lane=threadIdx.x,rows=bounds[lane+1]-bounds[lane];counts[lane]=rows;
    if(rows<0||rows>tokens)atomicExch(route_counts+2,1);
    if(lane==0){
        if(route_counts[0]!=64||route_counts[1]<0||route_counts[1]>tokens*8||bounds[0]!=0||bounds[64]!=route_counts[1])atomicExch(route_counts+2,1);
        result->tokens=tokens;result->owned_rows=route_counts[1];
    }
    result->expert_counts[lane]=rows;__syncthreads();
    if(lane==0)invalid=route_counts[2];__syncthreads();
    if(lane<14){
        const int p=lane/7,wi=lane%7,j=wi<6?(wi+1)*8:64;auto& set=result->product[p];
        for(int e=0;e<64;++e)set.expert[wi][e]=0;
        for(int e=0;e<=64;++e)set.prefix[wi][e]=0;
        int at=0;
        if(!invalid)for(int e=0;e<64;++e){const int count=counts[e];if(count&&selector.width[p][count]==wi){
            set.expert[wi][at]=e;set.prefix[wi][at+1]=set.prefix[wi][at]+(count+j-1)/j;++at;
        }}
        set.size[wi]=at;set.columns[wi]=set.prefix[wi][at];
        if(set.columns[wi]>selector.grid_columns[p][wi])atomicExch(route_counts+2,1);
    }
}
template<ggml_type T,int J,int WI>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(T,J,false),ggml_cuda_mmq_get_occupancy(T,J,false))
__global__ void count_product(const EP4CountBuckets* buckets,int projection,const int32_t* status,
    const uint8_t* bank,size_t blob,size_t offset,const int* xq,const int32_t* bounds,const int32_t* ids,float* dst,int bpr,int total,int rows){
    constexpr int I=ggml_cuda_mmq_get_I(T,J,false);static_assert(I==64||I==128);
    static_assert(ggml_cuda_mmq_get_K_vram(T,J,false)==256);static_assert(!ggml_cuda_mmq_get_stream_k(T,J,false));
    if(*status)return;
    const auto& plan=buckets->product[projection];const int column=blockIdx.y;
    if(column>=plan.columns[WI])return;
    int lo=0,hi=plan.size[WI]-1;
    while(lo<hi){const int mid=(lo+hi+1)/2;if(plan.prefix[WI][mid]<=column)lo=mid;else hi=mid-1;}
    const int expert=plan.expert[WI][lo],start=bounds[expert]+(column-plan.prefix[WI][lo])*J,left=bounds[expert+1]-start;
    if(left<=0)return;
    const int i=blockIdx.x*I;extern __shared__ int out_ids[];const int lane=threadIdx.y*64+threadIdx.x;
    if(lane<J)out_ids[lane]=lane<left?ids[start+lane]:0;__syncthreads();
    mul_mat_q_process_tile<T,J,false,false>((const char*)(bank+size_t(expert)*blob+offset),i*bpr,
        xq+start*(sizeof(block_q8_1_mmq)/sizeof(int)),out_ids,dst+i,nullptr,nullptr,bpr,total,rows,rows-i-1,left-1,0,bpr);
}
template<ggml_type T,int J,int WI>
bool launch(const EP4CountRequest& r,int projection,const EP4CountSelector& selector,cudaStream_t stream,std::string& error){
    const int columns=selector.grid_columns[projection][WI];if(!columns)return true;
    const auto& d=ggml_cuda_info().devices[ggml_cuda_get_device()];const auto c=ggml_cuda_mmq_get_config(T,J,false,d.cc);
    const int rows=projection?2048:1024,cols=projection?512:2048;
    const dim3 grid(rows/c.I,columns,1),threads(64,c.nthreads/64);
    count_product<T,J,WI><<<grid,threads,mmq_get_nbytes_shared(c,d.cc),stream>>>(r.buckets,projection,r.route_counts+2,r.bank,r.blob_bytes,
        projection?r.down_offset:0,(const int*)(projection?r.hq:r.xq),r.bounds,projection?r.destination:r.identity,
        projection?r.parts:r.gu,cols/ggml_blck_size(T),r.tokens*8,rows);
    return check(cudaGetLastError(),error);
}
template<ggml_type T>
bool products(const EP4CountRequest& r,int p,const EP4CountSelector& s,cudaStream_t st,std::string& e){
#define EP4_BUCKET(J,I) if(!launch<T,J,I>(r,p,s,st,e))return false
    EP4_BUCKET(8,0);EP4_BUCKET(16,1);EP4_BUCKET(24,2);EP4_BUCKET(32,3);EP4_BUCKET(40,4);EP4_BUCKET(48,5);EP4_BUCKET(64,6);
#undef EP4_BUCKET
    return true;
}
bool product(const EP4CountRequest& r,int p,const EP4CountSelector& s,cudaStream_t st,std::string& e){
    switch(p?r.down_type:r.gu_type){
        case 12:return products<GGML_TYPE_Q4_K>(r,p,s,st,e);
        case 13:return products<GGML_TYPE_Q5_K>(r,p,s,st,e);
        case 14:return products<GGML_TYPE_Q6_K>(r,p,s,st,e);
        case 23:return products<GGML_TYPE_IQ4_XS>(r,p,s,st,e);
        default:return reject("unadmitted product type",e);
    }
}
}
bool ep4_count_selector(int gu,int down,int tokens,EP4CountSelector& out,std::string& error){
    out={};if(!pair(gu,down)||tokens<9||tokens>512)return reject("selector shape/type",error);
    const auto& d=ggml_cuda_info().devices[ggml_cuda_get_device()];
    if(d.cc!=GGML_CUDA_CC_VEGA20||d.warp_size!=64)return reject("requires gfx906 wave64",error);
    for(int p=0;p<2;++p){const auto type=static_cast<ggml_type>(p?down:gu);
        for(int wi=0;wi<7;++wi){const int j=kEP4CountWidths[wi];const auto c=ggml_cuda_mmq_get_config(type,j,false,d.cc);
            if(c.type==GGML_TYPE_COUNT||mmq_get_nbytes_shared(c,d.cc)>d.smpbo)continue;
            if(c.J!=j||(c.I!=64&&c.I!=128)||c.K_vram!=256||c.stream_k||c.fallback||(c.nthreads!=256&&c.nthreads!=512))return reject("native tile contract",error);
            out.mask[p]|=1u<<wi;out.tile_rows[p][wi]=c.I;
        }
        if(!out.mask[p])return reject("no admitted native width",error);out.width[p][0]=255;
        for(int count=1;count<=512;++count)out.width[p][count]=static_cast<uint8_t>(ep4_count_width(count,out.mask[p]));
        for(int wi=0;wi<7;++wi)out.grid_columns[p][wi]=ep4_count_grid_cap(out.width[p],wi,tokens);
    }
    return true;
}
bool ep4_count_chain(const EP4CountRequest& r,void* stream,std::string& error){
    if(!stream||!pair(r.gu_type,r.down_type)||r.tokens<9||r.tokens>512||!r.bank||!r.bounds||!r.token||!r.destination||
       !r.route_counts||!r.identity||!r.input||!r.xq||!r.hq||!r.gu||!r.hidden||!r.parts||!r.buckets||
       !qwen4_resident_requested()||qwen4_compact_requested()||!qwen4_tab_fits(r.gu_type,1024,2048)||!qwen4_tab_fits(r.down_type,2048,512))return reject("complete-chain admission",error);
    const size_t gu=matrix_bytes(r.gu_type,1024,2048),down=matrix_bytes(r.down_type,2048,512);
    if(!gu||!down||r.up_offset!=gu/2||r.down_offset!=gu||r.blob_bytes!=gu+down||r.bank_bytes!=64*(gu+down))return reject("whole original-bank extent",error);
    EP4CountSelector selector;if(!ep4_count_selector(r.gu_type,r.down_type,r.tokens,selector,error))return false;
    try{auto st=reinterpret_cast<cudaStream_t>(stream);
        make_buckets<<<1,64,0,st>>>(r.bounds,r.route_counts,r.tokens,selector,r.buckets);
        if(!check(cudaGetLastError(),error)||!check(cudaMemsetAsync(r.gu,0,size_t(r.tokens)*8*1024*4,st),error))return false;
        iota(r.identity,r.tokens*8,stream);quantize(r.input,r.token,r.xq,r.gu_type,2048,2048,r.tokens*8,stream);
        if(!product(r,0,selector,st,error))return false;
        swiglu(r.gu,r.hidden,r.tokens*8,512,false,stream);quantize(r.hidden,nullptr,r.hq,r.down_type,512,512,r.tokens*8,stream);
        return product(r,1,selector,st,error)&&check(cudaGetLastError(),error);
    }catch(const std::exception& e){error=std::string("EP4 count buckets: ")+e.what();return false;}
}
}
