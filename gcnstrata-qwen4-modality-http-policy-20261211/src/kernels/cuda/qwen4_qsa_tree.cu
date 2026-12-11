// Bench-only Qwen4 ancestor QSA overlays. Native indexer arithmetic follows
// native_qsa_indexer.cu (MIT; ggml authors, 2023-2026); no existing kernel changes.
#include "strata/kernels/qwen4_qsa_tree.hpp"
#include "strata/kernels/mrope.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <climits>
#include <stdexcept>

namespace strata::kernels {
namespace {
constexpr int D=128, R=4, ROT=64, THREADS=256, H=2, HD=256, QS=HD/64;
static_assert(D==strata::core::kCompiledGeometry.idx_key_dim && R==strata::core::kCompiledGeometry.idx_block);
bool valid(const Qwen4QsaTreeView& t, uint32_t* error, void* stream) {
    return t.paths && t.steps && t.n>=1 && t.n<=8 && t.max_cells>0 &&
           t.max_cells<=INT_MAX-8 && error && stream;
}
bool valid_rows(const Qwen4QsaTreeView& t, int first, int count, uint32_t* error, void* stream) {
    return valid(t,error,stream) && first>=0 && count>=1 && first<=t.n-count;
}
void check() {const auto e=cudaGetLastError();if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
__device__ float warp_sum(float x) {
#pragma unroll
    for(int o=16;o;o>>=1)x+=__shfl_xor_sync(0xffffffffu,x,o);
    return x;
}
__global__ void validate_tree(Qwen4QsaTreeView t,uint32_t* error) {
    if(threadIdx.x)return;
    const int base=t.steps[kStepPos];
    bool bad=base<0 || base>=t.max_cells;
    for(int row=0;row<t.n;++row) {
        const auto* s=t.steps+row*kStepCount;
        const int depth=s[kStepPos]-base;
        if(depth<0||depth>7||s[kStepPos]>=t.max_cells||s[kStepNKv]!=s[kStepPos]+1||
           s[kStepNBid]!=s[kStepNKv]/R||s[kStepWidth]!=(s[kStepNKv]<2051?s[kStepNKv]:2051)) {bad=true;continue;}
        if((row==0)!=(depth==0)||t.paths[row*8]!=0||t.paths[row*8+depth]!=row)bad=true;
        for(int d=0;d<8;++d) {
            const int node=t.paths[row*8+d];
            if(d>depth) {if(node!=-1)bad=true;continue;}
            if(node<0||node>row||t.steps[node*kStepCount+kStepPos]!=base+d) {bad=true;continue;}
            for(int j=0;j<=d;++j)if(t.paths[node*8+j]!=t.paths[row*8+j])bad=true;
        }
    }
    if(bad)atomicOr(error,1u);
}

// Identical native pooled_value expression and angle construction.
template<bool TAB>
__device__ float rotate_value(const float* values,int d,int pos,float theta,
                              RopeKernelArgs k,const int32_t* mtab,RopeTab rt) {
    float y=values[d];
    if(d<ROT) {
        const int pair=d%(ROT/2);float c,s;
        if(!(TAB&&rope_tab_cs(rt,mrope_pos(mtab,pos,pair),pair,c,s))) {
            const float extrap=mrope_pos(mtab,pos,pair)*powf(theta,float(pair));
            rope_scaled_angle(extrap,k.freq_scale,k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,pair,c,s);
        }
        const float a=values[pair],z=values[pair+ROT/2];
        y=d<ROT/2?a*c-z*s:a*s+z*c;
    }
    return y;
}
__device__ float square_sum(float mean,float* partials,int d) {
    float sum=d<D?mean*mean:0.0f;
    sum=warp_sum(sum);
    const int lane=d%32;
    if(lane==0)partials[d/32]=sum;
    __syncthreads();
    sum=lane<THREADS/32?partials[lane]:0.0f;
    return warp_sum(sum);
}
template<bool TAB>
__global__ void tree_dead(Qwen4QsaTreeView t,const float* raw,const float* committed,
                          const float* gamma,float eps,float* dead,float theta,
                          RopeKernelArgs k,const int32_t* mtab,RopeTab rt,const uint32_t* error) {
    if(*error)return;
    const int d=threadIdx.x;
    if(t.steps[kStepPos]!=0) {if(d<D)dead[d]=committed[d];return;}
    __shared__ float values[D],partials[32];
    float mean=0.0f;
    if(d<D) {
        const float incoming=__half2float(__float2half_rn(raw[d]));
        float sum=incoming;
#pragma unroll
        for(int j=1;j<R;++j)sum=__fadd_rn(sum,incoming);
        mean=__fmaf_rn(0.25f,sum,0.0f);
    }
    const float sum=square_sum(mean,partials,d);
    const float scale=rsqrtf(sum/D+eps);
    if(d<D)values[d]=scale*mean*gamma[d];
    __syncthreads();
    if(d<D) {
        // Cell-zero spare uses literal angle zero, even with an M-RoPE table.
        dead[d]=rotate_value<TAB>(values,d,0,theta,k,nullptr,rt);
    }
}
template<bool TAB>
__global__ void tree_pooled(Qwen4QsaTreeView t,const float* raw,const float* tail,
                            const float* gamma,float eps,Qwen4QsaTreeIndexer out,int pos_base,
                            float theta,RopeKernelArgs k,const int32_t* mtab,RopeTab rt,const uint32_t* error,int first_row) {
    if(*error)return;
    const int row=first_row+blockIdx.y,rel=blockIdx.x,d=threadIdx.x;
    const int base=t.steps[kStepPos],b=base/R+rel;
    const bool complete=b<t.steps[row*kStepCount+kStepNBid];
    __shared__ float values[D],partials[32];
    float mean=0.0f;
    if(d<D&&complete) {
        float vals[R];
#pragma unroll
        for(int j=0;j<R;++j) {
            const int cell=b*R+j;
            vals[j]=cell<base?tail[j*D+d]:__half2float(__float2half_rn(raw[t.paths[row*8+cell-base]*D+d]));
        }
        float sum=vals[0];
#pragma unroll
        for(int j=1;j<R;++j)sum=__fadd_rn(sum,vals[j]);
        mean=__fmaf_rn(0.25f,sum,0.0f);
    }
    const float sum=square_sum(mean,partials,d);
    const float scale=rsqrtf(sum/D+eps);
    if(d<D)values[d]=scale*mean*gamma[d];
    __syncthreads();
    if(d<D)out.pooled[(row*3+rel)*D+d]=complete?
        rotate_value<TAB>(values,d,pos_base+R*b,theta,k,mtab,rt):out.dead[d];
}
__global__ void tree_tail(Qwen4QsaTreeView t,const float* raw,const float* committed,
                          const int32_t* old_block,Qwen4QsaTreeIndexer out,int pos_base,const uint32_t* error,int first_row) {
    if(*error)return;
    const int row=first_row+blockIdx.x,base=t.steps[kStepPos],pos=t.steps[row*kStepCount+kStepPos];
    for(int x=threadIdx.x;x<3*D;x+=blockDim.x) {
        const int slot=x/D,d=x%D;
        const int cell=pos-((pos-slot+R)%R);
        out.tail[row*3*D+x]=cell<base?committed[x]:
            __half2float(__float2half_rn(raw[t.paths[row*8+cell-base]*D+d]));
    }
    if(threadIdx.x==0) {
        const int nbid=t.steps[row*kStepCount+kStepNBid];
        out.block_pos[row]=nbid>base/R?pos_base+R*(nbid-1):*old_block;
    }
}
__global__ void patch_scores(Qwen4QsaTreeView t,const float* pooled,const float* query,
                             int max_blocks,float* out,const uint32_t* error,int first_row) {
    if(*error)return;
    const int row=first_row+blockIdx.x,rel=threadIdx.x/32,lane=threadIdx.x%32;
    if(rel>=3)return;
    const int b=t.steps[kStepPos]/R+rel;
    if(b>=t.steps[row*kStepCount+kStepNBid]||b>=max_blocks)return;
    const float4 k4=*reinterpret_cast<const float4*>(pooled+(row*3+rel)*D+lane*4);
    const float* q=query+row*4*D+lane*4;
    float score=0.0f;
#pragma unroll
    for(int h=0;h<4;++h) {
        const float4 q4=*reinterpret_cast<const float4*>(q+h*D);
        float dot=k4.x*q4.x+k4.y*q4.y+k4.z*q4.z+k4.w*q4.w;
#pragma unroll
        for(int o=16;o>0;o>>=1)dot+=__shfl_xor_sync(0xffffffffu,dot,o);
        score+=dot>0.0f?dot:0.0f;
    }
    if(lane==0)out[(size_t)row*max_blocks+b]=score;
}
__global__ void tree_tables(Qwen4QsaTreeView t,const int32_t* canonical,Qwen4QsaTreeKv out,uint32_t* error,int first_row) {
    if(*error)return;
    const int row=first_row+blockIdx.y,first=t.steps[kStepPos]/R,last=t.steps[row*kStepCount+kStepPos]/R;
    for(int b=blockIdx.x*blockDim.x+threadIdx.x;b<out.logical_pages;b+=gridDim.x*blockDim.x) {
        const int p=canonical[b];
        if(p<0||p>=out.logical_pages) {atomicOr(error,2u);continue;}
        out.tables[(size_t)row*out.logical_pages+b]=b>=first&&b<=last?out.logical_pages+row*3+b-first:p;
    }
}
__global__ void tree_pages(Qwen4QsaTreeView t,const int32_t* canonical,QsaAttnPools nodes,
                           Qwen4QsaTreeKv out,uint32_t* error,int first_row) {
    if(*error)return;
    const int row=first_row+blockIdx.y,rel=blockIdx.x,base=t.steps[kStepPos],last=t.steps[row*kStepCount+kStepPos];
    const int b=base/R+rel,page=out.logical_pages+row*3+rel;
    for(int x=threadIdx.x;x<H*R*HD;x+=blockDim.x) {
        const int h=x/(R*HD),cell=b*R+(x/HD)%R,d=x%HD;
        const size_t dst=(size_t)page*H*R*HD+x;
        if(cell>last) {out.k_q[dst]=0;out.v_q[dst]=0;continue;}
        const bool old=cell<base;const int id=old?cell:t.paths[row*8+cell-base];
        const int p=old?canonical[id/R]:nodes.page_table[id/R];
        const size_t src=((size_t)p*H*R+h*R+id%R)*HD+d;
        out.k_q[dst]=old?out.k_q[src]:nodes.k_q[src];
        out.v_q[dst]=old?out.v_q[src]:nodes.v_q[src];
    }
    for(int x=threadIdx.x;x<H*R*QS;x+=blockDim.x) {
        const int h=x/(R*QS),cell=b*R+(x/QS)%R,d=x%QS;
        const size_t dst=(size_t)page*H*R*QS+x;
        if(cell>last) {out.k_scale[dst]=0;out.v_scale[dst]=0;continue;}
        const bool old=cell<base;const int id=old?cell:t.paths[row*8+cell-base];
        const int p=old?canonical[id/R]:nodes.page_table[id/R];
        const size_t src=((size_t)p*H*R+h*R+id%R)*QS+d;
        out.k_scale[dst]=old?out.k_scale[src]:nodes.k_scale[src];
        out.v_scale[dst]=old?out.v_scale[src]:nodes.v_scale[src];
    }
}
__global__ void validate_commit(Qwen4QsaTreeView t,const int32_t* rows,const int32_t* keep,
                               const int32_t* table,uint32_t* error,const int32_t* active) {
    // T1 shares the commit graph but has already appended canonical KV.
    // Test epoch control before dereferencing any tree-only input.
    if((active&&!*active)||threadIdx.x||*error)return;
    const int n=*keep,base=t.steps[kStepPos];
    bool bad=n<1||n>t.n||rows[0]!=0;
    for(int r=0;r<n&&!bad;++r) {
        const int node=rows[r];
        if(node<0||node>=t.n||t.steps[node*kStepCount+kStepPos]!=base+r) {bad=true;break;}
        for(int d=0;d<=r;++d)if(t.paths[node*8+d]!=rows[d])bad=true;
        const int page=table[(base+r)/R];
        if(page<0||page>=(t.max_cells+R-1)/R)bad=true;
    }
    if(bad)atomicOr(error,4u);
}
__global__ void commit_pages(Qwen4QsaTreeView t,const int32_t* rows,const int32_t* keep,
                            QsaAttnPools nodes,Qwen4QsaTreeKv out,const int32_t* table,
                            const uint32_t* error,const int32_t* active) {
    if((active&&!*active)||*error)return;
    const int r=blockIdx.x;
    if(r>=*keep)return;
    const int node=rows[r],cell=t.steps[kStepPos]+r;
    const int source_page=nodes.page_table[node/R],dest_page=table[cell/R];
    for(int x=threadIdx.x;x<H*HD;x+=blockDim.x) {
        const int h=x/HD,d=x%HD;
        const size_t src=((size_t)source_page*H*R+h*R+node%R)*HD+d;
        const size_t dst=((size_t)dest_page*H*R+h*R+cell%R)*HD+d;
        out.k_q[dst]=nodes.k_q[src];out.v_q[dst]=nodes.v_q[src];
    }
    for(int x=threadIdx.x;x<H*QS;x+=blockDim.x) {
        const int h=x/QS,d=x%QS;
        const size_t src=((size_t)source_page*H*R+h*R+node%R)*QS+d;
        const size_t dst=((size_t)dest_page*H*R+h*R+cell%R)*QS+d;
        out.k_scale[dst]=nodes.k_scale[src];out.v_scale[dst]=nodes.v_scale[src];
    }
}
} // namespace

bool qwen4_qsa_tree_indexer_rows(const Qwen4QsaTreeView& t,int first,int count,const float* raw,const float* tail,const float* dead,
                          const int32_t* block_pos,const float* gamma,float eps,const Qwen4QsaTreeIndexer& out,
                          const QsaShapes& s,int pos_base,const RopeScaling& scaling,uint32_t* error,void* stream) {
    if(!valid_rows(t,first,count,error,stream)||!raw||!tail||!dead||!block_pos||!gamma||!out.pooled||!out.tail||!out.dead||!out.block_pos||
       s.idx_dim!=D||s.idx_n_head!=4||s.idx_block!=R||s.n_rot!=ROT||s.idx_top_k!=2048||
       pos_base<0||pos_base%R||int64_t(pos_base)+t.max_cells>INT_MAX||!std::isfinite(eps)||eps<=0||rope_scaling_invalid(scaling))return false;
    auto cs=static_cast<cudaStream_t>(stream);
    validate_tree<<<1,64,0,cs>>>(t,error);
    const float theta=powf(float(scaling.freq_base),-2.0f/ROT);
    const RopeKernelArgs k=scaling.kernel_args(ROT);const RopeTab rt=rope_table_for(scaling);const int32_t* mtab=mrope_table();
#define TREE_INDEXER(TAB) tree_dead<TAB><<<1,THREADS,0,cs>>>(t,raw,dead,gamma,eps,out.dead,theta,k,mtab,rt,error); \
    tree_pooled<TAB><<<dim3(3,count),THREADS,0,cs>>>(t,raw,tail,gamma,eps,out,pos_base,theta,k,mtab,rt,error,first)
    if(rt.cos) {TREE_INDEXER(true);} else {TREE_INDEXER(false);}
#undef TREE_INDEXER
    tree_tail<<<count,256,0,cs>>>(t,raw,tail,block_pos,out,pos_base,error,first);check();return true;
}
bool qwen4_qsa_tree_score_patch_rows(const Qwen4QsaTreeView& t,int first,int count,const float* pooled,const float* q,int max_blocks,
                              float* scores,uint32_t* error,void* stream) {
    if(!valid_rows(t,first,count,error,stream)||!pooled||!q||!scores||max_blocks<t.max_cells/R+1)return false;
    patch_scores<<<count,128,0,static_cast<cudaStream_t>(stream)>>>(t,pooled,q,max_blocks,scores,error,first);check();return true;
}
bool qwen4_qsa_tree_kv_rows(const Qwen4QsaTreeView& t,int first,int count,const int32_t* table,const QsaAttnPools& nodes,
                      const Qwen4QsaTreeKv& out,uint32_t* error,void* stream) {
    if(!valid_rows(t,first,count,error,stream)||!table||!nodes.k_q||!nodes.v_q||!nodes.k_scale||!nodes.v_scale||!nodes.page_table||
       !out.k_q||!out.v_q||!out.k_scale||!out.v_scale||!out.tables||out.logical_pages!=(t.max_cells+3)/4)return false;
    const auto cs=static_cast<cudaStream_t>(stream);
    validate_tree<<<1,64,0,cs>>>(t,error);
    tree_tables<<<dim3(64,count),256,0,cs>>>(t,table,out,error,first);
    tree_pages<<<dim3(3,count),256,0,cs>>>(t,table,nodes,out,error,first);check();return true;
}
bool qwen4_qsa_tree_indexer(const Qwen4QsaTreeView& t,const float* raw,const float* tail,const float* dead,
                          const int32_t* block_pos,const float* gamma,float eps,const Qwen4QsaTreeIndexer& out,
                          const QsaShapes& s,int pos_base,const RopeScaling& scaling,uint32_t* error,void* stream) {
    return qwen4_qsa_tree_indexer_rows(t,0,t.n,raw,tail,dead,block_pos,gamma,eps,out,s,pos_base,scaling,error,stream);
}
bool qwen4_qsa_tree_score_patch(const Qwen4QsaTreeView& t,const float* pooled,const float* q,int max_blocks,
                              float* scores,uint32_t* error,void* stream) {
    return qwen4_qsa_tree_score_patch_rows(t,0,t.n,pooled,q,max_blocks,scores,error,stream);
}
bool qwen4_qsa_tree_kv(const Qwen4QsaTreeView& t,const int32_t* table,const QsaAttnPools& nodes,
                      const Qwen4QsaTreeKv& out,uint32_t* error,void* stream) {
    return qwen4_qsa_tree_kv_rows(t,0,t.n,table,nodes,out,error,stream);
}
bool qwen4_qsa_tree_commit(const Qwen4QsaTreeView& t,const int32_t* rows,const int32_t* keep,
                          const QsaAttnPools& nodes,const Qwen4QsaTreeKv& out,
                          const int32_t* table,uint32_t* error,void* stream,const int32_t* active) {
    if(!valid(t,error,stream)||!rows||!keep||!table||!nodes.k_q||!nodes.v_q||
       !nodes.k_scale||!nodes.v_scale||!nodes.page_table||!out.k_q||!out.v_q||
       !out.k_scale||!out.v_scale||out.logical_pages!=(t.max_cells+3)/4)return false;
    const auto cs=static_cast<cudaStream_t>(stream);
    validate_commit<<<1,64,0,cs>>>(t,rows,keep,table,error,active);
    commit_pages<<<t.n,256,0,cs>>>(t,rows,keep,nodes,out,table,error,active);check();return true;
}
} // namespace strata::kernels
