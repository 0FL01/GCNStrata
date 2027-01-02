// Dyluhn Agnes DFlash2. Block convolution and split attention follow the
// noncausal Flash-Next path in core/dflash2_qwen.cu, not Qwen4 Lite.
#include "draft.hpp"
#include "sample.hpp"
#include <algorithm>
#include <cmath>

namespace agnes {
namespace {
constexpr int W=DRAFT_WINDOW, B=DRAFT_BLOCK, L=5, T=5*H, D=128;
constexpr int Q=32*D, KV=8*D, F=7680, G=H/16, Dyn=4*G, Mask=248077;
constexpr int Chunk=32, Parts=W/Chunk, Span=512, Tiles=(V+Span-1)/Span;
struct Winner { float score; int id; };
struct Ring { float k[W*KV], v[W*KV]; };
struct State {
    Ring ring[L];
    float x[MAX_BATCH*H], h[MAX_BATCH*H], k[MAX_BATCH*KV], v[MAX_BATCH*KV];
    float prepared[B*H], dyn[B*Dyn], q[B*Q], att[B*Q], gate[B*F], up[B*F];
    float partial[8*Parts*B*4*(D+2)], logits[(B-1)*V];
    uint16_t emb[2*H];
    Candidates candidates[B-1];
    float hidden[(B-1)*H],projected[(B-1)*256], transitions[B-1][16][16];
    Winner best[(B-1)*Tiles];
    int ids[B-1];
    // Largest linear activation pack: fc at MAX_BATCH, G64 codes + scales.
    alignas(16) char scratch[MAX_BATCH*(T/64)*68];
};
static_assert(W==2048 && Parts==64 && B==8);
static_assert(sizeof(State)<180*1024*1024);

Mat matrix(const Weights& w, const char* name, int out, int in) {
    Mat m=w.mat(name);
    if (m.out!=out || m.in!=in) throw std::runtime_error("bad DFlash2 shape: "+w.prefix+name);
    return m;
}
Weights layer(const Weights& w, int i) {
    return {w.impl,w.prefix+"layers."+std::to_string(i)+"."};
}
__device__ float wave_sum(float x) {
    for (int d=32;d;d>>=1) x+=__shfl_xor(x,d,64);
    return x;
}
__global__ void embed(const uint16_t* emb, float* x) {
    int i=blockIdx.x*256+threadIdx.x;
    x[i]=__uint_as_float(unsigned(emb[i<H ? i : H+i%H])<<16);
}
__global__ void rms(const float* x, const float* w, float* out) {
    int t=threadIdx.x, row=blockIdx.x*H;
    __shared__ float sums[4];
    float s=0;
    for (int i=t;i<H;i+=256) s+=x[row+i]*x[row+i];
    s=wave_sum(s);
    if (!(t%64)) sums[t/64]=s;
    __syncthreads();
    float scale=rsqrtf((sums[0]+sums[1]+sums[2]+sums[3])/H+1.e-6f);
    for (int i=t;i<H;i+=256) out[row+i]=(x[row+i]*scale)*w[i];
}
__global__ void rope(float* x, const float* w, int pos) {
    int c=threadIdx.x;
    x+=(blockIdx.y*gridDim.x+blockIdx.x)*D+c;
    float a=x[0], b=x[64];
    float scale=rsqrtf(wave_sum(a*a+b*b)/D+1.e-6f);
    float sn,cs;
    sincosf((pos+int(blockIdx.y))*powf(10000.f,-float(c)/64.f),&sn,&cs);
    a=(a*scale)*w[c]; b=(b*scale)*w[c+64];
    x[0]=a*cs-b*sn; x[64]=b*cs+a*sn;
}
__global__ void store(Ring* dst, const float* k, const float* v, int pos) {
    int row=blockIdx.y, c=blockIdx.x*256+threadIdx.x;
    int i=((pos+row)%W)*KV+c;
    dst->k[i]=k[row*KV+c]; dst->v[i]=v[row*KV+c];
}
__global__ void conv(const float* x, const float* dyn, const float* base, int stage, float* y) {
    int row=blockIdx.y, c=blockIdx.x*256+threadIdx.x, i=row*H+c;
    dyn+=row*Dyn+stage*2*G+c/16;
    base+=stage*2*H+c;
    float a=(base[0]+dyn[0])*x[i];
    if (row) a+=(base[H]+dyn[G])*x[i-H];
    if (stage) y[i]+=a;
    else y[i]=a;
}
__global__ void swiglu(float* gate, const float* up) {
    int i=blockIdx.x*256+threadIdx.x;
    gate[i]=(gate[i]/(1.f+expf(-gate[i])))*up[i];
}

// One KV head and 32 chronological keys per CTA. All queries see the same
// last W-n committed rows plus the entire temporary block, including masks.
__global__ void __launch_bounds__(256) attend(const float* q, const float* k, const float* v,
                                             const Ring* ring, int first, int prefix, int n, float* partial) {
    __shared__ float qs[B*4][D+1], ks[Chunk][D+1], vs[Chunk][D+1], ps[B*4][Chunk+1];
    int g=blockIdx.x, part=blockIdx.y, t=threadIdx.x, nq=n*4;
    int count=prefix+n-part*Chunk;
    if (count>Chunk) count=Chunk;
    for (int i=t;i<nq*D;i+=256) {
        int j=i/D, c=i%D;
        qs[j][c]=q[(j/4)*Q+(g*4+j%4)*D+c];
    }
    for (int i=t;i<count*D;i+=256) {
        int j=i/D, c=i%D, key=part*Chunk+j;
        if (key<prefix) {
            int off=((first+key)%W)*KV+g*D+c;
            ks[j][c]=ring->k[off]; vs[j][c]=ring->v[off];
        } else {
            int off=(key-prefix)*KV+g*D+c;
            ks[j][c]=k[off]; vs[j][c]=v[off];
        }
    }
    __syncthreads();
    int qi=t/8, lane=t%8;
    float m=-INFINITY, score[4], sum=0;
    if (qi<nq) {
#pragma unroll
        for (int i=0;i<4;i++) {
            int j=lane+i*8;
            float dot=0;
            if (j<count) {
#pragma unroll 8
                for (int d=0;d<D;d++) dot=fmaf(qs[qi][d],ks[j][d],dot);
            }
            score[i]=j<count ? dot*0.08838834764831845f : -INFINITY;
            m=fmaxf(m,score[i]);
        }
        for (int d=4;d;d>>=1) m=fmaxf(m,__shfl_xor(m,d,8));
#pragma unroll
        for (int i=0;i<4;i++) {
            float e=expf(score[i]-m);
            ps[qi][lane+i*8]=e;
            sum+=e;
        }
        for (int d=4;d;d>>=1) sum+=__shfl_xor(sum,d,8);
    }
    __syncthreads();
    if (qi>=nq) return;
    float a[16]={};
    for (int j=0;j<count;j++) {
#pragma unroll
        for (int d=0;d<16;d++) a[d]=fmaf(ps[qi][j],vs[j][lane*16+d],a[d]);
    }
    float* p=partial+((g*gridDim.y+part)*nq+qi)*(D+2);
    for (int d=0;d<16;d++) p[lane*16+d]=a[d];
    if (!lane) { p[D]=m; p[D+1]=sum; }
}
__global__ void merge(const float* partial, int parts, float* out) {
    __shared__ float weights[Parts], denom;
    int g=blockIdx.x, qi=blockIdx.y, d=threadIdx.x, stride=gridDim.y*(D+2);
    const float* p=partial+g*parts*stride+qi*(D+2);
    if (d<64) {
        float m=d<parts ? p[d*stride+D] : -INFINITY, big=m;
        for (int i=32;i;i>>=1) big=fmaxf(big,__shfl_xor(big,i,64));
        float w=expf(m-big);
        weights[d]=w;
        float z=wave_sum(d<parts ? w*p[d*stride+D+1] : 0.f);
        if (!d) denom=z;
    }
    __syncthreads();
    float a=0;
    for (int j=0;j<parts;j++) a=fmaf(weights[j],p[j*stride+d],a);
    out[(qi/4)*Q+(g*4+qi%4)*D+d]=a/denom;
}
__device__ Winner better(Winner a, Winner b) {
    return b.score>a.score || (b.score==a.score && b.id<a.id) ? b : a;
}
__global__ void top1(const float* logits, Winner* best, int* ids) {
    int row=blockIdx.y, tile=blockIdx.x, lane=threadIdx.x;
    Winner a={-INFINITY,V};
    if (logits) {
        for (int i=lane;i<Span;i+=64) {
            int id=tile*Span+i;
            if (id<TokensUsed) a=better(a,{logits[row*V+id],id});
        }
    } else {
        for (int i=lane;i<Tiles;i+=64) a=better(a,best[row*Tiles+i]);
    }
    for (int d=32;d;d>>=1) a=better(a,{__shfl_xor(a.score,d,64),__shfl_xor(a.id,d,64)});
    if (!lane) {
        if (logits) best[row*Tiles+tile]=a;
        else ids[row]=a.id;
    }
}
// A candidate's transition score depends on the token chosen at the
// previous position, not just its ordinal. First predecessor is the anchor.
__global__ void transitions(State* s,const uint16_t* pred,const uint16_t* succ,int anchor) {
    __shared__ float left[16][257],right[16][257];
    int row=blockIdx.x,t=threadIdx.x;
    const auto& c=s->candidates[row];
    for(int j=0;j<16;++j) {
        int a=row?s->candidates[row-1].id[j]:anchor;
        int b=c.id[j];
        left[j][t]=__uint_as_float(unsigned(pred[a*256+t])<<16)*s->projected[row*256+t];
        right[j][t]=__uint_as_float(unsigned(succ[b*256+t])<<16);
    }
    __syncthreads();
    int j=t/16,k=t%16;
    float dot=0;
#pragma unroll 8
    for(int i=0;i<256;i++) dot=fmaf(left[j][i],right[k][i],dot);
    s->transitions[row][j][k]=c.score[k]+dot;
}
__global__ void walk(State* s,int steps) {
    int previous=0;
    for(int row=0;row<steps;row++) {
        auto* scores=s->transitions[row][previous];
        int best=0;
        for(int k=1;k<16;k++) if(scores[k]>scores[best]) best=k;
        s->ids[row]=s->candidates[row].id[best];
        previous=best;
    }
}
} // namespace

size_t draft_bytes() { return sizeof(State); }
size_t draft_history_bytes() { return sizeof(State::ring); }

void draft_append(Run r, Weights w, void* state, const float* taps) {
    if (r.pos<0 || r.n<0) throw std::invalid_argument("invalid draft context range");
    if (!r.n || r.pos>=DRAFT_LIMIT) return;
    if (!state || !taps) throw std::invalid_argument("missing draft context");
    State* s=static_cast<State*>(state);
    auto st=r.stream;
    r.tmp={s->scratch,sizeof(s->scratch)};
    int end=r.pos+std::min(r.n,DRAFT_LIMIT-r.pos);
    int first=std::max(r.pos,end-W);
    taps+=size_t(first-r.pos)*T;
    // Each tap row is independent. Agnes linear preserves the G64 dot and
    // XOR reduction order across decode and bulk paths; all other operations
    // here use a fixed wave/CTA per head/row regardless of chunk boundaries.
    r.verify=false;
    for (r.pos=first;r.pos<end;r.pos+=r.n) {
        int n=r.n=std::min(MAX_BATCH,end-r.pos);
        linear(r,matrix(w,"fc.weight",H,T),taps,s->x);
        rms<<<n,256,0,st>>>(s->x,w.vec("hidden_norm.weight"),s->h);
        for (int i=0;i<L;i++) {
            auto l=layer(w,i);
            linear(r,matrix(l,"self_attn.k_proj.weight",KV,H),s->h,s->k);
            linear(r,matrix(l,"self_attn.v_proj.weight",KV,H),s->h,s->v);
            rope<<<dim3(8,n),64,0,st>>>(s->k,l.vec("self_attn.k_norm.weight"),r.pos);
            store<<<dim3(KV/256,n),256,0,st>>>(&s->ring[i],s->k,s->v,r.pos);
        }
        taps+=n*T;
        check(hipGetLastError());
    }
}

int draft_propose(Run r, Weights w, void* state, Mat lm_head,
                  const uint16_t* embeddings, int anchor, int* ids, const Proposal* shared) {
    if (r.pos<0 || r.n<1 || r.n>B) throw std::invalid_argument("invalid draft block");
    if (r.n==1 || r.pos>=DRAFT_LIMIT-1) return 0;
    if (!state || !embeddings || !ids || anchor<0 || anchor>=V || lm_head.in!=H || lm_head.out!=V)
        throw std::invalid_argument("invalid draft inputs");
    State* s=static_cast<State*>(state);
    auto st=r.stream;
    r.tmp={s->scratch,sizeof(s->scratch)};
    r.verify=false;
    int n=r.n=std::min(r.n,DRAFT_LIMIT-r.pos);
    int prefix=std::min(r.pos,W-n), parts=(prefix+n+Chunk-1)/Chunk;
    check(hipMemcpyAsync(s->emb,embeddings+size_t(anchor)*H,H*sizeof(uint16_t),hipMemcpyHostToDevice,st));
    check(hipMemcpyAsync(s->emb+H,embeddings+size_t(Mask)*H,H*sizeof(uint16_t),hipMemcpyHostToDevice,st));
    embed<<<n*H/256,256,0,st>>>(s->emb,s->x);
    dim3 grid(H/256,n);
    for (int i=0;i<L;i++) {
        auto l=layer(w,i);
        const float* base=l.vec("attention_conv.base_kernel");
        rms<<<n,256,0,st>>>(s->x,l.vec("input_layernorm.weight"),s->h);
        linear(r,matrix(l,"attention_conv.kernel_projection.weight",Dyn,H),s->h,s->dyn);
        conv<<<grid,256,0,st>>>(s->h,s->dyn,base,0,s->prepared);
        linear(r,matrix(l,"self_attn.q_proj.weight",Q,H),s->prepared,s->q);
        linear(r,matrix(l,"self_attn.k_proj.weight",KV,H),s->prepared,s->k);
        linear(r,matrix(l,"self_attn.v_proj.weight",KV,H),s->prepared,s->v);
        rope<<<dim3(32,n),64,0,st>>>(s->q,l.vec("self_attn.q_norm.weight"),r.pos);
        rope<<<dim3(8,n),64,0,st>>>(s->k,l.vec("self_attn.k_norm.weight"),r.pos);
        attend<<<dim3(8,parts),256,0,st>>>(s->q,s->k,s->v,&s->ring[i],r.pos-prefix,prefix,n,s->partial);
        merge<<<dim3(8,n*4),D,0,st>>>(s->partial,parts,s->att);
        linear(r,matrix(l,"self_attn.o_proj.weight",H,Q),s->att,s->prepared);
        conv<<<grid,256,0,st>>>(s->prepared,s->dyn,base,1,s->x);
        base=l.vec("mlp_conv.base_kernel");
        rms<<<n,256,0,st>>>(s->x,l.vec("post_attention_layernorm.weight"),s->h);
        linear(r,matrix(l,"mlp_conv.kernel_projection.weight",Dyn,H),s->h,s->dyn);
        conv<<<grid,256,0,st>>>(s->h,s->dyn,base,0,s->prepared);
        linear(r,matrix(l,"mlp.gate_proj.weight",F,H),s->prepared,s->gate);
        linear(r,matrix(l,"mlp.up_proj.weight",F,H),s->prepared,s->up);
        swiglu<<<n*F/256,256,0,st>>>(s->gate,s->up);
        linear(r,matrix(l,"mlp.down_proj.weight",H,F),s->gate,s->prepared);
        conv<<<grid,256,0,st>>>(s->prepared,s->dyn,base,1,s->x);
        check(hipGetLastError());
    }
    // Score the complete head before conditional candidate selection.
    r.n=n-1;
    rms<<<r.n,256,0,st>>>(s->x+H,w.vec("norm.weight"),s->hidden);
    linear(r,lm_head,s->hidden,s->logits);
    if(shared && shared->temperature>0 && std::getenv("AGNES_UNARY")) {
        sample(r,s->logits,shared->temperature,shared->top_k,shared->top_p,shared->seed,shared->draw,ids);
        return r.n;
    }
    if(!std::getenv("AGNES_UNARY")) {
        auto proj=matrix(w,"candidate_selector.hidden_projection.weight",256,H);
        auto pred=matrix(w,"candidate_selector.predecessor_codebook",V,256);
        auto succ=matrix(w,"candidate_selector.successor_codebook",V,256);
        top16(r,s->logits,s->candidates);
        linear(r,proj,s->hidden,s->projected);
        transitions<<<r.n,256,0,st>>>(s,static_cast<const uint16_t*>(pred.data),
                                        static_cast<const uint16_t*>(succ.data),anchor);
        if(shared && shared->temperature>0) {
            Candidates lattice[B-1];
            float edges[B-1][16][16];
            check(hipGetLastError());
            check(hipMemcpyAsync(lattice,s->candidates,sizeof(lattice[0])*r.n,hipMemcpyDeviceToHost,st));
            check(hipMemcpyAsync(edges,s->transitions,sizeof(edges[0])*r.n,hipMemcpyDeviceToHost,st));
            check(hipStreamSynchronize(st));
            int prev=0;
            for(int i=0;i<r.n;++i) {
                auto& c=lattice[i];
                ids[i]=propose(c,edges[i][prev],shared->temperature,shared->top_k,shared->top_p,
                               shared->seed,shared->draw+i);
                prev=std::find(c.id,c.id+16,ids[i])-c.id;
                if(prev>=16 || ids[i]<0 || ids[i]>=TokensUsed) throw std::runtime_error("conditional sampler");
            }
            return r.n;
        }
        walk<<<1,1,0,st>>>(s,r.n);
    } else {
        top1<<<dim3(Tiles,r.n),64,0,st>>>(s->logits,s->best,nullptr);
        top1<<<r.n,64,0,st>>>(nullptr,s->best,s->ids);
    }
    check(hipGetLastError());
    check(hipMemcpyAsync(ids,s->ids,r.n*sizeof(int),hipMemcpyDeviceToHost,st));
    check(hipStreamSynchronize(st));
    for (int i=0;i<r.n;i++) if (ids[i]>=TokensUsed) throw std::runtime_error("invalid draft logits");
    return r.n;
}
} // namespace agnes
