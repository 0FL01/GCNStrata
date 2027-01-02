#include "agnes.hpp"
#include <cmath>
#include <algorithm>

namespace agnes {
namespace {
constexpr int D=256, Q=24, KV=2, G=Q/KV, I=128, IQ=4, IX=(IQ+1)*I;
constexpr int Top=512, Chunk=64, Ring=12;
// State starts with Ring raw index keys. A prefix checkpoint sharing KV
// and complete pooled rows need only copy the first 6144 bytes both ways.
// Canonical subset at length p: (p/4 % 3)*4 through that slot + p%4 (exclusive).
// Three blocks cover the starting partial block plus eight speculative rows.
struct Head {
    int8_t code[D];
    float scale[D/64];
};
struct Row { Head k[KV], v[KV]; };
struct State {
    float* raw;
    Row* rows;
    float* pooled;
};
static_assert(sizeof(Row)==1088);

__device__ __forceinline__ float sum64(float x) {
#pragma unroll
    for(int s=32;s;s>>=1) x+=__shfl_xor(x,s,64);
    return x;
}
__device__ __forceinline__ float max64(float x) {
#pragma unroll
    for(int s=32;s;s>>=1) x=fmaxf(x,__shfl_xor(x,s,64));
    return x;
}
// One wave per head. The first 64 channels are a split-half pair, also
// for the 128-wide indexer. Text T/H/W positions coincide. YaRN beta 32/1,
// original 262144, theta 1e7, factor 4: floor/ceil correction pair 14/22.
template<int Width>
__device__ __forceinline__ void normalize(float (&a)[Width/64],const float* w,int pos) {
    const int l=threadIdx.x&63;
    float ss=0;
#pragma unroll
    for(int j=0;j<Width/64;j++) ss=fmaf(a[j],a[j],ss);
    const float inv=rsqrtf(sum64(ss)*(1.f/Width)+1.e-6f);
#pragma unroll
    for(int j=0;j<Width/64;j++) a[j]=(a[j]*inv)*(1.f+w[l+64*j]);
    const int pair=l&31;
    const float ramp=fminf(1.f,fmaxf(0.f,(pair-14)*0.125f));
    const float freq=powf(1.e7f,-pair*(1.f/32))*(1.f-.75f*ramp);
    float s,c;
    sincosf(pos*freq,&s,&c);
    const float other=__shfl_xor(a[0],32,64);
    a[0]=(a[0]*c+(l<32?-other:other)*s)*1.138629436112f;
}
__device__ __forceinline__ void quantize(Head& dst,const float (&a)[4]) {
    int l=threadIdx.x&63;
#pragma unroll
    for(int j=0;j<4;j++) {
        float m=max64(fabsf(a[j]));
        float scale=m*(1.f/127);
        if(!l) dst.scale[j]=scale;
        dst.code[j*64+l]=int8_t(nearbyintf(a[j]*(m>0?127.f/m:0.f)));
    }
}
struct Norms { const float *q,*k,*iq,*ik; };
__global__ void prepare(State st,int pos,float* qg,const float* k,const float* v,
                        float* idx,Norms norm) {
    const int r=blockIdx.y,h=blockIdx.x,l=threadIdx.x,p=pos+r;
    if(h<Q+KV) {
        float a[4];
        const float* src=h<Q?qg+(r*Q+h)*2*D:k+(r*KV+h-Q)*D;
#pragma unroll
        for(int i=0;i<4;i++) a[i]=src[l+i*64];
        normalize<D>(a,h<Q?norm.q:norm.k,p);
        if(h<Q) {
#pragma unroll
            for(int i=0;i<4;i++) qg[(r*Q+h)*2*D+l+i*64]=a[i];
        } else {
            quantize(st.rows[p].k[h-Q],a);
#pragma unroll
            for(int i=0;i<4;i++) a[i]=v[(r*KV+h-Q)*D+l+i*64];
            quantize(st.rows[p].v[h-Q],a);
        }
        return;
    }
    if(h<Q+KV+IQ) {
        float* u=idx+r*IX+(h-Q-KV)*I+l;
        float a[2]={u[0],u[64]};
        normalize<I>(a,norm.iq,p);
        u[0]=a[0]; u[64]=a[1];
    } else if((p&3)==3) {
        // Read old slots before publishing ANY new ring entries. Within this
        // call raw keys never alias the normalized index queries.
        float a[2]={};
#pragma unroll
        for(int j=0;j<4;j++) {
            int t=p-3+j;
            const float* u=t<pos?st.raw+(t%Ring)*I:idx+(t-pos)*IX+IQ*I;
            a[0]+=u[l]; a[1]+=u[l+64];
        }
        a[0]*=.25f; a[1]*=.25f;
        normalize<I>(a,norm.ik,p-3);
        float* out=st.pooled+(p/4)*I+l;
        out[0]=a[0]; out[64]=a[1];
    }
}
__global__ void publish(float* raw,const float* idx,int pos,int n) {
    int r=n-1-int(blockIdx.x), d=threadIdx.x;
    raw[((pos+r)%Ring)*I+d]=idx[r*IX+IQ*I+d];
}

// A team of 16 lanes owns one physical block; broadcast its eight values
// per lane across up to four queries. Same FMA and tree for every batch.
template<int S>
__device__ __forceinline__ float swap_half(float x) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x),(S<<10)|31));
}

// Reduce-scatter across heads: two exchanges by 8 and one by 4, then
// complete the XOR tree. Lanes 0/4/8/12 own distinct head sums. Preserve
// both the dot-product reduction tree and the order of the four ReLUs.
template<int B>
__global__ void score(const float* pooled,const float* idx,int pos,int n,int stride,unsigned* out) {
    __shared__ float query[B][IQ][I];
    int t=threadIdx.x,l=t&15,b=blockIdx.x*16+t/16,r0=blockIdx.y*B;
#pragma unroll
    for(int j=0;j<B;j++) {
        const float* u=idx+min(r0+j,n-1)*IX;
        query[j][t/I][t%I]=u[t];
        query[j][2+t/I][t%I]=u[t+2*I];
    }
    __syncthreads();
    if(b>=stride) return;
    float a[8];
#pragma unroll
    for(int i=0;i<8;i++) a[i]=pooled[b*I+l+16*i];
#pragma unroll
    for(int j=0;j<B;j++) {
        int r=r0+j;
        float partial[IQ];
#pragma unroll
        for(int h=0;h<IQ;h++) {
            float x=0;
#pragma unroll
            for(int i=0;i<8;i++) x=fmaf(a[i],query[j][h][l+16*i],x);
            partial[h]=x;
        }
#pragma unroll
        for(int h=0;h<2;h++) {
            float a=partial[h],b=partial[h+2];
            partial[h]=((l&8)?b:a)+swap_half<8>((l&8)?a:b);
        }
        float y=((l&4)?partial[1]:partial[0])+swap_half<4>((l&4)?partial[0]:partial[1]);
        y+=swap_half<2>(y);
        y+=swap_half<1>(y);
        y=fmaxf(y,0.f);
        const float total=((y+swap_half<4>(y))+swap_half<8>(y))+swap_half<12>(y);
        if(!l && r<n && b<(pos+r+1)/4) out[r*stride+b]=__float_as_uint(total*0.0883883476483f);
    }
}

// Parallel coarse screen for long rows. Retain the whole crossing bin,
// including equal scores. Physical order survives both compaction and ties.
constexpr int Tile=4096, Tiles=32, Limit=2048;
struct Screen { int hist[Tiles][256]; unsigned bits[Tiles*Tile/32]; };
__device__ __forceinline__ int digit(unsigned bits) {
    return min(255,max(0,int(bits>>19)-(121<<4)));
}
__global__ void histogram(const unsigned* scores,int stride,int pos,Screen* ws) {
    __shared__ int hist[4][256];
    int r=blockIdx.y,t=threadIdx.x,tile=blockIdx.x,n=(pos+r+1)/4;
#pragma unroll
    for(int i=0;i<4;i++) hist[i][t]=0;
    __syncthreads();
#pragma unroll
    for(int i=0;i<Tile;i+=256) {
        int b=tile*Tile+i+t;
        if(b<n) atomicAdd(&hist[t/64][digit(scores[r*stride+b])],1);
    }
    __syncthreads();
    ws[r].hist[tile][t]=hist[0][t]+hist[1][t]+hist[2][t]+hist[3][t];
}
__device__ __forceinline__ int scan64(int v) {
#pragma unroll
    for(int s=1;s<64;s*=2) {
        int lo=__shfl_up(v,s,64);
        if(int(threadIdx.x&63)>=s) v+=lo;
    }
    return v;
}
// Inclusive scan, 256 or 1024 threads. sums must hold one int per wave.
__device__ __forceinline__ int scan(int v,int* sums) {
    int t=threadIdx.x,w=t/64;
    int x=scan64(v);
    if((t&63)==63) sums[w]=x;
    __syncthreads();
    if(w==0) {
        int s=scan64(t<int(blockDim.x)/64?sums[t]:0);
        if(t<int(blockDim.x)/64) sums[t]=s;
    }
    __syncthreads();
    int result=x+(w?sums[w-1]:0);
    __syncthreads();
    return result;
}
__global__ void screen(const unsigned* scores,int stride,int pos,Screen* ws) {
    __shared__ int sums[4],cut;
    int t=threadIdx.x,r=blockIdx.y,d=255-t,n=(pos+r+1)/4;
    int count=0;
    for(int j=0;j<int(gridDim.x);j++) count+=ws[r].hist[j][d];
    int inc=scan(count,sums);
    if(inc>=Top && inc-count<Top) cut=d;
    __syncthreads();
#pragma unroll
    for(int i=0;i<Tile;i+=256) {
        int b=blockIdx.x*Tile+t+i;
        unsigned long long m=__ballot(b<n && digit(scores[r*stride+b])>=cut);
        if((t&63)<2) ws[r].bits[b/32+(t&1)]=unsigned(m>>(32*(t&1)));
    }
}
// Refine in nonnegative float bit order. For saturated bins or pathological
// ties, use the same radix on the whole row instead of truncating the map.
__global__ void __launch_bounds__(1024) select_blocks(const unsigned* all,int stride,int pos,
                                                     const Screen* ws,int* ids) {
    __shared__ int map[Limit],sums[16],hist[4][256],rank;
    __shared__ unsigned threshold;
    int t=threadIdx.x,r=blockIdx.x,n=(pos+r+1)/4;
    if(n<=Top) return;
    const unsigned* scores=all+r*stride;
    bool compact=false;
    if(ws) {
        unsigned masks[4];
        int count=0;
#pragma unroll
        for(int i=0;i<4;i++) {
            masks[i]=(128*t+32*i<n)?ws[r].bits[t*4+i]:0;
            count+=__popc(masks[i]);
        }
        int off=scan(count,sums)-count;
        int total=sums[15];
        compact=total<=Limit;
        if(compact) {
#pragma unroll
            for(int i=0;i<4;i++) {
                for(unsigned m=masks[i];m;m&=m-1) map[off++]=128*t+32*i+__ffs(m)-1;
            }
            n=total;
        }
    }
    if(!t) { rank=Top; threshold=0; }
    __syncthreads();
    unsigned mask=0;
#pragma unroll 1
    for(int shift=24;shift>=0;shift-=8) {
        hist[t/256][t%256]=0;
        unsigned prefix=threshold;
        int need=rank;
        __syncthreads();
        for(int j=t;j<n;j+=1024) {
            unsigned v=scores[compact?map[j]:j];
            if((v&mask)==prefix) atomicAdd(&hist[t/256][(v>>shift)&255],1);
        }
        __syncthreads();
        int d=255-(t&255);
        int count=t<256?hist[0][d]+hist[1][d]+hist[2][d]+hist[3][d]:0;
        int inc=scan(count,sums);
        if(inc>=need && inc-count<need) {
            threshold=prefix|(unsigned(d)<<shift);
            rank=need-(inc-count);
        }
        mask|=255u<<shift;
        __syncthreads();
    }
    // rank is now exactly how many occurrences of threshold to include.
    int begin=t*n/1024,end=(t+1)*n/1024;
    int eq=0,gt=0;
    for(int j=begin;j<end;j++) {
        unsigned v=scores[compact?map[j]:j];
        eq+=v==threshold; gt+=v>threshold;
    }
    int ties=min(eq,max(0,rank-(scan(eq,sums)-eq)));
    int off=scan(gt+ties,sums)-gt-ties;
    for(int j=begin;j<end;j++) {
        int b=compact?map[j]:j;
        unsigned v=scores[b];
        if(v>threshold || (v==threshold && ties-- > 0)) ids[r*Top+off++]=b;
    }
}

// Rows up to 32K blocks stay in VGPRs; HBM is read once. Histogram copies are
// bank-aligned, so equal digits never add LDS conflicts.
constexpr int Resident=32*1024;
struct Cut { unsigned lo; int width,need,whole; };

template<int W>
__global__ void __launch_bounds__(1024) select_resident(const unsigned* all,int stride,
                                                       int pos,int* ids) {
    __shared__ int hist[256*32],sums[16];
    __shared__ unsigned bits[2][W*32];
    __shared__ Cut cut;
    int t=threadIdx.x,r=blockIdx.x,n=(pos+r+1)/4,lane=t&31;
    if(n<=Top) return;
    const unsigned* row=all+size_t(r)*stride;
    unsigned key[W];
#pragma unroll
    for(int i=0;i<W;i++) {
        int b=i*1024+t;
        unsigned v=row[min(b,n-1)];
        key[i]=b<n?v:0u;
    }

    // A clamped crossing bin restarts on the full nonnegative key. The
    // padding above loses every zero tie to lower, real block IDs.
    unsigned lo=0;
    int width=31,need=Top,whole=0;
#pragma unroll 1
    for(int pass=0;;pass++) {
#pragma unroll
        for(int i=0;i<8;i++) hist[i*1024+t]=0;
        __syncthreads();
        int shift=max(width-8,0);
        if(pass==0) {
#pragma unroll
            for(int i=0;i<W;i++) {
                // Do not hoist all 32 histogram offsets into live ranges
                // spanning the refinement loop: the 1024-lane limit is 64 VGPR.
                unsigned x=key[i];
                asm volatile("" : "+v"(x));
                atomicAdd(&hist[digit(x)*32+lane],1);
            }
        } else {
#pragma unroll
            for(int i=0;i<W;i++) {
                unsigned x=key[i]-lo;           // wraps high below lo
                if(!(x>>width)) atomicAdd(&hist[int(x>>shift)*32+lane],1);
            }
        }
        __syncthreads();
        int d=255-(t&255),count=0;
        if(t<256) {
            // Rotate copies so 64 different bins do not read one bank.
#pragma unroll 4
            for(int c=0;c<32;c++) count+=hist[d*32+((c+t)&31)];
        }
        int inc=scan(count,sums);
        if(inc>=need && inc-count<need) {       // exactly one lane
            bool full=inc==need;
            bool edge=pass==0 && !full && (d==0 || d==255);
            if(edge) {
                cut.lo=0; cut.width=31; cut.need=Top;
            } else {
                cut.lo=pass?lo+(unsigned(d)<<shift):unsigned((121<<4)+d)<<19;
                cut.width=pass?shift:19;
                cut.need=need-(inc-count);
            }
            cut.whole=full;
        }
        __syncthreads();
        lo=cut.lo; width=cut.width; need=cut.need; whole=cut.whole;
        if(whole || width==0) break;            // group-uniform
    }

    // whole: take every key >= lo. Otherwise take keys > lo, plus the
    // first `need` keys equal to lo in block order.
    unsigned floor=whole?lo:lo+1;
#pragma unroll
    for(int i=0;i<W;i++) {
        unsigned long long g=__ballot(key[i]>=floor);
        unsigned long long e=__ballot(!whole && key[i]==lo);
        if((t&63)<2) {
            int j=i*32+(t>>6)*2+(t&1);
            bits[0][j]=(t&1)?unsigned(g>>32):unsigned(g);
            bits[1][j]=(t&1)?unsigned(e>>32):unsigned(e);
        }
    }
    __syncthreads();
    unsigned m=0,e=0;
    if(t<W*32) { m=bits[0][t]; e=bits[1][t]; }
    if(!whole) {
        int c=__popc(e);
        int before=scan(c,sums)-c;
        int keep=min(c,max(0,need-before));
        if(!keep) e=0;
        else for(int k=c;k>keep;k--) e&=~(0x80000000u>>__clz(e));
        m|=e;
    }
    int c=__popc(m);
    int off=scan(c,sums)-c;
    for(;m;m&=m-1) ids[r*Top+off++]=32*t+__ffs(m)-1;
}

void resident(const unsigned* scores,int stride,int pos,int n,int* out,hipStream_t stream) {
    if(stride>Resident) throw std::runtime_error("too many blocks");
    if(stride<=4096) select_resident<4><<<n,1024,0,stream>>>(scores,stride,pos,out);
    else if(stride<=8192) select_resident<8><<<n,1024,0,stream>>>(scores,stride,pos,out);
    else if(stride<=16384) select_resident<16><<<n,1024,0,stream>>>(scores,stride,pos,out);
    else select_resident<32><<<n,1024,0,stream>>>(scores,stride,pos,out);
}

// 32 lanes own one cell, eight contiguous K channels/lane. Exchange the
// unwanted half of each partial vector at each butterfly stage, leaving
// a complete head score on its corresponding lane rather than 12 allreduces.
template<int s=8>
__device__ __forceinline__ float reduce_heads(float (&p)[16],int lane) {
#pragma unroll
    for(int i=0;i<s;i++) {
        float send=(lane&s)?p[i]:p[i+s];
        float keep=(lane&s)?p[i+s]:p[i];
        p[i]=keep+__shfl_xor(send,s,32);
    }
    if constexpr(s>1) return reduce_heads<s/2>(p,lane);
    else return p[0]+__shfl_xor(p[0],16,32);
}
struct Partial { float value[D],peak,sum; };
// Keep each dot accumulator scalar. Dynamic indexing of the dual partials
// with HIP-Clang 23 emits a register-selection ladder and SGPR spills.
template<int h=0>
__device__ __forceinline__ void dual(const float (&query)[G][8][32],const float (&k)[2][8],
                                       float (&left)[16],float (&right)[16],int l) {
    if constexpr(h==4 || h==8) __builtin_amdgcn_sched_barrier(0);
    float a=0,b=0;
#pragma unroll
    for(int j=0;j<8;++j) {
        float q=query[h][j][l];
        a=fmaf(k[0][j],q,a);
        b=fmaf(k[1][j],q,b);
    }
    left[h]=a; right[h]=b;
    if constexpr(h+1<G) dual<h+1>(query,k,left,right,l);
}
// Two cells per lane reuse each query read. Transpose the eight channels
// on entry so the reads are bank-linear without a per-FMA half selection.
// Once the dots are done, reuse the query storage to stage packed values:
// each wave now computes three heads x four adjacent channels per lane.
__global__ void __launch_bounds__(256,2) attend_fast(const Row* rows,const float* qg,const int* ids,
                                                    int pos,int chunks,Partial* parts) {
    const int t=threadIdx.x,l=t&31,lane=t&63,w=t/64,r=blockIdx.z,g=blockIdx.y;
    const int visible=pos+r+1,blocks=visible/4,c0=blockIdx.x*Chunk;
    const int count=min(Chunk,min(Top,blocks)*4+(visible&3)-c0);
    if(count<=0) return;
    Partial* out=parts+(r*chunks+blockIdx.x)*Q+g*G;
    __shared__ int row[Chunk];
    __shared__ union {
        float query[G][8][32];
        unsigned value[Chunk][64];
    } tile;
    __shared__ float prob[G][Chunk],scale[Chunk][4];
    if(t<Chunk) {
        // Pad speculative loads with a valid cell, never a future ID.
        int cell=c0+min(t,count-1),b=cell/4;
        if(blocks>Top) b=b<Top?ids[r*Top+b]:blocks;
        row[t]=4*b+(cell&3);
    }
#pragma unroll
    for(int h=0;h<G;h++) tile.query[h][t%8][t/8]=qg[(r*Q+g*G+h)*2*D+t];
    __syncthreads();
#pragma unroll 1
    for(int i=0;8*i<count;i+=2) {
        float k[2][8],left[16]={},right[16]={};
#pragma unroll
        for(int a=0;a<2;a++) {
            const Head& key=rows[row[t/32+8*(i+a)]].k[g];
            uint2 u=*reinterpret_cast<const uint2*>(key.code+l*8);
            float sc=key.scale[l/8];
#pragma unroll
            for(int j=0;j<8;j++) k[a][j]=float(int8_t((j<4?u.x:u.y)>>(8*(j&3))))*sc;
        }
        dual(tile.query,k,left,right,l);
        float a=reduce_heads(left,l),b=reduce_heads(right,l);
        if(l<G) {
            prob[l][t/32+8*i]=a*(1.f/16);
            prob[l][t/32+8*(i+1)]=b*(1.f/16);
        }
    }
    // One vector load per 16 bytes, plus four scales shared within
    // each 16-lane team. Overlap VMEM latency with the softmax trees.
    uint4 v[4];
    float vs[4];
#pragma unroll
    for(int i=0;i<4;i++) {
        const Head& val=rows[row[t/16+16*i]].v[g];
        v[i]=*reinterpret_cast<const uint4*>(val.code+16*(t%16));
        vs[i]=val.scale[t%4];
    }
    __syncthreads();
#pragma unroll
    for(int h=w;h<G;h+=4) {
        float a=lane<count?prob[h][lane]:-3.402823466e38f;
        float peak=max64(a);
        float e=lane<count?__expf(a-peak):0.f;
        float sum=sum64(e);
        prob[h][lane]=e;
        if(!lane) { out[h].peak=peak; out[h].sum=sum; }
    }
#pragma unroll
    for(int i=0;i<4;i++) {
        int c=t/16+16*i;
        unsigned* u=tile.value[c]+4*(t%16);
        u[0]=v[i].x; u[1]=v[i].y; u[2]=v[i].z; u[3]=v[i].w;
        if(t%16<4) scale[c][t%4]=vs[i];
    }
    __syncthreads();
    float acc[3][4]={};
#pragma unroll 8
    for(int c=0;c<count;c++) {
        unsigned u=tile.value[c][lane];
        float sc=scale[c][lane/16];
#pragma unroll
        for(int j=0;j<4;j++) {
            float x=float(int8_t(u>>(8*j)))*sc;
#pragma unroll
            for(int a=0;a<3;a++) acc[a][j]=fmaf(prob[w+4*a][c],x,acc[a][j]);
        }
    }
#pragma unroll
    for(int a=0;a<3;a++) {
#pragma unroll
        for(int j=0;j<4;j++) out[w+4*a].value[4*lane+j]=acc[a][j];
    }
}
__global__ void merge(const Partial* parts,const float* qg,int pos,int chunks,float* gated) {
    int t=threadIdx.x,r=blockIdx.y,h=blockIdx.x,visible=pos+r+1;
    int count=(4*min(Top,visible/4)+(visible&3)+Chunk-1)/Chunk;
    const Partial* src=parts+r*chunks*Q+h;
    __shared__ float scale[33],den;
    if(t<64) {
        float m=t<count?src[t*Q].peak:-3.402823466e38f;
        float peak=max64(m);
        float s=t<count?__expf(m-peak):0.f;
        float total=sum64(t<count?src[t*Q].sum*s:0.f);
        if(t<count) scale[t]=s;
        if(!t) den=total;
    }
    __syncthreads();
    float acc=0;
#pragma unroll 4
    for(int c=0;c<count;c++) acc=fmaf(scale[c],src[c*Q].value[t],acc);
    float gate=qg[((r*Q+h)*2+1)*D+t];
    gated[(r*Q+h)*D+t]=(acc/den)/(1.f+__expf(-gate));
}
} // namespace

// Offset relative to state, length in bytes. Use this same span for both
// directions when the append-only prefix (KV + complete pools) is resident.
void qsa_tail(int prefix,size_t& offset,size_t& bytes) {
    if(prefix<0 || prefix>500000) throw std::invalid_argument("invalid QSA prefix");
    offset=((prefix&~3)%Ring)*I*sizeof(float);
    bytes=(prefix&3)*I*sizeof(float);
}

size_t qsa_bytes(int capacity) {
    if(capacity<1 || capacity>500000) throw std::invalid_argument("invalid QSA capacity");
    return (Ring*I*sizeof(float)+capacity*sizeof(Row)+(capacity/4)*I*sizeof(float)+255)&~size_t(255);
}

void qsa(Run r,Weights w,void* state,int capacity,const float* x,float* y) {
    if(!state || capacity<1 || capacity>500000 || r.n<1 || r.n>MAX_BATCH ||
       (r.verify && r.n>8) || r.pos<0 || r.pos>capacity-r.n)
        throw std::invalid_argument("invalid QSA window");
    auto* raw=static_cast<float*>(state);
    auto* rows=reinterpret_cast<Row*>(raw+Ring*I);
    State st{raw,rows,reinterpret_cast<float*>(rows+capacity)};
    int n=r.n,end=r.pos+n,stride=end/4;
    auto stream=r.stream;
    float* qg=r.tmp.take(n*Q*2*D);
    float* idx=r.tmp.take(n*IX);
    float* k=r.tmp.take(n*KV*D);
    float* v=r.tmp.take(n*KV*D);
    fan(r,x,{{w.mat("self_attn.q_proj.weight"),qg},
             {w.mat("self_attn.k_proj.weight"),k},
             {w.mat("self_attn.v_proj.weight"),v},
             {w.mat("self_attn.indexer.index_qk_proj.weight"),idx}});
    Norms norms{w.vec("self_attn.q_norm.weight"),w.vec("self_attn.k_norm.weight"),
                w.vec("self_attn.indexer.q_layernorm.weight"),w.vec("self_attn.indexer.k_layernorm.weight")};
    prepare<<<dim3(Q+KV+IQ+1,n),64,0,stream>>>(st,r.pos,qg,k,v,idx,norms);
    publish<<<std::min(n,Ring),I,0,stream>>>(raw,idx,r.pos,n);
    check(hipGetLastError());

    int* ids=r.tmp.take<int>(n*Top);
    if(stride>Top) {
        // Scores and chunk outputs are disjoint in time. At 500K, T256,
        // the wider phase needs 128 MB scores plus 12 MiB screen workspace.
        Arena scratch=r.tmp;
        auto* scores=scratch.take<unsigned>(size_t(n)*stride);
        if(n<4) score<1><<<dim3((stride+15)/16,n),256,0,stream>>>(st.pooled,idx,r.pos,n,stride,scores);
        else score<4><<<dim3((stride+15)/16,(n+3)/4),256,0,stream>>>(st.pooled,idx,r.pos,n,stride,scores);
        if(stride<=Resident) resident(scores,stride,r.pos,n,ids,stream);
        else {
            auto* ws=scratch.take<Screen>(n);
            dim3 grid((stride+Tile-1)/Tile,n);
            histogram<<<grid,256,0,stream>>>(scores,stride,r.pos,ws);
            screen<<<grid,256,0,stream>>>(scores,stride,r.pos,ws);
            select_blocks<<<n,1024,0,stream>>>(scores,stride,r.pos,ws,ids);
        }
        check(hipGetLastError());
    }
    float* gated=r.tmp.take(n*Q*D);
    int chunks=(std::min(end,Top*4+3)+Chunk-1)/Chunk;
    Arena scratch=r.tmp;
    constexpr int Batch=128;
    auto* parts=scratch.take<Partial>(size_t(std::min(n,Batch))*chunks*Q);
    for(int i=0;i<n;i+=Batch) {
        int batch=std::min(Batch,n-i);
        attend_fast<<<dim3(chunks,KV,batch),D,0,stream>>>(rows,qg+i*Q*2*D,ids+i*Top,r.pos+i,chunks,parts);
        merge<<<dim3(Q,batch),D,0,stream>>>(parts,qg+i*Q*2*D,r.pos+i,chunks,gated+i*Q*D);
    }
    check(hipGetLastError());
    linear(r,w.mat("self_attn.o_proj.weight"),gated,y);
}
} // namespace agnes
