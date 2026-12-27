#pragma once
// Included in nemo after the folded head views. Only steady lexical MTP
// proposals use this cache. Neither host borrows any target scratch.
namespace scout {
using Bins=lexical::ScoutBins;
using top_detail::Best;
using q8i::I;
using U=unsigned __attribute__((ext_vector_type(4)));
constexpr int groups=width/32, blocks=Bins::rows*groups, candidates=2*Bins::bins;
static_assert(groups==96 && candidates==1024);

// Four lanes per G32 at load time. Give the largest magnitude the -8
// endpoint, then fit the scale to the rounded codes. Put the two halves
// of a group in corresponding nibbles of a single 16-byte vector.
__global__ void pack(lex_detail::View left,lex_detail::View right,const Bins* map,unsigned* weights,__half* scales) {
    int t=blockIdx.x*blockDim.x+threadIdx.x, i=t/4, lane=t%4;
    int row=map->row[i/groups].physical;
    auto view=row<32768 ? left : right;
    int group=(row%32768/2)*groups+i%groups;
    int w[8],peak=0;
#pragma unroll
    for (int j=0;j<2;++j) {
        auto pair=view.q[group*4+j*2+lane/2];
        auto octet=(row&1) ? pair.hi : pair.lo;
#pragma unroll
        for (int k=0;k<4;++k) {
            int v=octet[(lane%2)*4+k];
            w[j*4+k]=v;
            int key=2*abs(v)+(v<0);
            if (key>peak) peak=key;
        }
    }
#pragma unroll
    for (int d=2;d;d>>=1) {
        int other=__shfl_xor(peak,d,64);
        if (other>peak) peak=other;
    }
    float inv=peak ? ((peak&1) ? 8.f : -8.f)/(peak/2) : 0.f;
    unsigned packed=0;
    int xy=0,xx=0;
#pragma unroll
    for (int j=0;j<8;++j) {
        int q=int(nearbyintf(w[j]*inv));
        if (q>7) q=7;
        xy+=q*w[j]; xx+=q*q;
        packed|=(unsigned(q)&15u)<<(8*(j%4)+4*(j/4));
    }
    weights[t]=packed;
#pragma unroll
    for (int d=2;d;d>>=1) {
        xy+=__shfl_xor(xy,d,64);
        xx+=__shfl_xor(xx,d,64);
    }
    if (!lane) {
        __half d[2];
        __builtin_memcpy(d,view.scales+group,sizeof(d));
        scales[i]=__float2half(xx ? __half2float(d[row&1])*float(xy)/xx : 0.f);
    }
}

// A half wave reads two rows in three stripes. Shift both nibbles to
// the sign end of each SDOT4 byte (a common factor of 16 for ranking).
__global__ void __launch_bounds__(256) screen(const U* __restrict__ weights,const __half* __restrict__ scales,
                                             const I* __restrict__ a,float* scores) {
    int t=blockIdx.x*256+threadIdx.x, row=t/32, lane=t%32;
    // Issue the weight reads up front but bound activation lookahead:
    // keeping all three G32 input stripes live can spill on gfx906.
    U tile[3][2];
    __half scale[3][2];
#pragma unroll
    for (int j=0;j<3;++j) {
#pragma unroll
        for (int r=0;r<2;++r) {
            int i=(2*row+r)*groups+j*32+lane;
            tile[j][r]=weights[i];
            scale[j][r]=scales[i];
        }
    }
    float z[2]={};
#pragma unroll
    for (int stripe=0;stripe<groups;stripe+=32) {
        if (stripe) __builtin_amdgcn_sched_barrier(0);
        int k=stripe+lane;
        I lo=a[2*k], hi=a[2*k+1];
        float da=reinterpret_cast<const float*>(a+2*groups)[k];
#pragma unroll
        for (int r=0;r<2;++r) {
            U w=tile[stripe/32][r];
            I l=(I)((w<<4)&0xf0f0f0f0u), h=(I)(w&0xf0f0f0f0u);
            z[r]=q8i::update(l,h,__half2float(scale[stripe/32][r]),lo,hi,da,z[r]);
        }
    }
#pragma unroll
    for (int r=0;r<2;++r) {
        float score=q8i::leader_sum<true>(z[r]);
        if (!lane) scores[2*row+r]=score;
    }
}
constexpr Best none{-__builtin_inff(),vocab};
__device__ Best checked(float x,int row) {
    return isfinite(x) ? Best{x,row} : Best{__builtin_inff(),-1};
}
// Track the two best per lane. Only the winning lane has to substitute
// its second choice before the second wave reduction.
__global__ void shortlist(const Bins* map,const float* scores,int* ids) {
    int b=blockIdx.x*4+threadIdx.x/64, lane=threadIdx.x%64;
    Best first=none,second=none;
    for (int i=map->start[b]+lane;i<map->start[b+1];i+=64) {
        Best x=checked(scores[i],i);
        Best win=top_detail::better(x,first);
        second=top_detail::better(second,win.id==x.id ? first : x);
        first=win;
    }
    Best a=top_detail::fold(first);
    Best b2=top_detail::fold(first.id==a.id ? second : first);
    if (!lane) { ids[2*b]=a.id; ids[2*b+1]=b2.id; }
}

// Re-read only surviving rows from the same paired Q8 planes as joined().
// Keep its six octets/lane, FP32 FMA order and reduce_first tree intact.
__global__ void rescore(lex_detail::View left,lex_detail::View right,const Bins* map,
                        const plane_detail::Inputs* x,const int* ids,Best* out) {
    int i=blockIdx.x*4+threadIdx.x/64, lane=threadIdx.x%64;
    int id=ids[i];
    if (id<0 || id==vocab) {
        if (!lane) out[i]=id<0 ? Best{__builtin_inff(),-1} : none;
        return;
    }
    auto entry=map->row[id];
    int row=entry.physical%32768;
    auto view=entry.physical<32768 ? left : right;
    float acc=0;
#pragma unroll
    for (int stripe=0;stripe<width/8;stripe+=64) {
        int k=stripe+lane;
        plane_detail::Octet v[2];
        __half d[2];
        plane_detail::load_pairs(view.q,view.scales,width/8,row&~1,k,v,d);
        auto w=(row&1) ? v[1] : v[0];
        auto a=x[k];
        float dot=0;
#pragma unroll
        for (int j=0;j<8;++j) dot=fmaf(float(w[j]),a[j],dot);
        acc=fmaf(__half2float(d[row&1]),dot,acc);
    }
    acc=plane_detail::reduce_first(acc);
    if (!lane) out[i]=checked(acc,entry.canonical);
}
__global__ void finish(const Best* raw,Best* result) {
    Best first=none;
#pragma unroll
    for (int i=0;i<candidates;i+=64) first=top_detail::better(first,raw[i+threadIdx.x]);
    first=top_detail::fold(first);
    Best second=none;
#pragma unroll
    for (int i=0;i<candidates;i+=64) {
        Best x=raw[i+threadIdx.x];
        if (x.id!=first.id) second=top_detail::better(second,x);
    }
    second=top_detail::fold(second);
    if (!threadIdx.x) { result[0]=first; result[1]=second; }
}
struct Scratch {
    alignas(16) unsigned input[9*groups];
    int ids[candidates];
    Best exact[candidates];
};
struct Host {
    lex_detail::View left,right;
    Bins* map=nullptr;
    U* weights=nullptr;
    __half* scales=nullptr;
    Scratch* tmp=nullptr;
    void init(Layer& pool,lex_detail::View a,lex_detail::View b,const int* sorted,const uint16_t* order,hipStream_t stream) {
        left=a; right=b;
        auto bins=std::make_unique<Bins>(sorted,order);
        map=static_cast<Bins*>(pool.reserve(sizeof(Bins)));
        HIP_OK(hipMemcpy(map,bins.get(),sizeof(Bins),hipMemcpyHostToDevice));
        weights=static_cast<U*>(pool.reserve(blocks*(sizeof(U)+sizeof(__half))));
        scales=reinterpret_cast<__half*>(weights+blocks);
        tmp=static_cast<Scratch*>(pool.reserve(sizeof(Scratch)));
        pack<<<blocks/64,256,0,stream>>>(left,right,map,reinterpret_cast<unsigned*>(weights),scales);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(stream));
    }
    void run(const float* x,float* scores,Best* result,hipStream_t stream) const {
        q8i::encode<<<groups/16,128,0,stream>>>(reinterpret_cast<const q8i::F*>(x),tmp->input,groups);
        screen<<<Bins::rows/16,256,0,stream>>>(weights,scales,reinterpret_cast<const I*>(tmp->input),scores);
        shortlist<<<Bins::bins/4,256,0,stream>>>(map,scores,tmp->ids);
        rescore<<<candidates/4,256,0,stream>>>(left,right,map,reinterpret_cast<const plane_detail::Inputs*>(x),tmp->ids,tmp->exact);
        finish<<<1,64,0,stream>>>(tmp->exact,result);
        HIP_OK(hipGetLastError());
    }
};
} // namespace scout
