#pragma once
// Included inside nemo. D19: only the two final standalone Dense Down GEMVs.
namespace end_down {
constexpr int rows=moe_detail::embed, groups=moe_detail::dense/32, tile=16;
constexpr int blocks=rows*groups, threads=tile*32;
static_assert(rows==3072 && groups==384 && tile*sizeof(int)==64);

// Decode replica [row tile][G32 block][quartet][row in tile]. Each quartet
// is one aligned cache line. Keep the original fp16 scale bits in a tail.
__global__ void transpose(const q8i::I* src,int* dst) {
    const int j=blockIdx.x*256+threadIdx.x, row=j/groups, k=j%groups;
    const int base=(row/tile*groups+k)*tile;
    const auto lo=src[j], hi=src[j+blocks];
#pragma unroll
    for(int i=0;i<4;++i) {
        dst[8*base+i*tile+row%tile]=lo[i];
        dst[8*base+(i+4)*tile+row%tile]=hi[i];
    }
    reinterpret_cast<unsigned short*>(dst+8*blocks)[base+row%tile]=
        reinterpret_cast<const unsigned short*>(src+2*blocks)[j];
}

// Encode once, never infer zeros from the unquantized hidden row. The first
// eight dwords of each group are signed bytes, as in q8i::update.
__global__ void encode(const q8i::F* x,unsigned* a) {
    const int i=blockIdx.x*128+threadIdx.x;
    unsigned q;
    float scale;
    q8i::byte_digits(x[i],q,scale);
    a[i]=q;
    if(!(i%8)) reinterpret_cast<float*>(a+8*groups)[i/8]=scale;
}

// Four independent G32 lanes per wave. Skip only integer dot terms, never
// a scale multiply or FMA. Transpose the partials back for the stock tree.
__global__ void __launch_bounds__(threads)
project(const int* __restrict__ w,const q8i::I* __restrict__ a,float* __restrict__ y) {
    const int t=threadIdx.x, lane=t/tile, row=t%tile;
    const int offset=blockIdx.x*groups;
    const auto* scales=reinterpret_cast<const __half*>(w+8*blocks);
    const auto* factors=reinterpret_cast<const float*>(a+2*groups);
    float acc=0;
#pragma unroll 2
    for(int k=lane;k<groups;k+=32) {
        const auto lo=a[2*k], hi=a[2*k+1];
        const float factor=factors[k];
        const float dw=__half2float(scales[(offset+k)*tile+row]);
        const int* line=w+(offset+k)*8*tile+row;
        int v[8]={};
#pragma unroll
        for(int i=0;i<4;++i) {
            if(lo[i]) v[i]=line[i*tile];
            if(hi[i]) v[i+4]=line[(i+4)*tile];
        }
        int sum=0;
#pragma unroll
        for(int i=0;i<4;++i) {
            sum=__builtin_amdgcn_sdot4(v[i],lo[i],sum,false);
            sum=__builtin_amdgcn_sdot4(v[i+4],hi[i],sum,false);
        }
        acc=fmaf(float(sum),dw*factor,acc);
    }
    __shared__ float partial[tile][33];
    partial[row][lane]=acc;
    __syncthreads();
    float z=q8i::leader_sum<true>(partial[t/32][t%32]);
    if(!(t%32)) y[blockIdx.x*tile+t/32]=z;
}

struct Replica {
    int* weights=nullptr;
    unsigned* digits=nullptr;
    void init(Layer& l,const void* source) {
        const char* flag=std::getenv("NEMO_D19_END");
        if(!flag || std::string_view(flag)!="1") return;
        weights=static_cast<int*>(l.reserve(size_t(blocks)*34));
        transpose<<<blocks/256,256>>>(static_cast<const q8i::I*>(source),weights);
        HIP_OK(hipGetLastError());
        // Dense batch_h is dead during singleton decode on this stream.
        digits=reinterpret_cast<unsigned*>(l.workspace(9*groups));
    }
    void run(const float* h,float* y,hipStream_t s) const {
        encode<<<groups/16,128,0,s>>>(reinterpret_cast<const q8i::F*>(h),digits);
        HIP_OK(hipGetLastError());
        project<<<rows/tile,threads,0,s>>>(weights,reinterpret_cast<const q8i::I*>(digits),y);
    }
};
} // namespace end_down
