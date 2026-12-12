// Q4_K original storage, no repack. Each group of 16 lanes consumes one
// full block. Keep two independent dot streams until DIRECT512's XOR16.
namespace {
static_assert(Fmt<12>::ipb==16 && Fmt<12>::step==2);
struct GuSlice { int a,b,sum; float d; };
__device__ __forceinline__ GuSlice gu_slice(const block_q8_1* x,int i,int j) {
    auto& t=x[2*(i/4)+j];
    const int* q=reinterpret_cast<const int*>(t.qs)+i%4;
    int a=q[0],b=q[4];
    return {a,b,__dp4a(0x01010101,a,__dp4a(0x01010101,b,0)),__low2float(t.ds)};
}

__device__ __forceinline__ float gu_interleave_dot(const block_q4_K& w,int lane,const GuSlice (&x)[2]) {
    // One header address per 16 lanes. Zip the two scale and min bytes,
    // including the high two bits of each upper-half field, with v_perm.
    uint4 h;
    __builtin_memcpy(&h,&w,sizeof(h));
    unsigned sel=0x05040100u+((lane&4)?0x02020202u:0u);
    unsigned top=__builtin_amdgcn_perm(h.z,h.y,sel);
    unsigned low=__builtin_amdgcn_perm(h.w>>4,h.w,sel);
    unsigned sm=(lane&8)?((low&0x0f0f0f0fu)|((top>>2)&0x30303030u)):(top&0x3f3f3f3fu);
    const unsigned* q=reinterpret_cast<const unsigned*>(w.qs)+8*((lane/4)%4)+lane%4;
    unsigned a=q[0],b=q[4];
    float sd=0,mn=0;
#pragma unroll
    for(int j=0;j<2;++j) {
        int u=(a>>(4*j))&0x0f0f0f0f, v=(b>>(4*j))&0x0f0f0f0f;
        int dot=__dp4a(v,x[j].b,__dp4a(u,x[j].a,0));
        sd+=x[j].d*(dot*int((sm>>(8*j))&255));
        mn+=x[j].d*(x[j].sum*int((sm>>(16+8*j))&255));
    }
    float d=__builtin_bit_cast(_Float16,uint16_t(h.x));
    float m=__builtin_bit_cast(_Float16,uint16_t(h.x>>16));
    return d*sd-m*mn;
}

template<int Threads,int Lanes,bool Stage>
__global__ void __launch_bounds__(Threads) gu_interleave(const int32_t* ids,const int32_t* resident,
        const uint8_t* cache,const unsigned long long* offsets,const uint8_t* const* sources,
        const block_q8_1* x,const uint8_t** resolved,block_q8_1* hq,volatile uint32_t* error) {
    constexpr int groups=Threads/Lanes,rows=32/groups,halves=32/Lanes;
    __shared__ float gate[32],up[32];
    __shared__ GuSlice staged[Stage?256:1];
    const int tid=threadIdx.x, lane=tid%Lanes, entry=blockIdx.y, first=32*blockIdx.x;
    const auto* token=x+(entry/8)*64;
    const int id=ids[entry], slot=unsigned(id)<256?resident[id]:-1;
    const auto* blob=unsigned(slot)<2560?cache+offsets[slot]:nullptr;
    // Activation is independent of route resolution. Precompute only the
    // exact lane sums (not ds.y) once per CTA, then broadcast through LDS.
    if constexpr(Stage) if(tid<256) staged[tid]=gu_slice(token,tid%128,tid/128);
    if(blob && blob!=sources[id]) blob=nullptr;
    if(!first && !tid) {
        resolved[entry]=blob;
        if(!blob) { *error=1; __threadfence_system(); }
    }
    if(!blob) return;
    if constexpr(Stage) __syncthreads();
    const auto* weights=reinterpret_cast<const block_q4_K*>(blob);
    float acc[rows][2][halves]={};
#pragma unroll 1
    for(int k=0;k<4;++k) {
#pragma unroll
        for(int p=0;p<halves;++p) {
            int i=32*k+16*p+lane;
            GuSlice slices[2];
#pragma unroll
            for(int j=0;j<2;++j) slices[j]=Stage?staged[i+128*j]:gu_slice(token,i,j);
#pragma unroll
            for(int r=0;r<rows;++r) {
#pragma unroll
                for(int h=0;h<2;++h) {
                    int row=first+tid/Lanes+r*groups+512*h;
                    acc[r][h][p]+=gu_interleave_dot(weights[8*row+i/16],lane,slices);
                }
            }
        }
    }
#pragma unroll
    for(int r=0;r<rows;++r) {
        float g=acc[r][0][0],u=acc[r][1][0];
        if constexpr(halves==2) { g+=acc[r][0][1]; u+=acc[r][1][1]; }
#pragma unroll
        for(int d=Lanes/2;d;d>>=1) {
            g+=__shfl_xor_sync(0xffffffff,g,d,Lanes);
            u+=__shfl_xor_sync(0xffffffff,u,d,Lanes);
        }
        if(!lane) { gate[tid/Lanes+r*groups]=g; up[tid/Lanes+r*groups]=u; }
    }
    __syncthreads();
    if(tid<32) {
#pragma clang fp contract(off)
        const float g=gate[tid];
        q8_1_store((g/(1.0f+__expf(-g)))*up[tid],hq,entry*512+first+tid);
    }
}
} // namespace
