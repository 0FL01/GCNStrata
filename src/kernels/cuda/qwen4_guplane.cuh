// A logical lane consumes two words per K step. Transpose the four
// steps into adjacent register tuples, retaining the exact Q4_K nibbles.
namespace {
struct GuPlane {
    uint4 words[2][1024*32];
    uint4 sm[1024*8];
    uint4 dm[1024*2];
};
static_assert(sizeof(GuPlane)==kGuPlaneBytes && Fmt<12>::ipb==16 && Fmt<12>::step==2);

__global__ void guplane_pack(const int32_t* resident,const uint8_t* cache,const unsigned long long* offsets,
                             GuPlane* banks,uint32_t* error) {
    int e=blockIdx.y, slot=resident[e], i=blockIdx.x*256+threadIdx.x;
    if(unsigned(slot)>=2560) { atomicExch(error,1u); return; }
    const auto* blocks=reinterpret_cast<const block_q4_K*>(cache+offsets[slot]);
    const int pair=(i/4)%4, col=i%4;
    unsigned a[4],b[4],sm[4],dm[4];
#pragma unroll
    for(int k=0;k<4;++k) {
        const auto& r=blocks[(i/32)*8+(i/16)%2+2*k];
        const auto* q=reinterpret_cast<const unsigned*>(r.qs+32*pair)+col;
        a[k]=q[0]; b[k]=q[4];
        uint8_t s0,s1,m0,m1;
        get_scale_min_k4(2*pair,r.scales,s0,m0);
        get_scale_min_k4(2*pair+1,r.scales,s1,m1);
        sm[k]=s0|(unsigned(s1)<<8)|(unsigned(m0)<<16)|(unsigned(m1)<<24);
        dm[k]=__builtin_bit_cast(unsigned,r.dm);
    }
    auto& p=banks[e];
    p.words[0][i]=make_uint4(a[0],b[0],a[1],b[1]);
    p.words[1][i]=make_uint4(a[2],b[2],a[3],b[3]);
    if(!col) p.sm[i/4]=make_uint4(sm[0],sm[1],sm[2],sm[3]);
    if(!(i%16)) p.dm[i/16]=make_uint4(dm[0],dm[1],dm[2],dm[3]);
}

// Read one Q8 slice per lane and K step, reuse across all rows and both
// projections. Keep the two 8-byte lane sums, not the rounded Q8 block sum.
template<int Threads>
__global__ void __launch_bounds__(Threads) guplane_kernel(const int32_t* ids,const int32_t* resident,
        const uint8_t* cache,const unsigned long long* offsets,const GuPlane* banks,
        const uint8_t* const* sources,const block_q8_1* x,const uint8_t** resolved,
        block_q8_1* hq,volatile uint32_t* error) {
    constexpr int warps=Threads/32, rows=32/warps;
    __shared__ float gate[32],up[32];
    const int tid=threadIdx.x, lane=tid%32, entry=blockIdx.y, first=32*blockIdx.x;
    const int id=ids[entry], slot=unsigned(id)<256 ? resident[id] : -1;
    const auto* blob=unsigned(slot)<2560 ? cache+offsets[slot] : nullptr;
    if(blob && blob!=sources[id]) blob=nullptr;
    if(!first && !tid) {
        resolved[entry]=blob;
        if(!blob) { *error=1; __threadfence_system(); }
    }
    if(!blob) return;
    const auto& p=banks[id];
    float acc[2*rows]={};
#pragma unroll
    for(int k=0;k<4;++k) {
        int a[2],b[2],sum[2]; float d[2];
#pragma unroll
        for(int j=0;j<2;++j) {
            const auto& t=x[(entry/8)*64+16*k+2*(lane/4)+j];
            const auto* q=reinterpret_cast<const int*>(t.qs)+lane%4;
            a[j]=q[0]; b[j]=q[4]; d[j]=__low2float(t.ds);
            sum[j]=__dp4a(0x01010101,a[j],__dp4a(0x01010101,b[j],0));
        }
#pragma unroll
        for(int h=0;h<2*rows;++h) {
            int i=(first+warps*(h%rows)+512*(h/rows))*32+tid;
            uint4 w=p.words[k/2][i],s=p.sm[i/4],m=p.dm[i/16];
            unsigned lo=k%2?w.z:w.x, hi=k%2?w.w:w.y;
            unsigned sm=k==0?s.x:k==1?s.y:k==2?s.z:s.w;
            unsigned dm=k==0?m.x:k==1?m.y:k==2?m.z:m.w;
            float sd=0,mn=0;
#pragma unroll
            for(int j=0;j<2;++j) {
                int u=(lo>>(4*j))&0x0f0f0f0f, v=(hi>>(4*j))&0x0f0f0f0f;
                int dot=__dp4a(u,a[j],__dp4a(v,b[j],0));
                sd+=d[j]*(dot*int((sm>>(8*j))&255));
                mn+=d[j]*(sum[j]*int((sm>>(16+8*j))&255));
            }
            float scale=__builtin_bit_cast(_Float16,uint16_t(dm));
            float bias=__builtin_bit_cast(_Float16,uint16_t(dm>>16));
            acc[h]+=scale*sd-bias*mn;
        }
    }
#pragma unroll
    for(int r=0;r<rows;++r) {
        float g=warp_sum(acc[r]),u=warp_sum(acc[r+rows]);
        if(!lane) { gate[tid/32+r*warps]=g; up[tid/32+r*warps]=u; }
    }
    __syncthreads();
    if(tid<32) {
#pragma clang fp contract(off)
        const float g=gate[tid];
        q8_1_store((g/(1.0f+__expf(-g)))*up[tid],hq,entry*512+first+tid);
    }
}
} // namespace

bool qwen4_guplane_pack(const int32_t* resident,const uint8_t* cache,const unsigned long long* offsets,
                         uint8_t* bank,uint32_t* error,void* stream) {
    guplane_pack<<<dim3(128,256),256,0,static_cast<cudaStream_t>(stream)>>>(resident,cache,offsets,
        reinterpret_cast<GuPlane*>(bank),error);
    return cudaGetLastError()==cudaSuccess;
}
