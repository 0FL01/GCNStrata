// Inside tail56's anonymous namespace. The two edge formats share only
// CTA geometry and the HQ epilogue; their K decompositions are different.
static_assert(Fmt<23>::ipb==8 && Fmt<23>::step==4);
struct IqGuTile {
    int4 lo[64],hi[64];
    float d[64];
};
struct TailGuTile { Tail56Slice slices[256]; };

__device__ __forceinline__ float iq_gu_partial(const block_iq4_xs& b,int group,
                                               int4 lo,int4 hi,float dx) {
    // IQ4_XS superblocks are 136 bytes apart. Don't assume 16-byte alignment.
    unsigned q[4],sc;
    __builtin_memcpy(q,b.qs+16*group,sizeof(q));
    __builtin_memcpy(&sc,b.scales_l,sizeof(sc));
    const int scale=int(((sc>>(4*group))&15)|(((b.scales_h>>(2*group))&3)<<4))-32;
    const int a[]={lo.x,lo.y,lo.z,lo.w},c[]={hi.x,hi.y,hi.z,hi.w};
    int low=0,high=0;
#pragma unroll
    for(int j=0;j<4;++j) {
        const int2 v=get_int_from_table_16(int(q[j]),kvalues_iq4nl);
        low=ggml_cuda_dp4a(v.x,a[j],low);
        high=ggml_cuda_dp4a(v.y,c[j],high);
    }
    // Integer sum is exact even at 32 * 127 * 127. Preserve the two
    // original float multiplies and the lane, lane+32 addition order.
    return (__half2float(b.d)*dx)*((low+high)*scale);
}

template<bool IQ>
__global__ void __launch_bounds__(1024) gu_edges(const int32_t* ids,const int32_t* resident,
        const uint8_t* cache,const unsigned long long* offsets,const Tail56Bank* bank,
        const uint8_t* const* sources,const block_q8_1* x,const uint8_t** resolved,
        block_q8_1* hq,volatile uint32_t* error) {
    __shared__ float gate[32],up[32];
    __shared__ std::conditional_t<IQ,IqGuTile,TailGuTile> tile;
    const int tid=threadIdx.x, lane=tid%32, entry=blockIdx.y, first=32*blockIdx.x;
    const auto* token=x+(entry/8)*64;
    const int id=ids[entry], slot=unsigned(id)<256?resident[id]:-1;
    const auto* blob=unsigned(slot)<2560?cache+offsets[slot]:nullptr;
    if constexpr(IQ) {
        if(tid<64) {
            __builtin_memcpy(&tile.lo[tid],token[tid].qs,16);
            __builtin_memcpy(&tile.hi[tid],token[tid].qs+16,16);
            tile.d[tid]=__low2float(token[tid].ds);
        }
    } else if(tid<256) {
        const auto z=gu_slice(token,tid%128,tid/128);
        tile.slices[tid]={z.a,z.b,z.sum,z.d};
    }
    if(blob && blob!=sources[id]) blob=nullptr;
    if(!first && !tid) {
        resolved[entry]=blob;
        if(!blob) { *error=1; __threadfence_system(); }
    }
    if(!blob) return;
    __syncthreads();
    float g=0,u=0;
    const int row=first+tid/32;
    if constexpr(IQ) {
        const auto* w=reinterpret_cast<const block_iq4_xs*>(blob)+8*row;
#pragma unroll 1
        for(int k=lane;k<64;k+=32) {
            const int4 a=tile.lo[k],b=tile.hi[k];
            const float dx=tile.d[k];
            g+=iq_gu_partial(w[k/8],lane%8,a,b,dx);
            u+=iq_gu_partial(w[4096+k/8],lane%8,a,b,dx);
        }
    } else {
        const auto* w=reinterpret_cast<const block_q5_K*>(blob);
        const auto* sm=bank[id].sm;
#pragma unroll 1
        for(int k=lane;k<128;k+=32) {
            const Tail56Slice slices[2]={tile.slices[k],tile.slices[128+k]};
            const int i=8*row+k/16, pair=lane/4%4;
            g+=tail56_partial(w[i],sm[4*i+pair],slices,lane);
            u+=tail56_partial(w[i+4096],sm[4*(i+4096)+pair],slices,lane);
        }
    }
    g=warp_sum(g); u=warp_sum(u);
    if(!lane) { gate[tid/32]=g; up[tid/32]=u; }
    __syncthreads();
    if(tid<32) {
#pragma clang fp contract(off)
        const float v=gate[tid];
        q8_1_store((v/(1.0f+__expf(-v)))*up[tid],hq,entry*512+first+tid);
    }
}
