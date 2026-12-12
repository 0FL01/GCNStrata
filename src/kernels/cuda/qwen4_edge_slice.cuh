// Included after tail56_partial. Same resident images and 256-thread geometry
// as DIRECT512. Both formats reuse activations, but only Q5_K has a min term.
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

// Only logical lanes 0 and 32 write. XOR16 stays inside each 32-lane
// group; after rotate8 the live columns 0..3 read i+4 == i^4. Never use
// this for the all-lane HQ quantizer or for the original Down reductions.
template<bool Dpp>
__device__ __forceinline__ float edge_writer(float x) {
    if constexpr(!Dpp) return warp_sum(x);
    x+=__int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x),(16<<10)|31));
    x+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),0x128,15,15,false));
    x+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),0x104,15,15,false));
    x+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),0x04e,15,15,false));
    x+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),0x0b1,15,15,false));
    return x;
}

template<bool IQ,int Pairs,bool Dpp>
__global__ void __launch_bounds__(256) edge_slice(const int32_t* ids,const int32_t* resident,
        const uint8_t* cache,const unsigned long long* offsets,const Tail56Bank* bank,
        const uint8_t* const* sources,const block_q8_1* x,const uint8_t** resolved,
        block_q8_1* hq,volatile uint32_t* error) {
    static_assert(Pairs==2 || Pairs==4);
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
    } else {
        const auto z=gu_activation(token,tid%128,tid/128);
        tile.slices[tid]={z.a,z.b,z.sum,z.d};
    }
    if(blob && blob!=sources[id]) blob=nullptr;
    if(!first && !tid) {
        resolved[entry]=blob;
        if(!blob) { *error=1; __threadfence_system(); }
    }
    if(!blob) return;
    __syncthreads();
#pragma unroll 1
    for(int pass=0;pass<4/Pairs;++pass) {
        const int base=tid/32+pass*Pairs*8;
        float acc[2*Pairs]={};
        if constexpr(IQ) {
            const auto* w=reinterpret_cast<const block_iq4_xs*>(blob);
#pragma unroll 1
            for(int k=lane;k<64;k+=32) {
                const int4 a=tile.lo[k],b=tile.hi[k];
                const float dx=tile.d[k];
#pragma unroll
                for(int i=0;i<2*Pairs;++i) {
                    const int row=first+base+8*(i%Pairs)+512*(i/Pairs);
                    acc[i]+=iq_gu_partial(w[8*row+k/8],lane%8,a,b,dx);
                }
            }
        } else {
            const auto* w=reinterpret_cast<const block_q5_K*>(blob);
#pragma unroll 1
            for(int k=lane;k<128;k+=32) {
                const Tail56Slice slices[2]={tile.slices[k],tile.slices[128+k]};
#pragma unroll
                for(int i=0;i<2*Pairs;++i) {
                    const int row=first+base+8*(i%Pairs)+512*(i/Pairs);
                    const int index=8*row+k/16;
                    acc[i]+=tail56_partial(w[index],bank[id].sm[4*index+(lane/4)%4],slices,lane);
                }
            }
        }
#pragma unroll
        for(int i=0;i<Pairs;++i) {
            const float g=edge_writer<Dpp>(acc[i]),u=edge_writer<Dpp>(acc[i+Pairs]);
            if(!lane) { gate[base+8*i]=g; up[base+8*i]=u; }
        }
    }
    __syncthreads();
    if(tid<32) {
#pragma clang fp contract(off)
        const float g=gate[tid];
        q8_1_store((g/(1.0f+__expf(-g)))*up[tid],hq,entry*512+first+tid);
    }
}

template<bool IQ>
void launch_edge_slice(int mode,int tokens,const int32_t* ids,const int32_t* resident,
        const uint8_t* cache,const unsigned long long* offsets,const Tail56Bank* bank,
        const uint8_t* const* sources,const void* xq,const uint8_t** resolved,
        block_q8_1* hq,uint32_t* error,cudaStream_t stream) {
    if(tokens!=2 || mode<1 || mode>4 || (!IQ && !bank)) {
        std::fprintf(stderr,"invalid edge slice mode, bank or width\n"); std::exit(1);
    }
    auto launch=[&](auto v) {
        constexpr int m=decltype(v)::value;
        edge_slice<IQ,(m<=2?2:4),(m%2==0)><<<dim3(16,16),256,0,stream>>>(ids,resident,cache,offsets,
            bank,sources,static_cast<const block_q8_1*>(xq),resolved,hq,error);
    };
    switch(mode) {
        case 1: launch(std::integral_constant<int,1>{}); break;
        case 2: launch(std::integral_constant<int,2>{}); break;
        case 3: launch(std::integral_constant<int,3>{}); break;
        case 4: launch(std::integral_constant<int,4>{}); break;
    }
    check("edge_slice/gu_hq");
}
