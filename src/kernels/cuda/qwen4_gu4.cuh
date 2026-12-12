// Included next to DIRECT512. Only duplicate the expensive 6-bit fields.
namespace {
static_assert(Fmt<12>::ipb==16 && Fmt<12>::step==2 && kGu4Bytes==8192*4*sizeof(unsigned));
__global__ void gu4_pack(const int32_t* resident,const uint8_t* cache,const unsigned long long* offsets,
                         unsigned* bank,const uint8_t** sources,uint32_t* error) {
    const int e=blockIdx.y, i=blockIdx.x*256+threadIdx.x, slot=resident[e];
    if(unsigned(slot)>=2560) { atomicExch(error,1u); return; }
    const auto* blob=cache+offsets[slot];
    if(!i) sources[e]=blob;
    const auto& b=reinterpret_cast<const block_q4_K*>(blob)[i/4];
    uint8_t s0,s1,m0,m1;
    get_scale_min_k4(2*(i%4),b.scales,s0,m0);
    get_scale_min_k4(2*(i%4)+1,b.scales,s1,m1);
    bank[e*32768+i]=s0|(unsigned(s1)<<8)|(unsigned(m0)<<16)|(unsigned(m1)<<24);
}

// Register-resident lane slices, shared by all gate/up rows in the warp.
// A full Q8_1 sum (ds.y) would change where the min is rounded.
struct Gu4Slice { int u,v,sum; float d; };
__device__ __forceinline__ float gu4_partial(const block_q4_K& b,unsigned scale,
                                            const Gu4Slice (&x)[2],int lane) {
    const int pair=(lane/4)%4;
    const auto* q=reinterpret_cast<const unsigned*>(b.qs+32*pair)+lane%4;
    const unsigned a=q[0], c=q[4];
    float sd=0,mn=0;
#pragma unroll
    for(int j=0;j<2;++j) {
        // Raw 0..15 already fits signed dot4: equivalent to centered
        // (q-8) dot x + 8*sum(x), without sign extension or correction.
        const int lo=(a>>(4*j))&0x0f0f0f0f, hi=(c>>(4*j))&0x0f0f0f0f;
        const auto& t=x[j];
        int dot=ggml_cuda_dp4a(hi,t.v,ggml_cuda_dp4a(lo,t.u,0));
        sd+=t.d*(dot*int((scale>>(8*j))&255));
        mn+=t.d*(t.sum*int((scale>>(16+8*j))&255));
    }
    const float2 dm=__half22float2(b.dm);
    return dm.x*sd-dm.y*mn;
}

__global__ void __launch_bounds__(256) gu4_kernel(const int32_t* ids,const int32_t* resident,
        const uint8_t* cache,const unsigned long long* offsets,const unsigned* bank,
        const uint8_t* const* sources,const block_q8_1* x,const uint8_t** resolved,
        block_q8_1* hq,volatile uint32_t* error) {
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
    // Invert the row/block loops: carry eight accumulators instead of
    // keeping all 32 activation words live. Same k sequence in every lane.
    float acc[8]={};
    const int r=first+tid/32;
#pragma unroll 1
    for(int k=0;k<4;++k) {
        Gu4Slice slices[2];
#pragma unroll
        for(int j=0;j<2;++j) {
            const auto& b=x[(entry/8)*64+16*k+2*(lane/4)+j];
            const auto* q=reinterpret_cast<const int*>(b.qs)+lane%4;
            int u=q[0],v=q[4];
            slices[j]={u,v,ggml_cuda_dp4a(0x01010101,v,ggml_cuda_dp4a(0x01010101,u,0)),__low2float(b.ds)};
        }
        const int block=2*k+lane/16;
#pragma unroll
        for(int i=0;i<8;++i) {
            const int index=(r+8*(i%4)+512*(i/4))*8+block;
            const auto& b=reinterpret_cast<const block_q4_K*>(blob)[index];
            const unsigned sm=bank[id*32768+4*index+(lane/4)%4];
            acc[i]+=gu4_partial(b,sm,slices,lane);
        }
    }
#pragma unroll
    for(int i=0;i<4;++i) {
        float g=warp_sum(acc[i]), u=warp_sum(acc[i+4]);
        if(!lane) { gate[tid/32+i*8]=g; up[tid/32+i*8]=u; }
    }
    __syncthreads();
    if(tid<32) {
#pragma clang fp contract(off)
        const float g=gate[tid];
        q8_1_store((g/(1.0f+__expf(-g)))*up[tid],hq,entry*512+first+tid);
    }
}
} // namespace

bool qwen4_gu4_pack(const int32_t* resident,const uint8_t* cache,const unsigned long long* offsets,
                    uint8_t* bank,const uint8_t** sources,uint32_t* error,void* stream) {
    gu4_pack<<<dim3(128,256),256,0,static_cast<cudaStream_t>(stream)>>>(resident,cache,offsets,
        reinterpret_cast<unsigned*>(bank),sources,error);
    return cudaGetLastError()==cudaSuccess;
}

void native_qwen4_gu4(int gu_type,const int32_t* ids,int tokens,const int32_t* resident,
                       const uint8_t* cache,const unsigned long long* offsets,const uint8_t* bank,
                       const uint8_t* const* sources,const void* xq,void* scratch,float* parts,
                       uint32_t* error,void* stream) {
    if(gu_type!=12 || tokens<1 || tokens>4) { std::fprintf(stderr,"gu4: unexpected format or width\n"); std::exit(1); }
    auto s=static_cast<cudaStream_t>(stream);
    int entries=tokens*8;
    auto** resolved=static_cast<const uint8_t**>(scratch);
    auto* hq=reinterpret_cast<block_q8_1*>(static_cast<float*>(scratch)+3*entries*512);
    gu4_kernel<<<dim3(16,entries),256,0,s>>>(ids,resident,cache,offsets,reinterpret_cast<const unsigned*>(bank),
        sources,static_cast<const block_q8_1*>(xq),resolved,hq,error);
    check("gu4/gu_hq");
    qwen4_phase_trace_expert_mark(Q4Phase::RoutedGuDone,stream);
    qwen4_phase_trace_expert_mark(Q4Phase::RoutedHqDone,stream);
    direct512_down<12><<<dim3(256,entries),256,0,s>>>(resolved,hq,parts);
    check("gu4/down");
}
