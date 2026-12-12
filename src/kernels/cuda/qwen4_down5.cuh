// Included inside strata::kernels next to direct512_gu.
namespace {
// Each physical lane owns logical lanes t and t+16. The two uint4 planes
// store their four dot4 operands in order, not sign-centered: raw 0..31
// already fits signed dot4 and needs no correction to the R6 dot product.
constexpr int groups5 = 2048*16;
struct Bank5 {
    uint4 words[2][groups5];
    unsigned sm[2048*8]; // sc0, sc1, min0, min1, shared by four lanes
    unsigned dm[2048*2]; // original half2 shared by sixteen lanes
};
static_assert(sizeof(Bank5)==kDown5Bytes);

__device__ __forceinline__ float partial5(uint4 w,unsigned sm,unsigned dm,const unsigned* x) {
    float sd=0, mn=0;
#pragma unroll
    for(int j=0;j<2;++j) {
        const unsigned* a=x+9*j;
        const int col=threadIdx.x&3;
        const int u=a[1+col], v=a[5+col];
        const int dot=__dp4a(int(j?w.z:w.x),u,__dp4a(int(j?w.w:w.y),v,0));
        // Q8_1.ds.y is NOT this lane's sum. Use its two four-byte slices.
        const int sum=__dp4a(0x01010101,u,__dp4a(0x01010101,v,0));
        const float d=__builtin_bit_cast(_Float16,uint16_t(a[0]));
        sd+=d*(dot*int((sm>>(8*j))&255));
        mn+=d*(sum*int((sm>>(16+8*j))&255));
    }
    const float d=__builtin_bit_cast(_Float16,uint16_t(dm));
    const float m=__builtin_bit_cast(_Float16,uint16_t(dm>>16));
    return 0.0f+(d*sd-m*mn);
}

__device__ __forceinline__ float exact_down_value(const Bank5& bank,const unsigned* hidden,int entry,int i,int lane) {
    const unsigned* x=hidden+entry*144+(lane/4)*18;
    const int pair=(i/16)*8+lane/4;
    const float lo=partial5(bank.words[0][i],bank.sm[pair],bank.dm[2*(i/16)],x);
    const float hi=partial5(bank.words[1][i],bank.sm[pair+4],bank.dm[2*(i/16)+1],x+72);
    float y=lo+hi; // original XOR 16
#pragma unroll
    for(int delta=8;delta;delta>>=1) y+=__shfl_xor_sync(0xffffffff,y,delta,16);
    return y;
}

// Four output columns per CTA. Wave e owns expert e; each 16-lane
// subgroup computes one unweighted column with the original sidecar tree.
// Bad routes must still reach the barrier and suppress the entire token.
template<class Bank,class Hidden>
__global__ void __launch_bounds__(512) exact_down_k8(const Bank* banks,const int32_t* ids,
        const uint8_t* const* resolved,const uint8_t* const* sources,const Hidden* hidden,
        const float* weights,const float* shared,float* output,volatile uint32_t* error) {
    __shared__ float part[8][4];
    __shared__ unsigned invalid[8];
    const int tid=threadIdx.x, wave=tid/64, lane=tid%16, token=blockIdx.y;
    const int entry=8*token+wave, id=ids[entry], i=64*blockIdx.x+tid%64;
    const bool valid=unsigned(id)<256 && resolved[entry] && resolved[entry]==sources[id];
    if(!(tid%64)) {
        invalid[wave]=!valid;
        if(!valid && !blockIdx.x) { *error=1; __threadfence_system(); }
    }
    if(valid) {
        const float y=exact_down_value(banks[id],hidden,entry,i,lane);
        if(!lane) part[wave][(tid%64)/16]=y;
    }
    __syncthreads();
    if(tid<4) {
        unsigned bad=0;
#pragma unroll
        for(int e=0;e<8;++e) bad|=invalid[e];
        if(bad) return;
        // native_moe.cu combine<false,false>: one rounded product, then
        // seven contracted additions in router order, then shared plain.
        const float* w=weights+8*token;
        float sum=part[0][tid]*w[0];
#pragma unroll
        for(int e=1;e<8;++e) sum=fmaf(part[e][tid],w[e],sum);
        const int col=token*2048+4*blockIdx.x+tid;
        output[col]=sum+shared[col];
    }
}

template<class Bank,class Hidden>
void launch_down_k8(const Bank* banks,const int32_t* ids,const uint8_t* const* resolved,
                    const uint8_t* const* sources,const Hidden* hidden,int tokens,const Qwen4DownK8& k,
                    uint32_t* error,cudaStream_t s) {
    // Do not wait before GU/HQ: it is independent of the shared fork.
    if(k.join && cudaStreamWaitEvent(s,static_cast<cudaEvent_t>(k.join),0)!=cudaSuccess) {
        std::fprintf(stderr,"down_k8: shared join failed\n"); std::exit(1);
    }
    exact_down_k8<<<dim3(512,tokens),512,0,s>>>(banks,ids,resolved,sources,hidden,k.weights,k.shared,k.output,error);
    check("exact_down_k8");
}

__global__ void __launch_bounds__(256) down5_kernel(const Bank5* banks,const int32_t* ids,
        const uint8_t* const* resolved,const uint8_t* const* sources,const unsigned* hidden,
        float* parts,volatile uint32_t* error) {
    const int entry=blockIdx.y, lane=threadIdx.x&15, i=blockIdx.x*256+threadIdx.x;
    const int id=ids[entry];
    // Compare the actual GU source, not just a non-negative resident slot.
    if(unsigned(id)>=256 || !resolved[entry] || resolved[entry]!=sources[id]) {
        if(!i) { *error=1; __threadfence_system(); }
        return;
    }
    const auto& bank=banks[id];
    const float y=exact_down_value(bank,hidden,entry,i,lane);
    if(!lane) parts[entry*2048+i/16]=y;
}

// No intermediate expansion: expand Q5_K directly into
// the two coalesced planes directly. Save the original blob for replay checks.
__global__ void down5_pack(const int32_t* resident,const uint8_t* cache,const unsigned long long* offsets,
                           size_t down_off,Bank5* banks,const uint8_t** sources,uint32_t* error) {
    const int e=blockIdx.y, i=blockIdx.x*256+threadIdx.x, g=(i%16)/4;
    const int slot=resident[e];
    if(unsigned(slot)>=2560) { atomicExch(error,1u); return; }
    const auto* blob=cache+offsets[slot];
    if(!i) sources[e]=blob;
    const int row=i/16, col=i%4;
    const auto* blocks=reinterpret_cast<const block_q5_K*>(blob+down_off);
#pragma unroll
    for(int h=0;h<2;++h) {
        const auto& r=blocks[2*row+h];
        if(!col) {
            uint8_t s0,s1,m0,m1;
            get_scale_min_k4(2*g,r.scales,s0,m0);
            get_scale_min_k4(2*g+1,r.scales,s1,m1);
            banks[e].sm[row*8+4*h+g]=s0|(unsigned(s1)<<8)|(unsigned(m0)<<16)|(unsigned(m1)<<24);
            if(!g) banks[e].dm[2*row+h]=__builtin_bit_cast(unsigned,r.dm);
        }
        auto word=[&](int j,int start) {
            unsigned v=0;
#pragma unroll
            for(int t=0;t<4;++t) {
                const int k=4*col+start+t;
                const unsigned code=((r.qs[32*g+k]>>(4*j))&15)|(((r.qh[k]>>(2*g+j))&1)<<4);
                v|=code<<(8*t);
            }
            return v;
        };
        banks[e].words[h][i]=make_uint4(word(0,0),word(0,16),word(1,0),word(1,16));
    }
}
} // namespace

bool qwen4_down5_pack(const int32_t* resident, const uint8_t* cache, const unsigned long long* offsets,
                      size_t down_off, uint8_t* bank, const uint8_t** sources, uint32_t* error, void* stream) {
    down5_pack<<<dim3(groups5/256,256),256,0,static_cast<cudaStream_t>(stream)>>>(resident,cache,offsets,
        down_off,reinterpret_cast<Bank5*>(bank),sources,error);
    return cudaGetLastError()==cudaSuccess;
}

void native_qwen4_down5(int gu_type, const int32_t* ids, int tokens, const int32_t* resident,
                        const uint8_t* cache, const unsigned long long* offsets, const uint8_t* bank,
                        const uint8_t* const* sources, const void* xq, void* scratch, float* parts,
                        uint32_t* error, void* stream, const Qwen4DownK8* k8) {
    if(tokens<1 || tokens>8) { std::fprintf(stderr,"down5: invalid width\n"); std::exit(1); }
    auto s=static_cast<cudaStream_t>(stream);
    int entries=tokens*8;
    auto** resolved=static_cast<const uint8_t**>(scratch);
    auto* hq=reinterpret_cast<block_q8_1*>(static_cast<float*>(scratch)+3*entries*512);
    auto gu=[&](auto type) {
        constexpr int TG=decltype(type)::value;
        direct512_gu<TG,true><<<dim3(16,entries),256,0,s>>>(ids,resident,2560,cache,offsets,0,
            static_cast<const block_q8_1*>(xq),resolved,hq,error,sources);
        check("down5/gu_hq");
    };
    if(gu_type==23) gu(std::integral_constant<int,23>{});
    else if(gu_type==12) gu(std::integral_constant<int,12>{});
    else { std::fprintf(stderr,"down5: unsupported GU %d\n",gu_type); std::exit(1); }
    qwen4_phase_trace_expert_mark(Q4Phase::RoutedGuDone,stream);
    qwen4_phase_trace_expert_mark(Q4Phase::RoutedHqDone,stream);
    if(k8) return launch_down_k8(reinterpret_cast<const Bank5*>(bank),ids,resolved,sources,
                                  reinterpret_cast<const unsigned*>(hq),tokens,*k8,error,s);
    down5_kernel<<<dim3(groups5/256,entries),256,0,s>>>(reinterpret_cast<const Bank5*>(bank),ids,resolved,
        sources,reinterpret_cast<const unsigned*>(hq),parts,error);
    check("down5/down");
}
