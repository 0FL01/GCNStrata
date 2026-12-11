// Included inside strata::kernels next to direct512_gu.
namespace {
// Plane 0: first four words. Plane 1: fifth word + half2(a,b).
// Each byte column is a 40-bit stream of eight signed five-bit codes. Shift
// into bits 7:3 for signed dot4 (undo x8 after accumulation); no byte carries.
constexpr int groups5 = 2048*16;
struct Bank5 { uint4 lo[groups5]; uint2 hi[groups5]; };
static_assert(sizeof(Bank5)==kDown5Bytes);

template<int J> __host__ __device__ inline unsigned unpack5(uint4 l, unsigned h) {
    constexpr int k=5*J/8, shift=5*J%8;
    const unsigned w[]={l.x,l.y,l.z,l.w,h};
    if constexpr(shift<=3) return (w[k]<<(3-shift))&0xf8f8f8f8u;
    else {
        constexpr unsigned mask=((1u<<(shift-3))-1)*(1u<<(11-shift))*0x01010101u;
        return ((w[k]>>(shift-3))&(0xf8f8f8f8u^mask)) | ((w[k+1]<<(11-shift))&mask);
    }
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
    const uint4 l=bank.lo[i]; const uint2 h=bank.hi[i];
    const unsigned* x=hidden+(entry*16+lane)*9;
    int dot=0, sum=0;
    auto step=[&](auto j) {
        constexpr int J=decltype(j)::value;
        const int q=x[J+1];
        dot=__dp4a(int(unpack5<J>(l,h.x)),q,dot);
        sum=__dp4a(0x01010101,q,sum);
    };
#define D5_STEP(j) step(std::integral_constant<int,j>{})
    D5_STEP(0); D5_STEP(1); D5_STEP(2); D5_STEP(3);
    D5_STEP(4); D5_STEP(5); D5_STEP(6); D5_STEP(7);
#undef D5_STEP
    const float d=__builtin_bit_cast(_Float16,uint16_t(x[0]));
    const float a=__builtin_bit_cast(_Float16,uint16_t(h.y));
    const float b=__builtin_bit_cast(_Float16,uint16_t(h.y>>16));
    float y=d*(a*float(dot>>3)+b*float(sum));
#pragma unroll
    for(int delta=8;delta;delta>>=1) y+=__shfl_xor_sync(0xffffffff,y,delta,16);
    if(!lane) parts[entry*2048+i/16]=y;
}

// No intermediate expansion: read each original Q5_K group once and write
// the two coalesced planes directly. Save the original blob for replay checks.
__global__ void down5_pack(const int32_t* resident,const uint8_t* cache,const unsigned long long* offsets,
                           size_t down_off,Bank5* banks,const uint8_t** sources,uint32_t* error) {
    const int e=blockIdx.y, i=blockIdx.x*256+threadIdx.x, g=i&7;
    const int slot=resident[e];
    if(unsigned(slot)>=2560) { atomicExch(error,1u); return; }
    const auto* blob=cache+offsets[slot];
    if(!i) sources[e]=blob;
    const auto& r=reinterpret_cast<const block_q5_K*>(blob+down_off)[i/8];
    uint8_t sc,mn;
    get_scale_min_k4(g,r.scales,sc,mn);
    const float scale=__low2float(r.dm)*sc;
    const _Float16 a=scale,b=16.f*scale-__half2float(__high2half(r.dm))*mn;
    if(!isfinite(float(a)) || !isfinite(float(b))) { atomicExch(error,1u); return; }
    unsigned v[5]={};
#pragma unroll
    for(int j=0;j<4;++j) {
        uint64_t bits=0;
#pragma unroll
        for(int t=0;t<8;++t) {
            int k=t*4+j;
            unsigned code=((r.qs[32*(g/2)+k]>>(4*(g&1)))&15) | (((r.qh[k]>>g)&1)<<4);
            bits|=uint64_t(code^16)<<(5*t);
        }
#pragma unroll
        for(int k=0;k<5;++k) v[k]|=unsigned((bits>>(8*k))&255)<<(8*j);
    }
    banks[e].lo[i]=make_uint4(v[0],v[1],v[2],v[3]);
    banks[e].hi[i]=make_uint2(v[4],__builtin_bit_cast(uint16_t,a)|(unsigned(__builtin_bit_cast(uint16_t,b))<<16));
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
                        uint32_t* error, void* stream) {
    auto s=static_cast<cudaStream_t>(stream);
    int entries=tokens*8;
    auto** resolved=static_cast<const uint8_t**>(scratch);
    auto* hq=reinterpret_cast<block_q8_1*>(static_cast<float*>(scratch)+3*entries*512);
    auto gu=[&](auto type) {
        constexpr int TG=decltype(type)::value;
        direct512_gu<TG><<<dim3(16,entries),256,0,s>>>(ids,resident,2560,cache,offsets,0,
            static_cast<const block_q8_1*>(xq),resolved,hq,error);
        check("down5/gu_hq");
    };
    if(gu_type==23) gu(std::integral_constant<int,23>{});
    else if(gu_type==12) gu(std::integral_constant<int,12>{});
    else { std::fprintf(stderr,"down5: unsupported GU %d\n",gu_type); std::exit(1); }
    qwen4_phase_trace_expert_mark(Q4Phase::RoutedGuDone,stream);
    qwen4_phase_trace_expert_mark(Q4Phase::RoutedHqDone,stream);
    down5_kernel<<<dim3(groups5/256,entries),256,0,s>>>(reinterpret_cast<const Bank5*>(bank),ids,resolved,
        sources,reinterpret_cast<const unsigned*>(hq),parts,error);
    check("down5/down");
}
