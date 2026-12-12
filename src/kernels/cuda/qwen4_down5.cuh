// Included inside strata::kernels next to direct512_gu.
#include "qwen4_gu_slice.cuh"
#include "qwen4_edge_gu.cuh"
#include "qwen4_furnace.cuh"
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

template<bool Dpp>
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
    const unsigned* x=hidden+entry*144+(lane/4)*18;
    const int pair=(i/16)*8+lane/4;
    const float lo=partial5(bank.words[0][i],bank.sm[pair],bank.dm[2*(i/16)],x);
    const float hi=partial5(bank.words[1][i],bank.sm[pair+4],bank.dm[2*(i/16)+1],x+72);
    float y=lo+hi; // original XOR 16
    y=expert_writer_sum<Dpp,16>(y);
    if(!lane) parts[entry*2048+i/16]=y;
}

// T2 only. Recompute the same unambiguous owner as Furnace GU so no
// extra route map or allocation is needed. The peer CTA exits uniformly;
// both independent reductions run on all lanes of the owner wave.
__global__ void __launch_bounds__(256) furnace_down5(const Bank5* banks,const int32_t* ids,
        const uint8_t* const* resolved,const uint8_t* const* sources,const unsigned* hidden,
        float* parts,volatile uint32_t* error) {
    const int entry=blockIdx.y, lane=threadIdx.x&15, i=blockIdx.x*256+threadIdx.x;
    int id;
    const int peer=furnace_peer(ids,entry,id);
    if(peer==entry) return;
    if(unsigned(id)>=256 || !resolved[entry] || resolved[entry]!=sources[id] ||
       (peer>=0 && resolved[peer]!=resolved[entry])) {
        if(!i) { *error=1; __threadfence_system(); }
        return;
    }
    const auto& bank=banks[id];
    const int pair=(i/16)*8+lane/4;
    const uint4 w0=bank.words[0][i], w1=bank.words[1][i];
    const unsigned sm0=bank.sm[pair], sm1=bank.sm[pair+4];
    const unsigned dm0=bank.dm[2*(i/16)], dm1=bank.dm[2*(i/16)+1];
    auto project=[&](int dst) {
        const unsigned* x=hidden+dst*144+(lane/4)*18;
        const float lo=partial5(w0,sm0,dm0,x);
        const float hi=partial5(w1,sm1,dm1,x+72);
        const float y=expert_writer_sum<true,16>(lo+hi);
        if(!lane) parts[dst*2048+i/16]=y;
    };
    project(entry);
    if(peer>=0) project(peer);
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

void native_qwen4_down5(int layer, int gu_type, const int32_t* ids, int tokens, const int32_t* resident,
                        const uint8_t* cache, const unsigned long long* offsets, const uint8_t* bank,
                        const uint8_t* const* sources, const void* xq, void* scratch, float* parts,
                        uint32_t* error, void* stream) {
    auto s=static_cast<cudaStream_t>(stream);
    int entries=tokens*8;
    auto** resolved=static_cast<const uint8_t**>(scratch);
    auto* hq=reinterpret_cast<block_q8_1*>(static_cast<float*>(scratch)+3*entries*512);
    const auto dpp = expert_dpp(gu_type, tokens);
    bool paired_down=false;
    auto gu=[&](auto type, auto mode) {
        constexpr int TG=decltype(type)::value;
        direct512_gu<TG,true,decltype(mode)::value><<<dim3(16,entries),256,0,s>>>(ids,resident,2560,cache,offsets,0,
            static_cast<const block_q8_1*>(xq),resolved,hq,error,sources);
        check("down5/gu_hq");
    };
    if (gu_slice_enabled() && gu_type == 12 && tokens == 2) {
        if (layer < 8 || layer >= 32 || !error || !sources || !offsets) {
            std::fprintf(stderr, "GU_SLICE: invalid Down5 owner or slot guards\n");
            std::exit(1);
        }
        if (expert_opt_in("STRATA_Q4_FURNACE")) {
            paired_down=dpp.down && expert_opt_in("STRATA_Q4_FURNACE_DOWN");
            furnace_gu<<<dim3(16, entries), 256, 0, s>>>(ids, resident, cache, offsets, sources,
                static_cast<const block_q8_1*>(xq), resolved, hq, error);
            check("down5/furnace");
            static thread_local unsigned fired;
            if (!(fired & (1u << layer))) {
                fired |= 1u << layer;
                int gpu = -1;
                if (cudaGetDevice(&gpu) != cudaSuccess) std::exit(1);
                std::fprintf(stderr, "STRATA_Q4_FURNACE=1 gpu=%d layer=%d T2 Q4_K DPP\n", gpu, layer);
            }
        } else {
            gu_slice<<<dim3(16, entries), 256, 0, s>>>(ids, resident, cache, offsets, sources,
                static_cast<const block_q8_1*>(xq), resolved, hq, error);
            check("down5/gu_slice");
        }
        static thread_local bool seen[32] = {};
        if (!seen[layer]) {
            seen[layer] = true;
            std::fprintf(stderr, "STRATA_Q4_GU_SLICE=1 layer=%d T2 Q4_K down5=1\n", layer);
        }
    } else if (gu_type == 23 && swift_edge_gu(tokens)) {
        iq_edge_gu<<<dim3(16, entries), 256, 0, s>>>(ids, resident, cache, offsets, sources,
            static_cast<const block_q8_1*>(xq), resolved, hq, error);
        check("down5/iq_edge_gu");
        swift_edge_marker<23>();
    } else if (gu_type == 23) {
        expert_launch(dpp.gu, [&](auto mode) { gu(std::integral_constant<int,23>{}, mode); });
    } else if (gu_type == 12) gu(std::integral_constant<int,12>{}, std::false_type{});
    else { std::fprintf(stderr,"down5: unsupported GU %d\n",gu_type); std::exit(1); }
    qwen4_phase_trace_expert_mark(Q4Phase::RoutedGuDone,stream);
    qwen4_phase_trace_expert_mark(Q4Phase::RoutedHqDone,stream);
    if (paired_down) {
        furnace_down5<<<dim3(groups5/256,entries),256,0,s>>>(reinterpret_cast<const Bank5*>(bank),ids,resolved,
            sources,reinterpret_cast<const unsigned*>(hq),parts,error);
        check("down5/furnace_down");
        static thread_local unsigned fired;
        if (!(fired & (1u << layer))) {
            fired |= 1u << layer;
            std::fprintf(stderr, "STRATA_Q4_FURNACE_DOWN=1 layer=%d T2 Q5_K DPP\n", layer);
        }
        return;
    }
    expert_launch(dpp.down, [&](auto mode) {
        down5_kernel<decltype(mode)::value><<<dim3(groups5/256,entries),256,0,s>>>(reinterpret_cast<const Bank5*>(bank),ids,resolved,
            sources,reinterpret_cast<const unsigned*>(hq),parts,error);
        check("down5/down");
    });
}
