// Isolated gfx906 L16 replay. Not linked into Strata. See iq_kernels.cu for
// llama.cpp (MIT, third_party/ggml/LICENSE) dot and quantizer provenance.
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "ep_common.cuh"
#include "strata/core/qwen4_micro_pipeline.hpp"
#include "strata/kernels/native_mmvq.hpp"

namespace {
using namespace qwen4_ep_bench;
constexpr int N=2048, Ktop=8, H=512, layer=16;
constexpr int blocks_per_expert=3*N*H/32;
struct Activation { half2 ds; int qs[8]; };
static_assert(sizeof(Activation)==36 && sizeof(uint2)==8);

extern "C" void packet44_down(const uint8_t**, const void*, float*, cudaStream_t);
int mode;

// GU packet holds 8 bytes of Gate and 8 bytes of Up for one logical lane.
// Keep Down offsets, lane order, activation, quantization and writer tree unchanged.
template<bool Stripe>
__host__ __device__ constexpr int packet(int row,int b) {
    return Stripe ? ((row/8*8+b/8)*64 + (row&7)*8 + (b&7)) : row*64+b;
}
__device__ __forceinline__ float reduce_pair(float s) {
    float xsum=s;
    xsum += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(xsum), (16 << 10) | 31));
    // Rotate by eight is XOR8 within each row. Only columns 0..3 need
    // XOR4's result, so their +4 source is valid and exactly i^4.
    xsum += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(xsum), 0x128, 15, 15, false));
    xsum += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(xsum), 0x104, 15, 15, false));
    xsum += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(xsum), 0x04e, 15, 15, false));
    xsum += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(xsum), 0x0b1, 15, 15, false));
    return xsum;
}


template<bool Stripe,int Unroll>
__device__ __forceinline__ float2 pair_row(const uint8_t* blob,int row,const Activation* x,int lane) {
    auto codes=reinterpret_cast<const uint4*>(blob);
    auto scales=reinterpret_cast<const half2*>(blob+32*2*H*64);
    float sg=0,su=0;
#pragma unroll Unroll
    for(int i=0;i<64;i+=8) {
        const int b=i+lane/4,j=2*(lane%4),p=packet<Stripe>(row,b);
        const uint4 w=codes[4*p+(lane&3)];
        const half2 d=scales[p];
        const int a=x[b].qs[j],c=x[b].qs[j+1];
        const int g=STRATA_DP4A(int(w.y),c,STRATA_DP4A(int(w.x),a,0));
        const int u=STRATA_DP4A(int(w.w),c,STRATA_DP4A(int(w.z),a,0));
        const float ax=__low2float(x[b].ds);
        sg+=__low2float(d)*ax*float(g);
        su+=__high2float(d)*ax*float(u);
    }
    return make_float2(reduce_pair(sg),reduce_pair(su));
}

__device__ __forceinline__ void q8_1_store(const float xi, Activation* __restrict__ y, const long long i) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = K::q8_1_finite(amax / 127.0f);   // #606: q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = K::q8_1_quant(xi, d, amax);
    const long long ib = i / 32, iqs = i % 32;
    reinterpret_cast<int8_t*>(y[ib].qs)[iqs] = q;
    if (iqs == 0) y[ib].ds = K::q8_1_ds(d, sum);
}

template<int Threads,bool Stripe,int Unroll>
__global__ void __launch_bounds__(Threads) paired_gu(const int32_t* ids, const int32_t* resident, int slots,
        const uint8_t* cache, const unsigned long long* offsets, size_t stride, const Activation* x,
        const uint8_t** resolved, Activation* hq, volatile uint32_t* error, const uint8_t* const* sources) {
    __shared__ uint32_t staged[64 * 9];
    __shared__ float gate[32], up[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int entry = blockIdx.y, first = blockIdx.x * 32;
    const int id = ids[entry], slot = unsigned(id) < 256 ? resident[id] : -1;
    const auto* blob = slot >= 0 && slot < slots ? cache + (offsets ? offsets[slot] : slot * stride) : nullptr;
    // A valid but permuted slot can belong to a smaller GU layout. Reject
    // before dereferencing even the first tile, not just at Down dispatch.
    if (blob && (!sources || blob != sources[id])) blob = nullptr;
    if (!first && !tid) {
        resolved[entry] = blob;
        if (!blob) { *error = 1; __threadfence_system(); }
    }
    if (!blob) return;
    const auto* words = reinterpret_cast<const uint32_t*>(x + (entry / 8) * 64);
    for (int i = tid; i < 64 * 9; i += Threads) staged[i] = words[i];
    __syncthreads();
    const auto* activation = reinterpret_cast<const Activation*>(staged);
    // Keep native Fmt<8>'s four lanes per raw block, two signed DOT4s per
    // lane and the same lane-strided accumulation and warp_sum as grouped.
#pragma unroll
    for (int j = warp; j < warp + 32; j += Threads/32) {
        const auto v=pair_row<Stripe,Unroll>(blob,first+j,activation,lane);
        if (!lane) { gate[j]=v.x; up[j]=v.y; }
    }
    __syncthreads();
    if (tid < 32) {
#pragma clang fp contract(off)
        const float g = gate[tid];
        const float h = (g / (1.0f + __expf(-g))) * up[tid];
        q8_1_store(h, hq, entry * 512 + first + tid);
    }
}

struct Bank {
    Buffer raw, sources;
    K::NativeExpertLayout layout;
    Bank(const Weights& w, bool soa):layout(w.layout) {
        if(layout.gu_type!=8 || layout.d_type!=8 || layout.up_off!=H*64*34 ||
           layout.down_off!=2*layout.up_off || layout.bytes!=blocks_per_expert*34 ||
           w.blobs.size()!=256*layout.bytes) fail("unexpected expert layout");
        std::vector<uint8_t> packed;
        if(soa) {
            packed.resize(w.blobs.size());
            for(int e=0;e<256;e++) {
                auto* dst=packed.data()+e*layout.bytes;
                auto* src=w.blobs.data()+e*layout.bytes;
                for(int row=0;row<H;row++) for(int b=0;b<64;b++) {
                    int p=mode>=10 ? packet<true>(row,b) : packet<false>(row,b);
                    const auto* g=src+(64*row+b)*34;
                    const auto* u=g+H*64*34;
                    auto* scales=dst+32*2*H*64+4*p;
                    std::memcpy(scales,g,2); std::memcpy(scales+2,u,2);
                    for(int j=0;j<4;j++) {
                        auto* q=dst+64*p+16*j;
                        std::memcpy(q,g+2+8*j,8); std::memcpy(q+8,u+2+8*j,8);
                    }
                }
                std::memcpy(dst+layout.down_off,src+layout.down_off,layout.bytes-layout.down_off);
            }
        }
        raw.init(0,w.blobs.size()); raw.put(soa?packed:w.blobs);
        std::vector<const uint8_t*> p;
        for(int i=0;i<256;++i) p.push_back(raw.data+i*layout.bytes);
        sources.init(0,p.size()*sizeof(p[0])); sources.put(p);
    }
};

// Like direct512_pair, check every hidden block in grouped order and every
// Down float in original order. Build grouped inputs directly from expert IDs,
// never from the tested resident mapping, offsets or resolved pointers.
struct Arm {
    Bank& bank;

    static constexpr int n=2,entries=16;
    Buffer xq,ids,res,off,scratch,parts,error,plan;
    std::vector<int32_t> routes;
    cudaStream_t stream;
    Arm(Bank& b,cudaStream_t s,int count):bank(b),routes(16*count),stream(s){
        std::vector<int32_t> slots(256);
        std::vector<unsigned long long> offsets(256);
        for(int i=0;i<256;++i){slots[i]=255-i; offsets[slots[i]]=i*b.layout.bytes;}
        res.init(0,256*4); res.put(slots); off.init(0,256*8); off.put(offsets);
        xq.init(0,count*4608); ids.init(0,count*64);
        scratch.init(0,K::native_expert_scratch_bytes(entries,H));
        parts.init(0,count*entries*N*4); error.init(0,4); plan.init(0,sizeof(EpPlan));
    }
    void clear() { ck(cudaMemsetAsync(error.data,0,4,stream),"clear"); }
    void poison() {
        ck(cudaMemsetAsync(parts.data,0xff,parts.bytes,stream),"parts poison");
        ck(cudaMemsetAsync(scratch.data,0xff,scratch.bytes,stream),"scratch poison");
    }
    void join() { ck(cudaStreamSynchronize(stream),"join"); }
    void direct(int g) {
        auto resolved=scratch.as<const uint8_t*>();
        auto hq=reinterpret_cast<Activation*>(scratch.data+3*entries*H*4);
        if (!mode) {
            K::native_qwen4_direct512(8,ids.as<int32_t>()+g*entries,n,res.as<int32_t>(),256,
                bank.raw.data,off.as<unsigned long long>(),bank.layout.bytes,xq.data+g*n*64*36,scratch.data,
                parts.as<float>()+g*entries*N,error.as<uint32_t>(),stream,bank.sources.as<const uint8_t*>());
            return;
        }
        auto launch=[&]<int Threads,bool Stripe,int U>() {
            paired_gu<Threads,Stripe,U><<<dim3(16,entries),Threads,0,stream>>>(ids.as<int32_t>()+g*entries,res.as<int32_t>(),256,
            bank.raw.data,off.as<unsigned long long>(),bank.layout.bytes,xq.as<Activation>()+g*n*64,
            resolved,hq,error.as<uint32_t>(),bank.sources.as<const uint8_t*>());
        };
        switch(mode) {
            case 1: launch.operator()<256,false,2>(); break;
            case 2: launch.operator()<256,false,4>(); break;
            case 3: launch.operator()<256,false,8>(); break;
            case 4: launch.operator()<512,false,2>(); break;
            case 5: launch.operator()<512,false,4>(); break;
            case 6: launch.operator()<512,false,8>(); break;
            case 7: launch.operator()<1024,false,2>(); break;
            case 8: launch.operator()<1024,false,4>(); break;
            case 9: launch.operator()<1024,false,8>(); break;
            case 11: launch.operator()<256,true,2>(); break;
            case 12: launch.operator()<256,true,4>(); break;
            case 13: launch.operator()<256,true,8>(); break;
            case 14: launch.operator()<512,true,2>(); break;
            case 15: launch.operator()<512,true,4>(); break;
            case 16: launch.operator()<512,true,8>(); break;
            case 17: launch.operator()<1024,true,2>(); break;
            case 18: launch.operator()<1024,true,4>(); break;
            case 19: launch.operator()<1024,true,8>(); break;
            default: fail("invalid packet mode");
        }
        ck(cudaGetLastError(),"paired_gu");
        packet44_down(resolved,hq,parts.as<float>()+g*entries*N,stream);
        ck(cudaGetLastError(),"packet44_down");
    }
    void reference(int g, std::vector<uint8_t>& hq_ref) {
        EpPlan p{};
        int m=0,r=0;
        for(int e=255;e>=0;--e) {
            int first=r;
            for(int j=0;j<entries;++j) if(routes[g*entries+j]==e) { p.dst[r]=j; p.tok[r++]=j/Ktop; }
            if(first!=r) { p.ptr[m]=reinterpret_cast<unsigned long long>(bank.raw.data+e*bank.layout.bytes); p.start[m++]=first; }
        }
        if(r!=entries) fail("group coverage");
        p.start[m]=r; p.counts[0]=m; p.counts[1]=r;
        join(); plan.put(&p,sizeof p); auto* d=plan.as<EpPlan>();
        auto out=parts.as<float>()+g*entries*N;
        K::native_expert_grouped(bank.layout,d->ptr,d->start,d->counts,d->dst,d->tok,entries,entries,
            xq.data+g*n*64*36,scratch.data,out,stream);
        join(); auto hidden=scratch.get();
        for(int j=0;j<entries;j++)
            std::memcpy(hq_ref.data()+(g*entries+p.dst[j])*576,hidden.data()+3*entries*H*4+j*576,576);
        std::vector<uint8_t> ref(entries*N*4);
        ck(cudaMemcpy(ref.data(),out,ref.size(),cudaMemcpyDeviceToHost),"ref");
        for(int i=0;i<entries*N;++i) {
            float v; std::memcpy(&v,ref.data()+4*i,4);
            if(!std::isfinite(v)) fail("nonfinite Down");
        }
    }
};
struct Record { int32_t ids[16]; uint8_t xq[4608]; };
static_assert(sizeof(Record)==4672);
}
#include <fstream>
int main(int argc,char** argv) try {
    if(argc!=4) fail("need shard capture native|pmc");
    bool native=std::string(argv[3])=="native";
    if(!native && std::string(argv[3])!="pmc") fail("mode");
    std::ifstream f(argv[2],std::ios::binary|std::ios::ate);
    auto bytes=std::streamoff(f.tellg());
    if(bytes!=256*4672) fail("invalid capture extent");
    int count=bytes/4672;
    std::vector<Record> records(count);
    f.seekg(0);
    if(!f.read((char*)records.data(),bytes)||f.peek()!=EOF) fail("capture read");
    std::vector<int> dup(count);
    for(int i=0;i<count;i++) {
        bool seen[2][256]={};
        for(int j=0;j<16;j++) {
            int e=records[i].ids[j];
            if(unsigned(e)>=256 || seen[j/8][e]) fail("bad top8");
            if(j>=8 && seen[0][e]) dup[i]++;
            seen[j/8][e]=true;
        }
        if(i && !std::memcmp(&records[i],&records[i-1],4672)) fail("adjacent duplicate capture");
    }
    On device(0); cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"stream");
    K::native_expert_set_mode(7,0);
    Weights weights(argv[1],layer);
    auto fixture=[&](Arm& a) {
        std::vector<uint8_t> xq(count*4608);
        for(int i=0;i<count;i++) {
            std::memcpy(a.routes.data()+16*i,records[i].ids,64);
            std::memcpy(xq.data()+4608*i,records[i].xq,4608);
        }
        a.ids.put(a.routes); a.xq.put(xq); ck(cudaDeviceSynchronize(),"fixture");
        a.clear(); a.poison();
    };
    std::vector<uint8_t> expected,hq_ref(count*16*576);
    {
        Bank original(weights,false);
        Arm ref(original,s,count); fixture(ref);
        for(int i=0;i<count;i++) ref.reference(i,hq_ref);
        expected=ref.parts.get();
        for(auto* b:{&original.raw,&original.sources,&ref.ids,&ref.xq,&ref.plan,&ref.scratch,&ref.parts}) b->check();
    } // release original device bank before packing and allocating SoA
    mode=std::stoi(std::getenv("PACKET44")?std::getenv("PACKET44"):"0");
    Bank bank(weights,mode!=0); Arm a(bank,s,count); fixture(a);
    for(int i=0;i<count;i++) {
        ck(cudaMemsetAsync(a.scratch.data,0xff,a.scratch.bytes,s),"HQ poison");
        a.direct(i); a.join(); auto got=a.scratch.get();
        if(std::memcmp(got.data()+3*16*H*4,hq_ref.data()+i*16*576,16*576))
            fail("grouped HQ mismatch at pair "+std::to_string(i));
    }
    if(a.parts.get()!=expected || a.error.get()!=std::vector<uint8_t>(4)) fail("grouped Down or route mismatch");
    printf("PARITY PASS records=%d hq_bytes=%d down_f32=%d resident=256 layer=16\n",count,count*16*576,count*16*N);
    std::vector<hipEvent_t> events(count+1);
    if(native) for(auto& e:events) ck(hipEventCreate(&e),"event");
    a.poison(); a.join();
    for(int i=0;i<=count;i++) {
        if(native) ck(hipEventRecord(events[i],s),"record");
        if(i<count) a.direct(i);
    }
    a.join();
    if(a.parts.get()!=expected || a.error.get()!=std::vector<uint8_t>(4)) fail("sequence mismatch");
    for(auto* b:{&bank.raw,&bank.sources,&a.ids,&a.xq,&a.res,&a.off,&a.plan,&a.scratch,&a.parts,&a.error}) b->check();
    for(int i=0;i<count;i++) {
        float ms=0;
        if(native) ck(hipEventElapsedTime(&ms,events[i],events[i+1]),"elapsed");
        printf("PAIR %d %d %.6f\n",i,dup[i],ms*1000);
    }
    if(native) for(auto e:events) ck(hipEventDestroy(e),"destroy event");
    ck(cudaStreamDestroy(s),"destroy"); puts("SEQUENCE PASS"); return 0;
} catch(const std::exception& e){puts(e.what());return 1;}
