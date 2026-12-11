#pragma once
namespace strata::kernels {
void down5_probe_stage(bool, int, const int32_t*, int, const int32_t*, const uint8_t*,
                       const unsigned long long*, size_t, const void*, void*, float*, uint32_t*, void*);
}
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
static_assert(sizeof(Bank5)==552*2048);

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

__global__ void __launch_bounds__(256) down5_kernel(const Bank5* banks,const int32_t* ids,
        const uint8_t* const* resolved,const unsigned* hidden,float* parts) {
    const int entry=blockIdx.y, lane=threadIdx.x&15, i=blockIdx.x*256+threadIdx.x;
    if(!resolved[entry]) return;
    const auto& bank=banks[ids[entry]];
    const unsigned* x=hidden+entry*144+(lane/4)*18;
    const int pair=(i/16)*8+lane/4;
    const float lo=partial5(bank.words[0][i],bank.sm[pair],bank.dm[2*(i/16)],x);
    const float hi=partial5(bank.words[1][i],bank.sm[pair+4],bank.dm[2*(i/16)+1],x+72);
    float y=lo+hi; // original XOR 16
#pragma unroll
    for(int delta=8;delta;delta>>=1) y+=__shfl_xor_sync(0xffffffff,y,delta,16);
    if(!lane) parts[entry*2048+i/16]=y;
}

template<class T> T read5(const uint8_t* p) { T v; std::memcpy(&v,p,sizeof v); return v; }
struct Raw5 {
    const uint8_t* block;
    int g;
    unsigned sc, mn;
    Raw5(const Weights& w,int e,int i):block(w.blobs.data()+e*w.layout.bytes+w.layout.down_off+176*(i/8)),g(i%8) {
        const auto* s=block+4;
        sc=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
        mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
    }
    int code(int k) const {
        return ((block[48+32*(g/2)+k]>>(4*(g%2)))&15) | (((block[16+k]>>g)&1)<<4);
    }
};

void pack5(const Weights& w,Buffer& packed,int layer,bool upload) {
    need(w.layout.d_type==13 && w.layout.bytes-w.layout.down_off==176*4096,"Q5_K extent");
    std::vector<Bank5> banks(256);
    for(int e=0;e<256;++e) for(int p=0;p<2048*8;++p) {
        auto& b=banks[e];
        Raw5 a(w,e,2*p), c(w,e,2*p+1);
        b.sm[p]=a.sc|(c.sc<<8)|(a.mn<<16)|(c.mn<<24);
        if(!(p%4)) b.dm[p/4]=read5<unsigned>(a.block);
        for(int col=0;col<4;++col) {
            auto word=[&](const Raw5& r,int k) {
                unsigned v=0;
                for(int j=0;j<4;++j) v|=unsigned(r.code(4*col+k+j))<<(8*j);
                return v;
            };
            b.words[(p/4)%2][16*(p/8)+4*(p%4)+col]=make_uint4(word(a,0),word(a,16),word(c,0),word(c,16));
        }
    }
    // Walk the consumer's addressing independently, reconstruct all GGUF
    // metadata (including the top two scale bits) and compare every code.
    for(int e=0;e<256;++e) for(int block=0;block<4096;++block) {
        uint8_t bytes[12]={};
        for(int g=0;g<8;++g) {
            unsigned sm=banks[e].sm[4*block+g/2]>>(8*(g%2));
            unsigned sc=sm&255, mn=(sm>>16)&255;
            if(g<4) { bytes[g]=sc; bytes[g+4]=mn; }
            else {
                bytes[g-4]|=(sc>>4)<<6;
                bytes[g]|=(mn>>4)<<6;
                bytes[g+4]=(sc&15)|(mn<<4);
            }
        }
        if(std::memcmp(bytes,Raw5(w,e,8*block).block+4,12)) fail("Q5 scale roundtrip");
    }
    for(int e=0;e<256;++e) for(int i=0;i<groups5;++i) for(int h=0;h<2;++h) {
        const auto& b=banks[e];
        const auto v=b.words[h][i];
        const int p=i/16*8+(i%16)/4+4*h;
        const unsigned sm=b.sm[p];
        for(int j=0;j<2;++j) {
            Raw5 r(w,e,2*p+j);
            if(b.dm[2*(i/16)+h]!=read5<unsigned>(r.block) || ((sm>>(8*j))&255)!=r.sc ||
               ((sm>>(16+8*j))&255)!=r.mn) fail("Q5 metadata roundtrip");
            for(int k=0;k<8;++k) {
                const unsigned word=k<4?(j?v.z:v.x):(j?v.w:v.y);
                if(int8_t(word>>(8*(k%4)))!=r.code(4*(i%4)+16*(k/4)+k%4)) fail("Q5 code roundtrip");
            }
        }
    }
    std::printf(R"({"kind":"down5_pack","layer":%d,"codes_exact":268435456,"metadata_exact":true,"bytes":%zu})" "\n",layer,sizeof(Bank5));
    if(upload) { packed.init(0,banks.size()*sizeof(Bank5)); packed.put(banks); }
}
}
namespace {
void down5_pair(const Weights& w,const Frame& f,Buffer& bank,Buffer& packed,int cycles) {
    Shared in(f,0);
    const int entries=f.t*8;
    const size_t hq=3*entries*512*4;
    auto s=in.stream;
    Buffer resident,offsets,error,scratch,parts,out;
    std::vector<int32_t> slots(256);
    std::vector<unsigned long long> off(256);
    for(int i=0;i<256;++i) { slots[i]=255-i; off[255-i]=i*w.layout.bytes; }
    resident.init(0,1024); resident.put(slots);
    offsets.init(0,2048); offsets.put(off);
    error.init(0,4); ck(cudaMemset(error.data,0,4),"clear error");
    scratch.init(0,K::native_expert_scratch_bytes(entries,512));
    parts.init(0,entries*N*4); out.init(0,f.output.size()*4);
    ck(cudaDeviceSynchronize(),"fixture upload");
    auto stage=[&](bool gu) {
        K::down5_probe_stage(gu,w.layout.gu_type,in.ids.as<int32_t>(),entries,resident.as<int32_t>(),bank.data,
            offsets.as<unsigned long long>(),w.layout.bytes,in.q.data,scratch.data,parts.as<float>(),error.as<uint32_t>(),s);
    };
    auto down=[&] {
        down5_kernel<<<dim3(groups5/256,entries),256,0,s>>>(packed.as<Bank5>(),in.ids.as<int32_t>(),
            scratch.as<const uint8_t*>(),reinterpret_cast<const unsigned*>(scratch.data+hq),parts.as<float>());
        ck(cudaGetLastError(),"Down5");
    };
    Graph a,b,da,db;
    a.make(0,s,[&] {
        in.quantize();
        K::native_qwen4_direct512(w.layout.gu_type,in.ids.as<int32_t>(),f.t,resident.as<int32_t>(),256,bank.data,
            offsets.as<unsigned long long>(),w.layout.bytes,in.q.data,scratch.data,parts.as<float>(),error.as<uint32_t>(),s);
        in.combine(parts,out);
    });
    b.make(0,s,[&] { in.quantize(); stage(true); down(); in.combine(parts,out); });
    da.make(0,s,[&] { stage(false); }); db.make(0,s,down);
    auto run=[&](Graph& graph) {
        ck(cudaEventRecord(in.begin,s),"begin"); ck(cudaGraphLaunch(graph.exec,s),"launch");
        ck(cudaEventRecord(in.end,s),"end"); ck(cudaStreamSynchronize(s),"join");
        float ms; ck(cudaEventElapsedTime(&ms,in.begin,in.end),"elapsed"); return double(ms)*1000;
    };
    run(a); require_exact(out,f.output,"R6 capture");
    auto hidden=scratch.get(), ref=parts.get();
    for(auto* buf:{&parts,&scratch,&out}) ck(cudaMemsetAsync(buf->data,255,buf->bytes,s),"poison");
    run(b); auto candidate=scratch.get(), trial=parts.get(), result=out.get();
    need(!std::memcmp(hidden.data()+hq,candidate.data()+hq,entries*576),"GU hidden mismatch");
    run(da); exact(ref,parts.get(),"R6 Down"); run(db); exact(trial,parts.get(),"W5 Down");
    exact(ref,trial,"R6 vs exact Down");
    require_exact(out,f.output,"exact Down combine");
    auto abba=[&](Graph& x,Graph& y) {
        std::array<std::vector<double>,2> us;
        for(int i=-3;i<cycles;++i) for(int arm:{0,1,1,0}) {
            double t=run(arm?y:x); if(i>=0) us[arm].push_back(t);
        }
        return us;
    };
    auto full=abba(a,b), isolated=abba(da,db);
    run(b); exact(trial,parts.get(),"W5 repeat"); exact(result,out.get(),"combine repeat");
    need(error.get()==std::vector<uint8_t>(4),"route error"); in.integrity();
    for(auto* buf:{&resident,&offsets,&bank,&packed,&parts,&scratch,&out,&error}) buf->check();
    std::printf(R"({"kind":"down5","layer":%d,"T":%d,"exact":true)",f.layer,f.t);
    auto emit=[](const char* key,const std::vector<double>& v) {
        std::printf(",\"%s\":[",key);
        for(size_t i=0;i<v.size();++i) std::printf("%s%.6f",i?",":"",v[i]);
        std::printf("]");
    };
    emit("r6_full_us",full[0]); emit("w5_full_us",full[1]);
    emit("r6_down_us",isolated[0]); emit("w5_down_us",isolated[1]); std::puts("}");
}
}
