#pragma once
namespace strata::kernels {
void down5_probe_stage(bool, int, const int32_t*, int, const int32_t*, const uint8_t*,
                       const unsigned long long*, size_t, const void*, void*, float*, uint32_t*, void*);
}
namespace {
// Plane 0: first four words. Plane 1: fifth word + half2(a,b).
// Each byte column is a 40-bit stream of eight signed five-bit codes. Shift
// into bits 7:3 for signed dot4 (undo x8 after accumulation); no byte carries.
constexpr int groups5 = 2048*16;
struct Bank5 { uint4 lo[groups5]; uint2 hi[groups5]; };
static_assert(sizeof(Bank5)==24*groups5);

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
        const uint8_t* const* resolved,const unsigned* hidden,float* parts) {
    const int entry=blockIdx.y, lane=threadIdx.x&15, i=blockIdx.x*256+threadIdx.x;
    if(!resolved[entry]) return;
    const auto& bank=banks[ids[entry]];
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

template<class T> T read5(const uint8_t* p) { T v; std::memcpy(&v,p,sizeof v); return v; }
struct Raw5 {
    const uint8_t* block;
    int g;
    float a, minus;
    Raw5(const Weights& w,int e,int i):block(w.blobs.data()+e*w.layout.bytes+w.layout.down_off+176*(i/8)),g(i%8) {
        const auto* s=block+4;
        int sc=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
        int mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
        a=float(read5<_Float16>(block))*sc;
        minus=float(read5<_Float16>(block+2))*mn;
    }
    int code(int k) const {
        return ((block[48+32*(g/2)+k]>>(4*(g%2)))&15) | (((block[16+k]>>g)&1)<<4);
    }
};

void pack5(const Weights& w,Buffer& packed,int layer,bool upload) {
    need(w.layout.d_type==13 && w.layout.bytes-w.layout.down_off==176*4096,"Q5_K extent");
    std::vector<Bank5> banks(256);
    double err=0,norm=0,max_abs=0;
    for(int e=0;e<256;++e) for(int i=0;i<groups5;++i) {
        Raw5 r(w,e,i);
        const _Float16 a=r.a,b=16*r.a-r.minus;
        unsigned v[5]={};
        for(int j=0;j<4;++j) {
            uint64_t bits=0;
            for(int t=0;t<8;++t) {
                int code=r.code(t*4+j);
                bits|=uint64_t((code-16)&31)<<(5*t);
                double ref=r.a*code-r.minus, diff=float(a)*(code-16)+float(b)-ref;
                err+=diff*diff; norm+=ref*ref; max_abs=std::max(max_abs,std::abs(diff));
            }
            for(int k=0;k<5;++k) v[k]|=unsigned((bits>>(8*k))&255)<<(8*j);
        }
        auto& l=banks[e].lo[i]; l=make_uint4(v[0],v[1],v[2],v[3]);
        banks[e].hi[i]=make_uint2(v[4],__builtin_bit_cast(uint16_t,a)|(unsigned(__builtin_bit_cast(uint16_t,b))<<16));
        auto check_word=[&](int t,unsigned word) {
            for(int j=0;j<4;++j) if(int8_t(word>>(8*j))!=8*(r.code(t*4+j)-16)) fail("signed W5 roundtrip");
        };
#define D5_CHECK(j) check_word(j,unpack5<j>(l,v[4]))
        D5_CHECK(0); D5_CHECK(1); D5_CHECK(2); D5_CHECK(3);
        D5_CHECK(4); D5_CHECK(5); D5_CHECK(6); D5_CHECK(7);
#undef D5_CHECK
    }
    need(norm>0 && std::isfinite(err+norm),"nonfinite W5");
    std::printf("{\"kind\":\"down5_pack\",\"layer\":%d,\"codes_exact\":268435456,\"weight_rel_l2\":%.9g,\"max_abs\":%.9g}\n",layer,std::sqrt(err/norm),max_abs);
    if(upload) { packed.init(0,banks.size()*sizeof(Bank5)); packed.put(banks); }
}
}
namespace {
struct Diff5 {
    double err=0,norm=0,peak=0;
    void add(float value,float ref) {
        double d=double(value)-ref;
        err+=d*d; norm+=double(ref)*ref; peak=std::max(peak,std::abs(d));
    }
    double rel() const { need(norm>0 && std::isfinite(err+norm),"nonfinite Down5"); return std::sqrt(err/norm); }
};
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
    Diff5 orig,repacked,own,combined;
    for(size_t i=0;i<f.output.size();++i) combined.add(read5<float>(result.data()+4*i),f.output[i]);
    for(int e=0;e<entries;++e) for(int row=0;row<N;++row) {
        float fp=0, rounded=0;
        for(int g=0;g<16;++g) {
            Raw5 r(w,f.ids[e],row*16+g);
            auto* x=hidden.data()+hq+36*(e*16+g);
            float d=read5<_Float16>(x);
            int dot=0,sum=0;
            for(int j=0;j<32;++j) {
                int q=int8_t(x[4+j]), code=r.code(j);
                fp+=(r.a*code-r.minus)*(d*q);
                dot+=(code-16)*q; sum+=q;
            }
            rounded+=d*(float(_Float16(r.a))*dot+float(_Float16(16*r.a-r.minus))*sum);
        }
        int offset=4*(e*N+row);
        float y=read5<float>(trial.data()+offset);
        orig.add(read5<float>(ref.data()+offset),fp); repacked.add(y,fp); own.add(y,rounded);
    }
    need(own.rel()<1e-5,"W5 CPU arithmetic mismatch");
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
    std::printf(R"({"kind":"down5","layer":%d,"T":%d,"r6_fp_rel":%.9g,"w5_fp_rel":%.9g,"w5_fp_max":%.9g,"own_rel":%.9g,"combine_rel":%.9g,"combine_max":%.9g)",
        f.layer,f.t,orig.rel(),repacked.rel(),repacked.peak,own.rel(),combined.rel(),combined.peak);
    auto emit=[](const char* key,const std::vector<double>& v) {
        std::printf(",\"%s\":[",key);
        for(size_t i=0;i<v.size();++i) std::printf("%s%.6f",i?",":"",v[i]);
        std::printf("]");
    };
    emit("r6_full_us",full[0]); emit("w5_full_us",full[1]);
    emit("r6_down_us",isolated[0]); emit("w5_down_us",isolated[1]); std::puts("}");
}
}
