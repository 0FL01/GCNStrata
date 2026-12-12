#pragma once
namespace {
template<class T> T read4(const uint8_t* p) { T v; std::memcpy(&v,p,sizeof v); return v; }
struct Bank4 { unsigned sm[8192*4]; };
static_assert(sizeof(Bank4)==K::kGu4Bytes);

// Independent host decoder and inverse for every original scale/min bit.
void pack4(const Weights& w,Buffer& bank,Buffer& packed,Buffer& sources,int layer,bool upload,std::vector<Bank4>& banks) {
    need(w.layout.gu_type==12 && w.layout.down_off==144*8192,"Q4_K extent");
    banks.resize(256);
    for(int e=0;e<256;++e) for(int b=0;b<8192;++b) {
        const auto* s=w.blobs.data()+e*w.layout.bytes+b*144+4;
        auto* sm=banks[e].sm+4*b;
        for(int g=0;g<8;++g) {
            unsigned sc=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
            unsigned mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
            sm[g/2]|=(sc|(mn<<16))<<(8*(g%2));
        }
        uint8_t bytes[12]={};
        for(int g=0;g<8;++g) {
            unsigned word=sm[g/2]>>(8*(g%2)), sc=word&255, mn=(word>>16)&255;
            if(g<4) { bytes[g]=sc; bytes[g+4]=mn; }
            else {
                bytes[g-4]|=(sc>>4)<<6;
                bytes[g]|=(mn>>4)<<6;
                bytes[g+4]=(sc&15)|(mn<<4);
            }
        }
        if(std::memcmp(bytes,s,12)) fail("Q4 metadata roundtrip");
    }
    std::printf(R"({"kind":"gu4_pack","layer":%d,"metadata_exact":true,"bytes":%zu})" "\n",layer,sizeof(Bank4));
    if(!upload) return;
    Buffer resident,offsets,error;
    std::vector<int32_t> slots(256);
    std::vector<unsigned long long> off(2560);
    for(int i=0;i<256;++i) { slots[i]=255-i; off[255-i]=i*w.layout.bytes; }
    resident.init(0,1024); resident.put(slots);
    offsets.init(0,off.size()*8); offsets.put(off);
    sources.init(0,256*sizeof(const uint8_t*));
    packed.init(0,banks.size()*sizeof(Bank4));
    error.init(0,4);
    auto pack=[&] {
        ck(cudaMemset(error.data,0,4),"clear pack status");
        need(K::qwen4_gu4_pack(resident.as<int32_t>(),bank.data,offsets.as<unsigned long long>(),
            packed.data,sources.as<const uint8_t*>(),error.as<uint32_t>(),nullptr),"pack launch");
        ck(cudaDeviceSynchronize(),"pack sync");
        return error.get()==std::vector<uint8_t>(4);
    };
    for(int bad:{-1,2560}) {
        auto corrupt=slots; corrupt[0]=bad; resident.put(corrupt);
        need(!pack(),"pack accepted corrupt slot");
    }
    resident.put(slots);
    need(pack(),"valid pack rejected");
    need(!std::memcmp(packed.get().data(),banks.data(),packed.bytes),"device pack vs host oracle");
    for(auto* buf:{&resident,&offsets,&error,&sources,&packed}) buf->check();
    std::puts(R"({"kind":"guexact_pack","gpu_exact":true,"invalid_slots":true})");
}
}
namespace {
// Host-only integer oracle. Compare centered scalar GGUF against the
// consumer's lane addressing on actual routed inputs, before float scaling.
void gu4_terms(const Weights& w,const Frame& f,const std::vector<Bank4>& banks) {
    for(int t=0;t<f.t;++t) {
        int x[2048];
        for(int g=0;g<64;++g) {
            const float* v=f.x.data()+2048*t+32*g;
            float a=0;
            for(int i=0;i<32;++i) a=std::max(a,std::abs(v[i]));
            float d=std::min(a/127.f,65504.f);
            for(int i=0;i<32;++i) x[32*g+i]=a?int(std::clamp(std::round(v[i]/d),-127.f,127.f)):0;
        }
        for(int route=0;route<8;++route) {
            const int e=f.ids[8*t+route];
            const auto* base=w.blobs.data()+e*w.layout.bytes;
            for(int row=0;row<1024;++row) for(int lane=0;lane<32;++lane) for(int k=0;k<4;++k) {
                int b=row*8+2*k+lane/16, pair=lane/4%4;
                const unsigned sm=banks[e].sm[4*b+pair];
                const auto* q=base+144*b+16+32*pair+4*(lane%4);
                for(int j=0;j<2;++j) {
                    const int g=16*k+2*(lane/4)+j;
                    const auto* s=base+144*(8*row+g/8)+4;
                    const int h=g%8;
                    int sc=h<4?s[h]&63:(s[h+4]&15)+16*(s[h-4]/64);
                    int mn=h<4?s[h+4]&63:s[h+4]/16+16*(s[h]/64);
                    int dot=0,sum=0,center=0;
                    for(int i=0;i<8;++i) {
                        int off=16*(i/4)+i%4, col=4*(lane%4)+off;
                        int v=x[g*32+col];
                        int raw=(s[12+32*(h/2)+col]>>(4*(h%2)))&15;
                        center+=(raw-8)*v;
                        dot+=int((q[off]>>(4*j))&15)*v;
                        sum+=v;
                    }
                    if((center+8*sum)*sc!=dot*int((sm>>(8*j))&255) || mn*sum!=sum*int((sm>>(16+8*j))&255))
                        fail("GU integer lane terms");
                }
            }
        }
    }
    std::printf(R"({"kind":"gu4_terms","layer":%d,"T":%d,"slice_pairs":%d,"integer_exact":true})" "\n",
                f.layer,f.t,f.t*8*1024*32*4*2);
}

void gu4_pair(const Weights& w,const Frame& f,Buffer& bank,Buffer& packed,Buffer& sources,int cycles) {
    Shared in(f,0);
    const int entries=f.t*8;
    const size_t hq=3*entries*512*4;
    auto s=in.stream;
    Buffer resident,offsets,error,scratch,parts,out;
    std::vector<int32_t> slots(256);
    std::vector<unsigned long long> off(2560);
    for(int i=0;i<256;++i) { slots[i]=255-i; off[255-i]=i*w.layout.bytes; }
    resident.init(0,1024); resident.put(slots);
    offsets.init(0,off.size()*8); offsets.put(off);
    error.init(0,4); ck(cudaMemset(error.data,0,4),"clear error");
    scratch.init(0,K::native_expert_scratch_bytes(entries,512));
    parts.init(0,entries*N*4); out.init(0,f.output.size()*4);
    ck(cudaDeviceSynchronize(),"fixture upload");
    Graph a,b;
    a.make(0,s,[&] {
        in.quantize();
        K::native_qwen4_direct512(w.layout.gu_type,in.ids.as<int32_t>(),f.t,resident.as<int32_t>(),256,bank.data,
            offsets.as<unsigned long long>(),w.layout.bytes,in.q.data,scratch.data,parts.as<float>(),error.as<uint32_t>(),s);
        in.combine(parts,out);
    });
    b.make(0,s,[&] {
        in.quantize();
        K::native_qwen4_gu4(w.layout.gu_type,in.ids.as<int32_t>(),f.t,resident.as<int32_t>(),bank.data,
            offsets.as<unsigned long long>(),packed.data,sources.as<const uint8_t*>(),in.q.data,scratch.data,
            parts.as<float>(),error.as<uint32_t>(),s);
        in.combine(parts,out);
    });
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
    exact(ref,trial,"R6 vs exact GU");
    require_exact(out,f.output,"exact GU combine");
    auto abba=[&](Graph& x,Graph& y) {
        std::array<std::vector<double>,2> us;
        for(int i=-3;i<cycles;++i) for(int arm:{0,1,1,0}) {
            double t=run(arm?y:x); if(i>=0) us[arm].push_back(t);
        }
        return us;
    };
    auto full=abba(a,b);
    run(b); exact(trial,parts.get(),"exact repeat"); exact(result,out.get(),"combine repeat");
    need(error.get()==std::vector<uint8_t>(4),"route error"); in.integrity();
    // Reject invalid IDs, both out-of-range slots and a valid permutation
    // before GU reads. No stale resolved pointer or partially updated output.
    const std::vector<uint8_t> clean(4);
    auto reject=[&] {
        ck(cudaMemsetAsync(parts.data,255,parts.bytes,s),"poison routes");
        run(b);
        need(error.get()!=clean,"corrupt route accepted");
        auto tmp=scratch.get(), y=parts.get();
        need(read4<const uint8_t*>(tmp.data())==nullptr,"stale GU pointer");
        need(std::all_of(y.begin(),y.begin()+N*4,[](uint8_t v){return v==255;}),"invalid route written");
        ck(cudaMemset(error.data,0,4),"clear route error");
    };
    for(int id:{-1,256}) {
        auto bad=f.ids; bad[0]=id; in.ids.put(bad); reject();
    }
    in.ids.put(f.ids);
    for(int slot:{-1,2560,slots[(f.ids[0]+1)%256]}) {
        auto bad=slots; bad[f.ids[0]]=slot; resident.put(bad); reject();
    }
    resident.put(slots);
    run(b); exact(ref,parts.get(),"slot recovery"); exact(result,out.get(),"combine recovery");
    need(error.get()==clean,"stale route error"); in.integrity();
    for(auto* buf:{&resident,&offsets,&bank,&packed,&sources,&parts,&scratch,&out,&error}) buf->check();
    std::printf(R"({"kind":"guexact","slot_guards":true,"layer":%d,"T":%d,"exact":true)",f.layer,f.t);
    auto emit=[](const char* key,const std::vector<double>& v) {
        std::printf(",\"%s\":[",key);
        for(size_t i=0;i<v.size();++i) std::printf("%s%.6f",i?",":"",v[i]);
        std::printf("]");
    };
    emit("r6_full_us",full[0]); emit("exact_full_us",full[1]);
    std::puts("}");
}
}
