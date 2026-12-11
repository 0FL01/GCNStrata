// Single-device routed-chain comparator. Only the original control must
// reproduce the capture; the alternate target must reproduce its own T1.
namespace strata::kernels {
void probe_gu_dot8(const int32_t*, int, const int32_t*, const uint8_t*, const unsigned long long*,
                   const float*, void*, void*, float*, uint32_t*, void*);
}
namespace {
constexpr size_t DotGroups=1024*64, DotStride=DotGroups*20+2048*352;

std::vector<uint8_t> dot8_pack(const Weights& w) {
    need(w.layout.gu_type==12 && w.layout.d_type==13 && w.layout.up_off==512*1152 &&
         w.layout.down_off==DotGroups*18 && w.layout.bytes==DotGroups*18+2048*352,"original Q4_K/Q5_K layout");
    std::vector<uint8_t> bank(256*DotStride);
    for (int e=0;e<256;e++) {
        const auto* src=w.blobs.data()+e*w.layout.bytes;
        auto* dst=bank.data()+e*DotStride;
        for (size_t g=0;g<DotGroups;g++) {
            int j=g&7;
            const auto* block=src+(g/8)*144;
            uint8_t sc,mn;
            strata::get_scale_min_k4(j,block+4,sc,mn);
            float a=strata::fp16_to_fp32(strata::read_u16(block))*sc;
            float b=8*a-strata::fp16_to_fp32(strata::read_u16(block+2))*mn;
            const _Float16 ab[]={_Float16(a),_Float16(b)};
            if (!std::isfinite(float(ab[0])) || !std::isfinite(float(ab[1]))) fail("nonfinite affine");
            std::memcpy(dst+16*DotGroups+4*g,ab,4);
            const auto* q=block+16+32*(j/2);
            int shift=4*(j&1);
            for (int i=0;i<16;i++) {
                int lo=(q[2*i]>>shift)&15, hi=(q[2*i+1]>>shift)&15;
                dst[16*g+i]=(lo|(hi<<4))^0x88;
            }
        }
        std::memcpy(dst+20*DotGroups,src+w.layout.down_off,2048*352);
    }
    return bank;
}

struct DotBank {
    Buffer bank,offsets,resident;
    void init(const std::vector<uint8_t>& data) {
        std::vector<int32_t> slots(256);
        std::vector<unsigned long long> off(256);
        for (int i=0;i<256;i++) {slots[i]=255-i; off[255-i]=i*(data.size()/256);}
        bank.init(0,data.size()); bank.put(data);
        offsets.init(0,256*8); offsets.put(off);
        resident.init(0,256*4); resident.put(slots);
    }
    void check() {bank.check(); offsets.check(); resident.check();}
};

struct DotChain {
    Shared input;
    Buffer prepared,scratch,parts,out,error;
    int entries;
    explicit DotChain(const Frame& f):input(f,0),entries(f.t*8) {
        prepared.init(0,2560*f.t);
        scratch.init(0,K::native_expert_scratch_bytes(entries,512));
        parts.init(0,entries*N*4); out.init(0,f.t*N*4); error.init(0,4);
        ck(cudaMemset(error.data,0,4),"dot8 clear error");
        ck(cudaDeviceSynchronize(),"dot8 fixture join");
    }
    void launch(DotBank& b,bool candidate) {
        auto s=input.stream;
        auto* ids=input.ids.as<int32_t>();
        auto* slots=b.resident.as<int32_t>();
        auto* offsets=b.offsets.as<unsigned long long>();
        if (candidate) {
            K::probe_gu_dot8(ids,input.f.t,slots,b.bank.data,offsets,input.x.as<float>(),prepared.data,
                             scratch.data,parts.as<float>(),error.as<uint32_t>(),s);
        } else {
            input.quantize();
            K::native_qwen4_direct512(12,ids,input.f.t,slots,256,b.bank.data,offsets,b.bank.bytes/256,
                                      input.q.data,scratch.data,parts.as<float>(),error.as<uint32_t>(),s);
        }
        input.combine(parts,out);
    }
    double replay(Graph& g) {
        auto s=input.stream;
        ck(cudaEventRecord(input.begin,s),"dot8 start");
        ck(cudaGraphLaunch(g.exec,s),"dot8 replay");
        ck(cudaEventRecord(input.end,s),"dot8 end");
        ck(cudaStreamSynchronize(s),"dot8 join");
        float ms;
        ck(cudaEventElapsedTime(&ms,input.begin,input.end),"dot8 elapsed");
        return 1000.*ms;
    }
    void check() {
        need(error.get()==std::vector<uint8_t>(4),"dot8 route resolution");
        input.integrity();
        for(auto* b:{&prepared,&scratch,&parts,&out,&error}) b->check();
    }
};

Frame dot8_slice(const Frame& f,int t) {
    Frame one=f;
    one.t=one.h[5]=1;
    auto slice=[t](auto& dst,const auto& src,int n) {
        dst.assign(src.begin()+t*n,src.begin()+(t+1)*n);
    };
    slice(one.x,f.x,N); slice(one.ids,f.ids,8); slice(one.w,f.w,8);
    slice(one.shared,f.shared,N); slice(one.sg,f.sg,1);
    slice(one.output,f.output,N); slice(one.tokens,f.tokens,1);
    return one;
}

void dot8_pair(const Frame& f,DotBank& orig,DotBank& packed,int cycles) {
    DotChain c(f);
    Graph a,b;
    auto direct=[&]{c.launch(orig,false);};
    auto trial=[&]{c.launch(packed,true);};
    direct(); trial(); ck(cudaStreamSynchronize(c.input.stream),"dot8 eager warm");
    a.make(0,c.input.stream,direct,0); b.make(0,c.input.stream,trial,0);
    c.replay(a); require_exact(c.out,f.output,"R6 DIRECT512");
    for(auto* buf:{&c.scratch,&c.parts,&c.out,&c.prepared})
        ck(cudaMemsetAsync(buf->data,0xff,buf->bytes,c.input.stream),"dot8 poison");
    c.replay(b);
    const auto y=c.out.get(),parts=c.parts.get(),scratch=c.scratch.get(),prep=c.prepared.get();
    const auto diff=compare(c.out,f.output);
    need(!diff.nonfinite,"nonfinite dot8 output");
    double err=0,norm=0;
    for (size_t i=0;i<f.output.size();i++) {
        float v; std::memcpy(&v,y.data()+4*i,4);
        double d=double(v)-f.output[i]; err+=d*d; norm+=double(f.output[i])*f.output[i];
    }
    for (int t=0;t<f.t;t++) {
        auto row=dot8_slice(f,t);
        DotChain single(row);
        single.launch(packed,true);
        ck(cudaStreamSynchronize(single.input.stream),"dot8 T1 eager");
        single.check();
        const auto h=single.scratch.get();
        need(!std::memcmp(h.data()+3*8*512*4,scratch.data()+3*c.entries*512*4+t*8*576,8*576),"T1 Q8 hidden");
        for (auto item:{std::pair{&single.prepared,&prep},std::pair{&single.parts,&parts},std::pair{&single.out,&y}}) {
            auto v=item.first->get();
            need(!std::memcmp(v.data(),item.second->data()+t*v.size(),v.size()),"T1 prep/Down/combine");
        }
    }
    std::vector<double> base,test;
    for (int i=-2;i<cycles;i++) {
        double a0=c.replay(a),b0=c.replay(b),b1=c.replay(b),a1=c.replay(a);
        if(i>=0) {base.insert(base.end(),{a0,a1}); test.insert(test.end(),{b0,b1});}
    }
    require_exact(c.out,f.output,"R6 replay");
    c.replay(b); exact(y,c.out.get(),"dot8 output replay"); exact(parts,c.parts.get(),"dot8 Down replay");
    c.check(); orig.check(); packed.check();
    std::printf(R"({"kind":"gu_dot8","layer":%d,"T":%d,"own_t1_exact":true,"combined_error_sq":%.12g,"combined_ref_sq":%.12g,"direct_us":)",
                f.layer,f.t,err,norm);
    print_numbers(base); std::printf(",\"dot8_us\":"); print_numbers(test); std::puts("}");
}

int dot8_main(const char* gguf,const char* csv,int cycles) {
    auto paths=split(csv);
    int layer=Frame(paths.front().c_str()).layer;
    need(layer>=8 && layer<=31,"GU dot8 requires layer 8..31");
    Weights w(gguf,layer);
    auto data=dot8_pack(w);
    DotBank orig,packed;
    if (cycles) {
        ck(cudaSetDevice(0),"dot8 device"); cudaDeviceProp p{};
        ck(cudaGetDeviceProperties(&p,0),"dot8 properties");
        need(K::gfx_arch_is(p.gcnArchName,"gfx906") && p.warpSize==64,"gfx906 wave64 only");
        K::iq_set_old_kernels(false); K::native_expert_set_expdec(0);
        orig.init(w.blobs); packed.init(data);
    }
    for (const auto& path:paths) {
        Frame f(path.c_str());
        need(f.layer==layer && f.h[12]==65536,"one resident layer per run");
        std::printf(R"({"kind":"dot8_fixture","layer":%d,"T":%d,"unique":%zu,"packed_bytes":%zu,"cycles":%d})" "\n",
                    layer,f.t,std::set<int32_t>(f.ids.begin(),f.ids.end()).size(),data.size(),cycles);
        if(cycles) dot8_pair(f,orig,packed,cycles);
    }
    return 0;
}
} // namespace
