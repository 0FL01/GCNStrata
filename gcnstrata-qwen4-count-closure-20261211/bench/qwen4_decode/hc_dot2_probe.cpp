// Explicit new HC arithmetic: actual retained BF16 frames, independent FP64
// dots, prefix/prefill/Q8 images, changing graph payloads and ABBA component time.
// Reuse the unchanged actual-frame parser, guarded allocation and BF16 baseline.
#define main hc_narrow_baseline_entry_unused
#include "hc_narrow_probe.cpp"
#undef main
#include "strata/core/qwen4_hc_dot2_policy.hpp"
#include "strata/kernels/qwen4_hc_dot2.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "hc_dot2_half_reference.hpp"

namespace HC2 = strata::core::qwen4_hc_dot2;
namespace {
float fp32(uint32_t bits) { float x;std::memcpy(&x,&bits,4);return x; }
float round16(float x) { return K::f32_from_f16(K::f16_from_f32(x)); }
struct Error {
    double e2=0,r2=0,a2=0,dot=0,max_abs=0;size_t n=0;
    void add(double a,double r) {
        if(!std::isfinite(a)||!std::isfinite(r))fail("HC DOT2 nonfinite numerical value");
        e2+=(a-r)*(a-r);r2+=r*r;a2+=a*a;dot+=a*r;max_abs=std::max(max_abs,std::abs(a-r));++n;
    }
    void report(const char* role,const Frame& f,bool independent)const {
        if(!n||r2==0)fail("HC DOT2 degenerate error reference");
        const double nr=std::sqrt(e2/r2),mr=max_abs/std::sqrt(r2/n),cos=a2?dot/std::sqrt(a2*r2):0;
        std::printf("{\"kind\":\"numerical_error\",\"layer\":%d,\"half\":%d,\"window\":%lld,\"role\":\"%s\",\"independent_fp64\":%s,\"nrmse\":%.12g,\"max_abs_over_rms\":%.12g,\"cosine\":%.12g,\"max_abs\":%.12g,\"words\":%zu}\n",f.layer(),f.half(),(long long)f.h[10],role,independent?"true":"false",nr,mr,cos,max_abs,n);
        // Arithmetic oracle only, not a language/task-quality tolerance.
        if(independent&&(nr>0.001||mr>0.01))fail(std::string("HC DOT2 independent arithmetic oracle: ")+role);
    }
};
struct HalfWeights {
    std::vector<uint16_t> hd,hu,hi;
    Buffer down,up,inject;
    static std::vector<uint16_t> convert(const std::vector<uint16_t>& src,const char* role) {
        std::vector<uint16_t> dst(src.size());size_t rounded=0,underflow=0;
        for(size_t i=0;i<src.size();++i) {
            bool changed=false;if(!HC2::convert(src[i],dst[i],changed))fail("HC DOT2 weight overflow/nonfinite");
            rounded+=changed;underflow+=((src[i]&0x7fff)!=0&&(dst[i]&0x7fff)==0);
        }
        std::printf("{\"kind\":\"hc_fp16_conversion\",\"role\":\"%s\",\"words\":%zu,\"rounded\":%zu,\"underflow_to_zero\":%zu}\n",role,src.size(),rounded,underflow);
        return dst;
    }
    explicit HalfWeights(const Weights& w):hd(convert(w.hd,"down")),hu(convert(w.hu,"up")),hi(convert(w.hi,"inject")),down(hd.size()*2),up(hu.size()*2),inject(hi.size()*2) {
        down.put(hd.data(),down.bytes);up.put(hu.data(),up.bytes);inject.put(hi.data(),inject.bytes);
    }
    void check()const {down.equals(hd.data(),down.bytes,"FP16 down");up.equals(hu.data(),up.bytes,"FP16 up");inject.equals(hi.data(),inject.bytes,"FP16 inject");}
};
// Snapshot keeps original row indices; the actual canonical FP32 residual is
// shared with the old target. Only lo/inject/mixed change arithmetic here.
using Snapshot=std::array<std::vector<uint32_t>,4>;
enum NewPart { NEW_LO,NEW_RS,NEW_IO,NEW_MIX };
struct Extra {
    Buffer after{TM*D*4},bf{TM*N*2},fp{TM*N*2},q{TM*N/32*36},qref{TM*N/32*36};
    void upload(const Frame& f) {const auto a=padded(f.values[AFTER],TM*D);after.put(a.data(),after.bytes);}
};
struct DotChain : Chain {
    int mode; // 0=window, 1=materialized contiguous prefill, 2=window fused Q8 image
    int flow; // -1 retained entry; 0 same entry with phase API; 1 pack once
    std::vector<std::unique_ptr<HalfWeights>>& halves;
    std::vector<std::unique_ptr<Extra>> extra;
    DotChain(int width,int access,const Frames& frames,std::vector<std::unique_ptr<Weights>>& w,
             std::vector<std::unique_ptr<HalfWeights>>& h,int dataflow=-1):Chain(width,-1,frames,w),mode(access),flow(dataflow),halves(h) {
        for(const auto& f:frames){extra.push_back(std::make_unique<Extra>());extra.back()->upload(*f);}
    }
    ~DotChain(){if(stream)(void)cudaStreamSynchronize(stream);}
    void upload(const Frames& frames) {Chain::upload(frames);for(size_t i=0;i<frames.size();++i)extra[i]->upload(*frames[i]);}
    void reset() {
        Chain::reset();
        for(size_t i=0;i<states.size();++i){auto& x=*extra[i];if(mode==1)ck(cudaMemcpyAsync(states[i]->r.data,x.after.data,x.after.bytes,cudaMemcpyDeviceToDevice,stream),"materialize prefill R outside timing");
            for(auto* b:{&x.bf,&x.fp,&x.q,&x.qref})ck(cudaMemsetAsync(b->data,Poison,b->bytes,stream),"poison HC images");}
    }
    void launch(int phase=-1) {
        for(size_t i=0;i<states.size();++i){auto& s=*states[i];auto& h=*halves[i];auto& x=*extra[i];
            std::array<K::FusedGrArgs,TM> a{};
            for(int row=0;row<t;++row){auto& z=a[row];z.R=s.r.as<float>()+size_t(row)*D;z.R_out=s.r.as<float>()+size_t(row)*D;
                z.apply=mode==1?false:(s.frame->h[14]>>row)&1;z.bo_prev=s.bo.as<float>()+size_t(row)*N;z.inj_prev=s.ip.as<float>()+size_t(row)*H;
                z.w_norm=s.w.norm.as<float>();z.w_down=h.down.as<uint16_t>();z.w_up=h.up.as<uint16_t>();z.w_inject=h.inject.as<uint16_t>();
                z.eps=fp32(uint32_t(s.frame->h[16]));z.lo=s.lo.as<float>()+size_t(row)*L;z.rs=s.rs.as<float>()+size_t(row)*H;
                z.inject_out=s.io.as<float>()+size_t(row)*H;z.mixed=s.mixed.as<float>()+size_t(row)*N;
                if(mode==2)z.q8_mixed=x.q.data+size_t(row)*N/32*36;
            }
            if(flow>=0){
                if(mode==1)K::qwen4_hc_dot2_probe_batch(a[0],t,x.bf.as<uint16_t>(),x.fp.as<uint16_t>(),s.xn.data,s.xn.bytes,flow,phase,stream);
                else K::qwen4_hc_dot2_probe_multi(a.data(),t,s.xn.data,s.xn.bytes,flow,phase,stream);
            }else if(mode==1)K::qwen4_hc_dot2_read_batch(a[0],t,x.bf.as<uint16_t>(),x.fp.as<uint16_t>(),stream);
            else if(K::qwen4_hc_dot2_read_multi(a.data(),t,stream)!=(mode==2))fail("HC DOT2 image dispatch");
        }
        ck(cudaGetLastError(),"launch HC DOT2 chain");
    }
    void eager(){reset();launch();ck(cudaStreamSynchronize(stream),"complete HC DOT2 eager");}
    void capture(){ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"begin HC DOT2 graph");launch();ck(cudaStreamEndCapture(stream,&graph),"end HC DOT2 graph");ck(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0),"instantiate HC DOT2 graph");ck(cudaGraphUpload(exec,stream),"upload HC DOT2 graph");ck(cudaStreamSynchronize(stream),"complete HC DOT2 graph upload");}
    double replay(){reset();ck(cudaEventRecord(begin,stream),"HC DOT2 begin");ck(cudaGraphLaunch(exec,stream),"replay HC DOT2 graph");ck(cudaEventRecord(end,stream),"HC DOT2 end");ck(cudaEventSynchronize(end),"complete HC DOT2 replay");float ms=0;ck(cudaEventElapsedTime(&ms,begin,end),"HC DOT2 elapsed");return double(ms)*1000;}
    std::vector<Snapshot> verify(const std::vector<Snapshot>* canonical=nullptr) {
        std::vector<Snapshot> out(states.size());
        for(size_t i=0;i<states.size();++i){auto& s=*states[i];auto& e=*extra[i];const auto& f=*s.frame;
            auto rr=padded(f.values[mode==1?AFTER:R],TM*D);std::copy_n(f.values[AFTER].begin(),size_t(t)*D,rr.begin());compare(s.r.words(),rr,"new arithmetic unchanged canonical R");
            auto rs=std::vector<uint32_t>(TM*H,PoisonWord);std::copy_n(f.values[RS].begin(),size_t(t)*H,rs.begin());compare(s.rs.words(),rs,"new arithmetic unchanged F32 RMS");
            const std::array<Buffer*,4> buffers={&s.lo,&s.rs,&s.io,&s.mixed};const int widths[4]={L,H,H,N};
            for(int p=0;p<4;++p){auto words=buffers[p]->words();for(size_t j=0;j<words.size();++j){if(j>=size_t(t)*widths[p]){if(words[j]!=PoisonWord)fail("HC DOT2 inactive output changed");}else if(!std::isfinite(fp32(words[j])))fail("HC DOT2 nonfinite output");}
                out[i][p].assign(words.begin(),words.begin()+size_t(t)*widths[p]);
                if(canonical){std::vector<uint32_t> expected((*canonical)[i][p].begin(),(*canonical)[i][p].begin()+size_t(t)*widths[p]);compare(out[i][p],expected,"HC DOT2 original-row prefix/batch/image arithmetic");}}
            if(mode==1){std::vector<uint16_t> bf(TM*N,uint16_t(0xa7a7)),fp=bf;
                for(int j=0;j<t*N;++j){const float v=fp32(out[i][NEW_MIX][j]);bf[j]=K::bf16_from_f32(v);fp[j]=K::f16_from_f32(v);}
                e.bf.equals(bf.data(),bf.size()*2,"prefill BF16 image");e.fp.equals(fp.data(),fp.size()*2,"prefill FP16 image");}
            if(mode==2){K::quantize_q8_1_rows(s.mixed.as<float>(),t,N,e.qref.data,stream);ck(cudaStreamSynchronize(stream),"Q8 reference image join");const auto q=e.q.get(),ref=e.qref.get();if(q!=ref)fail("HC DOT2 fused Q8 image differs native quantizer");}
            const auto original=padded(f.values[R],TM*D),bo=padded(f.values[BO],TM*N),ip=padded(f.values[IP],TM*H);
            compare(s.original.words(),original,"immutable original R");compare(s.bo.words(),bo,"immutable BO");compare(s.ip.words(),ip,"immutable pending injection");
            for(auto* b:{&s.original,&s.r,&s.bo,&s.ip,&s.lo,&s.rs,&s.io,&s.mixed,&s.xn,&e.after,&e.bf,&e.fp,&e.q,&e.qref})b->guard();
        }
        std::printf("{\"kind\":\"new_target_parity\",\"T\":%d,\"mode\":%d,\"window\":%lld,\"exact_canonical_R_RMS\":true,\"prefix_reference\":%s,\"guards\":true}\n",t,mode,(long long)states[0]->frame->h[10],canonical?"true":"false");return out;
    }
};

void fp64_reference(const Frame& f,const HalfWeights& w,const Snapshot& got) {
    std::vector<float> wd(w.hd.size()),wu(w.hu.size()),wi(w.hi.size());
    for(size_t i=0;i<wd.size();++i)wd[i]=K::f32_from_f16(w.hd[i]);
    for(size_t i=0;i<wu.size();++i)wu[i]=K::f32_from_f16(w.hu[i]);
    for(size_t i=0;i<wi.size();++i)wi[i]=K::f32_from_f16(w.hi[i]);
    Error lo,io,mix,old_lo,old_io,old_mix;
    for(int row=0;row<f.t();++row) {
        std::vector<float> normalized(D),x(D),low(L),low16(L);
        for(int i=0;i<D;++i) {
            normalized[i]=(fp32(f.values[AFTER][size_t(row)*D+i])*fp32(f.values[NORM][i]))*fp32(f.values[RS][size_t(row)*H+i/N]);
            x[i]=K::f32_from_f16(hc_dot2_reference::normalized_half(
                fp32(f.values[AFTER][size_t(row)*D+i]),fp32(f.values[NORM][i]),
                fp32(f.values[RS][size_t(row)*H+i/N])));
            if(!std::isfinite(x[i]))fail("FP16 activation overflow");
        }
        // Full scalar FP64 reductions, no GPU lane/chunk/tree implementation.
        for(int o=0;o<L;++o) {
            double acc=0;for(int j=0;j<D;++j)acc+=double(wd[size_t(o)*D+j])*x[j];
            const double v=acc/H;low[o]=float(v/(1.0+std::exp(-v)));low16[o]=round16(low[o]);
            const size_t at=size_t(row)*L+o;lo.add(fp32(got[NEW_LO][at]),low[o]);old_lo.add(fp32(got[NEW_LO][at]),fp32(f.values[LO][at]));
        }
        for(int o=0;o<H;++o) {
            double acc=0;for(int j=0;j<D;++j)acc+=double(wi[size_t(o)*D+j])*x[j];
            const size_t at=size_t(row)*H+o;io.add(fp32(got[NEW_IO][at]),acc);old_io.add(fp32(got[NEW_IO][at]),fp32(f.values[IO][at]));
        }
        std::vector<double> sum(N,0.0);
        for(int o=0;o<D;++o) {
            double acc=0;for(int j=0;j<L;++j)acc+=double(wu[size_t(o)*L+j])*low16[j];
            sum[o%N]+=double(normalized[o])/(1.0+std::exp(-acc));
        }
        for(int o=0;o<N;++o){const size_t at=size_t(row)*N+o;mix.add(fp32(got[NEW_MIX][at]),sum[o]/H);old_mix.add(fp32(got[NEW_MIX][at]),fp32(f.values[MIX][at]));}
    }
    lo.report("new_lo_vs_fp64",f,true);io.report("new_inject_vs_fp64",f,true);mix.report("new_mixed_vs_fp64",f,true);
    old_lo.report("new_lo_vs_original_bf16",f,false);old_io.report("new_inject_vs_original_bf16",f,false);old_mix.report("new_mixed_vs_original_bf16",f,false);
}
void paired_inputs(const Frames& a,const Frames& b) {
    if(a.size()!=b.size()||a[0]->t()!=TM||b[0]->t()!=TM||a[0]->h[10]==b[0]->h[10]||a[0]->h[11]==b[0]->h[11])fail("two distinct actual T8 windows required");
    bool changed=false;
    for(size_t i=0;i<a.size();++i){const auto& x=*a[i];const auto& y=*b[i];
        if(x.layer()!=y.layer()||x.half()!=y.half()||x.h[14]!=y.h[14]||x.h[15]!=1||y.h[15]!=1||x.h[16]!=y.h[16]||x.values[NORM]!=y.values[NORM])fail("actual pair changes graph-bound arguments");
        changed|=!std::equal(x.values[R].begin(),x.values[R].begin()+D,y.values[R].begin());
    }
    if(!changed)fail("actual first-row inputs must change");
}
} // namespace

#ifndef HC_DOT2_SHARED_IMPLEMENTATION
int main(int argc,char** argv) try {
    setvbuf(stdout,nullptr,_IONBF,0);
    if(argc!=6&&argc!=7)fail("usage: hc_dot2_probe PACK FIRST_LIST SECOND_LIST DEVICE REPEATS [WIDTHS_CSV]");
    const int device=number(argv[4],0,3),repeats=number(argv[5],1,100);
    std::vector<int> widths;std::string selected;std::istringstream input(argc==7?argv[6]:"1,2,3,4,5,6,7,8");
    while(std::getline(input,selected,',')){const int t=number(selected.c_str(),1,8);if(std::find(widths.begin(),widths.end(),t)!=widths.end())fail("duplicate width");widths.push_back(t);}
    if(widths.empty()||(argc==7&&std::string(argv[6]).back()==','))fail("empty widths");
    for(const char* key:{"STRATA_GR_V3","STRATA_GR_SPLIT","STRATA_Q4_HC_CHUNK4","STRATA_Q4_HC_DIRECT","STRATA_HC_PERSIST","STRATA_HC_Q8","STRATA_QFUSE"}){const char* v=std::getenv(key);if(v&&std::strcmp(v,"0"))fail(std::string("unqualified HC override ")+key);}
    const auto first=load_list(argv[2]),second=load_list(argv[3]);paired_inputs(first,second);
    ck(cudaSetDevice(device),"select HC DOT2 device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,device),"HC DOT2 properties");
    if(std::string(prop.gcnArchName).rfind("gfx906",0)||prop.warpSize!=64)fail("gfx906 wave64 required");
    K::fused_gr_check();K::fused_gr_set_fast(1);ck(cudaGetLastError(),"checked native HC baseline");
    Pack pack(argv[1]);std::vector<std::unique_ptr<Weights>> weights;std::vector<std::unique_ptr<HalfWeights>> half;
    for(const auto& f:first){weights.push_back(std::make_unique<Weights>(pack,*f));half.push_back(std::make_unique<HalfWeights>(*weights.back()));}
    // Validate the captured original target, then freeze independent new-target
    // canonical snapshots for each real window before testing any prefixes.
    Chain original8(TM,0,first,weights);original8.eager();(void)original8.verify();
    original8.upload(second);original8.eager();(void)original8.verify();
    DotChain canonical(TM,0,first,weights,half);canonical.eager();const auto a=canonical.verify();
    for(size_t i=0;i<first.size();++i)fp64_reference(*first[i],*half[i],a[i]);
    canonical.upload(second);canonical.eager();const auto b=canonical.verify();
    for(size_t i=0;i<second.size();++i)fp64_reference(*second[i],*half[i],b[i]);
    std::printf("{\"kind\":\"scope\",\"new_math\":\"%s\",\"actual_HC_reads\":%zu,\"captured_width\":8,\"new_numerical_target\":true,\"independent_fp64\":true,\"prefixes_are_actual_width_trajectories\":false,\"full_model_gain_claim\":false}\n",HC2::kMathIdentity,first.size());
    for(int t:widths) {
        Chain baseline(t,0,first,weights);baseline.eager();const auto old=baseline.verify();baseline.capture();(void)baseline.replay();(void)baseline.verify(&old);
        for(int mode=0;mode<3;++mode) {
            DotChain candidate(t,mode,first,weights,half);candidate.eager();(void)candidate.verify(&a);candidate.capture();(void)candidate.replay();(void)candidate.verify(&a);
            candidate.upload(second);(void)candidate.replay();(void)candidate.verify(&b);
            candidate.upload(first);(void)candidate.replay();(void)candidate.verify(&a);
            std::printf("{\"kind\":\"new_graph_A_B_A\",\"T\":%d,\"mode\":%d,\"same_allocations_and_graph\":true,\"PASS\":true}\n",t,mode);
            if(mode!=0)continue;
            for(int w=0;w<3;++w){(void)baseline.replay();(void)candidate.replay();}
            std::array<std::vector<double>,2> medians;
            for(int round=0;round<4;++round){const bool candidate_first=round==1||round==2;for(int arm=0;arm<2;++arm){const bool is_new=(arm==0)==candidate_first;
                std::vector<double> times;for(int r=0;r<repeats;++r)times.push_back(is_new?candidate.replay():baseline.replay());const double us=median(times);medians[is_new].push_back(us);
                std::printf("{\"kind\":\"component_time\",\"T\":%d,\"round\":%d,\"new_target\":%s,\"first\":%s,\"repeats\":%d,\"chain_us\":%.9f,\"per_HC_us\":%.9f,\"min_us\":%.9f,\"max_us\":%.9f}\n",t,round,is_new?"true":"false",arm==0?"true":"false",repeats,us,us/first.size(),*std::min_element(times.begin(),times.end()),*std::max_element(times.begin(),times.end()));
            }}
            (void)baseline.verify(&old);(void)candidate.verify(&a);const double old_us=median(medians[0]),new_us=median(medians[1]);
            std::printf("{\"kind\":\"component_summary\",\"T\":%d,\"old_chain_us\":%.9f,\"new_chain_us\":%.9f,\"saved_chain_us\":%.9f,\"speedup\":%.9f,\"actual_HC_reads\":%zu,\"reset_outside_timing\":true,\"no_model_TG_claim\":true}\n",t,old_us,new_us,old_us-new_us,old_us/new_us,first.size());
        }
    }
    for(size_t i=0;i<weights.size();++i){weights[i]->check();half[i]->check();}
    std::printf("{\"status\":\"PASS_HC_DOT2_COMPONENT\",\"checked_words\":%zu,\"canonical_F32_R_and_RMS\":true,\"actual_original_capture_exact\":true,\"new_target_prefix_prefill_q8_images\":true,\"changed_graph_payloads\":true,\"model_quality_qualified\":false}\n",compared_words);return 0;
}catch(const std::exception& e){std::fprintf(stderr,"hc_dot2_probe: %s\n",e.what());return 1;}
#endif
