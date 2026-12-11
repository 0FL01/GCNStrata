// Same-ELF, complete Phase vs coefficient-only ablation. The retained probe
// supplies the original GGUF oracle, captured routing, graph/events and guards.
#define main retained_w4a4_g16_probe_main
#include "w4a4_g16_expert_probe.cu"
#undef main
#include "strata/kernels/qwen4_w4a4_coeff16.hpp"

namespace {
namespace H = K::coeff16;

// Own buffers at exact Phase extents. In particular the G32 capacity padding
// differs from G16 and must not hide an image indexing bug.
struct PhaseArm {
    Common& c;
    Plan& plan;
    bool g32, compact;
    static constexpr int layout=1;
    int entries,input_capacity;
    Buffer prepared,gu,h,parts,out;
    PhaseArm(Common& c,Plan& p,bool bulk,bool packed,int spare_entries=0,int spare_inputs=0)
        : c(c),plan(p),g32(bulk),compact(packed),entries(p.cap+spare_entries),input_capacity(c.f.t+spare_inputs){
        const auto image=g32?K::qwen4_w4a4_activation_bytes:K::qwen4_w4a4_g16_activation_bytes;
        prepared.init(c.dev,image(input_capacity,2048));gu.init(c.dev,size_t(entries)*1024*4);
        h.init(c.dev,image(entries,512));parts.init(c.dev,size_t(entries)*2048*4);out.init(c.dev,size_t(c.f.t)*2048*4);
    }
    K::Qwen4AffineGuOutput view(){return {gu.as<float>(),gu.as<float>()+512,1024,1};}
    std::vector<uint8_t> canonical_gu(){auto rows=gu.get();rows.resize(size_t(plan.cap)*1024*4);return rows;}
    void weight_ops(){
        const auto gu_fn=g32?(compact?H::gu_g32_bulk4:K::qwen4_w4a4_gu_grouped_bulk4):
                            (compact?H::gu_g16:K::qwen4_w4a4_g16_gu_grouped);
        const auto silu=g32?K::qwen4_w4a4_swiglu_grouped:K::qwen4_w4a4_g16_swiglu_grouped;
        const auto down=g32?(compact?H::down_g32_bulk4:K::qwen4_w4a4_down_grouped_bulk4):
                           (compact?H::down_g16:K::qwen4_w4a4_g16_down_grouped);
        need(gu_fn(plan.gp(),plan.starts(),plan.p.as<int32_t>(),plan.tok(),plan.cap_groups,entries,prepared.data,input_capacity,view(),c.stream),"Phase GU");
        need(silu(view(),plan.starts(),plan.p.as<int32_t>(),entries,h.data,c.stream),"Phase SwiGLU/A4");
        need(down(plan.gp(),plan.starts(),plan.p.as<int32_t>(),plan.dst(),plan.cap_groups,entries,h.data,parts.as<float>(),2048,c.stream),"Phase down");
    }
    void run(){
        const auto prep=g32?K::qwen4_w4a4_prepare_f32:K::qwen4_w4a4_g16_prepare_f32;
        need(prep(c.x.as<float>(),c.f.t,2048,prepared.data,input_capacity,c.stream),"Phase input A4");
        plan.refresh();weight_ops();c.combine(parts,out);
    }
    std::array<Buffer*,5> outputs(){return {&prepared,&gu,&h,&parts,&out};}
};

void layout_identity(Plan& a,Plan& b){
    need(a.groups==b.groups&&a.po==b.po&&a.host.size()==b.host.size(),"paired plan extent");
    for(size_t i=0;i<a.host.size();++i){
        if(i>=size_t(a.po)&&i<size_t(a.po+2*a.groups))continue;
        need(a.host[i]==b.host[i],"paired routes/order changed");
    }
}

void run_pair(const Frame& seed,const Weights& w,const W4Packed& f32,const std::vector<uint8_t>& f16,
              const ReferenceBank& r32,const ReferenceBank& r16,int dev,int t,int count,bool g32){
    Common c(seed,t,dev);
    auto half_layout=f32.layout;half_layout.bytes=H::kExpertBytes;half_layout.down_off=H::kGuBytes;
    Buffer control_bank,pair_bank;
    control_bank.init(dev,f32.blobs.size());control_bank.put(f32.blobs);
    pair_bank.init(dev,f16.size());pair_bank.put(f16);
    Plan p32(c,w,control_bank,f32.layout),p16(c,w,pair_bank,half_layout);
    std::unique_ptr<BulkRoutes> bulk;
    if(g32){bulk=std::make_unique<BulkRoutes>(c,true);bulk->arrange(p32);bulk->arrange(p16);p32.groups=p32.host[0];p16.groups=p16.host[0];}
    layout_identity(p32,p16);
    need(size_t(p32.groups)==w.ids.size(),"full captured expert coverage");
    PhaseArm control(c,p32,g32,false),pair(c,p16,g32,true);
    PhaseArm* arms[]{&control,&pair};
    const ReferenceBank* refs[]{&r32,&r16};
    Graph graphs[2];
    std::array<std::vector<uint8_t>,5> initial[2];
    for(int i=0;i<2;++i){
        auto& arm=*arms[i];arm.run();ck(cudaStreamSynchronize(c.stream),"Phase eager join");
        own_reference(*refs[i],arm,g32?32:16);
        const auto ib=arm.outputs();
        for(size_t b=0;b<ib.size();++b)initial[i][b]=ib[b]->get();
        graphs[i].make(dev,c.stream,[&arm]{arm.run();});
        // Force graph to fill the live rows; guards and alignment tail stay at 0xa7.
        const size_t bytes_per_input=g32?1408:1792, bytes_per_hidden=g32?352:448;
        const size_t live[]{size_t(t)*bytes_per_input,arm.gu.bytes,size_t(p32.cap)*bytes_per_hidden,arm.parts.bytes,arm.out.bytes};
        for(size_t b=0;b<ib.size();++b)ck(cudaMemsetAsync(ib[b]->data,0xcd,live[b],c.stream),"Phase output poison");
    }
    auto launch=[&](int i){ck(cudaGraphLaunch(graphs[i].exec,c.stream),"Phase graph launch");};
    auto verify=[&](int i,const char* why){const auto ib=arms[i]->outputs();for(size_t b=0;b<ib.size();++b)exact(*ib[b],initial[i][b],why);};
    for(int i:{0,1,1,0})launch(i);
    ck(cudaStreamSynchronize(c.stream),"Phase ABBA join");verify(0,"FP32 eager/graph");verify(1,"FP16 eager/graph");
    need(initial[0][0]==initial[1][0],"input activation path changed");
    const auto diff=error(initial[1][4],initial[0][4]);
    need(diff.changed>0,"coefficient rounding not exercised by captured input");
    for(int round=0;round<3;++round){
        std::array<double,4> sample{};
        for(int j=0;j<4;++j)sample[j]=time_graph(graphs[(j==1||j==2)?1:0],c,count);
        std::printf("{\"kind\":\"timing\",\"T\":%d,\"round\":%d,\"iterations\":%d,\"order\":\"fp32,fp16,fp16,fp32\",\"ms\":[%.12g,%.12g,%.12g,%.12g]}\n",t,round,count,sample[0],sample[1],sample[2],sample[3]);
        std::fflush(stdout);
    }
    const auto saved=c.f.x;for(float& v:c.f.x)v=mul(-0.75f,v);c.x.put(c.f.x);
    for(int i:{1,0})launch(i);
    ck(cudaStreamSynchronize(c.stream),"changed captured input join");
    for(int i=0;i<2;++i){
        need(arms[i]->out.get()!=initial[i][4],"changed captured input not consumed");
        own_reference(*refs[i],*arms[i],g32?32:16);
    }
    c.f.x=saved;c.x.put(saved);
    for(int i=0;i<2;++i){
        auto& arm=*arms[i];const int32_t zero=0;
        ck(cudaMemcpyAsync(arm.plan.p.data,&zero,4,cudaMemcpyHostToDevice,c.stream),"empty plan");
        for(auto* b:{&arm.gu,&arm.h,&arm.parts})ck(cudaMemsetAsync(b->data,0xcd,b->bytes,c.stream),"empty plan poison");
        arm.weight_ops();ck(cudaStreamSynchronize(c.stream),"empty phase join");
        for(auto* b:{&arm.gu,&arm.h,&arm.parts}){
            exact(*b,std::vector<uint8_t>(b->bytes,0xcd),"empty plan must not write");
            ck(cudaMemsetAsync(b->data,0xa7,b->bytes,c.stream),"padding reset");
        }
        ck(cudaStreamSynchronize(c.stream),"padding reset join");arm.plan.p.put(arm.plan.host);
        launch(i);ck(cudaStreamSynchronize(c.stream),"capture reset join");verify(i,"original input after reset");
        if(!g32){
            PhaseArm extra(c,arm.plan,false,arm.compact,8,2);extra.run();ck(cudaStreamSynchronize(c.stream),"spare capacity join");
            own_reference(*refs[i],extra,16);exact(extra.out,initial[i][4],"spare capacity output");
        }
        arm.plan.integrity();
    }
    if(bulk)bulk->integrity();
    c.integrity();
    control_bank.equal(f32.blobs.data(),f32.blobs.size(),"resident FP32 bank");control_bank.check();
    pair_bank.equal(f16.data(),f16.size(),"resident FP16-pair bank");pair_bank.check();
    std::printf("{\"kind\":\"case\",\"T\":%d,\"capture_T\":%d,\"layer\":%d,\"dataflow\":\"%s\",\"resident_experts\":%d,\"entries\":%d,\"changed_words\":%zu,\"max_abs\":%.12g,\"nrmse\":%.12g,\"synthetic_common_combine\":%s,\"oracle_both_arms\":true,\"readback_both_banks\":true,\"guards\":true,\"graph_reset\":true}\n",
                t,seed.t,seed.layer,g32?"g32-bulk4":"g16-narrow",p32.groups,p32.cap,diff.changed,diff.max_abs,diff.nrmse,g32?"true":"false");
    std::fflush(stdout);
}
} // namespace

int main(int argc,char** argv)try{
    need(argc==6,"usage: w4a4_coeff16_probe DEVICE ITERATIONS narrow|prefill ORIGINAL_BANK CAPTURE");
    need(std::fesetround(FE_TONEAREST)==0,"CPU nearest-even rounding");
    const std::string mode=argv[3];need(mode=="narrow"||mode=="prefill","fixture mode");
    const bool bulk=mode=="prefill";
    const int dev=number(argv[1],0,0),iterations=number(argv[2],1,100);
    Weights weights(argv[4],bulk?256:16);
    const Frame frame=bulk?actual_prefill_frame(argv[5],10):Frame(argv[5]);
    need(frame.layer==weights.layer&&frame.layer==10&&frame.h[12]==65536&&frame.t==(bulk?512:2),"retained capture shape");
    std::set<int> used(frame.ids.begin(),frame.ids.end());
    need(used==std::set<int>(weights.ids.begin(),weights.ids.end()),"bank must exactly cover captured routing");
    W4Packed f32(weights);std::vector<uint8_t> f16, expert;f16.reserve(weights.ids.size()*H::kExpertBytes);
    for(size_t e=0;e<weights.ids.size();++e){
        const auto* src=f32.blobs.data()+e*f32.layout.bytes;
        need(H::pack(src,f32.layout.bytes,expert),"nonfinite or overflowing FP16 coefficients");
        need(!std::memcmp(expert.data(),src,K::kQwen4W4A4GuCodeBytes)&&
             !std::memcmp(expert.data()+H::kGuBytes,src+K::kQwen4W4A4GuBytes,K::kQwen4W4A4DownCodeBytes),"W4 codes changed");
        f16.insert(f16.end(),expert.begin(),expert.end());
    }
    ReferenceBank r32(weights),r16(weights,true);
    int visible=0;ck(cudaGetDeviceCount(&visible),"device count");need(visible==1,"one visible device required");
    ck(cudaSetDevice(dev),"component device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev),"component properties");
    need(std::string(prop.gcnArchName).find("gfx906")==0,"gfx906 only");
    for(int t:bulk?std::vector<int>{512}:std::vector<int>{2,3})run_pair(frame,weights,f32,f16,r32,r16,dev,t,iterations,bulk);
    std::printf("{\"status\":\"PASS_COEFF16_COMPONENT\",\"math\":\"%s\",\"old_expert_bytes\":%zu,\"new_expert_bytes\":%zu,\"cpu_gu_words\":%zu,\"cpu_down_words\":%zu,\"cpu_combine_words\":%zu,\"cpu_a4_image_bytes\":%zu,\"runtime_changed\":false,\"quality_qualified\":false,\"capacity_qualified\":false}\n",
                H::kMath,K::kQwen4W4A4ExpertBytes,H::kExpertBytes,w4_gu_words,w4_down_words,w4_combine_words,w4_image_bytes);
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
