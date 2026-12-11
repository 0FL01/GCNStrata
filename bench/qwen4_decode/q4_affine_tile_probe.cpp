// Component-only grouped activation tile and selected Qwen4 MMQ comparator.
// Reuse the retained fixture/oracle implementation without changing its source.
#define main q4_affine_retained_probe_main
#include "q4_affine_probe.cpp"
#undef main
#include "strata/core/expert_cache.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/moe_mmq_bucket.hpp"
#include "../../src/prefill/mmq_resident_sort.hpp"
#include <atomic>
#include <numeric>
#include <thread>

namespace M = strata::prefill::mmq;
namespace {
struct ResidentFixture {
    const Weights& source;
    strata::core::ExpertCache cache;
    std::vector<uint8_t> unused;
    explicit ResidentFixture(const Weights& w):source(w),unused(w.layout.bytes,0xa7) {
        std::string err;
        need(cache.open(256,40,256,int64_t(w.layout.bytes),err),err.c_str());
        std::vector<std::pair<int32_t,int32_t>> map;
        for(int e=0;e<256;++e)map.emplace_back(w.layer,e);
        need(cache.import_fixed_map(map,w.layer,w.layer+1,err),err.c_str());
        for(int e=0;e<256;++e){
            const auto* payload=w.slots[e]>=0?w.blobs.data()+size_t(w.slots[e])*w.layout.bytes:unused.data();
            need(cache.fill_fixed_slot_blocking(e,w.layer,e,payload,err,int64_t(w.layout.bytes)),err.c_str());
        }
        need(cache.seal_fixed_map(err),err.c_str());
        verify(false);
    }
    void verify(bool read_payload) {
        need(cache.valid()&&cache.fixed_sealed()&&cache.slots()==256&&cache.resident()==256,"component fixed cache map");
        std::vector<uint8_t> got(read_payload?source.layout.bytes:0);
        for(int e=0;e<256;++e){
            need(cache.slot_of(source.layer,e)==e&&cache.fixed_identity(e)==std::pair<int32_t,int32_t>{source.layer,e},"fixed cache identity");
            need(cache.slot_room(e)>=int64_t(source.layout.bytes)&&cache.device_slot(e),"fixed cache room");
            if(read_payload){
                ck(cudaMemcpy(got.data(),cache.device_slot(e),got.size(),cudaMemcpyDeviceToHost),"cache payload readback");
                const auto* expected=source.slots[e]>=0?source.blobs.data()+size_t(source.slots[e])*source.layout.bytes:unused.data();
                need(!std::memcmp(got.data(),expected,got.size()),"component resident payload changed");checked_bytes+=got.size();
            }
        }
    }
};

// The retained fixture selects at most twelve experts. Production leaves a
// partial (<16) group in ascending expert-ID order even when GROUP_SORT=1.
// This mirrors that exact route geometry; it is not a new grouping policy.
struct BulkRoutes {
    Common& c;
    std::vector<int32_t> counts,offsets,order,bounds,slot,src,ident;
    Buffer device_bounds,device_slot,device_src,device_ident,neutral_gate;
    explicit BulkRoutes(Common& common,bool actual=false):c(common),counts(256),offsets(257),slot(c.f.t*8),src(c.f.t*8),ident(c.f.t*8) {
        for(int e:c.f.ids)++counts[e];
        for(int e=0;e<256;++e){offsets[e+1]=offsets[e]+counts[e];if(counts[e])order.push_back(e);}
        need(actual||order.size()<16,"bounded fixture requires partial production MMQ group");
        auto cursor=offsets;
        for(int dst=0;dst<c.f.t*8;++dst){const int j=cursor[c.f.ids[dst]]++;slot[dst]=j;src[j]=dst/8;}
        if(actual&&order.size()>=16){
            // Same selected GROUP_SORT policy: full groups by ascending count,
            // stable expert-ID ties; the last partial group retains its order.
            strata::prefill::detail::mmq_resident_sort_rows(c.f.ids.data(),c.f.t*8,8,counts,offsets,
                order,slot.data(),src.data(),strata::prefill::detail::mmq_resident_sort_span(order.size(),16,true));
        }
        for(int e:order)bounds.push_back(offsets[e]);bounds.push_back(c.f.t*8);
        std::iota(ident.begin(),ident.end(),0);
        device_bounds.init(c.dev,bounds.size()*4);device_bounds.put(bounds);
        device_slot.init(c.dev,slot.size()*4);device_slot.put(slot);
        device_src.init(c.dev,src.size()*4);device_src.put(src);
        device_ident.init(c.dev,ident.size()*4);device_ident.put(ident);
        // The narrow capture already contains the gated shared output. A
        // finite neutral logit preserves it through the real prefill combine.
        std::vector<float> gates(c.f.t,100.0f);neutral_gate.init(c.dev,gates.size()*4);neutral_gate.put(gates);
    }
    void arrange(Plan& p) {
        std::fill(p.host.begin(),p.host.end(),0);p.host[0]=int(order.size());p.host[1]=p.cap;
        for(size_t g=0;g<order.size();++g){
            const int e=order[g];p.host[4+g]=bounds[g];
            const auto ptr=reinterpret_cast<unsigned long long>(p.bank.data+size_t(p.source.slots[e])*p.layout.bytes);
            std::memcpy(p.host.data()+p.po+2*g,&ptr,8);
        }
        p.host[4+order.size()]=p.cap;
        for(int dst=0;dst<p.cap;++dst){const int j=slot[dst];p.host[4+p.cap+1+j]=dst;p.host[4+2*p.cap+1+j]=dst/8;}
        p.p.put(p.host);p.integrity();
    }
    void combine(const float* parts,float* output) {
        strata::prefill::moe_combine(parts,device_slot.as<int32_t>(),c.w.as<float>(),c.shared.as<float>(),neutral_gate.as<float>(),output,c.f.t,c.stream);
    }
    void integrity(){
        device_bounds.equal(bounds.data(),bounds.size()*4,"bulk bounds");device_slot.equal(slot.data(),slot.size()*4,"bulk inverse slots");
        device_src.equal(src.data(),src.size()*4,"bulk token map");device_ident.equal(ident.data(),ident.size()*4,"bulk identity");
        const std::vector<float> gates(c.f.t,100.0f);neutral_gate.equal(gates.data(),gates.size()*4,"neutral pre-gated shared logit");
        for(auto* b:{&device_bounds,&device_slot,&device_src,&device_ident,&neutral_gate})b->check();
    }
};

struct TileArm:Candidate {
    bool tiled;BulkRoutes* bulk;
    TileArm(Common& c,Plan& p,K::Qwen4AffineDot d,bool tile,BulkRoutes* b):Candidate(c,p,d,1),tiled(tile),bulk(b){}
    void gu_hidden() {
        const auto fn=tiled?K::qwen4_affine_gu_grouped_tile4:K::qwen4_affine_gu_grouped;
        need(fn(plan.gp(),plan.starts(),plan.p.as<int32_t>(),plan.tok(),plan.cap_groups,plan.cap,prepared.data,c.f.t,view(),dot,c.stream),"tile/scalar GU admission");
        need(K::qwen4_affine_swiglu_q81_grouped(view(),plan.starts(),plan.p.as<int32_t>(),plan.cap,hq.data,c.stream),"tile hidden admission");
    }
    void down() {
        const int32_t* dst=bulk?bulk->device_ident.as<int32_t>():plan.dst();
        need(K::native_qwen4_down_grouped(plan.layout,plan.gp(),plan.starts(),plan.p.as<int32_t>(),dst,plan.cap_groups,hq.data,parts.as<float>(),c.stream),"tile down admission");
    }
    void run(int phase) {
        if(phase==0){prepare();plan.refresh();}
        if(phase!=2)gu_hidden();if(phase!=1)down();
        if(phase==0){if(bulk)bulk->combine(parts.as<float>(),out.as<float>());else c.combine(parts,out);}
    }
};

void same_hidden_original_down(Legacy& original,TileArm& candidate) {
    const size_t plane=(size_t(original.plan.cap)*512*4+255)&~size_t(255);
    ck(cudaMemcpyAsync(original.scratch.data+3*plane,candidate.hq.data,candidate.hq.bytes,
        cudaMemcpyDeviceToDevice,original.c.stream),"same hidden original-bank down input");
    original.run(2);ck(cudaStreamSynchronize(original.c.stream),"original-bank down join");
    const auto old=original.parts.get(),now=candidate.parts.get();
    if(!candidate.bulk)need(old==now,"original-bank down canonical outputs");
    else for(int entry=0;entry<original.plan.cap;++entry){
        const int dst=original.plan.host[4+original.plan.cap+1+entry];
        need(!std::memcmp(old.data()+size_t(dst)*2048*4,now.data()+size_t(entry)*2048*4,2048*4),
             "grouped-identity down versus original-bank canonical route");
    }
    checked_bytes+=old.size();original.scratch.check();original.parts.check();
}

struct BucketControl {
    Common& c;BulkRoutes& routes;ResidentFixture& resident;
    Buffer arena,out;M::Qwen4BucketRequest request;M::Qwen4BucketReceipt receipt{};
    size_t positions[5]{},sizes[5]{};
    cudaEvent_t phase_begin=nullptr,phase_down=nullptr,phase_end=nullptr;
    BucketControl(Common& common,BulkRoutes& r,ResidentFixture& f):c(common),routes(r),resident(f) {
        need(M::built()&&M::qwen4_resident_requested()&&M::qwen4_bucket_requested()&&!M::qwen4_compact_requested(),"selected MMQ resident/bucket policy");
        need(M::qwen4_tab_fits(f.source.layout.gu_type,1024,2048)&&M::qwen4_tab_fits(f.source.layout.d_type,2048,512),"selected MMQ original matrix types");
        const size_t entries=size_t(c.f.t)*8;
        sizes[0]=M::q8_bytes(entries,2048);sizes[1]=entries*1024*4;sizes[2]=entries*512*4;
        sizes[3]=M::q8_bytes(entries,512);sizes[4]=entries*2048*4;
        size_t bytes=0;
        for(int i=0;i<5;++i){positions[i]=(bytes+255)&~size_t(255);bytes=positions[i]+sizes[i]+256;}
        arena.init(c.dev,bytes);out.init(c.dev,size_t(c.f.t)*2048*4);
        ck(cudaMemsetAsync(arena.data+positions[0],0,sizes[0],c.stream),"MMQ input read guard");
        ck(cudaMemsetAsync(arena.data+positions[3],0,sizes[3],c.stream),"MMQ hidden read guard");
        request.tokens=request.capacity_tokens=c.f.t;request.n_embd=2048;request.n_ff=512;request.n_expert=256;request.n_used=8;request.n_layers=40;
        request.gu_type=f.source.layout.gu_type;request.down_type=f.source.layout.d_type;request.up_off=f.source.layout.up_off;request.down_off=f.source.layout.down_off;request.blob_bytes=f.source.layout.bytes;
        request.native=true;request.counts=r.counts.data();request.counts_count=r.counts.size();request.offsets=r.offsets.data();request.offsets_count=r.offsets.size();
        request.order=r.order.data();request.order_count=r.order.size();request.host_bounds=r.bounds.data();request.bounds_count=r.bounds.size();
        request.cache_begin=f.cache.device_slot(0);request.cache_bytes=f.cache.bytes();
        for(int e=0;e<256;++e){
            const int slot=f.cache.slot_of(f.source.layer,e);
            need(slot==e&&slot>=0&&slot<f.cache.slots(),"MMQ actual ExpertCache identity");
            request.weights[e]=f.cache.device_slot(slot);request.room[e]=f.cache.slot_room(slot);
            need(request.weights[e]&&request.room[e]>=request.blob_bytes,"MMQ actual ExpertCache room");
            if(f.source.slots[e]<0)need(r.counts[e]==0,"synthetic unselected cache slot must never route");
        }
        request.local_map_verified=true;request.region_begin=arena.data;request.region_bytes=arena.bytes;
        request.xq=arena.data+positions[0];request.gu=reinterpret_cast<float*>(arena.data+positions[1]);request.h=reinterpret_cast<float*>(arena.data+positions[2]);
        request.hq=arena.data+positions[3];request.down=reinterpret_cast<float*>(arena.data+positions[4]);
        request.bounds=r.device_bounds.as<int32_t>();request.ids=r.device_ident.as<int32_t>();request.ids_rows=entries;
        ck(cudaEventCreate(&phase_begin),"MMQ phase event");ck(cudaEventCreate(&phase_down),"MMQ phase event");ck(cudaEventCreate(&phase_end),"MMQ phase event");
        ck(cudaStreamSynchronize(c.stream),"MMQ initialized arena publication");
    }
    ~BucketControl(){cudaStreamSynchronize(c.stream);cudaEventDestroy(phase_begin);cudaEventDestroy(phase_down);cudaEventDestroy(phase_end);}
    void run(bool diagnostic=false) {
        M::quantize_scatter(c.x.as<float>(),routes.device_slot.as<int32_t>(),routes.device_src.as<int32_t>(),const_cast<void*>(request.xq),request.gu_type,2048,2048,c.f.t,8,c.stream);
        M::Qwen4BucketHooks hooks;
        if(diagnostic){hooks.context=this;hooks.phase=[](void* context,M::Qwen4BucketPhase phase,void* stream){
            auto* self=static_cast<BucketControl*>(context);
            ck(cudaEventRecord(phase==M::Qwen4BucketPhase::GateUp?self->phase_begin:self->phase_down,static_cast<cudaStream_t>(stream)),"MMQ diagnostic phase");
        };}
        need(M::try_qwen4_bucket(request,c.stream,hooks,diagnostic?&receipt:nullptr),"selected production MMQ bucket admission");
        if(diagnostic)ck(cudaEventRecord(phase_end,c.stream),"MMQ down end");
        routes.combine(request.down,out.as<float>());
    }
    void diagnostic() {
        run(true);ck(cudaStreamSynchronize(c.stream),"MMQ phase join");float gu=0,down=0;
        ck(cudaEventElapsedTime(&gu,phase_begin,phase_down),"MMQ GU phase time");ck(cudaEventElapsedTime(&down,phase_down,phase_end),"MMQ down phase time");
        uint64_t gu_launches=0,down_launches=0,gu_ctas=0,down_ctas=0;
        for(int i=0;i<M::kQwen4BucketWidths;++i){gu_launches+=receipt.gu[i].launches;down_launches+=receipt.down[i].launches;gu_ctas+=receipt.gu[i].tile.ctas;down_ctas+=receipt.down[i].tile.ctas;}
        need(gu_launches>0&&down_launches>0,"MMQ actual launch witness");
        std::printf("{\"kind\":\"production_mmq_bucket\",\"T\":%d,\"gu_swiglu_ms\":%.12g,\"hidden_quantize_down_ms\":%.12g,\"gu_launches\":%llu,\"down_launches\":%llu,\"gu_ctas\":%llu,\"down_ctas\":%llu,\"phase_sample_is_diagnostic\":true,\"fixed_cache_real_selected_experts\":%zu,\"unused_slots_are_poison\":true,\"model_residency_claim\":false}\n",c.f.t,double(gu),double(down),(unsigned long long)gu_launches,(unsigned long long)down_launches,(unsigned long long)gu_ctas,(unsigned long long)down_ctas,resident.source.ids.size());
    }
    void guards(){
        arena.check();out.check();std::array<uint8_t,256> padding;
        for(int i=0;i<5;++i){ck(cudaMemcpy(padding.data(),arena.data+positions[i]+sizes[i],padding.size(),cudaMemcpyDeviceToHost),"MMQ internal canary");for(uint8_t v:padding)need(v==0xa7,"MMQ internal arena overrun");}
    }
};

void tile_capacity_tail(const Frame& seed,const Weights& w,const Packed& packed,const Buffer& new_bank,int dev) {
    // Runtime T1 with capacity8 plus group-length remainders1..7 and a true
    // unused output suffix. This is a layout oracle, not a workload sample.
    for(int t=1;t<=7;++t){
        Common c(seed,t,dev);Plan plan(c,w,new_bank,packed.layout);
        for(auto dot:{K::Qwen4AffineDot::Dot4,K::Qwen4AffineDot::Dot8}){
            Buffer prepared,scalar,tile;prepared.init(dev,K::qwen4_affine_activation_bytes(8));
            scalar.init(dev,64*1024*4);tile.init(dev,scalar.bytes);
            need(K::qwen4_affine_prepare_f32(c.x.as<float>(),t,prepared.data,8,dot,c.stream),"capacity8 prepare");
            K::Qwen4AffineGuOutput a{scalar.as<float>(),scalar.as<float>()+512,1024,1},b{tile.as<float>(),tile.as<float>()+512,1024,1};
            need(!K::qwen4_affine_gu_grouped_tile4(plan.gp(),plan.starts(),plan.p.as<int32_t>(),plan.tok(),plan.cap_groups,64,prepared.data+4,8,b,dot,c.stream),"misaligned tile preparation rejected");
            need(K::qwen4_affine_gu_grouped(plan.gp(),plan.starts(),plan.p.as<int32_t>(),plan.tok(),plan.cap_groups,64,prepared.data,8,a,dot,c.stream),"capacity8 scalar GU");
            need(K::qwen4_affine_gu_grouped_tile4(plan.gp(),plan.starts(),plan.p.as<int32_t>(),plan.tok(),plan.cap_groups,64,prepared.data,8,b,dot,c.stream),"capacity8 tiled GU");
            ck(cudaStreamSynchronize(c.stream),"capacity8 GU join");const auto expected=scalar.get();exact(tile,expected,"tiled inactive suffix and partial group");
            for(size_t i=size_t(plan.cap)*1024*4;i<expected.size();++i)need(expected[i]==0xa7,"inactive GU output suffix changed");
            prepared.check();scalar.check();tile.check();
        }
    }
    std::printf("{\"kind\":\"tile_capacity_tail_pass\",\"cases\":14,\"T1_capacity8\":true,\"misaligned_prepared_rejected\":true,\"inactive_output_suffix_preserved\":true}\n");
}

void independent_actual_gu(const Weights& w,Common& c,Plan& p,const std::vector<uint8_t>& gu) {
    // Every actual token/expert entry is distinct work. Parallelize only the
    // unchanged original-code CPU scalar oracle, outside all GPU event timing.
    const auto q=c.q.get();std::atomic<int> next{0};std::array<std::exception_ptr,8> errors{};
    std::vector<std::thread> threads;
    for(size_t worker=0;worker<errors.size();++worker)threads.emplace_back([&,worker]{try{
        for(int entry;(entry=next.fetch_add(1))<p.cap;){
            const int dst=p.host[4+p.cap+1+entry],token=p.host[4+2*p.cap+1+entry],expert=c.f.ids[dst];
            const auto* original=w.blobs.data()+size_t(w.slots[expert])*w.layout.bytes;
            for(int row=0;row<1024;++row){
                const float expected=reference_row(original,q.data()+size_t(token)*64*36,row);
                const float actual=load<float>(gu.data()+(size_t(entry)*1024+row)*4);
                need(std::isfinite(expected)&&std::isfinite(actual),"nonfinite actual-prefill GU reference");
                if(std::memcmp(&actual,&expected,4))fail("actual-prefill scalar GU mismatch entry "+std::to_string(entry)+" row "+std::to_string(row));
            }
        }
    }catch(...){errors[worker]=std::current_exception();}});
    for(auto& thread:threads)thread.join();for(auto& error:errors)if(error)std::rethrow_exception(error);
    oracle_words+=size_t(p.cap)*1024;
}

Frame actual_prefill_frame(const char* path,int layer) {
    std::ifstream input(path,std::ios::binary);if(!input)fail("cannot open actual prefill dump");
    std::array<int64_t,3> shape{};read(input,shape.data(),shape.size());
    need(shape[0]>=32&&shape[0]<=4096&&shape[1]==2048&&shape[2]==8,"actual prefill header shape");
    Frame f;f.t=int(shape[0]);f.n=2048;f.k=8;f.layer=layer;
    f.x.resize(size_t(f.t)*f.n);f.ids.resize(size_t(f.t)*f.k);read(input,f.x.data(),f.x.size());read(input,f.ids.data(),f.ids.size());
    char extra;if(input.read(&extra,1))fail("actual prefill trailing bytes");
    for(float x:f.x)need(std::isfinite(x),"nonfinite actual prefill activation");
    for(int t=0;t<f.t;++t){std::set<int> unique;for(int slot=0;slot<8;++slot){const int e=f.ids[t*8+slot];need(e>=0&&e<256&&unique.insert(e).second,"actual prefill route IDs");}}
    // These are explicit common scaffolds, not captured routing weights or
    // shared outputs. Timing covers the same real combine in every bulk arm.
    f.w.assign(size_t(f.t)*8,0.125f);f.shared.assign(size_t(f.t)*2048,0.0f);
    f.sg.assign(f.t,100.0f);f.output.assign(size_t(f.t)*2048,0.0f);f.tokens.assign(f.t,0);
    f.h[4]=layer;f.h[5]=f.t;f.h[6]=2048;f.h[7]=8;f.h[10]=f.t;f.h[12]=65536;
    return f;
}

void tile_case(const Frame& seed,const Weights& w,const Packed& packed,const Buffer& old_bank,const Buffer& new_bank,
               ResidentFixture& resident,int dev,int t,int iterations,bool actual=false) {
    Common c(seed,t,dev);Plan old_plan(c,w,old_bank,w.layout),plan(c,w,new_bank,packed.layout);
    std::unique_ptr<BulkRoutes> routes;
    if(t>=32){routes=std::make_unique<BulkRoutes>(c,actual);routes->arrange(old_plan);routes->arrange(plan);}
    TileArm scalar4(c,plan,K::Qwen4AffineDot::Dot4,false,routes.get()),scalar8(c,plan,K::Qwen4AffineDot::Dot8,false,routes.get());
    TileArm tile4(c,plan,K::Qwen4AffineDot::Dot4,true,routes.get()),tile8(c,plan,K::Qwen4AffineDot::Dot8,true,routes.get());
    TileArm* arms[4]={&scalar4,&scalar8,&tile4,&tile8};
    const char* names[5]={"scalar_dot4","preload_dot8","tile4_dot4","tile4_dot8","selected_bucket_mmq"};
    std::unique_ptr<BucketControl> mmq;if(routes)mmq=std::make_unique<BucketControl>(c,*routes,resident);
    for(auto* a:arms)a->run(0);if(mmq)mmq->run();ck(cudaStreamSynchronize(c.stream),"all eager operators");
    const auto gu=scalar4.canonical_gu(),hq=scalar4.hq.get(),parts=scalar4.parts.get(),output=scalar4.out.get();
    (void)error(output,output); // Finite complete output, independently of old-target equality.
    for(auto* a:arms){need(a->canonical_gu()==gu,"tile/scalar GU exact");exact(a->hq,hq,"tile/scalar native hidden");exact(a->parts,parts,"tile/scalar down exact");exact(a->out,output,"tile/scalar complete exact");}
    if(actual)independent_actual_gu(w,c,plan,gu);else independent_gu(w,c,plan,gu);
    check_prepare(c,scalar4);check_prepare(c,scalar8);
    {Legacy original(c,old_plan);same_hidden_original_down(original,scalar4);}
    std::vector<uint8_t> mmq_expected;
    if(mmq){mmq_expected=mmq->out.get();const auto delta=error(output,mmq_expected);
        std::printf("{\"kind\":\"mmq_arithmetic_difference\",\"T\":%d,\"nrmse\":%.12g,\"max_abs\":%.12g,\"changed_words\":%zu,\"old_tensor_error_gate\":false,\"task_quality_claim\":false}\n",t,delta.nrmse,delta.max_abs,delta.changed);}
    Graph graphs[3][5];
    for(int phase=0;phase<3;++phase)for(int a=0;a<4;++a)graphs[phase][a].make(dev,c.stream,[&,a,phase]{arms[a]->run(phase);});
    if(mmq)graphs[0][4].make(dev,c.stream,[&]{mmq->run();});
    for(auto* a:arms)for(auto* b:{&a->gu,&a->hq,&a->parts,&a->out})ck(cudaMemsetAsync(b->data,0xcd,b->bytes,c.stream),"tile outputs poison");
    for(int a:{0,2,1,3,2,0})ck(cudaGraphLaunch(graphs[0][a].exec,c.stream),"tile graph A/B/A");
    if(mmq){ck(cudaMemsetAsync(mmq->out.data,0xcd,mmq->out.bytes,c.stream),"MMQ output poison");ck(cudaGraphLaunch(graphs[0][4].exec,c.stream),"MMQ own graph replay");}
    ck(cudaStreamSynchronize(c.stream),"tile graph join");
    for(auto* a:arms){need(a->canonical_gu()==gu,"tile graph GU exact");exact(a->hq,hq,"tile graph hidden");exact(a->parts,parts,"tile graph down");exact(a->out,output,"tile graph output");}
    if(mmq)exact(mmq->out,mmq_expected,"MMQ own graph output");
    const int timed=t>=768?std::min(iterations,3):t>=64?std::min(iterations,10):iterations;
    for(int phase=0;phase<3;++phase){
        const int count=phase==0&&mmq?5:4;
        std::vector<double> samples[5];
        for(int pass=0;pass<2;++pass)for(int j=0;j<count;++j){const int a=pass?count-1-j:j;samples[a].push_back(time_graph(graphs[phase][a],c,timed));}
        for(int a=0;a<count;++a)std::printf("{\"kind\":\"tile_timing\",\"T\":%d,\"entries\":%d,\"groups\":%d,\"phase\":%d,\"arm\":\"%s\",\"iterations\":%d,\"ms\":[%.12g,%.12g],\"order\":\"forward,reverse\",\"production_bucket_control\":%s,\"same_arithmetic_native_down\":%s}\n",t,plan.cap,plan.groups,phase,names[a],timed,samples[a][0],samples[a][1],a==4?"true":"false",a==4?"false":"true");
        std::fflush(stdout);
    }
    if(t==seed.t||t==64){
        const auto original_x=c.f.x;for(float& v:c.f.x)v=-0.75f*v;c.x.put(c.f.x);c.quantize();
        for(int a=0;a<4;++a)ck(cudaGraphLaunch(graphs[0][a].exec,c.stream),"changed tile input");
        if(mmq)ck(cudaGraphLaunch(graphs[0][4].exec,c.stream),"changed MMQ input");
        ck(cudaStreamSynchronize(c.stream),"changed input join");const auto bg=scalar4.canonical_gu();need(bg!=gu,"changed input was consumed");
        if(actual)independent_actual_gu(w,c,plan,bg);else independent_gu(w,c,plan,bg);
        const auto by=scalar4.out.get();(void)error(by,by);
        for(auto* a:arms){need(a->canonical_gu()==bg,"changed tile GU");exact(a->out,scalar4.out.get(),"changed complete tile output");}
        if(mmq){const auto b=mmq->out.get();(void)error(b,b);need(b!=mmq_expected,"changed MMQ input was consumed");mmq->run();ck(cudaStreamSynchronize(c.stream),"changed MMQ eager join");exact(mmq->out,b,"MMQ own changed-input graph/eager");}
        c.f.x=original_x;c.x.put(original_x);c.quantize();
        for(int a=0;a<4;++a)ck(cudaGraphLaunch(graphs[0][a].exec,c.stream),"tile input reset");if(mmq)ck(cudaGraphLaunch(graphs[0][4].exec,c.stream),"MMQ input reset");
        ck(cudaStreamSynchronize(c.stream),"reset join");for(auto* a:arms)exact(a->out,output,"tile A/B/A restored output");if(mmq)exact(mmq->out,mmq_expected,"MMQ A/B/A restored output");
    }
    if(t==seed.t){
        const int32_t zero=0;ck(cudaMemcpyAsync(plan.p.data,&zero,4,cudaMemcpyHostToDevice,c.stream),"empty plan count");
        for(auto* a:{&tile4,&tile8}){ck(cudaMemsetAsync(a->gu.data,0xcd,a->gu.bytes,c.stream),"empty tile poison");a->gu_hidden();}
        ck(cudaStreamSynchronize(c.stream),"empty tile join");for(auto* a:{&tile4,&tile8})exact(a->gu,std::vector<uint8_t>(a->gu.bytes,0xcd),"empty group leaves GU untouched");
        if(t<=8)plan.refresh();else plan.p.put(plan.host);
        for(int a:{2,3})ck(cudaGraphLaunch(graphs[0][a].exec,c.stream),"valid plan reset");ck(cudaStreamSynchronize(c.stream),"valid plan reset join");
        for(auto* a:{&tile4,&tile8})exact(a->out,output,"empty/valid tile output reset");
    }
    if(mmq){mmq->diagnostic();mmq->guards();routes->integrity();}
    for(auto* a:arms)a->guards();c.integrity();plan.integrity();old_plan.integrity();
    std::printf("{\"kind\":\"tile_case_pass\",\"T\":%d,\"actual_capture_T\":%d,\"repeated_capture_for_other_widths\":%s,\"actual_prefill_activation_routes\":%s,\"synthetic_common_combine_scaffold\":%s,\"same_math_four_arms_exact\":true,\"production_MMQ_control\":%s,\"CPU_GU_oracle_words_cumulative\":%zu,\"checked_bytes_cumulative\":%zu,\"task_quality_qualified\":false}\n",t,seed.t,t==seed.t?"false":"true",actual?"true":"false",actual?"true":"false",mmq?"true":"false",oracle_words,checked_bytes);std::fflush(stdout);
}
} // namespace

#ifndef STRATA_Q4_TILE_NO_MAIN
int main(int argc,char** argv)try{
    if(argc!=6&&argc!=7)fail("usage: q4_affine_tile_probe DEVICE ITERATIONS WIDTHS_CSV ORIGINAL_BANK CAPTURE; or DEVICE ITERATIONS actual ORIGINAL_BANK RAW_PREFILL LAYER");
    const bool actual=argc==7;if(actual)need(std::string(argv[3])=="actual","explicit actual-prefill mode required");
    for(const char* name:{"STRATA_EXPERT_V2","STRATA_EXPERT_V2K","STRATA_GROUPED_V1","STRATA_EXP_MODE","STRATA_EXPDEC","STRATA_HIP_SWIGLU_FUSED","STRATA_OLD_KERNELS","STRATA_NO_SUB16_GU","STRATA_TSUM","STRATA_Q4_KQUANT_REUSE","STRATA_MMQ_QWEN4_COMPACT","STRATA_MMQ_GROUP","STRATA_QUANT_GATHER"})
        if(std::getenv(name))fail(std::string("unselected component override: ")+name);
    for(const char* name:{"STRATA_MMQ_KQ","STRATA_MMQ_QWEN4_RESIDENT","STRATA_MMQ_QWEN4_BUCKET","STRATA_MMQ_QWEN4_GROUP_SORT"}){
        const char* value=std::getenv(name);need(value&&std::string(value)=="1","exact selected MMQ flags required");
    }
    const int dev=number(argv[1],0,3),iterations=number(argv[2],1,1000);
    Weights original(argv[4],actual?256:64);Frame frame=actual?actual_prefill_frame(argv[5],number(argv[6],8,31)):Frame(argv[5]);
    need(frame.layer==original.layer&&frame.h[12]==65536&&(actual||original.ids.size()<16),"actual selected Q4 fixture");
    Packed packed(original);ck(cudaSetDevice(dev),"tile device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev),"tile device properties");need(std::string(prop.gcnArchName).find("gfx906")==0,"tile gfx906 only");
    Buffer old_bank,new_bank;old_bank.init(dev,original.blobs.size());old_bank.put(original.blobs);new_bank.init(dev,packed.blobs.size());new_bank.put(packed.blobs);
    ResidentFixture resident(original);if(!actual)tile_capacity_tail(frame,original,packed,new_bank,dev);
    int cases=0;std::set<int> unique;
    const auto widths=actual?std::vector<std::string>{std::to_string(frame.t)}:split(argv[3]);
    for(const auto& item:widths){const int t=number(item,1,4096);need(t<=8||t>=32,"width outside narrow/production-bucket scope");need(unique.insert(t).second,"duplicate width");tile_case(frame,original,packed,old_bank,new_bank,resident,dev,t,iterations,actual);++cases;}
    resident.verify(true);old_bank.equal(original.blobs.data(),original.blobs.size(),"old source weights");new_bank.equal(packed.blobs.data(),packed.blobs.size(),"packed weights");old_bank.check();new_bank.check();
    std::printf("{\"status\":\"PASS_Q4_AFFINE_TILE_COMPONENT\",\"profile\":\"qwen4-q4k-affine-w4a8-v1\",\"cases\":%d,\"independent_GU_words\":%zu,\"checked_bytes\":%zu,\"LDS_bytes_per_CTA\":10240,\"runtime_or_quality_qualified\":false,\"model_capacity_qualified\":false}\n",cases,oracle_words,checked_bytes);return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
#endif
