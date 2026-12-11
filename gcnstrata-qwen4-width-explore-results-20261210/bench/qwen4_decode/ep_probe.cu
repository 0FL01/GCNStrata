#include "ep_common.cuh"
using namespace qwen4_ep_bench;
namespace {
struct Reference {
    Shared& common;const Weights& weights;
    Buffer bank,plan,res,scratch,parts,out,error;
    Graph graph;
    Reference(Shared& c,const Weights& weights):common(c),weights(weights) {
        const int d=c.dev,cap=c.f.t*c.f.k;On on(d);
        const int ptr_off=((4+(cap+1)+2*cap)+1)&~1;
        bank.init(d,weights.blobs.size());bank.put(weights.blobs);
        plan.init(d,size_t(ptr_off+5*cap+16)*4);res.init(d,256*4);
        std::vector<int32_t> identity(256);for(int i=0;i<256;i++)identity[i]=i;res.put(identity);
        scratch.init(d,K::native_expert_scratch_bytes(cap,512));parts.init(d,size_t(cap)*c.f.n*4);
        out.init(d,c.f.output.size()*4);error.init(d,4);const int zero=0;error.put(&zero,4);
        graph.make(d,c.stream,[&] {
            c.quantize();
            K::resident_plan(c.ids.as<int32_t>(),cap,c.f.k,res.as<int32_t>(),256,bank.data,nullptr,
                             weights.layout.bytes,plan.as<int32_t>(),cap,nullptr,0,c.stream,error.as<uint32_t>());
            const int32_t* p=plan.as<int32_t>();
            K::native_expert_grouped(weights.layout,reinterpret_cast<const unsigned long long*>(p+ptr_off),p+4,p,
                p+4+cap+1,p+4+cap+1+cap,cap,cap,c.q.data,scratch.data,parts.as<float>(),c.stream);
            c.combine(parts,out);
        });
    }
    void launch(){ck(cudaGraphLaunch(graph.exec,common.stream),"reference graph");}
    void integrity(){bank.equal(weights.blobs.data(),weights.blobs.size(),"reference bank");for(auto* b:{&bank,&plan,&res,&scratch,&parts,&out,&error})b->check();auto e=error.get();for(auto v:e)if(v)fail("reference plan error");}
};
struct Rank {
    int dev,rank,ranks;bool contiguous;Shared& common;const Weights& weights;
    Buffer bank,plan,ids,q,scratch,compact;
    std::vector<uint8_t> host_bank;
    cudaStream_t stream=nullptr;cudaEvent_t done=nullptr;
    Graph graph;
    Rank(Shared& c,const Weights& ws,int d,int r,int count,bool placement,Buffer& gathered):
        dev(d),rank(r),ranks(count),contiguous(placement),common(c),weights(ws) {
        On on(dev);const int cap=c.f.t*c.f.k;
        ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"rank stream");
        ck(cudaEventCreateWithFlags(&done,cudaEventDisableTiming),"rank done");
        host_bank=weights.rank_bank(ranks,rank,contiguous);bank.init(dev,host_bank.size());bank.put(host_bank);
        plan.init(dev,sizeof(EpPlan));ids.init(dev,c.f.ids.size()*4);ids.put(c.f.ids);q.init(dev,c.q.bytes);
        scratch.init(dev,K::native_expert_scratch_bytes(cap,512));compact.init(dev,size_t(cap)*c.f.n*4);
        graph.make(dev,stream,[&] {
            ep_plan_kernel<<<1,64,0,stream>>>(ids.as<int32_t>(),cap,c.f.k,ranks,rank,contiguous,bank.data,weights.layout.bytes,plan.as<EpPlan>());
            ck(cudaGetLastError(),"EP plan launch");
            EpPlan* p=plan.as<EpPlan>();
            K::native_expert_grouped(weights.layout,p->ptr,p->start,p->counts,p->dst,p->tok,cap,cap,q.data,
                scratch.data,compact.as<float>(),stream,std::max(1,cap/ranks));
            scatter_slots_kernel<<<dim3((c.f.n+255)/256,cap),256,0,stream>>>(compact.as<float>(),p,gathered.as<float>(),c.f.n);
            ck(cudaGetLastError(),"ordered P2P scatter");
        });
    }
    ~Rank(){On on(dev);if(stream)cudaStreamSynchronize(stream);if(done)cudaEventDestroy(done);if(stream)cudaStreamDestroy(stream);}
    void launch(){
        On on(dev);ck(cudaStreamWaitEvent(stream,common.ready,0),"input-ready cross-device wait");
        if(dev==common.dev) {
            ck(cudaMemcpyAsync(q.data,common.q.data,q.bytes,cudaMemcpyDeviceToDevice,stream),"local q8 copy");
            ck(cudaMemcpyAsync(ids.data,common.ids.data,ids.bytes,cudaMemcpyDeviceToDevice,stream),"local ids copy");
        } else {
            ck(cudaMemcpyPeerAsync(q.data,dev,common.q.data,common.dev,q.bytes,stream),"peer q8 broadcast");
            ck(cudaMemcpyPeerAsync(ids.data,dev,common.ids.data,common.dev,ids.bytes,stream),"peer ids broadcast");
        }
        ck(cudaGraphLaunch(graph.exec,stream),"rank graph");ck(cudaEventRecord(done,stream),"rank done record");
    }
    void integrity(){
        bank.equal(host_bank.data(),host_bank.size(),"rank bank");ids.equal(common.f.ids.data(),ids.bytes,"peer route ids");
        const auto originalq=common.q.get();q.equal(originalq.data(),originalq.size(),"peer q8 image");
        auto raw=plan.get();EpPlan p;std::memcpy(&p,raw.data(),sizeof p);
        std::vector<int> experts,rows;
        for(int e:common.f.ids)if((contiguous?e/(256/ranks):e%ranks)==rank&&std::find(experts.begin(),experts.end(),e)==experts.end())experts.push_back(e);
        if(p.counts[0]!=int(experts.size())||p.counts[2])fail("EP plan group/error mismatch");
        int pos=0;
        for(size_t g=0;g<experts.size();g++) {
            const int e=experts[g],slot=contiguous?e%(256/ranks):e/ranks;
            if(p.start[g]!=pos||p.ptr[g]!=(unsigned long long)(bank.data+slot*weights.layout.bytes))fail("EP plan start/weight pointer mismatch");
            for(size_t j=0;j<common.f.ids.size();j++)if(common.f.ids[j]==e) {
                if(p.dst[pos]!=pos||p.row[pos]!=int(j)||p.tok[pos]!=int(j)/common.f.k)fail("EP plan dropped/reordered route slot");
                ++pos;
            }
        }
        if(p.counts[1]!=pos||p.start[experts.size()]!=pos)fail("EP plan end/count mismatch");
        for(auto* b:{&bank,&plan,&ids,&q,&scratch,&compact})b->check();
    }
};
struct Parallel {
    Shared& common;Buffer parts,out;
    std::vector<std::unique_ptr<Rank>> ranks;
    Parallel(Shared& c,const Weights& ws,const std::vector<int>& devices,bool contiguous):common(c) {
        const int n=int(devices.size());
        parts.init(c.dev,size_t(c.f.t)*c.f.k*c.f.n*4,true);out.init(c.dev,c.f.output.size()*4);
        for(int r=0;r<n;r++)ranks.push_back(std::make_unique<Rank>(c,ws,devices[r],r,n,contiguous,parts));
    }
    void launch(){
        common.quantize();ck(cudaEventRecord(common.ready,common.stream),"ready event");
        // Launch peers before the coordinator's local share to expose maximum
        // overlap while retaining ordinary host/API scheduling in the metric.
        for(size_t r=1;r<ranks.size();r++)ranks[r]->launch();ranks[0]->launch();
        for(auto& r:ranks)ck(cudaStreamWaitEvent(common.stream,r->done,0),"rank join");
        common.combine(parts,out);
    }
    void integrity(){for(auto& r:ranks)r->integrity();parts.check();out.check();}
};
void enable_peers(const std::vector<int>& devices) {
    const int root=devices.front();
    for(size_t i=1;i<devices.size();i++)for(const auto pair:{std::pair<int,int>{root,devices[i]},{devices[i],root}}) {
        On on(pair.first);int can=0;ck(cudaDeviceCanAccessPeer(&can,pair.first,pair.second),"peer query");
        if(!can)fail("requested rank pair has no direct P2P");
        const auto e=cudaDeviceEnablePeerAccess(pair.second,0);
        if(e==cudaErrorPeerAccessAlreadyEnabled)cudaGetLastError();else ck(e,"peer enable");
    }
}
template<class Fn> std::pair<double,double> measured(Shared& c,Fn&& fn) {
    const auto start=std::chrono::steady_clock::now();
    ck(cudaEventRecord(c.begin,c.stream),"begin event");fn();ck(cudaEventRecord(c.end,c.stream),"end event");
    ck(cudaEventSynchronize(c.end),"end wait");float ms=0;ck(cudaEventElapsedTime(&ms,c.begin,c.end),"elapsed");
    const double wall=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
    return {ms*1000.,wall};
}
double median(std::vector<double> v){std::sort(v.begin(),v.end());return v[v.size()/2];}
} // namespace

int main(int argc,char** argv) {
    setvbuf(stdout,nullptr,_IONBF,0);
    try {
        if(argc<4||argc>5) {std::fprintf(stderr,"usage: ep_probe shard.gguf[,shard...] capture.bin dev[,dev...] [iterations=100]\n");return 2;}
        const Frame f(argv[2]);std::vector<int> devices;
        for(const auto& v:split(argv[3]))devices.push_back(number(v,0,31));
        if((devices.size()!=2&&devices.size()!=4)||std::set<int>(devices.begin(),devices.end()).size()!=devices.size())fail("distinct EP2 or EP4 devices required");
        const int iters=argc==5?number(argv[4],1,10000):100;
        enable_peers(devices);On owner(devices[0]);
        for(int d:devices){cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,d),"device properties");if(std::string(p.gcnArchName).find("gfx906")!=0)fail("gfx906 required");}
        const Weights weights(argv[1],f.layer);Shared common(f,devices[0]);Reference reference(common,weights);
        std::printf("{\"kind\":\"identity\",\"scope\":\"actual-layer MICRO; not full verifier or model TG\",\"capture\":%s,\"layer\":%d,\"T\":%d,\"pos\":%lld,\"window\":%lld,\"gu_type\":%d,\"down_type\":%d,\"expert_blob_bytes\":%zu,\"full_bank_bytes\":%zu,\"ranks\":%zu,\"iterations\":%d}\n",
            json_string(argv[2]).c_str(),f.layer,f.t,(long long)f.h[9],(long long)f.h[8],weights.layout.gu_type,weights.layout.d_type,weights.layout.bytes,weights.blobs.size(),devices.size(),iters);
        measured(common,[&]{reference.launch();});require_exact(reference.out,f.output,"reference_native_vs_runtime");
        for(bool contiguous:{false,true}) {
            Parallel ep(common,weights,devices,contiguous);
            measured(common,[&]{ep.launch();});
            require_exact(ep.out,f.output,contiguous?"ep_contiguous_vs_runtime":"ep_striped_vs_runtime");
            const auto baselineparts=reference.parts.get();ep.parts.equal(baselineparts.data(),baselineparts.size(),"canonical per-expert contributions");
            ep.integrity();
            for(int i=0;i<10;i++){measured(common,[&]{reference.launch();});measured(common,[&]{ep.launch();});}
            for(int round=0;round<4;round++) {
                const bool candidate_first=(round==1||round==2);
                for(int arm=0;arm<2;arm++) {
                    const bool candidate=(arm==0)==candidate_first;
                    std::vector<double> gpu,wall;
                    for(int i=0;i<iters;i++) {
                        auto t=measured(common,[&]{if(candidate)ep.launch();else reference.launch();});gpu.push_back(t.first);wall.push_back(t.second);
                    }
                    std::printf("{\"kind\":\"timing\",\"placement\":\"%s\",\"arm\":\"%s\",\"round\":%d,\"first\":%s,\"gpu_median_us\":%.6f,\"wall_median_us\":%.6f,\"gpu_min_us\":%.6f,\"gpu_max_us\":%.6f,\"iterations\":%d}\n",
                        contiguous?"contiguous":"striped",candidate?"EP":"reference",round,arm==0?"true":"false",median(gpu),median(wall),*std::min_element(gpu.begin(),gpu.end()),*std::max_element(gpu.begin(),gpu.end()),iters);
                }
            }
            measured(common,[&]{ep.launch();});require_exact(ep.out,f.output,"ep_after_timing");ep.integrity();
        }
        reference.integrity();common.integrity();std::puts("{\"kind\":\"closure\",\"status\":\"PASS\",\"all_outputs_fullword_exact\":true,\"per_expert_slots_exact\":true,\"input_weight_and_buffer_guards\":true}");
        return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"qwen4_decode_ep_probe: %s\n",e.what());return 1;}
}
