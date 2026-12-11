// Standalone Q5_K GU / Q6_K down full-chain discriminator. Reuse the guarded
// native-byte reader, gathered oracle and canonical-output mapping verbatim.
// Both arms allocate/upload identical auxiliary bytes. Only planar down reads
// them. Initialization cost is reported separately and never called free.
#define main qwen4_mmq_existing_probe_main
#include "mmq_real_probe.cpp"
#undef main
#include "mmq_native_planar_probe.hpp"
#include <chrono>

namespace np=mmq::probe::planar;
using Steady=std::chrono::steady_clock;
static double elapsed_ms(Steady::time_point start) {
    return std::chrono::duration<double,std::milli>(Steady::now()-start).count();
}

struct PlanarAux {
    std::vector<uint8_t> expected;
    mmq::probe::Q6NativePlanarLayer layer;
    double initialization_wall_ms=0,allocation_wall_ms=0,conversion_wall_ms=0,upload_wall_ms=0;
    float upload_device_ms=0;
    explicit PlanarAux(Device& dev) {
        if(dev.d.gt!=13 || dev.d.dt!=14 || dev.d.n!=2048 || dev.d.ff!=512 || dev.d.ne!=256 ||
           dev.d.gub!=1024*8*176 || dev.d.db!=np::q6_native_expert) fail("native-planar target requires actual Q5 GU/Q6 down");
        const auto begin=Steady::now();
        expected.resize(np::q6_layer_bytes);
        const auto convert=Steady::now();
        for(size_t e=0;e<np::experts;++e) {
            if(!np::pack_q6_expert(dev.d.weights.data()+e*dev.d.blob+dev.d.gub,dev.d.db,
                                  expected.data()+e*np::q6_expert_bytes,np::q6_expert_bytes))
                fail("Q6 compressed-plane conversion rejected");
        }
        conversion_wall_ms=elapsed_ms(convert);
        const auto allocation=Steady::now();
        auto* gpu=dev.alloc<uint8_t>(np::q6_layer_bytes);
        allocation_wall_ms=elapsed_ms(allocation);
        cudaEvent_t a,b;ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));
        const auto upload_begin=Steady::now();
        ck(cudaEventRecord(a));upload(gpu,expected);ck(cudaEventRecord(b));ck(cudaEventSynchronize(b));
        ck(cudaEventElapsedTime(&upload_device_ms,a,b));
        upload_wall_ms=elapsed_ms(upload_begin);
        cudaEventDestroy(a);cudaEventDestroy(b);
        layer.planes=gpu;layer.plane_bytes=expected.size();
        layer.canonical=dev.w;layer.canonical_bytes=dev.d.weights.size();
        layer.canonical_expert_stride=dev.d.blob;layer.down_offset=dev.d.gub;
        initialization_wall_ms=elapsed_ms(begin);
    }
    Integrity integrity(const Device& dev,const Layout& layout) const {
        Integrity result=dev.integrity(layout);
        InputDigest digest{"q6_native_planar",expected.size()};
        std::vector<uint8_t> chunk(1<<20);
        const auto* gpu=static_cast<const uint8_t*>(layer.planes);
        for(size_t at=0;at<expected.size();at+=chunk.size()) {
            const auto n=std::min(chunk.size(),expected.size()-at);
            ck(cudaMemcpy(chunk.data(),gpu+at,n,cudaMemcpyDeviceToHost));
            for(size_t i=0;i<n;++i) {
                digest.different_bytes+=chunk[i]!=expected[at+i];
                digest.expected_hash=(digest.expected_hash^expected[at+i])*1099511628211ull;
                digest.device_hash=(digest.device_hash^chunk[i])*1099511628211ull;
            }
        }
        result.input_bytes+=digest.bytes;result.input_different+=digest.different_bytes;
        result.inputs.push_back(digest);
        return result;
    }
};

static void chain(Device& dev,const Layout& layout,const PlanarAux& aux,bool candidate,ProductDispatch* dispatch) {
    if(!candidate) {dev.run_phased(layout,0,0,dispatch,true);return;}
    const auto& d=dev.d;
    mmq::quantize_scatter(dev.x,dev.slot,dev.src,dev.xq,d.gt,d.n,d.n,d.t,d.k,nullptr);
    dev.phased_product(layout,false,0,dispatch,true);
    mmq::swiglu(dev.gu,dev.h,d.t*d.k,d.ff,false,nullptr);
    mmq::quantize(dev.h,nullptr,dev.hq,d.dt,d.ff,d.ff,d.t*d.k,nullptr);
    mmq::probe::BucketRequest request;
    auto& p=request.product;
    p.type=d.dt;p.w_rows=d.n;p.w_cols=d.ff;p.xq=dev.hq;
    p.bounds=dev.bounds;p.host_bounds=layout.bounds.data();p.ids=dev.identity;
    p.total_rows=d.t*d.k;p.dst=dev.out;p.ld_dst=p.w_rows;p.tile_hint=0;
    p.qwen4_resident=true;p.n=layout.order.size();request.group_count=layout.groups.size();
    for(size_t j=0;j<layout.order.size();++j) request.weights[j]=dev.w+layout.order[j]*d.blob+d.gub;
    for(size_t g=0;g<layout.groups.size();++g) {
        const auto& group=layout.groups[g];request.groups[g]={group.first,group.last-group.first,group.maxr};
    }
    mmq::probe::BucketReceipt receipt;
    mmq::probe::run_q6_native_planar_bucketed(request,aux.layer,nullptr,dispatch?&receipt:nullptr);
    if(dispatch) dispatch->add(true,receipt);
}

static void fixed_optional_env(const char* name,const char* expected) {
    const char* value=std::getenv(name);
    if(value && std::strcmp(value,expected)!=0) fail("unexpected control for fixed Q6 native-planar experiment");
}

int main(int argc,char** argv) {
    if(argc!=6) fail("usage: qwen4_mmq_native_planar_probe manifest capture iterations prefix_tokens control|planar");
    const bool candidate=std::strcmp(argv[5],"planar")==0;
    if(!candidate && std::strcmp(argv[5],"control")!=0) fail("arm must be control or planar");
    char* end=nullptr;const long iters=std::strtol(argv[3],&end,10);
    if(!*argv[3] || *end || iters<1 || iters>100) fail("bad iterations");
    const long prefix=std::strtol(argv[4],&end,10);
    if(!*argv[4] || *end || prefix<0 || prefix>8192) fail("bad token prefix");
    for(const char* flag:{"STRATA_MMQ_PROBE_Q4K_I64","STRATA_MMQ_PROBE_Q4K_WAVE8",
                         "STRATA_MMQ_PROBE_Q4K_EXPAND","STRATA_MMQ_PROBE_Q4K_LDS_UNPACK"}) fixed_optional_env(flag,"0");
    fixed_optional_env("STRATA_MMQ_PROBE_ORDERS","full");
    fixed_optional_env("STRATA_MMQ_PROBE_SCHEDULES","bucketed");
    fixed_optional_env("STRATA_MMQ_PROBE_GU_HINTS","0");fixed_optional_env("STRATA_MMQ_PROBE_DOWN_HINTS","0");
    fixed_optional_env("STRATA_MMQ_PROBE_DEFAULT_ONLY","1");
    if(!mmq::qwen4_resident_requested() || mmq::qwen4_compact_requested()) fail("fixed resident bucket mode required");
    Data d(argv[1],argv[2],int(prefix));
    if(d.gt!=13 || d.dt!=14 || !mmq::fits(d.gt,2*d.ff) || !mmq::fits(d.dt,d.n)) fail("Q5/Q6 actual pair and native MMQ eligibility required");
    cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,0));
#if defined(GGML_USE_HIP)
    if(std::strncmp(prop.gcnArchName,"gfx906",6)!=0 || (prop.gcnArchName[6]!=0 && prop.gcnArchName[6]!=':')) fail("gfx906 only");
#else
    fail("native-planar probe requires HIP gfx906");
#endif
    Device dev(d);PlanarAux aux(dev);Layout base(d,0);
    dev.set(base);dev.poison();dev.run(base,0,0);ck(cudaDeviceSynchronize());
    const auto reference=dev.canonical(base),reference_gu=dev.canonical(base,dev.gu,2*d.ff);
    if(!compare(reference,reference).exact() || !compare(reference_gu,reference_gu).exact()) fail("nonfinite/unwritten gathered oracle");
    if(!aux.integrity(dev,base).exact()) fail("gathered oracle integrity failed");
    Layout layout(d,1);dev.set(layout);ProductDispatch dispatch;std::vector<float> samples;
    cudaEvent_t a,b;ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));
    for(int i=-3;i<iters;++i) {
        ck(cudaEventRecord(a));chain(dev,layout,aux,candidate,i==-3?&dispatch:nullptr);
        ck(cudaEventRecord(b));ck(cudaEventSynchronize(b));
        float ms;ck(cudaEventElapsedTime(&ms,a,b));if(i>=0)samples.push_back(ms);
    }
    const auto timed=compare(dev.canonical(layout),reference);
    const auto timed_integrity=aux.integrity(dev,layout);
    dev.poison();chain(dev,layout,aux,candidate,nullptr);ck(cudaDeviceSynchronize());
    const auto down=compare(dev.canonical(layout),reference);
    const auto gu=compare(dev.canonical(layout,dev.gu,2*d.ff),reference_gu);
    const auto replay_integrity=aux.integrity(dev,layout);
    const bool exact=timed.exact() && down.exact() && gu.exact() && timed_integrity.exact() && replay_integrity.exact();
    const float ms=median(samples);
    std::printf("{\"kind\":\"MICRO_Q6_NATIVE_PLANAR\",\"arm\":\"%s\",\"pair\":[13,14],\"tokens\":%lld,\"order\":\"full\",\"schedule\":\"bucketed\",\"grid\":\"bucketed_compact\",\"gu_hint\":0,\"down_hint\":0,\"active_experts\":%zu,\"chain_ms\":%.6f,\"iterations\":%ld,\"exact\":%s",candidate?"planar":"control",(long long)d.t,layout.order.size(),ms,iters,exact?"true":"false");
    std::printf(",\"oracle\":\"poisoned_replay_gu_down_v1\",\"timed_different\":%zu,\"timed_nonfinite\":%zu,\"different\":%zu,\"values\":%zu,\"nonfinite\":%zu,\"down_poison_words\":%zu,\"gu_different\":%zu,\"gu_values\":%zu,\"gu_nonfinite\":%zu,\"gu_poison_words\":%zu",timed.different,timed.nonfinite,down.different,reference.size(),down.nonfinite,down.poison_words,gu.different,reference_gu.size(),gu.nonfinite,gu.poison_words);
    std::printf(",\"q6_native_planar_applied_down_launches\":%llu,\"canonical_weights_retained\":true,\"auxiliary_bytes\":%zu,\"auxiliary_initializations\":1,\"per_chain_repack_launches\":0",candidate?(unsigned long long)dispatch.down_launches:0ull,np::q6_layer_bytes);
    std::printf(",\"auxiliary_initialization\":{\"wall_ms\":%.6f,\"conversion_wall_ms\":%.6f,\"device_allocation_wall_ms\":%.6f,\"upload_wall_ms\":%.6f,\"upload_device_ms\":%.6f,\"scope\":\"one_layer_host_aux_allocation_conversion_device_allocation_upload\"},\"first_use_serial_estimate_ms\":%.6f",aux.initialization_wall_ms,aux.conversion_wall_ms,aux.allocation_wall_ms,aux.upload_wall_ms,aux.upload_device_ms,aux.initialization_wall_ms+ms);
    std::printf(",\"integrity_oracle\":\"device_canary_inputs_v1\",\"reference_integrity_pass\":true");
    timed_integrity.print("timed_integrity");replay_integrity.print("replay_integrity");dispatch.print();
    std::printf(",\"samples_ms\":[");for(size_t i=0;i<samples.size();++i)std::printf("%s%.6f",i?",":"",samples[i]);
    std::printf("]}\n");std::fflush(stdout);
    cudaEventDestroy(a);cudaEventDestroy(b);
    return exact?0:2;
}
