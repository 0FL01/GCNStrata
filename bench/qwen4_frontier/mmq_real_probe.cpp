// Real Qwen4 routed MoE chain, using existing MMQ products and native bytes.
// argv: offset-manifest capture.bin [iterations=12]. Capture comes from
// STRATA_DUMP_MOE_INPUT / STRATA_DUMP_MOE_LAYER: T,N,K / X / route IDs.
// MICRO: includes activation quantize, device gather, GU, SwiGLU, hidden
// quantize, down. Host grouping is outside timing. No E2E rate is reported.
#include "strata/prefill/moe_mmq.hpp"
#include "mmq_bucketed_probe.hpp"
#include "../../src/prefill/mmq_resident_sort.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace mmq = strata::prefill::mmq;
static void fail(const char* s) { std::fprintf(stderr,"mmq_real_probe: %s\n",s); std::exit(1); }
static void ck(cudaError_t e) { if(e!=cudaSuccess) fail(cudaGetErrorString(e)); }
template<class T> static T* alloc(size_t n) { T* p=nullptr; ck(cudaMalloc((void**)&p,n*sizeof(T))); return p; }
template<class T> static void upload(T* p,const std::vector<T>& v) { ck(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice)); }
template<class T> static void read(std::ifstream& f,T* p,size_t n) { if(!f.read((char*)p,n*sizeof(T))) fail("truncated input"); }
static float median(std::vector<float> v) { std::sort(v.begin(),v.end()); return v[v.size()/2]; }

static std::vector<int> hint_list(const char* text) {
    std::vector<int> out;
    std::istringstream input(text ? text : "0"); std::string part;
    while(std::getline(input,part,',')) {
        char* end=nullptr; long v=std::strtol(part.c_str(),&end,10);
        if(part.empty() || !end || *end || !(v==0||v==8||v==16||v==24||v==32||v==40||v==48||v==64)) fail("bad product hint list");
        if(std::find(out.begin(),out.end(),(int)v)==out.end()) out.push_back((int)v);
    }
    if(out.empty() || (text && *text && text[std::strlen(text)-1]==',')) fail("empty product hint list");
    return out;
}
static std::vector<int> order_list(const char* text) {
    if(!text) return {0,1,2};
    std::vector<int> out; std::istringstream input(text); std::string part;
    while(std::getline(input,part,',')) {
        const int v=part=="id"?0:part=="full"?1:part=="sorted"?2:-1;
        if(v<0) fail("bad order list");
        if(std::find(out.begin(),out.end(),v)==out.end()) out.push_back(v);
    }
    if(out.empty() || text[std::strlen(text)-1]==',') fail("empty order list");
    return out;
}
struct ProductDispatch {
    std::map<int,int> gu_j,down_j;
    uint64_t gu_launches=0,down_launches=0,gu_ctas=0,down_ctas=0,gu_rectangular=0,down_rectangular=0;
    void add(bool down,const mmq::LaunchReceipt& r) {
        if(!r.j) return;
        ++(down ? down_j : gu_j)[r.j]; ++(down ? down_launches : gu_launches);
        (down ? down_ctas : gu_ctas)+=r.ctas;
        (down ? down_rectangular : gu_rectangular)+=r.rectangular_ctas;
    }
    void add(bool down,const mmq::probe::BucketReceipt& r) {
        for(int j=1;j<=64;j++) if(r.selected_j_groups[j]) (down ? down_j : gu_j)[j]+=r.selected_j_groups[j];
        (down ? down_launches : gu_launches)+=r.launches;
        (down ? down_ctas : gu_ctas)+=r.ctas;
        (down ? down_rectangular : gu_rectangular)+=r.rectangular_ctas;
    }
    void print() const {
        auto histogram=[](const char* name,const std::map<int,int>& h) {
            std::printf(",\"%s\":{",name); bool first=true;
            for(const auto& [j,n]:h) {std::printf("%s\"%d\":%d",first?"":",",j,n);first=false;}
            std::printf("}");
        };
        histogram("gu_selected_j_groups",gu_j); histogram("down_selected_j_groups",down_j);
        std::printf(",\"gu_launches\":%llu,\"down_launches\":%llu,\"gu_ctas\":%llu,\"down_ctas\":%llu,\"gu_rectangular_ctas\":%llu,\"down_rectangular_ctas\":%llu",
            (unsigned long long)gu_launches,(unsigned long long)down_launches,(unsigned long long)gu_ctas,
            (unsigned long long)down_ctas,(unsigned long long)gu_rectangular,(unsigned long long)down_rectangular);
    }
};

static std::vector<int> schedule_list(const char* text) {
    if(!text) return {0};
    std::vector<int> out; std::istringstream input(text); std::string part;
    while(std::getline(input,part,',')) {
        const int v=part=="grouped"?0:part=="phased"?1:part=="bucketed"?2:-1;
        if(v<0) fail("bad schedule list");
        if(std::find(out.begin(),out.end(),v)==out.end()) out.push_back(v);
    }
    if(out.empty() || text[std::strlen(text)-1]==',') fail("empty schedule list");
    return out;
}

struct Data {
    int gt,dt,n,ff,ne; int64_t t,k;
    size_t gub,db,blob;
    std::vector<uint8_t> weights;
    std::vector<float> x;
    std::vector<int32_t> ids;
    Data(const char* meta,const char* capture,int prefix=0) {
        std::ifstream mf(meta); std::string magic,path;
        std::getline(mf,magic); if(magic!="QWEN4_MMQ_META_V1") fail("bad metadata magic");
        mf>>gt>>dt>>n>>ff>>ne; mf.ignore(1000,'\n'); std::getline(mf,path);
        uint64_t go,uo,d_o; mf>>go>>uo>>d_o; if(!mf) fail("bad metadata");
        if(n!=2048 || ff!=512 || ne!=256 || !((gt==12&&dt==13)||(gt==23&&dt==13)||(gt==13&&dt==14))) fail("unsupported model geometry");
        gub=mmq::matrix_bytes(gt,2*ff,n); db=mmq::matrix_bytes(dt,n,ff); blob=gub+db;
        weights.resize(ne*blob+4096,0);
        std::ifstream wf(path,std::ios::binary); if(!wf) fail("cannot open GGUF");
        for(int e=0;e<ne;e++) {
            uint8_t* b=weights.data()+e*blob;
            wf.seekg(go+e*(gub/2)); read(wf,b,gub/2);
            wf.seekg(uo+e*(gub/2)); read(wf,b+gub/2,gub/2);
            wf.seekg(d_o+e*db); read(wf,b+gub,db);
        }
        std::ifstream cf(capture,std::ios::binary); int64_t cn;
        read(cf,&t,1); read(cf,&cn,1); read(cf,&k,1);
        if(cn!=n || k!=8 || t<1 || t>8192) fail("capture geometry mismatch");
        x.resize(t*n); ids.resize(t*k); read(cf,x.data(),x.size()); read(cf,ids.data(),ids.size());
        for(int32_t id:ids) if(id<0||id>=ne) fail("capture route out of range");
        if(prefix) {
            if(prefix<1 || prefix>t) fail("prefix outside captured rows");
            t=prefix; x.resize(t*n); ids.resize(t*k);
        }
    }
};

struct Group { int first,last,r0,nr,maxr; };
struct Layout {
    std::vector<int32_t> order,counts,off,slot,src,bounds,back;
    std::vector<Group> groups;
    double inflation=0;
    explicit Layout(const Data& d,int sorted):counts(d.ne),off(d.ne+1),slot(d.t*d.k),src(d.t*d.k),back(d.t*d.k) {
        for(auto id:d.ids) counts[id]++;
        for(int e=0;e<d.ne;e++) if(counts[e]) order.push_back(e);
        // Keep the original descending full sort as a historical comparator.
        if(sorted==2) std::stable_sort(order.begin(),order.end(),[&](int a,int b){return counts[a]>counts[b];});
        int at=0; for(auto e:order) {off[e]=at; at+=counts[e];}
        auto cursor=off;
        for(size_t p=0;p<d.ids.size();p++) {int q=cursor[d.ids[p]]++; slot[p]=q; src[q]=p/d.k; back[q]=p;}
        if(sorted==1) {
            // Exact runtime helper: ascending counts, ID ties, tail untouched.
            strata::prefill::detail::mmq_resident_sort_rows(d.ids.data(),d.t*d.k,d.k,
                counts,off,order,slot.data(),src.data(),
                strata::prefill::detail::mmq_resident_sort_span(order.size(),16,true));
            for(size_t p=0;p<d.ids.size();p++) back[slot[p]]=p;
        }
        const int ng=(order.size()+15)/16;
        bounds.resize(order.size()+1+ng*17);
        for(size_t j=0;j<order.size();j++) bounds[j]=off[order[j]];
        bounds[order.size()]=at;
        for(int g=0;g<ng;g++) {
            int j0=g*16,j1=std::min<int>(order.size(),j0+16),maxr=0;
            for(int j=j0;j<j1;j++) maxr=std::max(maxr,counts[order[j]]);
            for(int i=0;i<=16;i++) bounds[order.size()+1+g*17+i]=bounds[std::min<int>(order.size(),j0+i)]-bounds[j0];
            groups.push_back({j0,j1,bounds[j0],bounds[j1]-bounds[j0],maxr});
            inflation+=(j1-j0)*maxr;
        }
        inflation/=at;
    }
};

struct Device {
    const Data& d;
    uint8_t *w,*gub,*db,*xq,*hq;
    float *x,*gu,*h,*out;
    int32_t *slot,*src,*bounds,*identity;
    mmq::Context ctx;
    explicit Device(const Data& q):d(q) {
        const size_t rows=d.t*d.k;
        w=alloc<uint8_t>(d.weights.size()); upload(w,d.weights);
        x=alloc<float>(d.x.size()); upload(x,d.x);
        gub=alloc<uint8_t>(16*d.gub+4096); db=alloc<uint8_t>(16*d.db+4096);
        xq=alloc<uint8_t>(mmq::q8_bytes(rows,d.n)); hq=alloc<uint8_t>(mmq::q8_bytes(rows,d.ff));
        gu=alloc<float>(rows*2*d.ff); h=alloc<float>(rows*d.ff); out=alloc<float>(rows*d.n);
        slot=alloc<int32_t>(rows); src=alloc<int32_t>(rows); identity=alloc<int32_t>(rows); bounds=alloc<int32_t>(d.ne+1+17*((d.ne+15)/16));
        mmq::iota(identity,rows,nullptr);
    }
    ~Device() { for(void* p:{(void*)w,(void*)gub,(void*)db,(void*)xq,(void*)hq,(void*)x,(void*)gu,(void*)h,(void*)out,(void*)slot,(void*)src,(void*)bounds,(void*)identity}) cudaFree(p); }
    void set(const Layout& l) {upload(slot,l.slot); upload(src,l.src); upload(bounds,l.bounds);}
    void run(const Layout& l,int gu_hint,int down_hint,bool direct=false,ProductDispatch* dispatch=nullptr) {
        mmq::LaunchReceipt receipt;
        mmq::quantize_scatter(x,slot,src,xq,d.gt,d.n,d.n,d.t,d.k,nullptr);
        for(size_t gi=0;gi<l.groups.size();gi++) {
            const auto& g=l.groups[gi]; mmq::GatherGroup gg; gg.n=g.last-g.first;
            for(int j=g.first;j<g.last;j++) gg.blob[j-g.first]=w+l.order[j]*d.blob;
            mmq::WeightTab tg,td;
            if(direct) {
                for(int j=0;j<gg.n;j++) {tg.p[j]=gg.blob[j];td.p[j]=gg.blob[j]+d.gub;}
            } else if(!mmq::gather_native_group(gg,d.gub/2,d.gub/2,d.gub,d.db,gub,d.gub,db,d.db,nullptr,0,nullptr,4096)) fail("gather refused");
            mmq::Product p; p.w=gub; p.type=d.gt; p.w_rows=2*d.ff; p.w_cols=d.n; p.expert_bytes=d.gub;
            p.n=gg.n; p.xq=xq; p.bounds=bounds+g.first; p.ids=identity; p.total_rows=d.t*d.k;
            p.max_rows=g.maxr; p.dst=gu; p.ld_dst=2*d.ff; p.tile_hint=gu_hint;
            p.tab=direct?&tg:nullptr; p.qwen4_resident=direct;
            p.host_bounds=l.bounds.data()+g.first;
            p.launch_receipt=dispatch && direct?&receipt:nullptr;
            ctx.run(p,nullptr);
            if(dispatch && direct) dispatch->add(false,receipt);
            mmq::swiglu(gu+g.r0*2*d.ff,h+g.r0*d.ff,g.nr,d.ff,false,nullptr);
            mmq::quantize(h+g.r0*d.ff,nullptr,hq,d.dt,d.ff,d.ff,g.nr,nullptr);
            p.w=db; p.type=d.dt; p.w_rows=d.n; p.w_cols=d.ff; p.expert_bytes=d.db;
            p.xq=hq; p.bounds=bounds+l.order.size()+1+gi*17; p.total_rows=g.nr;
            p.dst=out+g.r0*d.n; p.ld_dst=d.n;
            p.tile_hint=down_hint;
            p.tab=direct?&td:nullptr;
            p.host_bounds=l.bounds.data()+l.order.size()+1+gi*17;
            ctx.run(p,nullptr);
            if(dispatch && direct) dispatch->add(true,receipt);
        }
    }
    void phased_product(const Layout& l,bool down,int hint,ProductDispatch* dispatch,bool bucketed) {
        mmq::Product p;
        p.type=down?d.dt:d.gt; p.w_rows=down?d.n:2*d.ff; p.w_cols=down?d.ff:d.n;
        p.xq=down?hq:xq; p.bounds=bounds; p.host_bounds=l.bounds.data(); p.ids=identity;
        p.total_rows=d.t*d.k; p.dst=down?out:gu; p.ld_dst=p.w_rows; p.tile_hint=hint;
        p.qwen4_resident=true;
        if(bucketed) {
#if defined(STRATA_QWEN4_MMQ_BUCKET_PROBE)
            mmq::probe::BucketRequest request;
            p.n=l.order.size(); request.product=p; request.group_count=l.groups.size();
            for(size_t j=0;j<l.order.size();j++) request.weights[j]=w+l.order[j]*d.blob+(down?d.gub:0);
            for(size_t g=0;g<l.groups.size();g++) {
                const auto& group=l.groups[g]; request.groups[g]={group.first,group.last-group.first,group.maxr};
            }
            mmq::probe::BucketReceipt receipt;
            mmq::probe::run_bucketed(request,nullptr,dispatch?&receipt:nullptr);
            if(dispatch) dispatch->add(down,receipt);
#else
            fail("bucketed schedule requires the qwen4_mmq_bucket_probe target");
#endif
            return;
        }
        mmq::LaunchReceipt receipt;
        for(const auto& group:l.groups) {
            mmq::WeightTab tab;
            p.n=group.last-group.first; p.max_rows=group.maxr;
            for(int j=0;j<p.n;j++) tab.p[j]=w+l.order[group.first+j]*d.blob+(down?d.gub:0);
            p.tab=&tab; p.bounds=bounds+group.first; p.host_bounds=l.bounds.data()+group.first;
            p.launch_receipt=dispatch?&receipt:nullptr;
            ctx.run(p,nullptr);
            if(dispatch) dispatch->add(down,receipt);
        }
    }
    void run_phased(const Layout& l,int gu_hint,int down_hint,ProductDispatch* dispatch,bool bucketed) {
        mmq::quantize_scatter(x,slot,src,xq,d.gt,d.n,d.n,d.t,d.k,nullptr);
        phased_product(l,false,gu_hint,dispatch,bucketed);
        mmq::swiglu(gu,h,d.t*d.k,d.ff,false,nullptr);
        mmq::quantize(h,nullptr,hq,d.dt,d.ff,d.ff,d.t*d.k,nullptr);
        phased_product(l,true,down_hint,dispatch,bucketed);
    }
    std::vector<float> canonical(const Layout& l) {
        std::vector<float> tmp(d.t*d.k*d.n),v(tmp.size());
        ck(cudaMemcpy(tmp.data(),out,tmp.size()*4,cudaMemcpyDeviceToHost));
        for(size_t r=0;r<l.back.size();r++) std::memcpy(v.data()+(size_t)l.back[r]*d.n,tmp.data()+r*d.n,d.n*4);
        return v;
    }
};

int main(int argc,char** argv) {
    if(argc<3 || argc>5) fail("usage: mmq_real_probe manifest.txt capture.bin [iterations] [prefix_tokens]");
    int iters=argc>=4?std::atoi(argv[3]):12; if(iters<1 || iters>100) fail("bad iterations");
    Data d(argv[1],argv[2],argc>=5?std::atoi(argv[4]):0);
    if(!mmq::fits(d.gt,2*d.ff)||!mmq::fits(d.dt,d.n)) fail("MMQ not eligible (set STRATA_MMQ_KQ=1)");
    cudaDeviceProp prop{}; ck(cudaGetDeviceProperties(&prop,0));
    std::fprintf(stderr,"MICRO device=%s T=%lld N=%d FF=%d NE=%d K=%lld pair=%d/%d whole=%d/%d\n",prop.name,(long long)d.t,d.n,d.ff,d.ne,(long long)d.k,d.gt,d.dt,mmq::whole_tiles(d.gt,2*d.ff,16),mmq::whole_tiles(d.dt,d.n,16));
    Device dev(d); Layout base(d,false); dev.set(base); dev.run(base,0,0); ck(cudaDeviceSynchronize());
    auto reference=dev.canonical(base);
    const bool direct=mmq::qwen4_resident_requested();
    if(direct && (!mmq::qwen4_tab_fits(d.gt,2*d.ff,d.n)||!mmq::qwen4_tab_fits(d.dt,d.n,d.ff))) fail("resident table admission failed");
    std::fprintf(stderr,"measured backend=%s compact=%d; reference=gather,id,hint0\n",direct?"resident":"gather",(int)mmq::qwen4_compact_requested());
    cudaEvent_t e0,e1; ck(cudaEventCreate(&e0)); ck(cudaEventCreate(&e1));
    const char* quick=std::getenv("STRATA_MMQ_PROBE_DEFAULT_ONLY");
    const std::vector<int> hints=quick && std::strcmp(quick,"1")==0 ? std::vector<int>{0} : std::vector<int>{0,8,16,24,32,40,48,64};
    const char* gu_hints=std::getenv("STRATA_MMQ_PROBE_GU_HINTS");
    const char* down_hints=std::getenv("STRATA_MMQ_PROBE_DOWN_HINTS");
    const bool independent=gu_hints || down_hints;
    std::vector<std::pair<int,int>> pairs;
    if(independent) for(int gh:hint_list(gu_hints)) for(int dh:hint_list(down_hints)) pairs.emplace_back(gh,dh);
    else for(int h:hints) pairs.emplace_back(h,h);
    const auto orders=order_list(std::getenv("STRATA_MMQ_PROBE_ORDERS"));
    const auto schedules=schedule_list(std::getenv("STRATA_MMQ_PROBE_SCHEDULES"));
    if(!direct && std::any_of(schedules.begin(),schedules.end(),[](int s){return s!=0;})) fail("phased schedules require resident mode");
    const bool collect_dispatch=independent || schedules.size()>1 || schedules[0]!=0;
    for(int sorted:orders) for(int schedule:schedules) for(const auto& [gu_hint,down_hint]:pairs) {
        Layout l(d,sorted); dev.set(l); std::vector<float> ts; ProductDispatch dispatch;
        for(int i=-3;i<iters;i++) {
            auto* receipt=collect_dispatch && i==-3?&dispatch:nullptr;
            ck(cudaEventRecord(e0));
            if(schedule) dev.run_phased(l,gu_hint,down_hint,receipt,schedule==2);
            else dev.run(l,gu_hint,down_hint,direct,receipt);
            ck(cudaEventRecord(e1));ck(cudaEventSynchronize(e1));float ms;ck(cudaEventElapsedTime(&ms,e0,e1));if(i>=0)ts.push_back(ms);
        }
        auto output=dev.canonical(l); size_t diff=0,nonfinite=0; double maxabs=0;
        for(size_t i=0;i<output.size();i++) {
            if(std::memcmp(&output[i],&reference[i],4)) diff++;
            if(!std::isfinite(output[i])) nonfinite++;
            maxabs=std::max(maxabs,std::fabs((double)output[i]-reference[i]));
        }
        const float ms=median(ts);
        const double ops=6.0*d.t*d.k*d.n*d.ff;
        const int hint=gu_hint==down_hint?gu_hint:-1;
        std::printf("{\"kind\":\"MICRO\",\"pair\":[%d,%d],\"tokens\":%lld,\"order\":\"%s\",\"hint\":%d,\"gu_hint\":%d,\"down_hint\":%d,\"active_experts\":%zu,\"max_row_inflation\":%.5f,\"chain_ms\":%.6f,\"equiv_tops\":%.6f,\"different\":%zu,\"values\":%zu,\"max_abs\":%.9g,\"nonfinite\":%zu,\"iterations\":%d",d.gt,d.dt,(long long)d.t,sorted==2?"sorted":sorted==1?"full":"id",hint,gu_hint,down_hint,l.order.size(),l.inflation,ms,ops/(ms*1e9),diff,output.size(),maxabs,nonfinite,iters);
        std::printf(",\"schedule\":\"%s\",\"grid\":\"%s\"",schedule==2?"bucketed":schedule==1?"phased":"grouped",
            schedule==2?"bucketed_compact":mmq::qwen4_compact_requested()?"group_compact":"group_rectangular");
        if(collect_dispatch) dispatch.print();
        std::printf("}\n");
        std::fflush(stdout);
    }
    cudaEventDestroy(e0);cudaEventDestroy(e1);
}
