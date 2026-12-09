// Real Qwen4 routed MoE chain, using existing MMQ products and native bytes.
// argv: offset-manifest capture.bin [iterations=12]. Capture comes from
// STRATA_DUMP_MOE_INPUT / STRATA_DUMP_MOE_LAYER: T,N,K / X / route IDs.
// MICRO: includes activation quantize, device gather, GU, SwiGLU, hidden
// quantize, down. Host grouping is outside timing. No E2E rate is reported.
#include "strata/prefill/moe_mmq.hpp"
#include "mmq_bucketed_probe.hpp"
#include "mmq_i64_probe.hpp"
#include "mmq_wave8_probe.hpp"
#include "mmq_expanded_probe.hpp"
#include "../../src/prefill/mmq_resident_sort.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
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
namespace expanded = mmq::probe::expanded;
static void fail(const char* s) { std::fprintf(stderr,"mmq_real_probe: %s\n",s); std::exit(1); }
static void ck(cudaError_t e) { if(e!=cudaSuccess) fail(cudaGetErrorString(e)); }
template<class T> static T* alloc(size_t n) { T* p=nullptr; ck(cudaMalloc((void**)&p,n*sizeof(T))); return p; }
template<class T> static void upload(T* p,const std::vector<T>& v) { ck(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice)); }
template<class T> static void read(std::ifstream& f,T* p,size_t n) { if(!f.read((char*)p,n*sizeof(T))) fail("truncated input"); }
static float median(std::vector<float> v) { std::sort(v.begin(),v.end()); return v[v.size()/2]; }

struct Comparison {
    size_t different=0, nonfinite=0, poison_words=0;
    double max_abs=0;
    bool exact() const { return different==0 && nonfinite==0; }
};
static Comparison compare(const std::vector<float>& value,const std::vector<float>& reference) {
    if(value.size()!=reference.size()) fail("oracle extent mismatch");
    Comparison result;
    for(size_t i=0;i<value.size();i++) {
        uint32_t bits; std::memcpy(&bits,&value[i],sizeof(bits));
        result.poison_words+=bits==0xffffffffu;
        result.different+=std::memcmp(&value[i],&reference[i],sizeof(float))!=0;
        if(!std::isfinite(value[i])) ++result.nonfinite;
        else if(std::isfinite(reference[i])) result.max_abs=std::max(result.max_abs,std::fabs((double)value[i]-reference[i]));
    }
    return result;
}

static bool i64_requested() {
    const char* text=std::getenv("STRATA_MMQ_PROBE_Q4K_I64");
    if(!text || std::strcmp(text,"0")==0) return false;
    if(std::strcmp(text,"1")!=0) fail("STRATA_MMQ_PROBE_Q4K_I64 must be 0 or 1");
#if defined(STRATA_QWEN4_MMQ_I64_PROBE)
    return true;
#else
    fail("Q4_K I64 requires the qwen4_mmq_i64_probe target");
    return false;
#endif
}

static bool wave8_requested() {
    const char* text=std::getenv("STRATA_MMQ_PROBE_Q4K_WAVE8");
    if(!text || std::strcmp(text,"0")==0) return false;
    if(std::strcmp(text,"1")!=0) fail("STRATA_MMQ_PROBE_Q4K_WAVE8 must be 0 or 1");
#if defined(STRATA_QWEN4_MMQ_WAVE8_PROBE)
    return true;
#else
    fail("Q4_K eight-wave requires the qwen4_mmq_wave8_probe target");
    return false;
#endif
}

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
static bool expanded_requested() {
    const char* text=std::getenv("STRATA_MMQ_PROBE_Q4K_EXPAND");
    if(!text || std::strcmp(text,"0")==0) return false;
    if(std::strcmp(text,"1")!=0) fail("STRATA_MMQ_PROBE_Q4K_EXPAND must be 0 or 1");
#if defined(STRATA_QWEN4_MMQ_EXPANDED_PROBE)
    return true;
#else
    fail("ephemeral Q4_K expansion requires qwen4_mmq_expanded_probe");
    return false;
#endif
}
static bool lds_unpack_requested() {
    const char* text=std::getenv("STRATA_MMQ_PROBE_Q4K_LDS_UNPACK");
    if(!text || std::strcmp(text,"0")==0) return false;
    if(std::strcmp(text,"1")!=0) fail("STRATA_MMQ_PROBE_Q4K_LDS_UNPACK must be 0 or 1");
#if defined(STRATA_QWEN4_MMQ_EXPANDED_PROBE)
    return true;
#else
    fail("Q4_K LDS unpack requires qwen4_mmq_expanded_probe");
    return false;
#endif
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
    int q4k_i64_gu_groups=0;
    int q4k_wave8_gu_groups=0;
    int q4k_expanded_gu_groups=0,q4k_lds_gu_groups=0,expansion_launches=0;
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

struct InputDigest {
    const char* name;
    size_t bytes=0,different_bytes=0;
    uint64_t expected_hash=14695981039346656037ull,device_hash=14695981039346656037ull;
};
struct Integrity {
    size_t guard_allocations=0,guard_words=0,guard_different=0;
    size_t q8_guard_bytes=0,q8_guard_different=0,input_bytes=0,input_different=0;
    std::vector<InputDigest> inputs;
    bool exact() const { return guard_different==0 && q8_guard_different==0 && input_different==0; }
    void print(const char* name) const {
        std::printf(",\"%s\":{\"exact\":%s,\"guard_allocations\":%zu,\"guard_words_checked\":%zu,\"guard_different_words\":%zu,\"q8_guard_bytes_checked\":%zu,\"q8_guard_different_bytes\":%zu,\"input_bytes_checked\":%zu,\"input_different_bytes\":%zu,\"input_hash\":\"fnv1a64\",\"inputs\":[",
            name,exact()?"true":"false",guard_allocations,guard_words,guard_different,q8_guard_bytes,q8_guard_different,input_bytes,input_different);
        for(size_t i=0;i<inputs.size();++i) {
            const auto& d=inputs[i];
            std::printf("%s{\"name\":\"%s\",\"bytes\":%zu,\"different_bytes\":%zu,\"expected_hash\":\"%016llx\",\"device_hash\":\"%016llx\"}",i?",":"",d.name,d.bytes,d.different_bytes,
                (unsigned long long)d.expected_hash,(unsigned long long)d.device_hash);
        }
        std::printf("]}");
    }
};

struct Device {
    const Data& d;
    bool q4k_i64=false;
    bool q4k_wave8=false;
    bool q4k_expanded=false,q4k_lds=false;
    mmq::probe::Q4KExpandedLayer expanded_layer;
    uint8_t *w,*gub,*db,*xq,*hq;
    float *x,*gu,*h,*out;
    int32_t *slot,*src,*bounds,*identity;
    mmq::Context ctx;
    static constexpr size_t guard_words=64,guard_bytes=guard_words*sizeof(uint32_t);
    // The original Q8 load guard is part of each payload, distinct from the
    // new outer canaries. Preserve its layout and the original poison bytes.
    static constexpr size_t q8_guard_bytes=128*144;
    struct Allocation {uint8_t* base;size_t payload_bytes;};
    std::vector<Allocation> allocations;
    static uint32_t canary(size_t allocation,size_t side,size_t word) {
        return 0xa5b60000u ^ (uint32_t(allocation+1)*0x9e3779b9u) ^
            (uint32_t(side+1)*0x7f4a7c15u) ^ uint32_t(word);
    }
    template<class T> T* alloc(size_t n) {
        if(n>(SIZE_MAX-2*guard_bytes)/sizeof(T)) fail("guarded allocation overflow");
        const size_t bytes=n*sizeof(T),index=allocations.size();
        auto* base=::alloc<uint8_t>(bytes+2*guard_bytes);
        std::array<uint32_t,guard_words> marker;
        for(size_t side=0;side<2;++side) {
            for(size_t i=0;i<guard_words;++i) marker[i]=canary(index,side,i);
            ck(cudaMemcpy(base+(side?guard_bytes+bytes:0),marker.data(),guard_bytes,cudaMemcpyHostToDevice));
        }
        allocations.push_back({base,bytes});
        return reinterpret_cast<T*>(base+guard_bytes);
    }
    explicit Device(const Data& q):d(q) {
        const size_t rows=d.t*d.k;
        w=alloc<uint8_t>(d.weights.size()); upload(w,d.weights);
        x=alloc<float>(d.x.size()); upload(x,d.x);
        gub=alloc<uint8_t>(16*d.gub+4096); db=alloc<uint8_t>(16*d.db+4096);
        xq=alloc<uint8_t>(mmq::q8_bytes(rows,d.n)); hq=alloc<uint8_t>(mmq::q8_bytes(rows,d.ff));
        gu=alloc<float>(rows*2*d.ff); h=alloc<float>(rows*d.ff); out=alloc<float>(rows*d.n);
        // The gathered GGML oracle loads all J IDs, including a partial final
        // column tile. Writeback masks those lanes, but the ID read needs room.
        constexpr size_t identity_guard=128;
        slot=alloc<int32_t>(rows); src=alloc<int32_t>(rows); identity=alloc<int32_t>(rows+identity_guard); bounds=alloc<int32_t>(d.ne+1+17*((d.ne+15)/16));
        mmq::iota(identity,rows+identity_guard,nullptr);
#if defined(STRATA_QWEN4_MMQ_EXPANDED_PROBE)
        if(d.gt!=12 || d.dt!=13 || d.gub!=expanded::native_gu_bytes) fail("expanded target requires actual Q4_K GU/Q5_K down");
        // Same scratch allocation in control and candidate; only candidate
        // executes expansion. Never linked into the runtime or other probes.
        expanded_layer.codes=alloc<uint8_t>(expanded::layer_bytes);
        expanded_layer.capacity=expanded::layer_bytes;
        expanded_layer.original=w;expanded_layer.expert_stride=d.blob;
        expanded_layer.original_bytes=d.weights.size();
#endif
    }
    ~Device() { for(const auto& a:allocations) cudaFree(a.base); }
    void set(const Layout& l) {upload(slot,l.slot); upload(src,l.src); upload(bounds,l.bounds);}
    Integrity integrity(const Layout& l) const {
        // Called after synchronization, never between timed event records.
        Integrity result;
        result.guard_allocations=allocations.size();
        std::array<uint32_t,guard_words> marker;
        for(size_t a=0;a<allocations.size();++a) for(size_t side=0;side<2;++side) {
            const auto& allocation=allocations[a];
            ck(cudaMemcpy(marker.data(),allocation.base+(side?guard_bytes+allocation.payload_bytes:0),guard_bytes,cudaMemcpyDeviceToHost));
            for(size_t i=0;i<guard_words;++i) result.guard_different+=marker[i]!=canary(a,side,i);
            result.guard_words+=guard_words;
        }
        std::array<uint8_t,q8_guard_bytes> read_guard;
        const size_t rows=d.t*d.k;
        for(const auto& p:std::array<std::pair<const uint8_t*,size_t>,2>{{
            {xq,mmq::q8_bytes(rows,d.n)},{hq,mmq::q8_bytes(rows,d.ff)}}}) {
            if(p.second<q8_guard_bytes) fail("Q8 allocation lacks the pinned read guard");
            ck(cudaMemcpy(read_guard.data(),p.first+p.second-q8_guard_bytes,q8_guard_bytes,cudaMemcpyDeviceToHost));
            for(auto v:read_guard) result.q8_guard_different+=v!=0xff;
            result.q8_guard_bytes+=q8_guard_bytes;
        }
        // Exact byte comparison is the acceptance test. FNV digests only
        // identify the full readback in the receipt; hash equality is not used
        // as a substitute for comparing every original input payload byte.
        std::vector<uint8_t> chunk(1<<20);
        auto check=[&](const char* name,const void* actual,const void* expected,size_t bytes) {
            InputDigest digest{name,bytes};
            const auto* ref=static_cast<const uint8_t*>(expected);
            const auto* dev=static_cast<const uint8_t*>(actual);
            for(size_t at=0;at<bytes;at+=chunk.size()) {
                const size_t count=std::min(chunk.size(),bytes-at);
                ck(cudaMemcpy(chunk.data(),dev+at,count,cudaMemcpyDeviceToHost));
                if(std::memcmp(chunk.data(),ref+at,count)!=0)
                    for(size_t i=0;i<count;++i) digest.different_bytes+=chunk[i]!=ref[at+i];
                for(size_t i=0;i<count;++i) {
                    digest.expected_hash=(digest.expected_hash^ref[at+i])*1099511628211ull;
                    digest.device_hash=(digest.device_hash^chunk[i])*1099511628211ull;
                }
            }
            result.input_bytes+=bytes;result.input_different+=digest.different_bytes;
            result.inputs.push_back(digest);
        };
        check("weights",w,d.weights.data(),d.weights.size());
        check("activations",x,d.x.data(),d.x.size()*sizeof(float));
        check("slot",slot,l.slot.data(),l.slot.size()*sizeof(int32_t));
        check("source_rows",src,l.src.data(),l.src.size()*sizeof(int32_t));
        check("bounds",bounds,l.bounds.data(),l.bounds.size()*sizeof(int32_t));
        std::vector<int32_t> expected_ids(rows+128);
        for(size_t i=0;i<expected_ids.size();++i) expected_ids[i]=i;
        check("identity",identity,expected_ids.data(),expected_ids.size()*sizeof(int32_t));
        return result;
    }
    void poison() {
        // Untimed validation only. 0xffffffff is a NaN for FP32 and for the
        // Q8 scale fields. All live products must be written by this replay.
        const size_t rows=d.t*d.k;
        ck(cudaMemset(gu,0xff,rows*2*d.ff*sizeof(float)));
        ck(cudaMemset(h,0xff,rows*d.ff*sizeof(float)));
        ck(cudaMemset(out,0xff,rows*d.n*sizeof(float)));
        ck(cudaMemset(xq,0xff,mmq::q8_bytes(rows,d.n)));
        ck(cudaMemset(hq,0xff,mmq::q8_bytes(rows,d.ff)));
#if defined(STRATA_QWEN4_MMQ_EXPANDED_PROBE)
        ck(cudaMemset(expanded_layer.codes,0xff,expanded_layer.capacity));
#endif
    }
    struct ExpansionCheck {
        size_t words=0,different=0,unwritten_active=0,active_experts=0;
        bool exact() const {return different==0 && unwritten_active==0;}
        void print(const char* name) const {
            std::printf(",\"%s\":{\"words_checked\":%zu,\"different_words\":%zu,\"unwritten_active_words\":%zu,\"active_experts\":%zu,\"exact\":%s}",
                name,words,different,unwritten_active,active_experts,exact()?"true":"false");
        }
    };
    ExpansionCheck expansion_integrity(const Layout& l) const {
        ExpansionCheck result;
#if defined(STRATA_QWEN4_MMQ_EXPANDED_PROBE)
        // Full staging payload, including inactive poisoned expert slots.
        // Only called outside event brackets, after timed chain or replay.
        std::vector<uint32_t> chunk(1<<18);
        for(int e=0;e<expanded::experts;++e) {
            const bool active=q4k_expanded && l.counts[e]>0;
            result.active_experts+=active;
            for(size_t offset=0;offset<expanded::bytes_per_expert/4;offset+=chunk.size()) {
                const auto* src=static_cast<const uint32_t*>(expanded_layer.codes)+size_t(e)*expanded::bytes_per_expert/4+offset;
                ck(cudaMemcpy(chunk.data(),src,chunk.size()*4,cudaMemcpyDeviceToHost));
                for(size_t j=0;j<chunk.size();++j) {
                    uint32_t expected=0xffffffffu;
                    if(active) {
                        const size_t at=offset+j,block=at/expanded::code_words;
                        const int word=at%expanded::code_words;
                        uint32_t packed;
                        std::memcpy(&packed,d.weights.data()+size_t(e)*d.blob+block*expanded::native_block_bytes+
                            expanded::metadata_bytes+expanded::source_packed_word(word)*4,4);
                        expected=expanded::code_word_from_packed(packed,word);
                        result.unwritten_active+=chunk[j]==0xffffffffu;
                    }
                    result.different+=chunk[j]!=expected;
                }
                result.words+=chunk.size();
            }
        }
#else
        (void)l;
#endif
        return result;
    }
    void gu_product(const mmq::Product& p,ProductDispatch* dispatch) {
#if defined(STRATA_QWEN4_MMQ_EXPANDED_PROBE)
        if(q4k_lds) {
            if(!mmq::probe::try_run_q4k_lds_unpack(p,expanded_layer,nullptr)) fail("LDS-only GU admission failed");
            if(dispatch) ++dispatch->q4k_lds_gu_groups;
            return;
        }
        if(q4k_expanded) {
            if(!mmq::probe::try_run_q4k_expanded(p,expanded_layer,nullptr)) fail("expanded GU admission failed");
            if(dispatch) ++dispatch->q4k_expanded_gu_groups;
            return;
        }
#endif
#if defined(STRATA_QWEN4_MMQ_WAVE8_PROBE)
        if(q4k_wave8 && mmq::probe::try_run_q4k_wave8(p,nullptr)) {
            if(dispatch) ++dispatch->q4k_wave8_gu_groups;
            return;
        }
#endif
#if defined(STRATA_QWEN4_MMQ_I64_PROBE)
        if(q4k_i64 && mmq::probe::try_run_q4k_i64(p,nullptr)) {
            if(dispatch) ++dispatch->q4k_i64_gu_groups;
            return;
        }
#else
        (void)dispatch;
#endif
        ctx.run(p,nullptr);
    }
    void run(const Layout& l,int gu_hint,int down_hint,bool direct=false,ProductDispatch* dispatch=nullptr) {
        mmq::LaunchReceipt receipt;
#if defined(STRATA_QWEN4_MMQ_EXPANDED_PROBE)
        if(q4k_expanded || q4k_lds) {
            if(!direct) fail("expanded chain requires resident GU");
            for(auto& word:expanded_layer.active) word=0;
            for(int e:l.order) expanded_layer.active[e/64]|=uint64_t(1)<<(e%64);
            if(q4k_expanded) {
                // Every global candidate sample/replay pays expansion.
                mmq::probe::expand_q4k_gu(expanded_layer,nullptr);
                if(dispatch) ++dispatch->expansion_launches;
            }
        }
#endif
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
            gu_product(p,dispatch);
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
    std::vector<float> canonical(const Layout& l,const float* buffer,int cols) {
        std::vector<float> tmp(d.t*d.k*cols),v(tmp.size());
        ck(cudaMemcpy(tmp.data(),buffer,tmp.size()*sizeof(float),cudaMemcpyDeviceToHost));
        for(size_t r=0;r<l.back.size();r++) std::memcpy(v.data()+(size_t)l.back[r]*cols,tmp.data()+r*cols,cols*sizeof(float));
        return v;
    }
    std::vector<float> canonical(const Layout& l) { return canonical(l,out,d.n); }
};

int main(int argc,char** argv) {
    if(argc<3 || argc>5) fail("usage: mmq_real_probe manifest.txt capture.bin [iterations] [prefix_tokens]");
    const bool q4k_i64=i64_requested();
    const bool q4k_wave8=wave8_requested();
    const bool q4k_expanded=expanded_requested();
    const bool q4k_lds=lds_unpack_requested();
    if((int)q4k_i64+(int)q4k_wave8+(int)q4k_expanded+(int)q4k_lds>1) fail("separate I64, eight-wave, global expansion and LDS-only experiments required");
    int iters=argc>=4?std::atoi(argv[3]):12; if(iters<1 || iters>100) fail("bad iterations");
    Data d(argv[1],argv[2],argc>=5?std::atoi(argv[4]):0);
    if(!mmq::fits(d.gt,2*d.ff)||!mmq::fits(d.dt,d.n)) fail("MMQ not eligible (set STRATA_MMQ_KQ=1)");
    cudaDeviceProp prop{}; ck(cudaGetDeviceProperties(&prop,0));
    std::fprintf(stderr,"MICRO device=%s T=%lld N=%d FF=%d NE=%d K=%lld pair=%d/%d whole=%d/%d\n",prop.name,(long long)d.t,d.n,d.ff,d.ne,(long long)d.k,d.gt,d.dt,mmq::whole_tiles(d.gt,2*d.ff,16),mmq::whole_tiles(d.dt,d.n,16));
    Device dev(d); Layout base(d,false); dev.set(base); dev.poison(); dev.run(base,0,0); ck(cudaDeviceSynchronize());
    auto reference=dev.canonical(base);
    auto reference_gu=dev.canonical(base,dev.gu,2*d.ff);
    if(!compare(reference,reference).exact() || !compare(reference_gu,reference_gu).exact()) fail("nonfinite or unwritten gathered oracle");
    const auto reference_integrity=dev.integrity(base);
    if(!reference_integrity.exact()) fail("gathered oracle changed a device canary, Q8 read guard or original input payload");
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
    if(q4k_i64 && (!direct || mmq::qwen4_compact_requested() ||
        std::any_of(schedules.begin(),schedules.end(),[](int s){return s!=0;})))
        fail("Q4_K I64 requires resident, rectangular, grouped mode");
    if(q4k_wave8 && (!direct || mmq::qwen4_compact_requested() ||
        std::any_of(schedules.begin(),schedules.end(),[](int s){return s!=0;})))
        fail("Q4_K eight-wave requires resident, rectangular, grouped mode");
    if((q4k_expanded || q4k_lds) && (!direct || mmq::qwen4_compact_requested() || d.gt!=12 || d.dt!=13 ||
        std::any_of(schedules.begin(),schedules.end(),[](int s){return s!=0;})))
        fail("expanded Q4_K requires the actual Q4/Q5 pair, resident, rectangular, grouped mode");
    // The oracle above always ran the original gather/id/default implementation.
    dev.q4k_i64=q4k_i64;
    dev.q4k_wave8=q4k_wave8;
    dev.q4k_expanded=q4k_expanded;dev.q4k_lds=q4k_lds;
    const bool collect_dispatch=independent || schedules.size()>1 || schedules[0]!=0 || q4k_i64 || q4k_wave8 || q4k_expanded || q4k_lds;
    bool all_exact=true;
    for(int sorted:orders) for(int schedule:schedules) for(const auto& [gu_hint,down_hint]:pairs) {
        Layout l(d,sorted); dev.set(l); std::vector<float> ts; ProductDispatch dispatch;
        for(int i=-3;i<iters;i++) {
            auto* receipt=collect_dispatch && i==-3?&dispatch:nullptr;
            ck(cudaEventRecord(e0));
            if(schedule) dev.run_phased(l,gu_hint,down_hint,receipt,schedule==2);
            else dev.run(l,gu_hint,down_hint,direct,receipt);
            ck(cudaEventRecord(e1));ck(cudaEventSynchronize(e1));float ms;ck(cudaEventElapsedTime(&ms,e0,e1));if(i>=0)ts.push_back(ms);
        }
        // Keep the old last-timed-output check, then validate a fresh replay.
        // Reused correct buffers can otherwise hide an omitted CTA/write.
        const Comparison timed=compare(dev.canonical(l),reference);
        const Integrity timed_integrity=dev.integrity(l);
        const auto timed_expansion=dev.expansion_integrity(l);
        dev.poison();
        if(schedule) dev.run_phased(l,gu_hint,down_hint,nullptr,schedule==2);
        else dev.run(l,gu_hint,down_hint,direct,nullptr);
        ck(cudaDeviceSynchronize());
        const Comparison down=compare(dev.canonical(l),reference);
        const Comparison gu=compare(dev.canonical(l,dev.gu,2*d.ff),reference_gu);
        const Integrity replay_integrity=dev.integrity(l);
        const auto replay_expansion=dev.expansion_integrity(l);
        const bool exact=timed.exact() && down.exact() && gu.exact() &&
            timed_integrity.exact() && replay_integrity.exact() && timed_expansion.exact() && replay_expansion.exact();
        all_exact &= exact;
        const float ms=median(ts);
        const double ops=6.0*d.t*d.k*d.n*d.ff;
        const int hint=gu_hint==down_hint?gu_hint:-1;
        std::printf("{\"kind\":\"MICRO\",\"pair\":[%d,%d],\"tokens\":%lld,\"order\":\"%s\",\"hint\":%d,\"gu_hint\":%d,\"down_hint\":%d,\"active_experts\":%zu,\"max_row_inflation\":%.5f,\"chain_ms\":%.6f,\"equiv_tops\":%.6f,\"different\":%zu,\"values\":%zu,\"max_abs\":%.9g,\"nonfinite\":%zu,\"iterations\":%d",d.gt,d.dt,(long long)d.t,sorted==2?"sorted":sorted==1?"full":"id",hint,gu_hint,down_hint,l.order.size(),l.inflation,ms,ops/(ms*1e9),down.different,reference.size(),down.max_abs,down.nonfinite,iters);
        std::printf(",\"oracle\":\"poisoned_replay_gu_down_v1\",\"exact\":%s,\"timed_different\":%zu,\"timed_nonfinite\":%zu,\"down_poison_words\":%zu,\"gu_different\":%zu,\"gu_values\":%zu,\"gu_nonfinite\":%zu,\"gu_poison_words\":%zu,\"gu_max_abs\":%.9g",exact?"true":"false",timed.different,timed.nonfinite,down.poison_words,gu.different,reference_gu.size(),gu.nonfinite,gu.poison_words,gu.max_abs);
        std::printf(",\"schedule\":\"%s\",\"grid\":\"%s\"",schedule==2?"bucketed":schedule==1?"phased":"grouped",
            schedule==2?"bucketed_compact":mmq::qwen4_compact_requested()?"group_compact":"group_rectangular");
        std::printf(",\"q4k_i64_requested\":%d,\"q4k_i64_applied_gu_groups\":%d",(int)q4k_i64,dispatch.q4k_i64_gu_groups);
        std::printf(",\"q4k_wave8_requested\":%d,\"q4k_wave8_applied_gu_groups\":%d",(int)q4k_wave8,dispatch.q4k_wave8_gu_groups);
        std::printf(",\"q4k_expanded_requested\":%d,\"q4k_expanded_applied_gu_groups\":%d,\"expansion_launches\":%d,\"expansion_timed\":%s",
            (int)q4k_expanded,dispatch.q4k_expanded_gu_groups,dispatch.expansion_launches,q4k_expanded?"true":"false");
        std::printf(",\"q4k_lds_requested\":%d,\"q4k_lds_applied_gu_groups\":%d",(int)q4k_lds,dispatch.q4k_lds_gu_groups);
#if defined(STRATA_QWEN4_MMQ_EXPANDED_PROBE)
        std::printf(",\"expansion_oracle\":\"q4k_ephemeral_codes_v1\",\"expansion_scratch_bytes\":%zu",expanded::layer_bytes);
        timed_expansion.print("timed_expansion_integrity");
        replay_expansion.print("replay_expansion_integrity");
#endif
        std::printf(",\"integrity_oracle\":\"device_canary_inputs_v1\",\"reference_integrity_pass\":true");
        timed_integrity.print("timed_integrity");
        replay_integrity.print("replay_integrity");
        std::printf(",\"samples_ms\":[");
        for(size_t i=0;i<ts.size();++i) std::printf("%s%.6f",i?",":"",ts[i]);
        std::printf("]");
        if(collect_dispatch) dispatch.print();
        std::printf("}\n");
        std::fflush(stdout);
    }
    cudaEventDestroy(e0);cudaEventDestroy(e1);
    return all_exact ? 0 : 2;
}
