#pragma once
#include "engram_bridge.hpp"
#include "engram_lane.hpp"
#include "engram_table.hpp"
#include "engram_gpu.hpp"

namespace nemo::engram {
// Identifies the set of frozen artifacts checked by the release guard. The
// loader independently pins the adapter and tokenizer, and checks geometry.
inline constexpr char manifest[]="54b3559a5707dc7275b308f986b340caa843ac30bc17045e56b8f583d097641a";
// This scope is a graph property, not an IPC toggle. No prompt-vs-decode
// distinction: a retained assistant thought is treated like its live tokens.
inline constexpr char scope[]="content-v3";
struct Context {
    Suffix text{};
    uint32_t masked=0;
};
static_assert(sizeof(Context)==sizeof(Suffix)+sizeof(uint32_t));
struct Lookup {
    Bridge bridge;
    Table table;
    Graft graft;
    const Model& model;
    uint64_t skipped=0; // stage 0 only, observed at the same fence as GPU counters
    std::array<int8_t,1000> controls{};
    static constexpr int stride=24*272;
    unsigned char* device;
    unsigned char* host=nullptr;
    enum class Schedule { Stock, Overlap, Serial, Auto };
    const Schedule schedule=[] {
        const auto* name=std::getenv("NEMO_D18_ENGRAM");
        const std::string_view mode=name ? name : "auto";
        if (mode=="stock") return Schedule::Stock;
        if (mode=="overlap") return Schedule::Overlap;
        if (mode=="serial") return Schedule::Serial;
        if (mode=="auto") return Schedule::Auto;
        throw std::runtime_error("invalid NEMO_D18_ENGRAM");
    }();
    const bool paired_steady=!std::getenv("NEMO_D18_PRIVATE_STEADY");
    std::unique_ptr<Lane> lane;
    using Clock=std::chrono::steady_clock;
    const bool timing=std::getenv("NEMO_CHAIN_TIMES");
    struct Price { uint64_t n=0, preads=0, hits=0; double hash=0, read=0; } hot,cold;
    uint64_t waits=0;
    double wait_us=0;
    Lookup(Layer& l,const std::string& root):bridge(root),table(root),graft(l,root,tile_rows),model(l.model) {
        // Only actual Tekken controls can change scope, never lookalikes in
        // quoted source, command output or user text. Reject vocabulary drift.
        auto bind=[&](const char* name,int8_t value) {
            auto first=model.pieces.begin(), last=first+controls.size();
            auto it=std::find(first,last,name);
            if (it==last || std::find(it+1,last,name)!=last)
                throw std::runtime_error("bad Engram segment control");
            controls[it-first]=value;
        };
        for (auto tag:{"[SYSTEM_PROMPT]","[MODEL_SETTINGS]","[AVAILABLE_TOOLS]","[THINK]","[TOOL_CALLS]","[ARGS]"})
            bind(tag,-1);
        for (auto tag:{"[/SYSTEM_PROMPT]","[/MODEL_SETTINGS]","[/AVAILABLE_TOOLS]","[/THINK]",
                       "[INST]","[/INST]","[TOOL_RESULTS]","[/TOOL_RESULTS]","<s>","</s>"})
            bind(tag,1);
        if (schedule!=Schedule::Stock) lane=std::make_unique<Lane>();
        device=static_cast<unsigned char*>(l.reserve(tile_rows*stride));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&host),2*tile_rows*stride,
                             hipHostMallocPortable|hipHostMallocCoherent));
    }
    ~Lookup() {
        lane.reset();
        if (timing) {
            for (const auto* p : {&hot,&cold}) if (p->n)
                std::cerr<<"engram decode "<<(p==&hot?"hot":"cold")<<" n="<<p->n
                         <<" hash_us="<<p->hash/p->n<<" read_us="<<p->read/p->n
                         <<" preads="<<p->preads<<" hits="<<p->hits<<'\n';
            if (waits) std::cerr<<"engram join n="<<waits<<" host_wait_us="<<wait_us/waits<<'\n';
        }
        if (host) (void)hipHostFree(host);
    }
    // Controls (including image boundaries) have no text. Don't hash the
    // previous word again or make n-grams across unrelated text segments.
    void push(Context& state,int id,uint32_t* rows=nullptr) const {
        const auto& text=model.pieces.at(id);
        if (id<1000 && controls[id]) state.masked=controls[id]<0;
        if (id<1000 || state.masked) {
            state.text={};
            if (rows) std::fill_n(rows,24,UINT32_MAX);
        } else if (rows) bridge.feed(state.text,text,rows);
        else bridge.advance(state.text,text);
    }
    void hash(Context& state,const int* ids,int n,uint32_t* rows) const {
        if (n<1 || n>tile_rows) throw std::runtime_error("invalid Engram tile");
        for (int i=0;i<n;++i) push(state,ids[i],rows+24*i);
    }
    const unsigned char* read(const uint32_t* rows,int n,int slot) {
        auto* out=host+slot*tile_rows*stride;
        table.gather(rows,n,out);
        return out;
    }
    const unsigned char* gather(Context& state,const int* ids,int n,int slot) {
        uint32_t rows[tile_rows*24];
        hash(state,ids,n,rows);
        return read(rows,n,slot);
    }
    // One causal lookup, on the lane or inline for the control. D16
    // restart gathers include invalid rows; steady skips those projections.
    const unsigned char* one(Context& branch,int id,int slot,bool skip_invalid,
                             const std::function<void()>& on_miss={}) {
        const auto start=timing?Clock::now():Clock::time_point{};
        uint32_t rows[24];
        push(branch,id,rows);
        if (skip_invalid && rows[0]==UINT32_MAX) return nullptr;
        const auto hashed=timing?Clock::now():Clock::time_point{};
        const auto before=table.stats();
        auto* out=host+slot*tile_rows*stride;
        table.gather(rows,1,out,on_miss);
        if (timing) {
            const auto after=table.stats();
            auto& p=after.reads==before.reads ? hot : cold;
            ++p.n;
            p.preads+=after.reads-before.reads;
            p.hits+=after.cache_hits-before.cache_hits;
            p.hash+=std::chrono::duration<double,std::micro>(hashed-start).count();
            p.read+=std::chrono::duration<double,std::micro>(Clock::now()-hashed).count();
        }
        return out;
    }
    void decode(float* r,Context& branch,int id,hipStream_t stream,Lane::Ticket* ticket=nullptr) {
        const auto start=timing && ticket?Clock::now():Clock::time_point{};
        const auto* rows=ticket ? ticket->result.get() : one(branch,id,0,true);
        if (timing && ticket) {
            ++waits;
            wait_us+=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        }
        if (!rows) { ++skipped; return; }
        apply(r,rows,1,stream);
    }
    void apply(float* r,const unsigned char* rows,int n,hipStream_t stream) {
        if (!rows) throw std::runtime_error("missing causal Engram rows");
        if (n>1) HIP_OK(hipMemcpyAsync(device,rows,n*stride,hipMemcpyHostToDevice,stream));
        graft.apply(r,n==1?rows:device,n,stream);
    }
};
} // namespace nemo::engram
