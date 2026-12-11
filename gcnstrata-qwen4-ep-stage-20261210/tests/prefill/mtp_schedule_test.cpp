#include "strata/program/mtp_prefill_schedule.hpp"
#include "strata/core/mtp_prefill_group.hpp"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <future>
#include <stdexcept>
#include <vector>

namespace ms = strata::program::mtp_schedule;

struct Backend {
    std::vector<std::string> log;
    std::vector<float> consumed;
    float slot=0;
    bool queued=false;
    int fail=0; // 1/2 false/throw in snapshot, 3/4 in enqueue, 5 wait failure.
    bool snapshot(const float* source,int64_t,int64_t,uint64_t& copied,std::string& e) {
        assert(!queued); log.push_back("copy"); slot=*source;copied=sizeof(float);
        if(fail==1) {e="copy refused";return false;}
        if(fail==2) throw std::runtime_error("copy threw after consumption");
        return true;
    }
    bool enqueue(const int32_t*,int64_t,int64_t,std::string& e) {
        assert(!queued);log.push_back("enqueue");queued=true;
        if(fail==3) {e="partial enqueue";return false;}
        if(fail==4) throw std::runtime_error("partial enqueue threw");
        return true;
    }
    bool wait(std::string& e) {
        log.push_back("wait");
        if(fail==5) {e="device wait";return false;}
        if(queued) consumed.push_back(slot);
        queued=false;return true;
    }
    [[noreturn]] void unretired() const {std::terminate();}
};

static void selectors() {
    ms::Mode mode=ms::Mode::snapshot_async;std::string e;
    assert(ms::parse(nullptr,mode,e) && mode==ms::Mode::off);
    for(const auto* s : {"0","1","2"}) assert(ms::parse(s,mode,e) && int(mode)==s[0]-'0');
    for(const auto* s : {"","01","-1","3"," 1","2x"}) assert(!ms::parse(s,mode,e));
    assert(ms::inactive(nullptr) && ms::inactive("0") && !ms::inactive(""));
    assert(ms::kBytes==128ull*1024*1024);
}

static void residency() {
    std::vector<int32_t> host(40*256), table(4*40*256,-1);
    for(int l=0;l<40;++l) for(int x=0;x<256;++x) {
        const int s=((l%10)*256+x+17*(l/10))%2560;
        host[l*256+x]=s;table[(l/10)*40*256+l*256+x]=s;
    }
    auto slot=[&](int o,int l,int x){return table[o*40*256+l*256+x];};
    auto valid=[&]{return ms::resident_map(host.data(),host.size(),slot);};
    assert(valid());
    const auto original=table;
    for(int bad : {-2,-1,2560,INT32_MAX}) {table.back()=bad;assert(!valid());table=original;}
    table.back()=table[table.size()-2];assert(!valid());table=original;
    table[39*256+255]=0;assert(!valid());table=original; // wrong physical owner.
    --host.back();assert(!valid());++host.back();assert(valid());
    assert(!ms::resident_map(host.data(),host.size()-1,slot));
    assert(!ms::resident_map(nullptr,host.size(),slot));
}

static void live_suffix() {
    using strata::core::mtp_prefill_group;
    for(int64_t n : {1,2,3,4,5,7,8,9,511,512,1024,1792,2047,2048,2560,4095,4096})
        for(int64_t pos : {int64_t(0),int64_t(28672),int64_t(349000)})
            for(int64_t first : {pos-1,pos,pos+1,pos+3,pos+4,pos+5,pos+n-4,pos+n-1,pos+n,pos+n+1}) {
                int64_t first_read=n;
                for(int64_t c=0;c<n;) {
                    const auto g=mtp_prefill_group(n-c,pos+c,first,4,8);
                    assert(g.rows>0 && c+g.rows<=n);
                    if(!g.skip) {first_read=std::min(first_read,c);}
                    c+=g.rows;
                }
                assert(ms::first_input(n,pos,first)==first_read);
            }
    // Synthetic multi-chunk suffix with a partial tail. The expected extent
    // follows the original four-row skip rule, independently of snapshot code.
    constexpr int64_t prompt_rows=4*4096+13, first_needed=3*4096-17;
    uint64_t copied=0;
    for(int64_t pos=0;pos<prompt_rows;pos+=4096) {
        const int64_t n=std::min<int64_t>(4096,prompt_rows-pos);
        copied+=uint64_t(n-ms::first_input(n,pos,first_needed))*8192*sizeof(float);
    }
    assert(copied==uint64_t(prompt_rows-(first_needed/4)*4)*8192*sizeof(float));
}

static void async_lifetime() {
    Backend b;ms::Pipeline p(b,ms::Mode::snapshot_async);std::string e;
    std::vector<int64_t> fronts;float source=3;int32_t token=1;
    auto publish=[&](int64_t n,int64_t pos,std::string&){
        assert(!b.queued);fronts.push_back(pos+n);b.log.push_back("publish");return true;
    };
    assert(p.begin(100,8,e));
    assert(p.submit(&source,&token,4,100,false,publish,e));
    assert(fronts.empty() && p.pending() && p.counters().completed==100);
    source=7; // producer can overwrite immediately after callback returns.
    assert(p.submit(&source,&token,4,104,true,publish,e));
    assert((b.consumed==std::vector<float>{3,7}));
    assert((fronts==std::vector<int64_t>{104,108}));
    assert((b.log==std::vector<std::string>{"copy","enqueue","wait","publish","copy","enqueue","wait","publish"}));
    assert(!p.pending() && p.counters().forced_sync==1 && p.counters().queued==108);
    assert(p.finish(publish,e) && p.idle());
    assert(p.counters().submitted==2 && p.counters().published==2 && p.counters().drains==2);
    assert(p.begin(200,12,e));assert(p.submit(&source,&token,4,200,false,publish,e));
    assert(p.finish(publish,e)); // STOP before remaining 8 rows: only completed work publishes.
    assert(p.counters().completed==204 && p.counters().requested==12 && p.idle());
    assert(p.begin(10,1,e));assert(p.finish(publish,e)); // STOP before first callback.
    assert(p.counters().queued==10 && p.counters().published==0 && p.idle());
}

static void sync_and_off() {
    Backend b;float source=1;int32_t token=2;std::string e;int publications=0;
    auto pub=[&](int64_t,int64_t,std::string&){++publications;return true;};
    {ms::Pipeline p(b,ms::Mode::off);assert(p.begin(-1,-1,e));assert(p.finish(pub,e));assert(p.idle());}
    assert(b.log.empty());
    ms::Pipeline p(b,ms::Mode::snapshot_sync);assert(p.begin(0,2,e));
    assert(p.submit(&source,&token,2,0,false,pub,e));assert(publications==1 && !p.pending());
    assert(p.finish(pub,e) && p.idle());
}

static void partial_failures() {
    for(int failure=1;failure<=4;++failure) {
        Backend b;b.fail=failure;ms::Pipeline p(b,ms::Mode::snapshot_async);std::string e;
        float source=2;int32_t token=1;int publications=0;
        auto pub=[&](int64_t,int64_t,std::string&){++publications;return true;};
        assert(p.begin(0,4,e));
        bool thrown=false,ok=false;
        try {ok=p.submit(&source,&token,4,0,false,pub,e);} catch(const std::runtime_error&) {thrown=true;}
        assert(!ok && thrown==(failure%2==0));
        // Even a throw after a partial enqueue owns a wait, but no frontier.
        (void)p.finish(pub,e);assert(p.idle() && !b.queued && publications==0);
        assert(b.log.back()=="wait" && p.counters().completed==0);
    }
    for(bool throws : {false,true}) {
        Backend b;ms::Pipeline p(b,ms::Mode::snapshot_async);std::string e;
        float source=1;int32_t token=1;
        auto pub=[&](int64_t,int64_t,std::string&)->bool {if(throws)throw std::runtime_error("publish");return false;};
        assert(p.begin(0,1,e));assert(p.submit(&source,&token,1,0,false,pub,e));
        bool thrown=false,ok=false;
        try {ok=p.finish(pub,e);} catch(const std::runtime_error&) {thrown=true;}
        assert(!ok && thrown==throws && p.idle() && !b.queued);
        assert(p.counters().completed==1 && p.counters().published==0);
    }
}

static void invalid_frontiers() {
    Backend b;float source=1;int32_t token=1;std::string e;
    auto pub=[](int64_t,int64_t,std::string&){return true;};
    for(auto pair : {std::pair<int64_t,int64_t>{-1,1},{0,0},{INT64_MAX,1}}) {
        ms::Pipeline p(b,ms::Mode::snapshot_async);assert(!p.begin(pair.first,pair.second,e));
        assert(!p.finish(pub,e) && p.idle());
    }
    for(auto pair : {std::pair<int64_t,int64_t>{1,4},{0,0},{0,4097},{0,5},{-1,1}}) {
        ms::Pipeline p(b,ms::Mode::snapshot_async);assert(p.begin(0,4,e));
        assert(!p.submit(&source,&token,pair.second,pair.first,false,pub,e));
        assert(!p.finish(pub,e) && p.idle());
    }
    assert(b.log.empty());
}

static void join_and_unwind() {
    struct Stage {Stage* next=nullptr;std::future<bool> f;};
    for(int failure=0;failure<4;++failure) {
        Stage a,b,c;a.next=&b;b.next=&c;std::atomic<int> finished=0;
        int joined=0,drained=0,completion=0;std::string e;
        a.f=std::async(std::launch::async,[&]()->bool{++finished;if(failure==1)throw std::runtime_error("first");return failure!=2;});
        b.f=std::async(std::launch::async,[&]{++finished;return true;});
        c.f=std::async(std::launch::async,[&]{++finished;return true;});
        bool thrown=false,ok=false;
        try {ok=ms::complete_run(
            [&]()->bool{if(failure==3)throw std::runtime_error("body");return true;},
            [&]{return ms::join_chain(&a,[](Stage* s){return s->next;},
                [&](Stage* s,std::string&){++joined;return s->f.get();},
                [&](Stage*,std::string&){assert(joined==3 && finished==3);++drained;return true;},e);},
            [&](std::string&){assert(joined==3 && drained==3 && finished==3);++completion;return true;},e);
        } catch(const std::runtime_error&) {thrown=true;}
        assert(thrown==(failure==1 || failure==3));assert(ok==(failure==0));
        assert(completion==1 && joined==3 && drained==3);
    }
}

int main() {
    selectors();residency();live_suffix();async_lifetime();sync_and_off();
    partial_failures();invalid_frontiers();join_and_unwind();
    std::puts("PASS 8 host scheduling groups (actual skip planner, ownership and real futures)");
}
