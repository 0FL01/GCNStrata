#pragma once
#include "memory.hpp"
#include <cstdlib>

namespace nemo::d21 {
// Single writer per Stage. A sample is never reused within a WG. Side stamps
// are observational only: the producer's original done event still gates main.
struct Sample {
    enum Point { start, block, mix, recur, out, mixed, shared, join, joined, end,
                 stop, side, routed, count };
    hipEvent_t event[count]{};
    bool used[count]{};
    int idx=-1;
    void mark(Point p,hipStream_t s) {
        HIP_OK(hipEventRecord(event[p],s));
        used[p]=true;
    }
    double us(Point a,Point b) const {
        float ms=0;
        HIP_OK(hipEventElapsedTime(&ms,event[a],event[b]));
        return 1000.*ms;
    }
    ~Sample() { for(auto e:event) if(e) (void)hipEventDestroy(e); }
};

struct OnDevice {
    int previous;
    explicit OnDevice(int d) {
        HIP_OK(hipGetDevice(&previous));
        HIP_OK(hipSetDevice(d));
    }
    ~OnDevice() { (void)hipSetDevice(previous); }
};

struct Cost {
    static constexpr int limit=384;
    std::unique_ptr<Sample[]> samples;
    int steps=0, taken=0;
    void arm(int device) {
        const char* flag=std::getenv("NEMO_D21_COST");
        if(!flag || std::strcmp(flag,"1")) return;
        OnDevice selected(device);
        auto pool=std::make_unique<Sample[]>(limit);
        for(int i=0;i<limit;++i) for(auto& e:pool[i].event)
            HIP_OK(hipEventCreateWithFlags(&e,hipEventDisableSystemFence));
        samples=std::move(pool);
        steps=taken=0;
    }
    Sample* begin(int d,hipStream_t s) {
        if(!samples || (steps++%4)!=d || taken==limit) return nullptr;
        // Rotate through all blocks and one stage-only control. Periods
        // 4*13 and 4*11 rotate across all three lanes of a full C3 WG.
        int first=architecture::cuts[d], last=architecture::cuts[d+1];
        int idx=first+(taken+last-first)%(last-first+1);
        auto& t=samples[taken++];
        if(idx<last) t.idx=idx;
        t.mark(Sample::start,s);
        return &t;
    }
    // Call only after WG workers join. A side stop can trail the original
    // done event and therefore the caller's main-stream fence.
    void report(int device) {
        if(!samples) return;
        OnDevice selected(device);
        auto pool=std::move(samples);
        using T=Sample;
        struct Mean { int n=0; double sum=0; };
        std::map<int,std::map<std::string,Mean>> rows;
        for(int i=0;i<taken;++i) {
            auto& t=pool[i];
            if(!t.used[T::stop]) continue;
            if(t.used[T::routed]) HIP_OK(hipEventSynchronize(t.event[T::routed]));
            auto add=[&](int idx,const char* key,T::Point a,T::Point b) {
                if(!t.used[a] || !t.used[b]) return;
                auto& v=rows[idx][key]; ++v.n; v.sum+=t.us(a,b);
            };
            add(-1,t.idx<0?"control":"detail",T::start,T::stop);
            int b=t.idx;
            if(b<0) continue;
            add(b,"total",T::block,T::end);
            add(b,"gdp_in",T::mix,T::recur);
            add(b,"gdp_rec",T::recur,T::out);
            add(b,"gdp_out",T::out,T::mixed);
            if(!t.used[T::recur]) add(b,"dsa",T::mix,T::mixed);
            if(t.used[T::join]) {
                add(b,"shared",T::shared,T::join);
                add(b,"wait",T::join,T::joined);
            } else add(b,"dense",T::shared,t.used[T::joined]?T::joined:T::end);
            add(b,"side",T::side,T::routed);
        }
        for(auto& [b,row]:rows) {
            std::cerr<<"D21_COST gpu="<<device<<" steps="<<steps<<" block="<<b;
            for(auto& [key,v]:row) std::cerr<<' '<<key<<"_us="<<v.sum/v.n<<' '<<key<<"_n="<<v.n;
            std::cerr<<'\n';
        }
    }
};
} // namespace nemo::d21
