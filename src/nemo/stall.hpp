#pragma once
#include <array>
#include <cstddef>

namespace nemo {
// Only input IDs drive depth. Model metadata pins EOS and the 1000 special IDs.
struct ThinkTokens {
    int open=-1, close=-1, tools=-1;
    // One-based age includes the opening ID. Reopening restarts the ramp.
    int age(int parent,int id) const {
        return id==open ? 1 : active(parent!=0,id) ? parent+1 : 0;
    }
    bool active(bool parent,int id) const {
        return id==open || (parent && id!=close && id!=tools && id!=2);
    }
};

// Derived solely from the prefix. A copy can consume a speculative child
// without publishing it; stale slots behind a delimiter are never consulted.
struct Stall {
    static constexpr int window=256, gram=6, pulse=32, period=128;
    std::array<int,window> ring{};
    int length=0, remaining=0;
    int back(int i) const { return ring[(length-1-i)%window]; }

    bool repeated() const {
        // Reject low-diversity and mostly byte-level syntax runs. Not a
        // language classifier: legitimate recurring prose/code can still fire.
        int distinct=0, pieces=0;
        for(int i=0;i<gram;++i) {
            pieces+=back(i)>=1256;
            int j=0;
            while(j<i && back(j)!=back(i)) ++j;
            distinct+=j==i;
        }
        if(distinct<4 || pieces<3) return false;
        for(int gap=32;gap+gram<=window && gap+gram<=length;++gap) {
            int i=0;
            while(i<gram && back(i)==back(i+gap)) ++i;
            if(i==gram) return true;
        }
        return false;
    }
    // Return the numerator of a linear decay, including the triggering row.
    int push(int age,int id) {
        if(!age || id<1000) {
            length=remaining=0;
            return 0;
        }
        ring[length%window]=id;
        ++length;
        if(!remaining && age>=193 && length>=192 && repeated()) remaining=period;
        if(!remaining) return 0;
        const int level=remaining-(period-pulse);
        --remaining;
        return level>0 ? level : 0;
    }

    // Only the final open thought matters. Non-terminating special IDs
    // clear repetition, not THINK age. Match only after the last special.
    int restore(const ThinkTokens& ids,const int* tokens,std::size_t n) {
        length=remaining=0;
        auto first=n;
        while(first && tokens[first-1]>=1000) --first;
        auto start=first;
        while(start && tokens[start-1]!=ids.open && ids.active(true,tokens[start-1])) --start;
        if(!start || tokens[start-1]!=ids.open) return 0;
        int age=int(first-start)+1;
        for(auto i=first;i<n;++i) push(++age,tokens[i]);
        return age;
    }
};
} // namespace nemo
