#pragma once
#include "lexical.hpp"
#include "mini_c64.hpp"

namespace nemo::lexical {
// H5, after fold_restart and before packing. Only token plans move here.
struct MiniFold {
    using Map=std::vector<uint16_t>;
    static constexpr int H=32768, R=2*H;
    Bank replica1; // GPU 0 only; leave GPU 1's own hot/full views alone
    Map hot0,hot3,joined1,joined32,mini32;
    std::vector<int> mini;
    int offset[4], count[4]; // GPU 0: Q0,Q1; GPU 3: Q3,Q2

    MiniFold(std::array<Bank,4>& banks,const std::vector<int>& draft) : replica1(banks[1]) {
        auto guard=[](bool ok){ if (!ok) throw std::runtime_error("unexpected C64 folded bank"); };
        auto& v=banks[3].tokens;
        guard(draft.size()==4*H && !banks[0].spill && !banks[1].spill &&
              banks[3].spill==17310 && banks[2].spill==194 && v.size()==3*R);
        auto ordered=draft;
        std::sort(ordered.begin(),ordered.end());
        std::vector<unsigned char> keep(4*R);
        for (int i=0;i<4*H;++i) keep.at(ordered[i])=mini_c64::rank(i);
        ordered=draft;
        std::sort(ordered.begin()+R,ordered.end());
        auto yes=[&](int id){ return keep.at(id)!=0; };
        for (int id:ordered) if (yes(id)) mini.push_back(id);
        guard(mini.size()==R);

        // Pack towards each boundary without crossing it: full and cold
        // intervals stay intact. Views start on pairs and split on CTAs.
        auto pack=[&](int i,int* p,int edge) {
            auto start=std::stable_partition(p,p+edge,[&](int id){ return !yes(id); });
            auto end=std::stable_partition(p+edge,p+H,yes);
            offset[i]=int(start-p);
            count[i]=int(end-start);
            guard(offset[i]%2==0 && count[i]>0 && count[i]%16==0);
        };
        auto* a=banks[0].tokens.data();
        auto* b=replica1.tokens.data();
        auto* c=v.data();
        auto* d=c+v.size()-H;
        pack(0,a,0); pack(1,b,0); pack(2,c,banks[3].spill); pack(3,d,H-banks[2].spill);
        guard(count[0]+count[1]==H && count[2]+count[3]==H);
        guard(std::equal(a,a+count[0],mini.begin()) && std::equal(b,b+count[1],mini.begin()+count[0]));

        // Restore the original sorted score slots before any tie break.
        auto map=[&](Map& out,const int* p,int length,auto begin,int n) {
            for (int i=0;i<length;++i) {
                auto pos=std::lower_bound(begin,begin+n,p[i]);
                guard(pos!=begin+n && *pos==p[i]);
                out.push_back(uint16_t(pos-begin));
            }
        };
        map(hot0,a,H,draft.begin(),H);
        map(hot3,c,H,draft.begin()+3*H,H);
        map(joined1,b,H,draft.begin(),R);
        map(joined32,c,H,ordered.begin()+R,R);
        map(joined32,d,H,ordered.begin()+R,R);
        map(mini32,c+offset[2],count[2],mini.begin()+H,H);
        map(mini32,d+offset[3],count[3],mini.begin()+H,H);
    }
};
} // namespace nemo::lexical
