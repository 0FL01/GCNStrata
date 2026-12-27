#include "../src/nemo/cold_draw.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace nemo {
constexpr bool state_test=true;
constexpr int vocab=64;
struct DraftHead {
    static constexpr int seats=8;
    struct Best { float score; int id; };
    Best* votes;
    int vote_count;
    const int* vote_map;
    bool look_full=false,pair=true;
    int runner=9;
};
#include "../src/nemo/runtime/parent_probe.hpp"
}

int main() {
    using namespace nemo;
    ParentProbe p;
    p.enabled=true;
    p.past.resize(vocab);
    int map[16];
    DraftHead::Best v[16];
    auto init=[&] {
        for (int i=0;i<16;++i) {
            map[i]=(i+8)%16+1;
            v[i]={-float(i%8),i};
        }
    };
    init();
    DraftHead h{v,16,map};
    p.primary=p.score('C',17,1,h);
    assert(p.primary.count==12 && p.primary.id[7]==12);
    assert(std::abs(p.primary.mass-2*(1-std::exp(-6.))/(1-std::exp(-1.)))<1.e-12);
    p.start(17,1,true);
    DraftHead::Best target[]={{1,12},{2,50},{0,1}};
    int id=cold_draw::draw(target,3,111);
    assert(p.label.rank[7]==2 && p.label.rank[0]==3 && p.label.rank[1]==0);
    p.close(id,111);
    init();
    p.primary=p.score('S',18,1,h);
    assert(p.primary.seen[7].n==1 && p.primary.seen[7].error>0);
    p.start(18,1,true);
    p.close(cold_draw::draw(target,1,1),1);
    assert(p.label.hi[0]==0 && p.label.hi[7]==0);
    p.clear();
    init();
    for (auto& x:v) x.score*=.5f;
    auto f=p.score('B',19,1,h);
    assert(f.count<0 && f.mass<0 && f.seen[7].n==0);
}
