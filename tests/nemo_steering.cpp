#include "../src/nemo/steering.hpp"
#include <cassert>

int main() {
    enum { inst=10, results, open, close, tools, args, x };
    nemo::d12::Plan p;
    p.ids={open,close,tools}; p.inst=inst; p.results=results; p.args=args;
    const std::vector<int> ids{inst,x,open,x,close,x,open,x,tools,args,x,results,x,open,x,2};
    p.rows.resize(ids.size());
    auto verify=[&](const std::vector<int>& want) {
        assert(want.size()==ids.size());
        for(int i=0;i<int(ids.size());++i) {
            p.set(i,tools); // rejected speculative row
            p.set(i,ids[i]);
            assert(p.rows[i].event==want[i]);
        }
    };
    p.windows={{0,16,0,1,1}};
    verify({0,0,0,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1});
    p.windows[0].mode=1;
    verify({-1,-1,0,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1});
    p.windows[0].mode=2;
    verify({0,0,0,0,0,0,0,0,-1,-1,-1,-1,-1,-1,-1,-1});
    p.windows.push_back({3,4,1,2,-1});
    p.windows.push_back({11,16,1,4,0});
    verify({0,0,0,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,2,2,-1});
    p.capture=14;
    p.truncate(3);
    assert(p.capture==-1 && p.windows.size()==1 && p.windows[0].end==3);
    verify({0,0,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1});
    p.truncate(0);
    assert(p.windows.empty());
}
