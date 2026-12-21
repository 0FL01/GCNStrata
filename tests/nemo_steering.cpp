#include "../src/nemo/steering.hpp"
#include <cassert>

int main() {
    using nemo::d12::recipe_allowed;
    assert(recipe_allowed("off"));
    assert(recipe_allowed("12:12:1:0:0:steer:-1"));
    assert(recipe_allowed("12:12:2:1:0.5:steer:-1"));
    assert(!recipe_allowed("12:12:2:1:0.5:steer:1"));
    assert(!recipe_allowed("14:17:2:1:0.5"));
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

    // Extension retains even a delayed window; divergence while armed
    // must not silently retarget an observation or action to another path.
    p.windows={{2,16,1,7,0},{12,16,1,3,.07f}};
    p.capture=14;
    p.begin_prompt(8,8);
    assert(p.windows.size()==2 && p.capture==14);
    auto divergent=[&] {
        try { p.begin_prompt(5,8); }
        catch(const std::runtime_error&) { return true; }
        return false;
    };
    assert(divergent());
    p.capture=-1;
    assert(divergent());
    p.truncate(8); // X drops delayed action; zero gain still pays through row 7
    assert(p.windows.size()==1 && p.windows[0].end==8);
    verify({-1,-1,0,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1});
    p.windows.push_back({8,16,2,7,.035f});
    p.capture=9;
    p.begin_prompt(3,10); // K: replay retained rows from an earlier checkpoint
    assert(p.capture==-1 && p.windows.size()==1 && p.windows[0].end==3);
    verify({-1,-1,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1});
}
