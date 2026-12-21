#include "../src/nemo/steering.hpp"
#include <cassert>

int main() {
    using nemo::d12::recipe_allowed;
    assert(recipe_allowed("off"));
    assert(recipe_allowed("12:12:1:0:0:steer:-1"));
    assert(recipe_allowed("12:12:2:1:0.5:steer:-1"));
    assert(!recipe_allowed("12:12:2:1:0.5:steer:1"));
    assert(!recipe_allowed("14:17:2:1:0.5"));
    assert(recipe_allowed("12:12:2:1:1:steer:-1"));
    assert(recipe_allowed("12:12:2:1:1.5:steer:-1"));
    assert(recipe_allowed("12:12:2:1:-0.5:steer:-1"));
    assert(recipe_allowed("12:12:2:1:1.5:steer:-1:orth"));
    assert(!recipe_allowed("12:12:2:1:0.5:steer:-1:orth"));
    assert(!recipe_allowed("12:12:2:1:1.5:steer:-2:orth"));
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
    // U and W have independent clocks. The latest depth interval replaces
    // rather than suspends its predecessor, even if it is shorter.
    p.select_depth(3,3,0,0);
    p.select_depth(3,8,2,1);
    assert(p.depth_at(2)==2 && p.depth_at(3)==0 && p.depth_at(7)==0);
    assert(p.depth_at(8)==1 && p.depth_at(9)==1 && p.depth_at(10)==2);
    p.begin_prompt(8,8);
    assert(divergent());
    p.truncate(8);
    assert(p.depth_at(7)==0 && p.depth_at(8)==2);
    p.select_depth(8,8,0,1);
    p.begin_prompt(5,10);
    assert(p.depth_at(4)==0 && p.depth_at(5)==2 && p.depth_at(8)==2);
    verify({-1,-1,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1});
    p.truncate(0);
    assert(p.depths.empty());
    auto invalid=[&](int start,int span,int mode) {
        try { p.select_depth(3,start,span,mode); }
        catch(const std::runtime_error&) { return true; }
        return false;
    };
    assert(invalid(2,1,1) && invalid(16,0,0) && invalid(4,13,1) && invalid(4,-1,1));
    assert(invalid(4,1,-1) && invalid(4,1,3));
    p.select_depth(3,4,12,2);
    assert(invalid(4,1,0) && invalid(3,1,0));
    p.truncate(0);

    struct Think {
        int age(int parent,int id) const {
            return id==open ? 1 : parent && id!=close && id!=tools && id!=2 ? parent+1 : 0;
        }
    } think;
    std::vector<int> tape(320,x);
    tape[0]=tape[204]=open; tape[201]=close; tape[300]=tools;
    p.rows.resize(tape.size());
    p.select_depth(0,63,3,0);
    p.select_depth(0,66,125,1);
    p.select_depth(0,191,1,2);
    p.select_depth(0,192,82,0);
    p.select_depth(0,274,1,1);
    using nemo::d12::depth_run;
    for(int micro:{1,7,128,320}) {
        int age=0;
        for(int i=0;i<int(tape.size());) {
            int n=std::min(micro-i%micro,int(tape.size())-i);
            auto run=depth_run(think,&p,2,tape.data()+i,i,n,age);
            assert(run.count>0 && run.count<=n);
            for(int j=0;j<run.count;++j) {
                int k=i+j;
                int expected=k<66 ? 0 : k<191 ? 1 : k==191 ? 2 : k<274 ? 0 : k==274 ? 1 : k<300 ? 2 : 0;
                assert(run.mode==expected);
                if(expected) assert(run.start_age+j==(k<201 ? k+1 : k-203));
            }
            i+=run.count;
        }
        assert(age==0);
    }
    // Reject a speculative closer, then re-evaluate the same input position
    // and its child from the real parent. No mutable plan cursor to restore.
    int age=190,miss=close;
    assert(depth_run(think,&p,2,&miss,190,1,age).mode==0 && age==0);
    age=190;
    assert(depth_run(think,&p,2,&tape[190],190,1,age).mode==1 && age==191);
    assert(depth_run(think,&p,2,&tape[191],191,1,age).mode==2 && age==192);
    p.truncate(0);
    assert(depth_run(think,&p,1,&tape[192],192,1,age).mode==1);
    assert(depth_run(think,nullptr,2,&tape[193],193,1,age).mode==2);
}
