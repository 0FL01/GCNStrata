// Host-only Session double: exercise the production planner and slab lifecycle.
#include <bits/stdc++.h>
#include <sys/mman.h>
#include <dlfcn.h>
using Tokens=std::vector<int>;
template<class T> using PinnedAlloc=std::allocator<T>;
namespace snapshot {
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
}
constexpr int width=1,vocab=2;
struct Span {float* ptr; size_t count;};
struct Layer {std::vector<Span> caches;};
struct Block {Layer l;};
struct Stage {std::vector<Block*> blocks; struct {Tokens rows;} visual;};
struct Draft {Layer layer; int hits=0; void reset_policy(){};};
struct DraftHead {static constexpr int window=64; int foreign;void note(const int*,int){}};
struct Checkpoint {int pos; std::vector<float> state,scores,hidden;};
struct Session {
    bool pipe3=true,observed=false;
    Stage st; Stage* stages[4]={&st,&st,&st,&st};
    Draft d,*draft=&d; DraftHead h,*draft_head=&h;
    struct Split {bool ranked=false;} sp,*split=&sp;
    Tokens tokens; std::deque<Checkpoint> snapshots;
    size_t words=1;
    template<class F> void history(F f){f(Span{nullptr,words});}
    void discard(){}
    void save(bool){if(snapshots.empty() || snapshots.back().pos!=int(tokens.size()))
        snapshots.push_back({int(tokens.size()),std::vector<float>(words, tokens.front()),{0,0},{0}});}
    void rewind(int n){tokens.resize(n);}
    int begin_prompt(const Tokens& ids){return ids==tokens?tokens.size():0;}
};
#define HIP_OK(x) ((void)0)
#include "../src/nemo/ram_cache.hpp"
int main(){
    setenv("NEMO_RAM_MIB","65",1);
    Session s; float data[10000]={}; Block block; block.l.caches.push_back({data,1}); s.st.blocks.push_back(&block); RamCache c(s);
    for(int fault=0;fault<4;++fault){
        c.clear(); s.tokens.assign(8192,1000); c.park({}); s.tokens.clear();
        auto& b=*c.entries.front(); Tokens ids(8192,1000);
        if(fault==0) reinterpret_cast<int*>(b.ids->p)[7]=ids[7]=1001;
        if(fault==1) b.n=9000;
        if(fault==2) b.points.front().pos--;
        if(fault==3) b.space="bad";
        assert(c.begin(ids)==0 && c.entries.empty());
    }
}
