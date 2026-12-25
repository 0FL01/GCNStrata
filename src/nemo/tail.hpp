#pragma once
#include "hyperloop.hpp"

namespace nemo {
// GPU3 owns both passes; Pipe3 speculates only on GPUs 0..2. The two
// recurrences share immutable weights and serialized scratch, never history.
struct Tail {
    static constexpr int first=38;
    static_assert(architecture::pattern.substr(64)=="*EMEM-M-" && cuts[3]<=first);
    using Blocks=std::vector<std::unique_ptr<Block>>;
    Hyperloop weights;
    float* entry;
    Tail(Layer& global,Blocks& blocks): weights(global,nullptr),entry(global.alloc(tile_rows*wide)) {
        // StateLayout walks every span of the layer, including these second
        // histories, for rewind, committed digests and RAM parking/restore.
        for (auto& b:blocks) if(b->idx>=first) {
            auto& l=b->l;
            if(b->gdp) { l.state(l.states.at(0).count); l.state(l.states.at(1).count); }
            if(b->dsa) { l.cache(l.caches.at(0).count); l.cache(l.caches.at(1).count); }
        }
    }
    static void bind(Block& b,int i) {
        if(b.gdp) { b.gdp->history=b.l.states[i].ptr; b.gdp->matrix=b.l.states[i+1].ptr; }
        if(b.dsa) { b.dsa->cache=b.l.caches[i].ptr; b.dsa->index=b.l.caches[i+1].ptr; }
    }
    void run(Blocks& blocks,float* r,int pos,int n,hipStream_t s,Fork* fork) {
        auto* side=n==1?fork:nullptr;
        move_rows(entry,r,size_t(n)*wide,hipMemcpyDeviceToDevice,s);
        Pending p;
        for(int i=first-cuts[3];i<int(blocks.size());++i) {
            auto& b=*blocks[i]; bind(b,0);
            b.run(r,pos,n,s,side,side?&p:nullptr);
        }
        flush(r,p,s);
        weights.bridge(entry,r,n,s);
        int sub=0;
        for(int i=first-cuts[3];i<int(blocks.size());++i) {
            auto& b=*blocks[i]; bind(b,2);
            // Explicit update before the next norm, also on single rows.
            b.run(r,pos,n,s,side,nullptr,weights.scales+3*sub);
            sub+=int(bool(b.mixer))+int(bool(b.ffn));
        }
        HIP_OK(hipGetLastError());
    }
};
} // namespace nemo
