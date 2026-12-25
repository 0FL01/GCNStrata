#pragma once
#include "lite.hpp"

namespace nemo {
// This object belongs to GPU3; the other stages never speculate into it.
// Dual keeps both causal recurrences in the ordinary StateLayout. Serial
// is a different graph: evaluate pass one against the committed pass-two
// prefix, write no GDP, overwrite this token's DSA row before publication.
struct Tail {
    static constexpr int first=38;
    static_assert(architecture::pattern.substr(64)=="*EMEM-M-" && cuts[3]<=first);
    using Blocks=std::vector<std::unique_ptr<Block>>;
    const std::string mode;
    Hyperloop weights;
    float* entry;
    float* lite=nullptr;
    uint64_t rows=0, bridges=0;
    // Lab-only capture on explicit diagnostic request, never at startup.
    std::ofstream pairs;
    int remaining=0;
    void record(float* row,int n,hipStream_t s) {
        n=std::min(n,remaining);
        std::vector<float> buf(2*n*wide);
        const size_t bytes=size_t(n)*wide*sizeof(float);
        HIP_OK(hipMemcpyAsync(buf.data(),entry,bytes,hipMemcpyDeviceToHost,s));
        HIP_OK(hipMemcpyAsync(buf.data()+n*wide,row,bytes,hipMemcpyDeviceToHost,s));
        HIP_OK(hipStreamSynchronize(s));
        for(int i=0;i<n;++i) for(int j:{i,i+n})
            pairs.write(reinterpret_cast<const char*>(buf.data()+j*wide),wide*sizeof(float));
        remaining-=n;
        if(!remaining) pairs.close();
        if(!pairs) throw std::runtime_error("tail capture");
    }
    explicit Tail(Layer& global,Blocks& blocks,const char* path,const char* kind)
      : mode(kind),weights(global,path),entry(global.alloc(tile_rows*wide)) {
        if(mode!="lite" && mode!="lite2" && mode!="mean" && mode!="dual" && mode!="serial" && mode!="scale" && mode!="direct" && mode!="dual-ns")
            throw std::runtime_error("unknown Hyperloop mode");
        if(mode=="lite" || mode=="lite2" || mode=="mean") {
            auto file=std::getenv("NEMO_LITE_PATH");
            std::ifstream in(file?file:"",std::ios::binary);
            std::array<float,2*wide+1> pack;
            if(!in.read(reinterpret_cast<char*>(pack.data()),sizeof(pack)) || in.peek()!=EOF || in.bad() ||
               !hyperloop::pinned(pack.data(),sizeof(pack),
                  mode=="lite2" ?
                  "\x4e\x4e\x17\x21\xc8\x23\xb8\xa4\x7c\xc4\xc9\xe6\xfc\x24\xfd\xb1"
                  "\x44\x0f\xb9\x41\x75\xd2\x90\x40\xbc\xc7\x58\x96\xd5\x02\xe2\x2d" :
                  "\x04\x40\x92\xa3\xf0\x51\x3c\xc3\x27\x3f\x90\xf5\x9d\xbb\x3b\xfe"
                  "\x09\x41\xda\xc7\x49\xd4\x78\x38\x42\xda\xd8\xa0\xdf\x8c\x1d\xb8"))
                throw std::runtime_error("invalid lite pack");
            // Constant-amplitude ablation: preserve the first fit's mean and direction.
            if(mode=="mean") std::fill_n(pack.data(),wide,0.f);
            lite=global.alloc(pack.size());
            HIP_OK(hipMemcpy(lite,pack.data(),sizeof(pack),hipMemcpyHostToDevice));
        }
        for (auto& b:blocks) if(b->idx>=first) {
            auto& l=b->l;
            if(dual()) {
                // Additional spans are automatically included in save, rewind,
                // D/J, RAM parking and restore. Weights and scratch stay shared.
                if(b->gdp) { l.state(l.states.at(0).count); l.state(l.states.at(1).count); }
                if(b->dsa) { l.cache(l.caches.at(0).count); l.cache(l.caches.at(1).count); }
            } else if(mode=="serial" && b->gdp) {
                b->gdp->next_history=l.alloc(l.states.at(0).count);
                b->gdp->next_matrix=l.alloc(l.states.at(1).count);
            }
        }
    }
    bool dual() const { return mode=="dual" || mode=="dual-ns"; }
    void bind(Block& b,bool second) const {
        if(dual()) {
            const int i=second?2:0;
            if(b.gdp) { b.gdp->history=b.l.states[i].ptr; b.gdp->matrix=b.l.states[i+1].ptr; }
            if(b.dsa) { b.dsa->cache=b.l.caches[i].ptr; b.dsa->index=b.l.caches[i+1].ptr; }
        } else if(mode=="serial" && b.gdp) {
            auto& g=*b.gdp;
            g.read_history=g.history; g.read_matrix=g.matrix;
            g.speculative=!second;
        }
    }
    void run(Blocks& blocks,float* r,int pos,int n,hipStream_t s,Fork* fork) {
        const int stride=mode=="serial"?1:n;
        for(int t=0;t<n;t+=stride) {
            float* row=r+t*wide;
            auto* side=stride==1?fork:nullptr;
            if(lite) {
                hyperloop::amplitude<<<3*stride,256,0,s>>>(row,lite,entry);
                hyperloop::inject<<<dim3(wide/256,stride),256,0,s>>>(row,lite,entry);
                bridges+=stride;
            } else if(mode!="scale") {
                move_rows(entry,row,size_t(stride)*wide,hipMemcpyDeviceToDevice,s);
                if(mode!="direct") {
                    Pending p;
                    for(int i=first-cuts[3];i<int(blocks.size());++i) {
                        auto& b=*blocks[i]; bind(b,false);
                        b.run(row,pos+t,stride,s,side,side?&p:nullptr);
                    }
                    flush(row,p,s);
                }
                if(remaining) record(row,stride,s);
                weights.bridge(entry,row,stride,s);
                bridges+=stride;
            }
            int sub=0;
            for(int i=first-cuts[3];i<int(blocks.size());++i) {
                auto& b=*blocks[i]; bind(b,true);
                const float* scale=mode=="dual-ns"?nullptr:weights.scales+3*sub;
                b.run(row,pos+t,stride,s,side,nullptr,scale);
                sub+=int(bool(b.mixer))+int(bool(b.ffn));
            }
            rows+=stride;
        }
        HIP_OK(hipGetLastError());
    }
};
} // namespace nemo
