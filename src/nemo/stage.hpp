#pragma once
#include "block.hpp"
#include "depth.hpp"

namespace nemo {
const bool use_mtp = std::getenv("NEMO_MTP") != nullptr;
using architecture::cuts;
const bool split_head=!trace;
// Single-token handoffs through pinned host memory with a kernel instead
// of a copy-engine transfer (SDMA start latency dominates 36 KiB).
__global__ void relay(float4* __restrict__ dst, const float4* __restrict__ src, int count) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<count) dst[i]=src[i];
}
inline void move_rows(float* dst, const float* src, size_t floats, hipMemcpyKind kind, hipStream_t s) {
    if (floats<=size_t(wide) && !(floats%4)) {
        const int count=int(floats/4);
        relay<<<(count+255)/256,256,0,s>>>(reinterpret_cast<float4*>(dst),reinterpret_cast<const float4*>(src),count);
        HIP_OK(hipGetLastError());
    } else HIP_OK(hipMemcpyAsync(dst,src,floats*4,kind,s));
}
// Absolute prompt positions only. V replaces the entire binding after a
// canonical rewind, so no snapshot can cross image identities.
struct VisualRows {
    std::map<int,std::array<float,width>> rows;
    void overlay(float* dst,int pos,int n,int streams,hipStream_t stream) const {
        if (rows.empty() || pos>rows.rbegin()->first) return;
        for (auto it=rows.lower_bound(pos);it!=rows.end() && it->first<pos+n;++it)
            for (int j=0;j<streams;++j)
                HIP_OK(hipMemcpyAsync(dst+((it->first-pos)*streams+j)*width,it->second.data(),
                                      width*sizeof(float),hipMemcpyHostToDevice,stream));
    }
};
struct Stage {
    VisualRows visual;
    int device;
    hipStream_t stream{};
    Layer global;
    std::unique_ptr<Fork> fork;
    std::vector<std::unique_ptr<Block>> blocks;
    // Deferred single-token residual update (fused into the next norm).
    const bool fuse=!trace;
    Pending pending;
    Pending* fused() { return fuse ? &pending : nullptr; }
    float *r, *hidden=nullptr, *logits=nullptr;
    float *scratch=nullptr;
    int* ids=nullptr;
    const QBlock* table=nullptr;
    const float *read=nullptr, *gain=nullptr;
    const void* head=nullptr;
    Stage(Model& m, int d, int ctx): device(d), global(m,"",ctx) {
        select();
        hipDeviceProp_t prop{};
        HIP_OK(hipGetDeviceProperties(&prop,d));
        if (std::string(prop.gcnArchName).substr(0,6)!="gfx906") throw std::runtime_error("expected gfx906");
        HIP_OK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        q8i::workspace(stream); // allocate before any request
        fork=std::make_unique<Fork>();
        r=global.alloc(tile_rows*wide);
        scratch=global.alloc(scratch_words);
        auto* buf=global.alloc(tile_rows*wide);
        if (!d) ids=static_cast<int*>(global.reserve(tile_rows*sizeof(int)));
        if (!d) table=static_cast<const QBlock*>(global.get("token_embd.weight"));
        for (int i=cuts[d]; i<cuts[d+1]; ++i) blocks.push_back(std::make_unique<Block>(m,i,ctx,scratch,buf));
        if (d==3) {
            read=wide_read(global,"output_wide_read.weight"); gain=global.f32("output_norm.weight");
            hidden=global.alloc(tile_rows*width);
            if (!split_head) { head=global.get("output.weight"); logits=global.alloc(vocab); }
        }
        HIP_OK(hipDeviceSynchronize());
        size_t free, total;
        HIP_OK(hipMemGetInfo(&free,&total));
        std::cerr<<"gpu="<<d<<" blocks=["<<cuts[d]<<","<<cuts[d+1]<<") free_mib="<<(free>>20)<<'\n';
    }
    void select() { HIP_OK(hipSetDevice(device)); }
    ~Stage() {
        (void)hipSetDevice(device);
        (void)hipStreamDestroy(stream);
    }
    // Pipelined speculation over GDP bank rings (stages 0..2 only).
    static void ring_block(Block* b) {
        auto& g=*b->gdp;
        g.bank_history[0]=g.history; g.bank_matrix[0]=g.matrix;
        if (b->l.states.size()!=2 || b->l.states[0].ptr!=g.history || b->l.states[1].ptr!=g.matrix)
            throw std::runtime_error("unexpected GDP state");
        for(int i=1;i<3;i++) {
            g.bank_history[i]=b->l.alloc(b->l.states[0].count);
            g.bank_matrix[i]=b->l.alloc(b->l.states[1].count);
        }
        g.committed=0;
    }
    void ring_init() {
        select();
        for (auto& b:blocks) if (b->gdp) ring_block(b.get());
        slots=global.alloc(3*size_t(wide));
    }
    Depth depth{"off",global.ctx};
    std::unique_ptr<Layer> loop_buffers;
    float *entry=nullptr, *first_out=nullptr, *direction=nullptr;
    float *fold_weights=nullptr, *fold_z=nullptr, *fold_sample=nullptr;
    int fold_target=-1;
    int fold_ready=0; // number of valid floats: F triple or G corrected row
    void configure(const Depth& recipe) {
        if(depth.lo<0 && (recipe.lo<cuts[device] || recipe.lo>=cuts[device+1])) return;
        select();
        HIP_OK(hipStreamSynchronize(stream));
        blocks.erase(std::remove_if(blocks.begin(),blocks.end(),[](auto& b){return b->visit>1;}),blocks.end());
        depth=Depth("off",global.ctx);
        loop_buffers.reset();
        entry=first_out=direction=nullptr;
        fold_weights=fold_z=fold_sample=nullptr;
        fold_target=-1;
        fold_ready=0;
        if(recipe.lo<cuts[device] || recipe.lo>=cuts[device+1]) return;
        const auto& controls=global.model.think;
        if(recipe.think && (controls.open<0 || controls.close<0 || controls.tools<0))
            throw std::runtime_error("missing THINK control tokens");
        depth=recipe;
        loop_buffers=std::make_unique<Layer>(global.model,"",global.ctx);
        if(depth.steer) direction=loop_buffers->alloc(wide);
        if(depth.fold) {
            if(depth.gain!=0) {
                fold_weights=loop_buffers->alloc(fold_words);
                fold_z=loop_buffers->alloc(tile_rows*fold_rank);
                fold_sample=loop_buffers->alloc(wide);
            } else if(depth.visits==2) fold_sample=loop_buffers->alloc(3*wide);
        } else if(depth.think && depth.visits==1) return;
        if(depth.adaptive()) {
            entry=loop_buffers->alloc(tile_rows*wide);
            first_out=loop_buffers->alloc(tile_rows*width);
            return;
        }
        entry=loop_buffers->alloc(tile_rows*wide);
        if(depth.visits>1) first_out=loop_buffers->alloc(tile_rows*wide);
        int dest=depth.hi-cuts[device]+1;
        for(int v=2;v<=depth.visits;++v) for(int i=depth.lo;i<=depth.hi;++i) {
            auto clone=std::make_unique<Block>(*blocks[i-cuts[device]],v);
            if(slots && clone->gdp) ring_block(clone.get());
            blocks.insert(blocks.begin()+dest++,std::move(clone));
        }
        HIP_OK(hipDeviceSynchronize());
    }
    void execute(Block& b,float* row,int pos,int n) {
        if(b.idx==depth.lo && b.visit==1) {
            flush(row,pending,stream);
            move_rows(entry,row,size_t(n)*wide,hipMemcpyDeviceToDevice,stream);
        }
        b.run(row,pos,n,stream,n==1?fork.get():nullptr,n==1?fused():nullptr);
        if(b.idx!=depth.hi) return;
        flush(row,pending,stream);
        if(b.visit<depth.visits)
            feedback<<<3*n,256,0,stream>>>(row,entry,b.visit==1?first_out:nullptr,depth.carry);
        else if(depth.fold) {
            // T1 reads y1-x before overwriting y1; T2 reads y2-y1 but
            // also applies its correction to y1, never to the feedback row.
            if(depth.gain!=0) {
                fold_encode<<<dim3(fold_rank,n),256,0,stream>>>(fold_z,fold_weights,row,first_out?first_out:entry);
                fold_apply<<<dim3(wide/256,n),256,0,stream>>>(row,first_out?first_out:row,fold_z,fold_weights,depth.gain);
                // Snapshot after the affine write, before later blocks reuse row.
                if(fold_target==pos+n-1) {
                    move_rows(fold_sample,row+(n-1)*wide,wide,hipMemcpyDeviceToDevice,stream);
                    fold_ready=wide;
                }
            } else if(first_out) {
                if(fold_target==pos+n-1) {
                    const int last=(n-1)*wide;
                    move_rows(fold_sample,entry+last,wide,hipMemcpyDeviceToDevice,stream);
                    move_rows(fold_sample+wide,first_out+last,wide,hipMemcpyDeviceToDevice,stream);
                    move_rows(fold_sample+2*wide,row+last,wide,hipMemcpyDeviceToDevice,stream);
                    fold_ready=3*wide;
                }
                move_rows(row,first_out,n*wide,hipMemcpyDeviceToDevice,stream);
            }
        } else depth_output<<<n*wide/256,256,0,stream>>>(row,b.visit==1?entry:first_out,depth.gain,b.visit==1);
        HIP_OK(hipGetLastError());
    }
    // A counterfactual shortcut uses the same block-12 router and experts
    // before the primary overwrites their scratch. No additional GDP write.
    // Only split this block: downstream DSA still receives the whole tile.
    int adapt(const int* tokens,int pos,int n,int age) {
        const auto& controls=global.model.think;
        auto& b=*blocks.front();
        auto& moe=*b.moe;
        for(int t=0;t<n;) {
            age=controls.age(age,tokens[t]);
            const int start=age;
            const bool late=start>64;
            int end=t+1;
            while(end<n) {
                int next=controls.age(age,tokens[end]);
                if((next>64)!=late) break;
                age=next;
                ++end;
            }
            int count=end-t;
            float* row=r+t*wide;
            const float* route=count==1 ? moe.routed : moe.scratch->h;
            if(late) {
                ramp_input<<<count*wide/256,256,0,stream>>>(row,entry,direction,start,-depth.steer,depth.carry);
                HIP_OK(hipGetLastError());
                if(entry) {
                    wide_input(entry,b.sc_read,b.sc_gain,b.shortcut,stream,count);
                    if(count==1) moe.route(b.shortcut,stream);
                    else moe.batch_route(b.shortcut,count,stream);
                    HIP_OK(hipGetLastError());
                    move_rows(first_out,route,size_t(count)*width,hipMemcpyDeviceToDevice,stream);
                }
            }
            // Block::step records fork.ready on this stream after the probe
            // copy. finish joins the primary route before flush consumes it.
            b.run(row,pos+t,count,stream,count==1?fork.get():nullptr,count==1?fused():nullptr);
            if(n>1 || (late && entry)) flush(row,pending,stream);
            if(late && entry && depth.gain!=0) {
                route_response<<<count*width/256,256,0,stream>>>(row,route,first_out,b.ffn->write,depth.gain);
                HIP_OK(hipGetLastError());
            }
            t=end;
        }
        for(size_t i=1;i<blocks.size();++i)
            blocks[i]->run(r,pos,n,stream,n==1?fork.get():nullptr,n==1?fused():nullptr);
        return age;
    }
    // Segment boundaries only split the GDP span, never a DSA batch. All
    // first-visit parents must be captured before the first row mutates them.
    bool segment(const int* tokens,int pos,int n,bool active) {
        const auto& controls=global.model.think;
        const int lo=depth.lo-cuts[device], span=depth.hi-depth.lo+1;
        if(depth.steer) {
            bool on=active;
            for(int t=0;t<n;) {
                on=controls.active(on,tokens[t]);
                int end=t+1;
                while(end<n && controls.active(on,tokens[end])==on) ++end;
                if(on) translate<<<(end-t)*wide/256,256,0,stream>>>(r+t*wide,direction,depth.steer);
                HIP_OK(hipGetLastError());
                t=end;
            }
            if(depth.visits==1) {
                for(auto& b:blocks) b->run(r,pos,n,stream,n==1?fork.get():nullptr,n==1?fused():nullptr);
                return on;
            }
        }
        for(int i=0;i<lo;++i) execute(*blocks[i],r,pos,n);
        for(int t=0;t<n;) {
            active=controls.active(active,tokens[t]);
            int end=t+1;
            while(end<n && tokens[end]!=controls.open && controls.active(active,tokens[end])==active) ++end;
            if(depth.visits>1) for(int i=lo;i<lo+span;++i) {
                auto& a=*blocks[i]->gdp;
                auto& b=*blocks[i+span]->gdp;
                if(!active && b.speculative) {
                    // Logical no-op. Keep one proposal slot for SW/SL and
                    // commit order, but never publish the unwritten bank.
                    b.spec.back()=b.committed;
                } else if(tokens[t]==controls.open) {
                    if(b.speculative) {
                        b.read_history=a.read_history;
                        b.read_matrix=a.read_matrix;
                    } else {
                        auto& states=blocks[i]->l.states;
                        move_rows(b.history,a.history,states[0].count,hipMemcpyDeviceToDevice,stream);
                        move_rows(b.matrix,a.matrix,states[1].count,hipMemcpyDeviceToDevice,stream);
                    }
                }
            }
            float* row=r+t*wide;
            int count=end-t;
            if(active) {
                for(int i=lo;i<lo+depth.visits*span;++i) execute(*blocks[i],row,pos+t,count);
            } else {
                for(int i=lo;i<lo+span;++i)
                    blocks[i]->run(row,pos+t,count,stream,count==1?fork.get():nullptr,count==1?fused():nullptr);
                // A singleton inside a tile must settle before scratch reuse.
                // A whole decode step can fuse straight into the next block.
                if(n>1) flush(row,pending,stream);
            }
            t=end;
        }
        for(int i=lo+depth.visits*span;i<int(blocks.size());++i) execute(*blocks[i],r,pos,n);
        return active;
    }
    void speculate() { for (auto& b:blocks) if (b->gdp) b->gdp->ring_speculate(); }
    // Blocks [first,last) of one single-token pass on a slot residual; the
    // split stage is shared by two in-flight tokens, so passes serialize.
    std::mutex busy;
    float* slots=nullptr;
    void range(int pos, const float* input, float* output, int first, int last, bool spec) {
        std::lock_guard<std::mutex> guard(busy);
        select();
        float* rb=slots+size_t(pos%3)*wide;
        if (!first) move_rows(rb,input,wide,hipMemcpyHostToDevice,stream);
        for (int i=first;i<last;++i) {
            auto& b=blocks[i];
            if (spec && b->gdp) b->gdp->ring_speculate();
            else if (b->gdp && !b->gdp->spec.empty()) throw std::runtime_error("verified token over speculative banks");
            execute(*b,rb,pos,1);
            if (spec && b->gdp) b->gdp->speculative=false;
        }
        flush(rb,pending,stream);
        if (last==int(blocks.size())) move_rows(output,rb,wide,hipMemcpyDeviceToHost,stream);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(stream));
    }
    void settle() { for (auto& b:blocks) if (b->gdp) b->gdp->speculative=false; }
    void commit_oldest() {
        for (auto& b:blocks) if (b->gdp && !b->gdp->spec.empty()) {
            auto& g=*b->gdp;
            g.ring_commit();
            b->l.states[0].ptr=g.history;
            b->l.states[1].ptr=g.matrix;
        }
    }
    void flush_spec() { for (auto& b:blocks) if (b->gdp) b->gdp->ring_flush(); }
    bool clean() const {
        for (auto& b:blocks) if (b->gdp && !b->gdp->spec.empty()) return false;
        return true;
    }
    // Transfer only three 3072-wide vectors per edge. Pinned bounce buffers
    // avoid depending on P2P access across the host's two PCIe switches.
    int step(const int* tokens, int pos, int n, float* input, float* output, bool last, int thinking=0) {
        auto s=stream;
        if (!device) {
            HIP_OK(hipMemcpyAsync(ids,tokens,n*sizeof(int),hipMemcpyHostToDevice,s));
            embedding<<<dim3(12,n),256,0,s>>>(table,ids,r);
            visual.overlay(r,pos,n,3,s);
            if (trace) for (int t=0;t<n;++t) dump(pos+t,"embed",-1,r+t*wide,wide,s);
        } else move_rows(r,input,size_t(n)*wide,hipMemcpyHostToDevice,s);
        if(depth.adaptive()) thinking=adapt(tokens,pos,n,thinking);
        else if(depth.think) thinking=segment(tokens,pos,n,thinking);
        else for (auto& b : blocks) execute(*b,r,pos,n);
        flush(r,pending,s);
        if (device!=3) move_rows(output,r,size_t(n)*wide,hipMemcpyDeviceToHost,s);
        else {
            if (output) {
                wide_input(r,read,gain,hidden,s,n);
                move_rows(output,hidden,size_t(n)*width,hipMemcpyDeviceToHost,s);
            }
            for (int t=trace?0:(last?n-1:n);t<n;++t) {
                float* row=hidden+t*width;
                if (!output) wide_input(r+t*wide,read,gain,row,s,1);
                dump(pos+t,"norm",-1,row,width,s);
                if (split_head) continue;
                q8_plane(head,row,logits,width,vocab,s);
                dump(pos+t,"logits",-1,logits,vocab,s);
            }
        }
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(s));
        return thinking;
    }
};

} // namespace nemo
