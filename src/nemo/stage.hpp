#pragma once
#include <functional>
#include "block.hpp"
#include "depth.hpp"
#include "first.hpp"
#include "engram.hpp"
#ifdef NEMO_HYPERLOOP_LITE
#include "tail.hpp"
#endif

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
#ifdef NEMO_HYPERLOOP_LITE
    std::unique_ptr<Tail> tail;
#endif
    // Echo owns [0,4) permanently. Only Helix separates its FIFO from S0;
    // ordinary Pipe3 and prefill still see one logical stage and bank ring.
    static constexpr int echo_end=4;
    static_assert(architecture::pattern.substr(0,echo_end)=="M-M-" && !architecture::graph.blocks[3].moe);
    std::unique_ptr<Stage> echo;
    Stage* parent;
    bool detached=false;
    Stage& input_stage() { return echo ? *echo : *this; }
    float* bridge=nullptr;
    bool bridge_live=false;
    VisualRows visual;
    int device;
    q8i::BatchStream batch_stream;
    hipStream_t stream{};
    Layer global;
    std::unique_ptr<Fork> fork;
    std::shared_ptr<engram::Lookup> graft;
    std::vector<std::unique_ptr<Block>> blocks;
    // Deferred single-token residual update (fused into the next norm).
    const bool fuse=!trace;
    Pending pending;
    Pending* fused() { return fuse ? &pending : nullptr; }
    float *r, *hidden=nullptr, *logits=nullptr;
    float *scratch=nullptr;
    int* ids=nullptr;
    // A target stage has a single writer. Stage::step fences or returns a
    // completion event; done/b_done are published only after it lands. Lookahead
    // shares only the immutable mmap; it owns a separate staging buffer.
    static constexpr int row_blocks=width/32;
    static constexpr size_t row_bytes=row_blocks*sizeof(QBlock);
    const QBlock* table=nullptr;
    QBlock* device_tile=nullptr;
    struct FreeHost { void operator()(QBlock* p) const { (void)hipHostFree(p); } };
    std::unique_ptr<QBlock,FreeHost> tile;
    // Passes queued back to back must not share the staging row (Helix).
    bool rotate=false;
    int turn=0;
    void load_embedding(Model& model) {
        if (!mi50_plan()) {
            ids=static_cast<int*>(global.reserve(tile_rows*sizeof(int)));
            table=static_cast<const QBlock*>(global.get("token_embd.weight"));
            return;
        }
        table=static_cast<const QBlock*>(model.data("token_embd.weight"));
        // Lookahead already locks this range for MTP. Also cover target-only.
        if (!use_mtp && std::getenv("NEMO_LOCK_EMBED") && ::mlock(table,model.bytes("token_embd.weight")))
            throw std::runtime_error("Nemo: cannot lock target embedding table");
        void* host=nullptr;
        HIP_OK(hipHostMalloc(&host,tile_rows*row_bytes,hipHostMallocPortable|hipHostMallocCoherent));
        tile.reset(static_cast<QBlock*>(host));
        device_tile=static_cast<QBlock*>(global.reserve(tile_rows*row_bytes));
    }
    void embed(const int* tokens,int n) {
        if (!tile) {
            HIP_OK(hipMemcpyAsync(ids,tokens,n*sizeof(int),hipMemcpyHostToDevice,stream));
            embedding<false><<<dim3(12,n),256,0,stream>>>(table,ids,r);
        } else {
            if (n<1 || n>tile_rows) throw std::runtime_error("invalid embedding tile");
            QBlock* staged=tile.get();
            if (rotate && n==1) {
                turn=(turn+1)%tile_rows;
                staged+=turn*row_blocks;
            }
            for (int i=0;i<n;++i) {
                if (unsigned(tokens[i])>=vocab) throw std::runtime_error("invalid embedding ID");
                std::memcpy(staged+i*row_blocks,table+size_t(tokens[i])*row_blocks,row_bytes);
            }
            // Single-token path reads the coherent host tile like relay().
            // For a full tile batch the transfer rather than issuing PCIe
            // reads for every scale and code from the unpack kernel.
            const bool mapped=n==1;
            if (!mapped) HIP_OK(hipMemcpyAsync(device_tile,tile.get(),n*row_bytes,hipMemcpyHostToDevice,stream));
            embedding<true><<<dim3(12,n),256,0,stream>>>(mapped?staged:device_tile,nullptr,r);
        }
        HIP_OK(hipGetLastError());
    }
    const float *read=nullptr, *gain=nullptr;
    const void* head=nullptr;
    // Stage 0 is single-writer. Only its stream touches the slots, including
    // on queued passes. A rejected ID still names the same raw projection;
    // its history, matrix and Engram path are never part of this table.
    // STOP/rollback need no undo. Layer owns the bank until stream drain.
    struct TokenCache {
        first::Tags tags;
        float* bank;
        size_t hits=0, fills=0;
        explicit TokenCache(Layer& l): bank(static_cast<float*>(l.reserve(
            size_t(first::slots)*gdp_detail::token_words*sizeof(float)))) {}
    };
    std::unique_ptr<TokenCache> memo;
    void clear_tokens() { if (input_stage().memo) input_stage().memo->tags.clear(); }
    void first_row(int id) {
        static_assert(architecture::graph.blocks[0].mixer==architecture::Mixer::GDP && !architecture::graph.blocks[0].moe);
        if (pending) throw std::logic_error("pending update before block zero");
        auto& b=*blocks.front(); auto& m=*b.mixer;
        auto& tags=memo->tags;
        const bool hit=tags.hit(id);
        if (!hit) {
            tags.evict(id);
            pending_norm(r,pending,m.read,m.gain,b.x,nullptr,nullptr,nullptr,stream);
        }
        b.gdp->token(b.x,b.y,stream,memo->bank+size_t(tags.index(id))*gdp_detail::token_words,hit);
        HIP_OK(hipGetLastError());
        if (!hit) tags.publish(id); // ordered before any reuse by the same stream
        ++(hit ? memo->hits : memo->fills);
        pending={b.y,nullptr,m.write,m.retain};
    }
    Stage(Model& m, int d, int ctx,Stage* host=nullptr): parent(host),device(d),global(m,"",ctx) {
        select();
        hipDeviceProp_t prop{};
        HIP_OK(hipGetDeviceProperties(&prop,d));
        if (std::string(prop.gcnArchName).substr(0,6)!="gfx906") throw std::runtime_error("expected gfx906");
        stream=batch_stream.open();
        if (!parent) fork=std::make_unique<Fork>(global);
        r=global.alloc(tile_rows*wide);
        // The prefix never stages a routed bank or a DSA panel.
        static_assert(gdp_detail::batch_words>=tile_rows*moe_detail::dense &&
                      gdp_detail::batch_words>=tile_rows*(engram::dim+2*width));
        global.scratch=scratch=global.alloc(parent ? gdp_detail::batch_words : scratch_words);
        auto* buf=global.alloc(tile_rows*wide);
        auto flag=std::getenv("NEMO_D19_ECHO");
        if (!d && flag && std::string_view(flag)=="1" && mi50_plan() && use_mtp && !trace && std::getenv("NEMO_ENGRAM")) {
            echo=std::make_unique<Stage>(m,2,ctx,this);
            graft=echo->graft;
            select();
            HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&bridge),tile_rows*wide*sizeof(float),hipHostMallocPortable));
        } else if (!d || parent) {
            load_embedding(m);
            if (auto root=std::getenv("NEMO_ENGRAM")) {
                if (!mi50_plan() || !*root) throw std::runtime_error("Engram requires mi50 and a bundle");
                graft=std::make_shared<engram::Lookup>(global,root,d);
                if (fuse) memo=std::make_unique<TokenCache>(global);
            }
        }
        const int first=parent ? 0 : echo ? echo_end : cuts[d];
        const int last=parent ? echo_end : cuts[d+1];
        for (int i=first; i<last; ++i) blocks.push_back(std::make_unique<Block>(m,i,ctx,scratch,buf));
        if (d==3) {
#ifdef NEMO_HYPERLOOP_LITE
            if(!std::getenv("NEMO_ENGRAM") || !mi50_plan() || trace)
                throw std::runtime_error("Hyperloop requires MI50 Engram");
            tail=std::make_unique<Tail>(global);
#endif
            read=wide_read(global,"output_wide_read.weight"); gain=global.f32("output_norm.weight");
            hidden=global.alloc(tile_rows*width);
            if (!split_head) { head=global.get("output.weight"); logits=global.alloc(vocab); }
        }
        HIP_OK(hipDeviceSynchronize());
        size_t free, total;
        HIP_OK(hipMemGetInfo(&free,&total));
        std::cerr<<"gpu="<<d<<" blocks=["<<first<<","<<last<<") free_mib="<<(free>>20)<<'\n';
    }
    void select() { HIP_OK(hipSetDevice(device)); }
    ~Stage() {
        (void)hipSetDevice(device);
        if (fork && fork->separate) {
            // A launch failure can bypass the join. Drain both consumers
            // before destroying any block weights or the stage buffers.
            (void)hipStreamSynchronize(fork->stream);
            (void)hipStreamSynchronize(stream);
        } else if (tile) (void)hipStreamSynchronize(stream); // also drain failed steps before releasing staging
        if (bridge) (void)hipHostFree(bridge);
    }
    // Pipelined speculation over GDP bank rings (stages 0..2 only).
    static constexpr const char* bad_state="unexpected GDP state";
    static constexpr const char* bad_banks="verified token over speculative banks";
    void ring_init(int banks=3) {
        if (echo) echo->ring_init(banks);
        select();
        for (auto& b:blocks) if (b->gdp) {
            auto& g=*b->gdp;
            g.bank_history[0]=g.history; g.bank_matrix[0]=g.matrix;
            if (b->l.states.size()!=2 || b->l.states[0].ptr!=g.history || b->l.states[1].ptr!=g.matrix)
                throw std::runtime_error(bad_state);
            for (int i=1;i<banks;++i) {
                g.bank_history[i]=global.alloc(b->l.states[0].count);
                g.bank_matrix[i]=global.alloc(b->l.states[1].count);
            }
            g.committed=0;
        }
        slots=global.alloc(3*size_t(wide));
    }
    // Only stage 1 owns a direction. T1 needs no probe scratch.
    float *direction=nullptr, *entry=nullptr, *first_out=nullptr;
    void configure_depth(const float* delta,bool t2) {
        select();
        direction=global.alloc(wide);
        HIP_OK(hipMemcpy(direction,delta,wide*sizeof(float),hipMemcpyHostToDevice));
        if(t2) {
            entry=global.alloc(tile_rows*wide);
            first_out=global.alloc(tile_rows*width);
        }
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
                ramp_input<<<count*wide/256,256,0,stream>>>(row,entry,direction,start,1.f,entry ? 1.f : 0.f);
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
            b.run(row,pos+t,count,stream,fork.get(),count==1?fused():nullptr);
            if(n>1 || (late && entry)) flush(row,pending,stream);
            if(late && entry) {
                route_response<<<count*width/256,256,0,stream>>>(row,route,first_out,b.ffn->write,0.5f);
                HIP_OK(hipGetLastError());
            }
            t=end;
        }
        for(size_t i=1;i<blocks.size();++i)
            blocks[i]->run(r,pos,n,stream,fork.get(),n==1?fused():nullptr);
        return age;
    }
    template<class F> void each_gdp(F f) {
        if (echo && !detached) echo->each_gdp(f);
        for (auto& b:blocks) if (b->gdp) f(*b);
    }
    void speculate() { each_gdp([](Block& b){ b.gdp->ring_speculate(); }); }
    // Batch GDP advances in place. Seed one spare bank for the whole
    // extension, leaving Layer::states and all committed banks untouched.
    // KV writes beyond the cursor are already outside the committed span.
    void begin_lead() {
        if (!clean()) throw std::logic_error(bad_banks);
        if (echo) {
            echo->select();
            echo->begin_lead();
            select();
        }
        for (auto& b:blocks) if (b->gdp) b->gdp->ring_speculate();
        for (auto& b:blocks) if (b->gdp) {
            auto& g=*b->gdp;
            HIP_OK(hipMemcpyAsync(g.next_history,g.history,b->l.states[0].count*4,hipMemcpyDeviceToDevice,stream));
            HIP_OK(hipMemcpyAsync(g.next_matrix,g.matrix,b->l.states[1].count*4,hipMemcpyDeviceToDevice,stream));
            g.speculative=false;
            g.history=g.next_history;
            g.matrix=g.next_matrix;
        }
    }
    // The last step has fenced the stream. C consumes the speculative
    // bank via commit_oldest(), while X just forgets it via flush_spec().
    void end_lead() {
        if (echo) echo->end_lead();
        for (auto& b:blocks) if (b->gdp) b->gdp->ring_select(b->gdp->committed);
    }
    // Blocks [first,last) of one single-token pass on a slot residual; the
    // split stage is shared by two in-flight tokens, so passes serialize.
    std::mutex busy;
    float* slots=nullptr;
    // With landed, only queue the pass and record its completion there.
    // attempt: a verified pass on a provisional ID, kept out of the committed
    // banks until adopt().
    void range(int pos, const float* input, float* output, int first, int last, bool spec, hipEvent_t landed=nullptr,
               bool attempt=false) {
        std::lock_guard<std::mutex> guard(busy);
        select();
        float* rb=slots+size_t(pos%3)*wide;
        if (!first) move_rows(rb,input,wide,hipMemcpyHostToDevice,stream);
        for (int i=first;i<last;++i) {
            auto& b=blocks[i];
            if (b->gdp && spec) b->gdp->ring_speculate();
            else if (b->gdp && !b->gdp->spec.empty()) throw std::runtime_error(bad_banks);
            else if (b->gdp && attempt) b->gdp->ring_try();
            b->run(rb,pos,1,stream,fork.get(),fused());
            if ((spec || attempt) && b->gdp) b->gdp->speculative=false;
        }
        flush(rb,pending,stream);
        if (last==int(blocks.size())) move_rows(output,rb,wide,hipMemcpyDeviceToHost,stream);
        HIP_OK(hipGetLastError());
        HIP_OK(landed ? hipEventRecord(landed,stream) : hipStreamSynchronize(stream));
    }
    void settle() { each_gdp([](Block& b){ b.gdp->speculative=false; }); }
    // Checkpoints and digests read the state through these views.
    static void publish(Block& b) {
        b.l.states[0].ptr=b.gdp->history;
        b.l.states[1].ptr=b.gdp->matrix;
    }
    void commit_oldest(bool hold=false) {
        if (echo && !detached) echo->commit_oldest(hold);
        for (auto& b:blocks) if (b->gdp && !b->gdp->spec.empty()) {
            b->gdp->ring_commit(hold);
            publish(*b);
        }
    }
    void attempt() { each_gdp([](Block& b){ b.gdp->ring_try(); }); }
    // The certificate named the provisional ID: its banks become committed.
    void adopt() { each_gdp([](Block& b){ b.gdp->ring_adopt(); publish(b); }); }
    // It named another ID. Undo a held commit and drop everything in flight.
    void revert() { each_gdp([](Block& b){ b.gdp->ring_revert(); publish(b); }); }
    void release() { each_gdp([](Block& b){ b.gdp->held=-1; }); }
    void abandon() { each_gdp([](Block& b){ b.gdp->trial=-1; }); }
    void flush_spec() { each_gdp([](Block& b){ b.gdp->ring_flush(); }); }
    bool clean() const {
        if (echo && !detached && !echo->clean()) return false;
        for (auto& b:blocks) if (b->gdp && !b->gdp->spec.empty()) return false;
        return true;
    }
    // Transfer only three 3072-wide vectors per edge. Pinned bounce buffers
    // avoid depending on P2P access across the host's two PCIe switches.
    // With pace, ask before issuing each block. A refusal abandons the pass:
    // returns -1, records nothing in landed, and leaves only disposable rows.
    int step(const int* tokens, int pos, int n, float* input, float* output, bool last, int thinking=0,
             const unsigned char* rows=nullptr, engram::Context* single=nullptr, hipEvent_t landed=nullptr,
             const std::function<bool(int)>* pace=nullptr) {
        auto s=stream;
        if (echo && !detached) {
            // Single scratch edge outside Helix. A queued verified pass can
            // still be consuming it, unlike ordinary fenced prefill steps.
            if (bridge_live) HIP_OK(hipStreamSynchronize(s));
            bridge_live=landed!=nullptr;
            echo->select();
            echo->step(tokens,pos,n,nullptr,bridge,last,thinking,rows,single);
            select();
            input=bridge;
        }
        const auto& images=parent ? parent->visual : visual;
        if ((!device && !echo) || parent) {
            embed(tokens,n);
            images.overlay(r,pos,n,3,s);
            if (trace) for (int t=0;t<n;++t) dump(pos+t,"embed",-1,r+t*wide,wide,s);
        } else move_rows(r,input,size_t(n)*wide,hipMemcpyHostToDevice,s);
        if(direction) thinking=adapt(tokens,pos,n,thinking);
        else for (auto& b : blocks) {
            if (pace && !(*pace)(b->idx-blocks.front()->idx)) {
                pending=Pending();
                HIP_OK(hipGetLastError());
                return -1;
            }
            // embed() still validates the ID and supplies the residual on hits.
            // Never seed from batched prefill or a visual replacement.
            if (memo && !b->idx && n==1 && !images.rows.count(pos)) {
                first_row(*tokens);
                continue;
            }
#ifdef NEMO_HYPERLOOP_LITE
            if(tail && b->idx==Tail::first) {
                flush(r,pending,s);
                tail->run(blocks,r,pos,n,s,fork.get());
                break;
            }
#endif
            // Logical layer zero is GDP + standalone dense in the MC directory.
            if (graft && b->idx==2) {
                flush(r,pending,s);
                // On decode, hide the read behind the first two blocks.
                if (single) graft->decode(r,*single,*tokens,s);
                else graft->apply(r,rows,n,s);
            }
            b->run(r,pos,n,s,fork.get(),n==1 ? fused() : nullptr);
        }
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
        HIP_OK(landed ? hipEventRecord(landed,s) : hipStreamSynchronize(s));
        return thinking;
    }
};

} // namespace nemo
