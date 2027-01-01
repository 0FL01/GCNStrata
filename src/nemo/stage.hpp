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
    VisualRows visual;
    int device;
    q8i::BatchStream batch_stream;
    hipStream_t stream{};
    Layer global;
    std::unique_ptr<Fork> fork;
    std::unique_ptr<engram::Lookup> graft;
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
    void clear_tokens() { if (memo) memo->tags.clear(); }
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
    // Two target tables share their first layer's planes until the primary
    // outgrows half depth. Never alias the two independent MTP writers.
    static constexpr size_t half_rows=250000;
    struct FreePlane { void operator()(float* p) const { (void)hipFree(p); } };
    std::unique_ptr<float,FreePlane> extension;
    Block *first_table=nullptr, *second_table=nullptr;
    void resize_primary(bool grow,size_t rows) {
        constexpr size_t k=dsa_detail::row_slots<true>, i=dsa_detail::index_stride;
        auto& b=*second_table;
        auto& home=*first_table->dsa;
        if (rows>half_rows || grow==bool(extension) || b.dsa->cache!=
                (grow ? home.cache+half_rows*k : extension.get()))
            throw std::logic_error("primary DSA not installed");
        select();
        HIP_OK(hipDeviceSynchronize());
        if (grow) {
            float* dst=nullptr;
            HIP_OK(hipMalloc(&dst,2*half_rows*(k+i)*sizeof(float)));
            extension.reset(dst);
        }
        auto move=[&](float*& plane,Span& span,float* dst) {
            if (rows) HIP_OK(hipMemcpy(dst,plane,rows*span.count*sizeof(float),hipMemcpyDeviceToDevice));
            plane=span.ptr=dst;
        };
        move(b.dsa->cache,b.l.caches[0],grow ? extension.get() : home.cache+half_rows*k);
        move(b.dsa->index,b.l.caches[1],grow ? extension.get()+2*half_rows*k : home.index+half_rows*i);
        if (!grow) extension.reset();
    }
    size_t joined=0, bypassed=0;
    int last_feedback=-1;
    Stage(Model& m, int d, int ctx): device(d), global(m,"",ctx) {
        select();
        hipDeviceProp_t prop{};
        HIP_OK(hipGetDeviceProperties(&prop,d));
        if (std::string(prop.gcnArchName).substr(0,6)!="gfx906") throw std::runtime_error("expected gfx906");
        stream=batch_stream.open();
        fork=std::make_unique<Fork>(global);
        r=global.alloc(tile_rows*wide);
        scratch=global.scratch;
        auto* buf=global.alloc(tile_rows*wide);
        if (!d) {
            load_embedding(m);
            if (auto root=std::getenv("NEMO_ENGRAM")) {
                if (!mi50_plan() || !*root) throw std::runtime_error("Engram requires mi50 and a bundle");
                graft=std::make_unique<engram::Lookup>(global,root);
                if (fuse) memo=std::make_unique<TokenCache>(global);
            }
        }
        const bool pair=ctx==2*half_rows && mi50_plan() && !trace && std::getenv("NEMO_ENGRAM");
        for (int i=cuts[d]; i<cuts[d+1]; ++i) {
            auto* lender=first_table ? first_table->dsa.get() : nullptr;
            auto& block=blocks.emplace_back(std::make_unique<Block>(m,i,ctx,scratch,buf,lender));
            if (pair && block->dsa) {
                if (second_table) throw std::logic_error("unexpected third DSA");
                (first_table ? second_table : first_table)=block.get();
            }
        }
        if (pair && !second_table) throw std::logic_error("expected paired DSA");
        const auto& plan=repeat::plan();
        if(plan.after && d==1) {
            // D25 excludes the legacy direction probe. Borrow its two scratch names.
            if(plan.begin<cuts[d] || plan.end>cuts[d+1]) throw std::logic_error("D26 conditional range");
            if(plan.rule==repeat::feedback) first_out=global.alloc(tile_rows*width);
            else if(!plan.corrector()) {
                entry=global.alloc(tile_rows*wide);
                first_out=global.alloc(tile_rows*wide);
            }
        }
        if(plan.active()) {
            if(!pair || !bread::enabled() || !use_mtp) throw std::logic_error("D26 requires D25");
            const int lo=std::max(plan.begin,cuts[d]), hi=std::min(plan.end,cuts[d+1]);
            for(int v=1;v<plan.passes;++v) for(int i=lo;i<hi;++i)
                blocks.insert(blocks.begin()+(hi-cuts[d]+(v-1)*(hi-lo)+i-lo),
                              std::make_unique<Block>(*blocks[i-cuts[d]],v));
            for(auto& b:blocks) if(plan.covers(b->idx)) b->damp();
        }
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
        std::cerr<<"gpu="<<d<<" blocks=["<<cuts[d]<<","<<cuts[d+1]<<") free_mib="<<(free>>20)<<'\n';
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
    }
    // Pipelined speculation over GDP bank rings (stages 0..2 only).
    static constexpr const char* bad_state="unexpected GDP state";
    static constexpr const char* bad_banks="verified token over speculative banks";
    void ring_init(int banks=3) {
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
    void speculate() { for (auto& b:blocks) if (b->gdp) b->gdp->ring_speculate(); }
    // Batch GDP advances in place. Seed one spare bank for the whole
    // extension, leaving Layer::states and all committed banks untouched.
    // KV writes beyond the cursor are already outside the committed span.
    void begin_lead() {
        if (!clean()) throw std::logic_error(bad_banks);
        speculate();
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
    void settle() { for (auto& b:blocks) if (b->gdp) b->gdp->speculative=false; }
    // Checkpoints and digests read the state through these views.
    static void publish(Block& b) {
        b.l.states[0].ptr=b.gdp->history;
        b.l.states[1].ptr=b.gdp->matrix;
    }
    void commit_oldest(bool hold=false) {
        for (auto& b:blocks) if (b->gdp && !b->gdp->spec.empty()) {
            b->gdp->ring_commit(hold);
            publish(*b);
        }
    }
    void attempt() { for (auto& b:blocks) if (b->gdp) b->gdp->ring_try(); }
    // The certificate named the provisional ID: its banks become committed.
    void adopt() { for (auto& b:blocks) if (b->gdp) { b->gdp->ring_adopt(); publish(*b); } }
    // It named another ID. Undo a held commit and drop everything in flight.
    void revert() { for (auto& b:blocks) if (b->gdp) { b->gdp->ring_revert(); publish(*b); } }
    void release() { for (auto& b:blocks) if (b->gdp) b->gdp->held=-1; }
    void abandon() { for (auto& b:blocks) if (b->gdp) b->gdp->trial=-1; }
    void flush_spec() { for (auto& b:blocks) if (b->gdp) b->gdp->ring_flush(); }
    bool clean() const {
        for (auto& b:blocks) if (b->gdp && !b->gdp->spec.empty()) return false;
        return true;
    }
    // Transfer only three 3072-wide vectors per edge. Pinned bounce buffers
    // avoid depending on P2P access across the host's two PCIe switches.
    // With pace, ask before issuing each block. A refusal abandons the pass:
    // returns -1, records nothing in landed, and leaves only disposable rows.
    int step(const int* tokens, int pos, int n, float* input, float* output, bool last, int thinking=0,
             const unsigned char* rows=nullptr, engram::Context* single=nullptr, hipEvent_t landed=nullptr,
             const std::function<bool(int)>* pace=nullptr, int sweep=0, bool join=false) {
        auto s=stream;
        const auto& plan=repeat::plan();
        const bool returning=plan.cross() && sweep>0;
        const bool outbound=plan.cross() && sweep+1<plan.passes;
        if (!device && !returning) {
            embed(tokens,n);
            visual.overlay(r,pos,n,3,s);
            if (trace) for (int t=0;t<n;++t) dump(pos+t,"embed",-1,r+t*wide,wide,s);
        } else move_rows(r,input,size_t(n)*wide,hipMemcpyHostToDevice,s);
        bread::SpanMask scope(thinking,global.model.think,tokens,n);
        const bool conditional=plan.after && device==1;
        const bool reroute=conditional && join && plan.rule==repeat::feedback;
        const bool parallel=conditional && !join && !plan.corrector();
        if(conditional) {
            (join ? joined : bypassed)+=n;
            last_feedback=reroute && n==1 ? pos : -1;
        }
        int ordinal=0;
        if(direction) thinking=adapt(tokens,pos,n,thinking);
        else for (auto& b : blocks) {
            if (plan.cross() && (plan.covers(b->idx) ? b->visit!=sweep :
                (b->idx<plan.begin ? returning : outbound))) continue;
            if (pace && !(*pace)(ordinal++)) {
                pending=Pending();
                HIP_OK(hipGetLastError());
                return -1;
            }
            // embed() still validates the ID and supplies the residual on hits.
            // Never seed from batched prefill or a visual replacement.
            if (memo && !b->idx && n==1 && !visual.rows.count(pos)) {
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
            // Outside deep THINK each visit sees the original span input and
            // advances its OWN history with ordinary weights. Only the first
            // result escapes. Inside THINK chain the same calibrated visits as
            // a3m/a2m. Mixed tiles were split before entering the stage.
            const bool independent=parallel && plan.covers(b->idx);
            if(independent && b->idx==plan.begin) {
                flush(r,pending,s);
                if(!b->visit) move_rows(entry,r,size_t(n)*wide,hipMemcpyDeviceToDevice,s);
                else move_rows(r,entry,size_t(n)*wide,hipMemcpyDeviceToDevice,s);
            }
            // Capture before the route normalizes. The primary add joins
            // fork.done before we touch either branch's output or scratch.
            if(reroute && b->edge) {
                flush(r,pending,s);
                move_rows(b->pre,r,size_t(n)*wide,hipMemcpyDeviceToDevice,s);
            }
            const bool feedback_end=reroute && b->idx==19;
            auto* tap=feedback_end ? first_out : (join ? b->second : nullptr);
            b->run(r,pos,n,s,fork.get(),n==1 ? fused() : nullptr,nullptr,independent,tap);
            if(reroute && b->edge)
                move_rows(b->route0,b->routed(n),size_t(n)*width,hipMemcpyDeviceToDevice,s);
            if(feedback_end) for(auto& c:blocks) if(c->edge) c->revise(r,first_out,n,s);
            if(independent && b->idx==plan.end-1) {
                if(!b->visit) move_rows(first_out,r,size_t(n)*wide,hipMemcpyDeviceToDevice,s);
                if(b->visit+1==plan.passes) move_rows(r,first_out,size_t(n)*wide,hipMemcpyDeviceToDevice,s);
            }
        }
        flush(r,pending,s);
        if (device!=3 || outbound) move_rows(output,r,size_t(n)*wide,hipMemcpyDeviceToHost,s);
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
