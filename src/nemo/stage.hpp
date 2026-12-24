#pragma once
#include "block.hpp"
#include "depth.hpp"
#include "credit_option.hpp"
#include <deque>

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
    // A target stage has a single writer. Stage::step fences before returning,
    // including before publishing done/b_done during a restart. Lookahead
    // shares only the immutable mmap; it owns a separate staging buffer.
    static constexpr int row_blocks=width/32;
    static constexpr size_t row_bytes=row_blocks*sizeof(QBlock);
    const QBlock* table=nullptr;
    QBlock* device_tile=nullptr;
    struct FreeHost { void operator()(QBlock* p) const { (void)hipHostFree(p); } };
    std::unique_ptr<QBlock,FreeHost> tile;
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
            for (int i=0;i<n;++i) {
                if (unsigned(tokens[i])>=vocab) throw std::runtime_error("invalid embedding ID");
                std::memcpy(tile.get()+i*row_blocks,table+size_t(tokens[i])*row_blocks,row_bytes);
            }
            // Single-token path reads the coherent host tile like relay().
            // For a full tile batch the transfer rather than issuing PCIe
            // reads for every scale and code from the unpack kernel.
            const bool mapped=n==1;
            if (!mapped) HIP_OK(hipMemcpyAsync(device_tile,tile.get(),n*row_bytes,hipMemcpyHostToDevice,stream));
            embedding<true><<<dim3(12,n),256,0,stream>>>(mapped?tile.get():device_tile,nullptr,r);
        }
        HIP_OK(hipGetLastError());
    }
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
        if (!d) load_embedding(m);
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
        if (tile) (void)hipStreamSynchronize(stream); // also drain failed steps before releasing staging
        (void)hipStreamDestroy(stream);
    }
    // Pipelined speculation over GDP bank rings (stages 0..2 only).
    void ring_init() {
        select();
        for (auto& b:blocks) if (b->gdp) {
            auto& g=*b->gdp;
            g.bank_history[0]=g.history; g.bank_matrix[0]=g.matrix;
            if (b->l.states.size()!=2 || b->l.states[0].ptr!=g.history || b->l.states[1].ptr!=g.matrix)
                throw std::runtime_error("unexpected GDP state");
            g.bank_history[1]=global.alloc(b->l.states[0].count);
            g.bank_matrix[1]=global.alloc(b->l.states[1].count);
            g.bank_history[2]=global.alloc(b->l.states[0].count);
            g.bank_matrix[2]=global.alloc(b->l.states[1].count);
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
    // t2-credit: {limit, offset, v[width]}. Replaced only on an idle stage,
    // before any history exists. The host trace is for lab replay only.
    struct CreditTrace { long rows=0; double sum=0,square=0; };
    float *credit=nullptr, *credit_out=nullptr;
    float credit_limit=0, credit_offset=0;
    std::unique_ptr<float[]> credit_host;
    std::vector<std::pair<int,int>> credit_rows;
    CreditTrace credit_trace;
    void configure_credit(const float* gate,bool observe) {
        select();
        HIP_OK(hipStreamSynchronize(stream));
        if(!credit) {
            credit=global.alloc(width);
            credit_out=global.alloc(2*tile_rows);
            if(observe) credit_host=std::make_unique<float[]>(2*tile_rows);
        }
        credit_limit=gate[0];
        credit_offset=gate[1];
        HIP_OK(hipMemcpy(credit,gate+2,width*sizeof(float),hipMemcpyHostToDevice));
        option.reset();
        decisions={};
    }
    // Random option policy instead of a gate. GO alone sets option_trace, to
    // keep the shortcut input of each thought's first steered row (age 65):
    // the state before its sign has acted anywhere.
    static_assert(credit_option::inputs==width);
    struct OptionRow { int opening,sign; std::array<float,width> x; };
    std::optional<credit_option::Policy> option;
    credit_option::Decisions decisions;
    std::array<float,width> option_x;
    std::deque<OptionRow> option_rows; // stable addresses for pending copies
    bool option_trace=false;
    bool learned() const { return option && option->learned; }
    void configure_option(const credit_option::Policy& policy) {
        select();
        HIP_OK(hipStreamSynchronize(stream));
        option=policy;
        decisions={};
    }
    // The sign of a late run, before its probe is launched. A learned policy
    // waits once per thought for the one row it reads.
    int option_sign(const float* x,int opening,int start,const credit_option::Phase& phase) {
        int sign;
        if(!option->learned) sign=option->sign(opening);
        else if(start>65) return decisions.recall(phase.decision);
        else {
            HIP_OK(hipMemcpyAsync(option_x.data(),x,sizeof(option_x),hipMemcpyDeviceToHost,stream));
            HIP_OK(hipStreamSynchronize(stream));
            sign=decisions.choose(*option,phase.decision,opening,option_x.data());
        }
        if(option_trace && start==65) {
            option_rows.push_back({opening,sign,{}});
            HIP_OK(hipMemcpyAsync(option_rows.back().x.data(),x,width*sizeof(float),hipMemcpyDeviceToHost,stream));
        }
        return sign;
    }
    void trace_credit() {
        if(!credit_host) return;
        for(auto [at,n]:std::exchange(credit_rows,{})) {
            HIP_OK(hipMemcpy(credit_host.get(),credit_out+2*at,2*n*sizeof(float),hipMemcpyDeviceToHost));
            for(int i=0;i<n;++i) {
                const double u=credit_host[2*i+1];
                ++credit_trace.rows; credit_trace.sum+=u; credit_trace.square+=u*u;
            }
        }
    }
    // A counterfactual shortcut uses the same block-12 router and experts
    // before the primary overwrites their scratch. No additional GDP write.
    // Only split this block: downstream DSA still receives the whole tile.
    credit_option::Phase adapt(const int* tokens,int pos,int n,credit_option::Phase phase) {
        const auto& controls=global.model.think;
        auto& b=*blocks.front();
        auto& moe=*b.moe;
        for(int t=0;t<n;) {
            phase.push(controls.age(phase.age,tokens[t]),tokens[t]);
            const int start=phase.age;
            const bool late=start>64;
            int end=t+1;
            while(end<n) {
                int next=controls.age(phase.age,tokens[end]);
                if((next>64)!=late) break;
                phase.push(next,tokens[end]);
                ++end;
            }
            int count=end-t;
            float* row=r+t*wide;
            const float* route=count==1 ? moe.routed : moe.scratch->h;
            float gain=0.5f; // a late run lies in one thought
            if(late) {
                ramp_input<<<count*wide/256,256,0,stream>>>(row,entry,direction,start,1.f,entry ? 1.f : 0.f);
                HIP_OK(hipGetLastError());
                if(entry) {
                    wide_input(entry,b.sc_read,b.sc_gain,b.shortcut,stream,count);
                    if(option) {
                        const int sign=option_sign(b.shortcut,pos+t-start+1,start,phase);
                        gain=option->gain(sign);
                        credit_trace.rows+=count; credit_trace.sum+=sign*count; credit_trace.square+=count;
                    } else if(credit) {
                        // Read x before run() reuses the shortcut buffer.
                        credit_gate<<<count,256,0,stream>>>(b.shortcut,credit,credit_offset,credit_limit,credit_out+2*t);
                        HIP_OK(hipGetLastError());
                        if(credit_host) credit_rows.emplace_back(t,count);
                    }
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
            if(late && entry) {
                if(credit && !option) credit_response<<<count*width/256,256,0,stream>>>(row,route,first_out,b.ffn->write,credit_out+2*t);
                else route_response<<<count*width/256,256,0,stream>>>(row,route,first_out,b.ffn->write,gain);
                HIP_OK(hipGetLastError());
            }
            t=end;
        }
        for(size_t i=1;i<blocks.size();++i)
            blocks[i]->run(r,pos,n,stream,n==1?fork.get():nullptr,n==1?fused():nullptr);
        return phase;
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
            b->run(rb,pos,1,stream,fork.get(),fused());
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
    // thinking describes the IDs before pos; the result, those through pos+n.
    credit_option::Phase step(const int* tokens, int pos, int n, float* input, float* output, bool last,
                              credit_option::Phase thinking={}) {
        auto s=stream;
        if (!device) {
            embed(tokens,n);
            visual.overlay(r,pos,n,3,s);
            if (trace) for (int t=0;t<n;++t) dump(pos+t,"embed",-1,r+t*wide,wide,s);
        } else move_rows(r,input,size_t(n)*wide,hipMemcpyHostToDevice,s);
        if(direction) thinking=adapt(tokens,pos,n,thinking);
        else for (auto& b : blocks) b->run(r,pos,n,s,n==1 ? fork.get() : nullptr,n==1 ? fused() : nullptr);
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
        trace_credit();
        return thinking;
    }
};

} // namespace nemo
