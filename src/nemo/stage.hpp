#pragma once
#include "block.hpp"
#include "depth.hpp"
#include "first.hpp"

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
namespace first {
using namespace gdp_detail;
constexpr size_t words=width+channels+heads*(1+steps)+nv;
// One launch to spill or reload. prepare() overwrites the working vectors;
// the immutable entry must never be its destination.
template<bool Load>
__global__ void transfer(float* slot,float* r,float* qkv,float* decay,float* beta,float* gate) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i>=int(words)) return;
    if (i<width) {
        if constexpr (Load) r[i]=r[i+width]=r[i+2*width]=slot[i];
        else slot[i]=r[i];
        return;
    }
    const int j=i-width;
    float* src=j<channels ? qkv+j : j<channels+heads ? decay+(j-channels) :
               j<channels+heads*(1+steps) ? beta+(j-channels-heads) : gate+(j-channels-heads*(1+steps));
    if constexpr (Load) *src=slot[i];
    else slot[i]=*src;
}
} // namespace first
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
    bool direct=false;
    void load_embedding(Model& model) {
        const char* mode=std::getenv("NEMO_D13_EMBED");
        if (!mode) {
            ids=static_cast<int*>(global.reserve(tile_rows*sizeof(int)));
            table=static_cast<const QBlock*>(global.get("token_embd.weight"));
            return;
        }
        direct=std::string_view(mode)=="1";
        if (!direct && std::string_view(mode)!="2") throw std::runtime_error("invalid NEMO_D13_EMBED");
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
            const bool mapped=direct && n==1;
            if (!mapped) HIP_OK(hipMemcpyAsync(device_tile,tile.get(),n*row_bytes,hipMemcpyHostToDevice,stream));
            embedding<true><<<dim3(12,n),256,0,stream>>>(mapped?tile.get():device_tile,nullptr,r);
        }
        HIP_OK(hipGetLastError());
    }
    const float *read=nullptr, *gain=nullptr;
    const void* head=nullptr;
    first::Tags tags;
    float* memo=nullptr;
    size_t hits=0, misses=0;
    void first_row(int token) {
        static_assert(architecture::graph.blocks[0].mixer==architecture::Mixer::GDP && !architecture::graph.blocks[0].moe);
        if (unsigned(token)>=vocab || pending) throw std::runtime_error("invalid first block input");
        auto& b=*blocks.front(); auto& g=*b.gdp; auto& m=*b.mixer;
        float* slot=memo+first::words*tags.index(token);
        constexpr int grid=(first::words+255)/256;
        if (tags.hit(token)) {
            ++hits;
            first::transfer<true><<<grid,256,0,stream>>>(slot,r,g.qkv,g.decay,g.beta,g.gate);
        } else {
            ++misses;
            tags.evict(token); // old occupant is invalid once the transfer is submitted
            embed(&token,1);
            pending_norm(r,pending,m.read,m.gain,b.x,nullptr,nullptr,nullptr,stream);
            g.input(b.x,stream);
            first::transfer<false><<<grid,256,0,stream>>>(slot,r,g.qkv,g.decay,g.beta,g.gate);
        }
        HIP_OK(hipGetLastError());
        g.advance(b.y,stream);
        HIP_OK(hipGetLastError());
        pending={b.y,nullptr,m.write,m.retain};
    }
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
        if (!d) {
            load_embedding(m);
            if (const char* flag=std::getenv("NEMO_D13_FIRST")) {
                if (std::string_view(flag)!="1" || !fuse || !mi50_plan() || !direct)
                    throw std::runtime_error("first requires mapped embeddings and MI50 decode");
                memo=static_cast<float*>(global.reserve(first::slots*first::words*sizeof(float)));
            }
        }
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
            b.run(row,pos+t,count,stream,count==1?fork.get():nullptr,count==1?fused():nullptr);
            if(n>1 || (late && entry)) flush(row,pending,stream);
            if(late && entry) {
                route_response<<<count*width/256,256,0,stream>>>(row,route,first_out,b.ffn->write,0.5f);
                HIP_OK(hipGetLastError());
            }
            t=end;
        }
        for(size_t i=1;i<blocks.size();++i)
            blocks[i]->run(r,pos,n,stream,n==1?fork.get():nullptr,n==1?fused():nullptr);
        return age;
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
    int step(const int* tokens, int pos, int n, float* input, float* output, bool last, int thinking=0) {
        auto s=stream;
        const bool cached=memo && n==1 && !visual.rows.count(pos);
        if (cached) first_row(tokens[0]);
        else if (!device) {
            embed(tokens,n);
            visual.overlay(r,pos,n,3,s);
            if (trace) for (int t=0;t<n;++t) dump(pos+t,"embed",-1,r+t*wide,wide,s);
        } else move_rows(r,input,size_t(n)*wide,hipMemcpyHostToDevice,s);
        if(direction) thinking=adapt(tokens,pos,n,thinking);
        else for (size_t i=cached;i<blocks.size();++i)
            blocks[i]->run(r,pos,n,s,n==1 ? fork.get() : nullptr,n==1 ? fused() : nullptr);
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
        // Stage 0 has one owner; publish only after its stream has drained.
        if (cached) tags.publish(tokens[0]);
        return thinking;
    }
};

} // namespace nemo
