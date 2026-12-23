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
    float effort2=0; // |direction|^2, read by Steady only
    void configure_depth(const float* delta,bool t2) {
        select();
        double sum=0;
        for(int i=0;i<wide;++i) sum+=double(delta[i])*delta[i];
        effort2=float(sum);
        direction=global.alloc(wide);
        HIP_OK(hipMemcpy(direction,delta,wide*sizeof(float),hipMemcpyHostToDevice));
        if(t2) {
            entry=global.alloc(tile_rows*wide);
            first_out=global.alloc(tile_rows*width);
        }
    }
    // Research second visit (loop.hpp) after an otherwise unchanged T1 block,
    // or for Fixed, T2's own probe held on the primary route. visits is
    // non-null only while a mode is selected, one record per position.
    loop::Mode loop_mode=loop::Mode::Off;
    float* first_mix=nullptr;
    int* first_ids=nullptr;
    loop::Visit* visits=nullptr;
    // Exit only. All but signals (one record per position) are tile scratch.
    loop::Exit loop_exit;
    float *first_logits=nullptr, *held_out=nullptr, *fit=nullptr, *gains=nullptr;
    loop::Signal* signals=nullptr;
    float* block_logits=nullptr; // witness only
    // Memory only, tile scratch: the GDP output and one flag per row.
    float* readout=nullptr;
    int* bounded=nullptr;
    // Steady only. effort is a cache of block 12, so rewind, RAM donors and D
    // treat it as they treat KV: a rejected draft row is overwritten, a reused
    // prefix keeps its rows. doses is tile scratch.
    loop::Effort* effort=nullptr;
    float* doses=nullptr;
    // Adrift only. trail is a cache of block 12 like effort. The others are scratch:
    // likeness one per earlier stretch of a thought, more one per row of the tile.
    loop::Trail* trail=nullptr;
    float *likeness=nullptr, *more=nullptr;
    loop::Place* places=nullptr; // Retrace only, in trail's stead; it shares the scratch
    // Reread, Ground and Renew. again.known is a cache of block 12 like effort, written for the
    // whole tile before this stage's attention blocks read it. Broad uses the rest of it only.
    loop::Reread again;
    // Circuit only, tile scratch: the residual before and after the first pass.
    float *before=nullptr, *once=nullptr;
    // Hindsight only. gates is a cache of block 12 like effort, written once the whole stage has
    // run; levels is tile scratch. learned holds read, then write.
    float *gates=nullptr, *levels=nullptr, *learned=nullptr;
    float bias=0;
    void configure_adapter(const std::vector<float>& file) { // after configure_loop
        select();
        gates=blocks.front()->l.cache(1);
        levels=global.alloc(tile_rows);
        learned=global.alloc(2*size_t(wide));
        HIP_OK(hipMemcpy(learned,file.data(),2*size_t(wide)*sizeof(float),hipMemcpyHostToDevice));
        bias=file.at(2*size_t(wide));
    }
    // age and work belong to the parent of the first row. r is what the next stage receives.
    void redirect(const int* tokens,int pos,int n,int age,const loop::Work& work) {
        flush(r,pending,stream);
        HIP_OK(hipMemsetAsync(gates+pos,0,size_t(n)*sizeof(float),stream));
        HIP_OK(hipMemsetAsync(visits+pos,0,size_t(n)*sizeof(loop::Visit),stream));
        for(const auto& x:loop::strides(global.model.think,tokens,n,age,work)) {
            float* row=r+size_t(x.at)*wide;
            const bool reads=x.age<=loop::overture;
            if(reads) effort_read<<<x.count,256,0,stream>>>(row,learned,1.f,levels);
            hindsight_follow<<<1,64,0,stream>>>(x.age,pos+x.at,x.count,levels,bias,gates,visits);
            if(!reads) hindsight_write<<<x.count*wide/256,256,0,stream>>>(row,learned+wide,gates+pos+x.at);
        }
        HIP_OK(hipGetLastError());
    }
    void configure_loop(loop::Mode mode,const loop::Exit& exit,int ctx) {
        if(mode==loop::Mode::Off) return;
        select();
        loop_mode=mode;
        // Fixed, Exit, Memory, Deep, Reread, Circuit, Ground, Finish, Outset, Returns, Adrift and
        // Retrace use T2's entry and first_out from configure_depth. Steady has no second visit.
        if(mode==loop::Mode::Circuit) {
            before=global.alloc(tile_rows*wide);
            once=global.alloc(tile_rows*wide);
            // The ring exists and nothing has run: bank 0 is the committed one.
            for(auto& b:blocks) if(loop::circling(b->idx) && b->gdp) {
                auto& g=*b->gdp;
                if(!g.bank_history[0] || g.committed || !g.spec.empty() || b->l.states.size()!=2)
                    throw std::runtime_error("NEMO_LOOP=circuit requires pipelined decode");
                const size_t history=b->l.states[0].count, matrix=b->l.states[1].count;
                g.twin_history[0]=b->l.state(history);
                g.twin_matrix[0]=b->l.state(matrix);
                for(int i=1;i<3;++i) {
                    g.twin_history[i]=global.alloc(history);
                    g.twin_matrix[i]=global.alloc(matrix);
                }
            }
        }
        if(mode==loop::Mode::Shadow || mode==loop::Mode::Replay || mode==loop::Mode::Reroute)
            first_mix=global.alloc(tile_rows*moe_detail::latent);
        if(mode==loop::Mode::Steady) {
            effort=reinterpret_cast<loop::Effort*>(blocks.front()->l.cache(sizeof(loop::Effort)/sizeof(float)));
            doses=global.alloc(tile_rows);
        }
        if(mode==loop::Mode::Adrift) {
            trail=reinterpret_cast<loop::Trail*>(blocks.front()->l.cache(sizeof(loop::Trail)/sizeof(float)));
            more=global.alloc(tile_rows);
            likeness=global.alloc(ctx/loop::stretch+1);
        }
        if(mode==loop::Mode::Retrace) {
            places=reinterpret_cast<loop::Place*>(blocks.front()->l.cache(sizeof(loop::Place)/sizeof(float)));
            more=global.alloc(tile_rows);
            likeness=global.alloc(ctx/loop::stretch+loop::reference);
        }
        if(mode==loop::Mode::Memory) {
            readout=global.alloc(tile_rows*width);
            bounded=static_cast<int*>(global.reserve(tile_rows*sizeof(int)));
        }
        if(mode==loop::Mode::Reroute || mode==loop::Mode::Exit)
            first_ids=static_cast<int*>(global.reserve(tile_rows*moe_detail::picks*sizeof(int)));
        if(mode==loop::Mode::Exit) {
            loop_exit=exit;
            first_logits=global.alloc(tile_rows*moe_detail::experts);
            if(exit.witness) block_logits=global.alloc(tile_rows*moe_detail::experts);
            held_out=global.alloc(tile_rows*width);
            fit=global.alloc(size_t(tile_rows)*2*gdp_detail::nv);
            gains=global.alloc(tile_rows*2);
            signals=static_cast<loop::Signal*>(global.reserve(size_t(ctx)*sizeof(loop::Signal)));
            HIP_OK(hipMemset(signals,0,size_t(ctx)*sizeof(loop::Signal)));
        }
        visits=static_cast<loop::Visit*>(global.reserve(size_t(ctx)*sizeof(loop::Visit)));
        HIP_OK(hipMemset(visits,0,size_t(ctx)*sizeof(loop::Visit)));
        if(mode==loop::Mode::Reread || mode==loop::Mode::Ground || mode==loop::Mode::Renew || mode==loop::Mode::Broad ||
           mode==loop::Mode::Asked) {
            again.renew=mode==loop::Mode::Renew;
            again.recalls=mode==loop::Mode::Asked;
            again.broad=mode==loop::Mode::Broad || again.recalls;
            again.thinking=mode!=loop::Mode::Reread;
            if(!again.broad) again.known=reinterpret_cast<int*>(blocks.front()->l.cache(1));
            again.visits=visits;
            for(auto& b:blocks) if(b->dsa) {
                if(b->idx!=14 && b->idx!=19) throw std::runtime_error("unexpected reread block"); // named in the recipe
                b->dsa->other=b->l.alloc(dsa_detail::heads*dsa_detail::dim+(again.broad ? 4*dsa_detail::heads : 1));
                b->dsa->again=&again;
            }
        }
    }
    void mark(const int* tokens,int pos,int n,int age,const loop::Work* work) {
        again.runs.clear();
        if(again.recalls) {
            // Without a row that the model wrote this tile is shipped T2's.
            again.asked.clear();
            HIP_OK(hipMemsetAsync(visits+pos,0,size_t(n)*sizeof(loop::Visit),stream));
            for(const auto& x:loop::recalls(global.model.think,tokens,n,age,*work)) {
                mark_asked<<<(x.run.count+255)/256,256,0,stream>>>(x.run.age,x.run.count,visits+pos+x.run.at);
                if(!x.asked.n) continue;
                again.runs.push_back(x.run);
                again.asked.push_back(x.asked);
            }
            HIP_OK(hipGetLastError());
            return;
        }
        if(again.broad) {
            // Without an exposed row nothing else is launched: this tile is shipped T2's.
            HIP_OK(hipMemsetAsync(visits+pos,0,size_t(n)*sizeof(loop::Visit),stream));
            again.runs=loop::exposures(global.model.think,tokens,n,age,*work);
            for(const auto& x:again.runs)
                mark_rows<<<(x.count+255)/256,256,0,stream>>>(x.age,pos+x.at,x.count,nullptr,visits,true);
            HIP_OK(hipGetLastError());
            return;
        }
        for(const auto& x:loop::segments(global.model.think,tokens,n,age,again.thinking)) {
            mark_rows<<<(x.count+255)/256,256,0,stream>>>(x.age,pos+x.at,x.count,again.known,visits,again.thinking);
            if(loop::asks(x.age,again.thinking)) again.runs.push_back(x);
        }
        HIP_OK(hipGetLastError());
    }
    template<class Record>
    std::vector<Record> records(const Record* all,int from,int count) {
        std::vector<Record> out(count);
        if(!count) return out;
        int saved;
        HIP_OK(hipGetDevice(&saved));
        select();
        HIP_OK(hipMemcpy(out.data(),all+from,size_t(count)*sizeof(Record),hipMemcpyDeviceToHost));
        HIP_OK(hipSetDevice(saved));
        return out;
    }
    std::vector<loop::Visit> visited(int from,int count) { return records(visits,from,count); }
    std::vector<loop::Signal> signaled(int from,int count) { return records(signals,from,count); }
    // row holds the finished block-12 residual: no update may be pending.
    // The first visit's mix, IDs and weights are intact in the MoE buffers.
    void revisit(float* row,int pos,int age,int n) {
        using moe_detail::latent;
        using moe_detail::picks;
        auto& b=*blocks.front();
        auto& moe=*b.moe;
        const bool reroute=first_ids!=nullptr;
        float* z=moe.second_mix(n);
        const int* ids=moe.second_ids(n);
        move_rows(first_mix,z,size_t(n)*latent,hipMemcpyDeviceToDevice,stream);
        if(reroute) HIP_OK(hipMemcpyAsync(first_ids,ids,size_t(n)*picks*sizeof(int),hipMemcpyDeviceToDevice,stream));
        wide_input(row,b.sc_read,b.sc_gain,b.shortcut,stream,n);
        HIP_OK(hipGetLastError());
        moe.revisit(b.shortcut,n,reroute,stream);
        loop_gate<<<n,256,0,stream>>>(first_mix,z,age,loop_mode!=loop::Mode::Shadow,first_ids,ids,visits+pos);
        HIP_OK(hipGetLastError());
        float* delta=n==1 ? moe.routed : moe.scratch->h; // the first route is consumed
        q8_batch(moe.expand,z,delta,latent,width,n,stream);
        loop_write<<<n*width/256,256,0,stream>>>(row,delta,b.ffn->write);
        HIP_OK(hipGetLastError());
    }
    // T2's probe on the primary's IDs and weights (Fixed). They exist only once
    // the primary has routed, so this runs after the block; entry still holds
    // the twice-shifted residual from before the GDP, T2's exact probe input.
    // For Memory, entry is that residual with T1's shift alone and the second
    // step comes from this block's GDP output; everything after it is Fixed's.
    // Leaves primary in first_out and probe in the MoE route buffer.
    void held_probe(int pos,int age,int n) {
        auto& b=*blocks.front();
        auto& moe=*b.moe;
        float* route=n==1 ? moe.routed : moe.scratch->h;
        // The batch expert rows overwrite route before the expansion does.
        move_rows(first_out,route,size_t(n)*width,hipMemcpyDeviceToDevice,stream);
        if(readout) memory_input<<<n,256,0,stream>>>(entry,readout,direction,b.sc_read,b.mixer->write,b.sc_gain,
                                                     age,b.shortcut,bounded);
        else wide_input(entry,b.sc_read,b.sc_gain,b.shortcut,stream,n);
        HIP_OK(hipGetLastError());
        moe.revisit(b.shortcut,n,false,stream);
        q8_batch(moe.expand,moe.second_mix(n),route,moe_detail::latent,width,n,stream);
        HIP_OK(hipGetLastError());
        loop_response<<<n,256,0,stream>>>(first_out,route,age,0.5f,visits+pos);
        HIP_OK(hipGetLastError());
        if(bounded) loop_flags<<<(n+255)/256,256,0,stream>>>(bounded,n,visits+pos);
        HIP_OK(hipGetLastError());
    }
    // Exit: T2's correction in two parts, each through its own gate (loop.hpp).
    // row holds the finished T1 block with no update pending, entry the probe
    // input, fit what recall measured inside this block's GDP. The held visit
    // comes first because the rerouted one replaces the primary's IDs and
    // weights. Zero runs all of it too, so its signals and its cost are real.
    void conditional_exit(float* row,int pos,int age,int n) {
        using moe_detail::experts;
        using moe_detail::latent;
        using moe_detail::picks;
        auto& b=*blocks.front();
        auto& moe=*b.moe;
        float* route=n==1 ? moe.routed : moe.scratch->h;
        const float* logits=n==1 ? moe.logits : moe.scratch->logits;
        const int* ids=moe.second_ids(n);
        move_rows(first_out,route,size_t(n)*width,hipMemcpyDeviceToDevice,stream);
        move_rows(first_logits,logits,size_t(n)*experts,hipMemcpyDeviceToDevice,stream);
        HIP_OK(hipMemcpyAsync(first_ids,ids,size_t(n)*picks*sizeof(int),hipMemcpyDeviceToDevice,stream));
        wide_input(entry,b.sc_read,b.sc_gain,b.shortcut,stream,n);
        HIP_OK(hipGetLastError());
        for(bool reroute:{false,true}) {
            moe.revisit(b.shortcut,n,reroute,stream);
            q8_batch(moe.expand,moe.second_mix(n),reroute ? route : held_out,latent,width,n,stream);
            HIP_OK(hipGetLastError());
        }
        exit_gate<<<n,256,0,stream>>>(first_out,held_out,route,fit,first_logits,logits,moe.bias,first_ids,ids,
                                      loop_exit,age,gains,visits+pos,signals+pos);
        HIP_OK(hipGetLastError());
        if(block_logits) {
            // row is still the finished T1 block: exit_write comes last.
            wide_input(row,b.sc_read,b.sc_gain,b.shortcut,stream,n);
            HIP_OK(hipGetLastError());
            moe.score(b.shortcut,n,block_logits,stream);
            exit_witness<<<(n+255)/256,256,0,stream>>>(first_ids,ids,logits,block_logits,moe.bias,n,
                                                       gains,visits+pos,signals+pos);
            HIP_OK(hipGetLastError());
        }
        exit_write<<<n*width/256,256,0,stream>>>(row,first_out,held_out,route,gains,b.ffn->write);
        HIP_OK(hipGetLastError());
    }
    // Circuit: r has just left the last of its blocks for the first time. Every row
    // takes the second pass, because the second states need all of them; only THINK
    // rows keep any of it. age is the parent of the first row.
    void recirculate(const int* tokens,int pos,int n,int age) {
        flush(r,pending,stream);
        move_rows(once,r,size_t(n)*wide,hipMemcpyDeviceToDevice,stream);
        for(auto& b:blocks) if(loop::circling(b->idx)) {
            if(b->gdp) b->gdp->exchange();
            else b->dsa->follow=true;
            b->run(r,pos,n,stream,n==1?fork.get():nullptr,n==1?fused():nullptr);
            if(b->gdp) b->gdp->exchange();
            else b->dsa->follow=false;
        }
        flush(r,pending,stream);
        const auto& controls=global.model.think;
        for(int at=0;at<n;) {
            age=controls.age(age,tokens[at]);
            const int start=age;
            int end=at+1;
            for(;end<n;++end) {
                const int next=controls.age(age,tokens[end]);
                if(!loop::consecutive(age,next)) break;
                age=next;
            }
            const int count=end-at;
            const size_t from=size_t(at)*wide;
            if(start) circuit_gate<<<count,256,0,stream>>>(before+from,once+from,r+from,start,visits+pos+at);
            else {
                move_rows(r+from,once+from,size_t(count)*wide,hipMemcpyDeviceToDevice,stream);
                HIP_OK(hipMemsetAsync(visits+pos+at,0,size_t(count)*sizeof(loop::Visit),stream));
            }
            HIP_OK(hipGetLastError());
            at=end;
        }
    }
    // Adrift: count consecutive rows before their shift, from age start or all outside
    // THINK (0). Routes once more, on the unsteered residual, and runs no expert for it.
    // The router's buffers are free until the probe and the block fill them again.
    void follow_trail(const float* row,int pos,int start,int count) {
        if(!start) {
            HIP_OK(hipMemsetAsync(trail+pos,0,size_t(count)*sizeof(loop::Trail),stream));
            return;
        }
        auto& b=*blocks.front();
        auto& moe=*b.moe;
        wide_input(row,b.sc_read,b.sc_gain,b.shortcut,stream,count);
        HIP_OK(hipGetLastError());
        if(count==1) moe.select(b.shortcut,stream);
        else moe.batch_select(b.shortcut,count,stream);
        adrift_record<<<(count+255)/256,256,0,stream>>>(moe.second_ids(count),count,trail+pos);
        loop::Trail* thought=trail+pos-(start-1);
        for(int last=loop::completes(start);last<start+count;last+=loop::stretch) {
            const int present=last/loop::stretch-1;
            if(present<loop::earlier) continue; // its order stays 0 and is never read
            adrift_compare<<<present,256,0,stream>>>(thought,present,likeness);
            adrift_order<<<1,64,0,stream>>>(likeness,present,thought);
        }
        if(start>loop::hold) adrift_gate<<<(count+255)/256,256,0,stream>>>(thought,start,count,more,visits+pos);
        HIP_OK(hipGetLastError());
    }
    // Retrace: the same at the same place. Rows outside THINK only pass the count on. How
    // many stretches the context has is known on the device alone, so launch for the most.
    void follow_places(const float* row,int pos,int start,int count) {
        auto& b=*blocks.front();
        auto& moe=*b.moe;
        if(start) {
            wide_input(row,b.sc_read,b.sc_gain,b.shortcut,stream,count);
            HIP_OK(hipGetLastError());
            if(count==1) moe.select(b.shortcut,stream);
            else moe.batch_select(b.shortcut,count,stream);
        }
        retrace_record<<<(count+255)/256,256,0,stream>>>(moe.second_ids(count),start,pos,count,places);
        HIP_OK(hipGetLastError());
        if(!start) return;
        for(int last=loop::completes(start);last<start+count;last+=loop::stretch) {
            const int own=last/loop::stretch-1, at=pos+last-start;
            retrace_compare<<<std::max(own,loop::reference),256,0,stream>>>(places,at,own,likeness);
            retrace_order<<<1,64,0,stream>>>(likeness,at,own,places);
        }
        if(start>loop::hold) retrace_gate<<<(count+255)/256,256,0,stream>>>(places+pos-(start-1),start,count,more,visits+pos);
        HIP_OK(hipGetLastError());
    }
    // A counterfactual shortcut uses the same block-12 router and experts
    // before the primary overwrites their scratch. No additional GDP write.
    // Only split this block: downstream DSA still receives the whole tile.
    // work belongs to the parent of the first row like age, and leaves as the last
    // row's. Finish, Outset, Returns, Broad, Asked and Hindsight only.
    int adapt(const int* tokens,int pos,int n,int age,loop::Work* work) {
        const auto& controls=global.model.think;
        auto& b=*blocks.front();
        auto& moe=*b.moe;
        const bool held=loop_mode==loop::Mode::Fixed || readout, gated=loop_mode==loop::Mode::Exit;
        const bool deep=loop_mode==loop::Mode::Deep, steady=loop_mode==loop::Mode::Steady;
        const bool finish=loop_mode==loop::Mode::Finish, outset=loop::opens(loop_mode); // also Returns
        const bool folds=loop::carries(loop_mode);
        if(folds && !work) throw std::runtime_error("missing phase of work");
        // Reread, Ground, Renew, Broad and Asked leave block 12 to shipped T2; their records are not
        // block 12's. So do Circuit and Hindsight.
        const bool redirects=gates!=nullptr;
        const bool rereads=again.visits!=nullptr || redirects, circles=once!=nullptr;
        const int parent=age;
        const loop::Work origin=redirects ? *work : loop::Work{};
        if(again.visits) mark(tokens,pos,n,age,work); // before the loop moves work on
        for(int t=0;t<n;) {
            age=controls.age(age,tokens[t]);
            const int start=age;
            if(folds) *work=controls.work(*work,start,tokens[t]);
            // Outset's opening rows take T2's path, past the end of the ramp.
            const bool opening=outset && loop::outset(start,*work);
            const bool late=start>64 || opening;
            // For Finish one choice holds for all late rows below: they are
            // consecutive, hence of one thought, and THINK does not change it.
            const bool rest=(deep && loop::shallow(start)) || (finish && late && work->through);
            float* entry=rest ? nullptr : this->entry; // null is T1
            int end=t+1;
            while(end<n) {
                int next=controls.age(age,tokens[end]);
                // For Outset the parent's work decides: a THINK ID changes neither flag.
                if((next>64)!=(start>64) || (deep && loop::shallow(next)!=rest) ||
                   ((steady || more) && !loop::consecutive(age,next)) || // more: Adrift, Retrace
                   (outset && (loop::outset(next,*work)!=opening || (opening && !loop::consecutive(age,next))))) break;
                age=next;
                if(folds) *work=controls.work(*work,age,tokens[end]);
                ++end;
            }
            int count=end-t;
            float* row=r+t*wide;
            const float* route=count==1 ? moe.routed : moe.scratch->h;
            if(steady) {
                // Every row extends the running sum; only THINK rows are read.
                if(start) effort_read<<<count,256,0,stream>>>(row,direction,effort2,doses);
                effort_follow<<<1,64,0,stream>>>(start,pos+t,count,doses,effort,visits);
                HIP_OK(hipGetLastError());
            }
            if(trail) follow_trail(row,pos+t,start,count);
            if(places) follow_places(row,pos+t,start,count);
            if(late) {
                ramp_input<<<count*wide/256,256,0,stream>>>(row,entry,direction,opening ? loop::whole+start : start,1.f,entry && !readout ? 1.f : 0.f,doses);
                HIP_OK(hipGetLastError());
                if(more) {
                    adrift_input<<<count*wide/256,256,0,stream>>>(row,entry,direction,more);
                    HIP_OK(hipGetLastError());
                }
                if(entry && !held && !gated) {
                    wide_input(entry,b.sc_read,b.sc_gain,b.shortcut,stream,count);
                    if(count==1) moe.route(b.shortcut,stream);
                    else moe.batch_route(b.shortcut,count,stream);
                    HIP_OK(hipGetLastError());
                    move_rows(first_out,route,size_t(count)*width,hipMemcpyDeviceToDevice,stream);
                }
            }
            // Block::step records fork.ready on this stream after the probe
            // copy. finish joins the primary route before flush consumes it.
            if(gated && late) b.gdp->fit=fit;
            if(late) b.mixed=readout; // null in every mode but Memory
            b.run(row,pos+t,count,stream,count==1?fork.get():nullptr,count==1?fused():nullptr);
            b.gdp->fit=nullptr;
            b.mixed=nullptr;
            if(n>1 || (late && (entry || visits))) flush(row,pending,stream);
            if(late && entry && !gated) {
                if(held) held_probe(pos+t,start,count);
                const float* primary=held ? first_out : route;
                const float* probe=held ? route : first_out;
                if(deep || (folds && !rereads)) loop_response<<<count,256,0,stream>>>(primary,probe,start,0.5f,visits+pos+t);
                route_response<<<count*width/256,256,0,stream>>>(row,primary,probe,b.ffn->write,0.5f);
                HIP_OK(hipGetLastError());
            }
            if(visits && !rereads && !circles) {
                if(late) {
                    if(gated) conditional_exit(row,pos+t,start,count);
                    else if(rest) {
                        loop_rest<<<(count+255)/256,256,0,stream>>>(start,count,visits+pos+t);
                        HIP_OK(hipGetLastError());
                    } else if(!held && !deep && !folds && !steady && !more) revisit(row,pos+t,start,count);
                } else HIP_OK(hipMemsetAsync(visits+pos+t,0,size_t(count)*sizeof(loop::Visit),stream));
            }
            t=end;
        }
        for(size_t i=1;i<blocks.size();++i) {
            if(circles && blocks[i]->idx==loop::circuit_first) {
                flush(r,pending,stream);
                move_rows(before,r,size_t(n)*wide,hipMemcpyDeviceToDevice,stream);
            }
            blocks[i]->run(r,pos,n,stream,n==1?fork.get():nullptr,n==1?fused():nullptr);
            if(circles && blocks[i]->idx==loop::circuit_last) recirculate(tokens,pos,n,parent);
        }
        if(redirects) redirect(tokens,pos,n,parent,origin);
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
            if(g.twin_history[0]) {
                b->l.states[2].ptr=g.twin_history[g.committed];
                b->l.states[3].ptr=g.twin_matrix[g.committed];
            }
        }
    }
    void flush_spec() { for (auto& b:blocks) if (b->gdp) b->gdp->ring_flush(); }
    bool clean() const {
        for (auto& b:blocks) if (b->gdp && !b->gdp->spec.empty()) return false;
        return true;
    }
    // Transfer only three 3072-wide vectors per edge. Pinned bounce buffers
    // avoid depending on P2P access across the host's two PCIe switches.
    int step(const int* tokens, int pos, int n, float* input, float* output, bool last, int thinking=0,
             loop::Work* work=nullptr) {
        auto s=stream;
        if (!device) {
            embed(tokens,n);
            visual.overlay(r,pos,n,3,s);
            if (trace) for (int t=0;t<n;++t) dump(pos+t,"embed",-1,r+t*wide,wide,s);
        } else move_rows(r,input,size_t(n)*wide,hipMemcpyHostToDevice,s);
        if(direction) thinking=adapt(tokens,pos,n,thinking,work);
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
        return thinking;
    }
};

} // namespace nemo
