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
    size_t single_calls=0;
    WideCoeff read_c{};
    float *r_alt=nullptr;
    const void* head=nullptr;
    void init_d13_coeffs() {
        std::vector<Residual*> list;
        for (auto& b : blocks) {
            if (b->mixer) list.push_back(b->mixer.get());
            if (b->ffn) list.push_back(b->ffn.get());
        }
        if (!list.empty()) {
            void* raw = nullptr;
            HIP_OK(hipMalloc(&raw, list.size() * sizeof(BlendCoeff)));
            std::unique_ptr<BlendCoeff, decltype(&hipFree)> tmp(static_cast<BlendCoeff*>(raw), &hipFree);
            for (size_t k = 0; k < list.size(); ++k)
                prepare_blend<<<1, 64>>>(list[k]->write, list[k]->retain, tmp.get() + k);
            HIP_OK(hipGetLastError());
            std::vector<BlendCoeff> host(list.size());
            HIP_OK(hipMemcpy(host.data(), tmp.get(), host.size() * sizeof(BlendCoeff), hipMemcpyDeviceToHost));
            for (size_t k = 0; k < list.size(); ++k) {
                list[k]->blend_c = host[k];
                HIP_OK(hipMemcpy(list[k]->read_c.c, list[k]->read, 3 * sizeof(float), hipMemcpyDeviceToHost));
            }
        }
        for (auto& b : blocks) {
            if (b->sc_read) HIP_OK(hipMemcpy(b->sc_read_c.c, b->sc_read, 3 * sizeof(float), hipMemcpyDeviceToHost));
        }
        if (device == 3) HIP_OK(hipMemcpy(read_c.c, read, 3 * sizeof(float), hipMemcpyDeviceToHost));
        const int mode = d13_residual();
        if (mode == 1 || mode == 3) r_alt = global.alloc(wide);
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
        if (!d) ids=static_cast<int*>(global.reserve(tile_rows*sizeof(int)));
        if (!d) table=static_cast<const QBlock*>(global.get("token_embd.weight"));
        for (int i=cuts[d]; i<cuts[d+1]; ++i) blocks.push_back(std::make_unique<Block>(m,i,ctx,scratch,buf));
        if (d==3) {
            read=wide_read(global,"output_wide_read.weight"); gain=global.f32("output_norm.weight");
            hidden=global.alloc(tile_rows*width);
            if (!split_head) { head=global.get("output.weight"); logits=global.alloc(vocab); }
        }
        HIP_OK(hipDeviceSynchronize());
        if (d13_residual() > 0) init_d13_coeffs();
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
    int adapt_d13_single(int token, int pos, int age, const float* input, float*& cur, float*& alt) {
        const auto& controls = global.model.think;
        auto& b = *blocks.front();
        auto& moe = *b.moe;
        age = controls.age(age, token);
        const bool late = age > 64;
        if (!late) {
            wide_d13::handoff_in_wide_norm_768<<<1, 768, 0, stream>>>(
                input, cur, b.mixer->read_c, b.mixer->gain, b.x, b.sc_read_c, b.sc_gain, b.shortcut);
            HIP_OK(hipGetLastError());
            b.step_after_mixer_norm(cur, alt, pos, stream, fork.get(), pending);
        } else {
            move_rows(cur, input, wide, hipMemcpyHostToDevice, stream);
            ramp_input<<<wide/256, 256, 0, stream>>>(cur, entry, direction, age, 1.f, entry ? 1.f : 0.f);
            HIP_OK(hipGetLastError());
            if (entry) {
                wide_input_d13(entry, b.sc_read_c, b.sc_gain, b.shortcut, stream);
                moe.route(b.shortcut, stream);
                HIP_OK(hipGetLastError());
                move_rows(first_out, moe.routed, width, hipMemcpyDeviceToDevice, stream);
            }
            b.step_d13(cur, alt, pos, stream, fork.get(), pending);
            if (entry) {
                flush_to_d13(cur, r, pending, stream);
                cur = r;
                alt = r_alt;
                route_response<<<width/256, 256, 0, stream>>>(r, moe.routed, first_out, b.ffn->write, 0.5f);
                HIP_OK(hipGetLastError());
            }
        }
        for (size_t i = 1; i < blocks.size(); ++i)
            blocks[i]->step_d13(cur, alt, pos, stream, fork.get(), pending);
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
        if (d13_residual() > 0 && fuse) {
            static_assert(architecture::graph.blocks[cuts[2]].mixer != architecture::Mixer::Dense &&
                          architecture::graph.blocks[cuts[2]].moe);
            ++single_calls;
            pending = Pending{};
            float* cur = rb;
            float* alt = r_alt;
            int i = first;
            if (!first && first < last) {
                auto& b = *blocks[0];
                if (spec && b.gdp) b.gdp->ring_speculate();
                else if (b.gdp && !b.gdp->spec.empty()) throw std::runtime_error("verified token over speculative banks");
                wide_d13::handoff_in_wide_norm_768<<<1, 768, 0, stream>>>(
                    input, cur, b.mixer->read_c, b.mixer->gain, b.x, b.sc_read_c, b.sc_gain, b.shortcut);
                HIP_OK(hipGetLastError());
                b.step_after_mixer_norm(cur, alt, pos, stream, fork.get(), pending);
                if (spec && b.gdp) b.gdp->speculative = false;
                i = 1;
            }
            for (; i < last; ++i) {
                auto& b = blocks[i];
                if (spec && b->gdp) b->gdp->ring_speculate();
                else if (b->gdp && !b->gdp->spec.empty()) throw std::runtime_error("verified token over speculative banks");
                b->step_d13(cur, alt, pos, stream, fork.get(), pending);
                if (spec && b->gdp) b->gdp->speculative = false;
            }
            if (last == int(blocks.size())) flush_to_d13(cur, output, pending, stream);
            else flush_to_d13(cur, rb, pending, stream);
            HIP_OK(hipGetLastError());
            HIP_OK(hipStreamSynchronize(stream));
            return;
        }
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
        if (d13_residual() > 0 && n == 1 && fuse && split_head) {
            static_assert(architecture::graph.blocks[cuts[0]].mixer == architecture::Mixer::GDP &&
                          !architecture::graph.blocks[cuts[0]].moe);
            static_assert(architecture::graph.blocks[cuts[1]].mixer != architecture::Mixer::Dense &&
                          architecture::graph.blocks[cuts[1]].moe);
            static_assert(architecture::graph.blocks[cuts[2]].mixer != architecture::Mixer::Dense &&
                          architecture::graph.blocks[cuts[2]].moe);
            static_assert(architecture::graph.blocks[cuts[3]].mixer != architecture::Mixer::Dense &&
                          architecture::graph.blocks[cuts[3]].moe);
            ++single_calls;
            pending = Pending{};
            float* cur = r;
            float* alt = r_alt;
            if (!device) {
                const bool has_visual = !visual.rows.empty() && pos <= visual.rows.rbegin()->first && visual.rows.count(pos);
                if (!has_visual) {
                    auto& b0 = *blocks[0];
                    wide_d13::embed_wide_norm_768<<<4, 768, 0, s>>>(
                        table, tokens[0], cur, b0.mixer->read_c, b0.mixer->gain, b0.x);
                    HIP_OK(hipGetLastError());
                    b0.step_after_mixer_norm(cur, alt, pos, s, fork.get(), pending);
                    for (size_t i = 1; i < blocks.size(); ++i)
                        blocks[i]->step_d13(cur, alt, pos, s, fork.get(), pending);
                } else {
                    HIP_OK(hipMemcpyAsync(ids, tokens, sizeof(int), hipMemcpyHostToDevice, s));
                    embedding<<<dim3(12, 1), 256, 0, s>>>(table, ids, cur);
                    visual.overlay(cur, pos, 1, 3, s);
                    for (auto& b : blocks) b->step_d13(cur, alt, pos, s, fork.get(), pending);
                }
            } else if (direction) {
                thinking = adapt_d13_single(tokens[0], pos, thinking, input, cur, alt);
            } else {
                auto& b0 = *blocks[0];
                wide_d13::handoff_in_wide_norm_768<<<1, 768, 0, s>>>(
                    input, cur, b0.mixer->read_c, b0.mixer->gain, b0.x, b0.sc_read_c, b0.sc_gain, b0.shortcut);
                HIP_OK(hipGetLastError());
                b0.step_after_mixer_norm(cur, alt, pos, s, fork.get(), pending);
                for (size_t i = 1; i < blocks.size(); ++i)
                    blocks[i]->step_d13(cur, alt, pos, s, fork.get(), pending);
            }
            if (device != 3) {
                flush_to_d13(cur, output, pending, s);
            } else {
                if (output) finish_hidden_d13(cur, pending, read_c, gain, hidden, output, s);
                else if (last) finish_hidden_d13(cur, pending, read_c, gain, hidden, nullptr, s);
                else flush_to_d13(cur, r, pending, s);
            }
            HIP_OK(hipGetLastError());
            HIP_OK(hipStreamSynchronize(s));
            return thinking;
        }
        if (!device) {
            HIP_OK(hipMemcpyAsync(ids,tokens,n*sizeof(int),hipMemcpyHostToDevice,s));
            embedding<<<dim3(12,n),256,0,s>>>(table,ids,r);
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
        return thinking;
    }
};

} // namespace nemo
