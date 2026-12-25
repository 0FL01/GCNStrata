#pragma once
#include "engram_bridge.hpp"
#include "engram_table.hpp"
#include "engram_gpu.hpp"

namespace nemo::engram {
// Identifies the set of frozen artifacts checked by the release guard. The
// loader independently pins the adapter and tokenizer, and checks geometry.
inline constexpr char manifest[]="54b3559a5707dc7275b308f986b340caa843ac30bc17045e56b8f583d097641a";
// This scope is a graph property, not an IPC toggle. No prompt-vs-decode
// distinction: a retained assistant thought is treated like its live tokens.
inline constexpr char scope[]="external-v3";
struct Context {
    Suffix text{};
    uint32_t thinking=0;
};
static_assert(sizeof(Context)==sizeof(Suffix)+sizeof(uint32_t));
struct Lookup {
    Bridge bridge;
    Table table;
    Graft graft;
    const Model& model;
    static constexpr int stride=24*272;
    unsigned char* device;
    unsigned char* host=nullptr;
    Lookup(Layer& l,const std::string& root):bridge(root),table(root),graft(l,root,tile_rows),model(l.model) {
        auto& t=model.think;
        if (t.open<0 || t.close<0 || t.tools<0) throw std::runtime_error("missing Engram segment controls");
        device=static_cast<unsigned char*>(l.reserve(tile_rows*stride));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&host),2*tile_rows*stride,
                             hipHostMallocPortable|hipHostMallocCoherent));
    }
    ~Lookup() { if (host) (void)hipHostFree(host); }
    // Controls (including image boundaries) have no text. Don't hash the
    // previous word again or make n-grams across unrelated text segments.
    void push(Context& state,int id,uint32_t* rows=nullptr) const {
        const auto& text=model.pieces.at(id);
        state.thinking=model.think.active(state.thinking,id);
        if (id<1000 || state.thinking) {
            state.text={};
            if (rows) std::fill_n(rows,24,UINT32_MAX);
        } else if (rows) bridge.feed(state.text,text,rows);
        else bridge.advance(state.text,text);
    }
    void hash(Context& state,const int* ids,int n,uint32_t* rows) const {
        if (n<1 || n>tile_rows) throw std::runtime_error("invalid Engram tile");
        for (int i=0;i<n;++i) push(state,ids[i],rows+24*i);
    }
    const unsigned char* read(const uint32_t* rows,int n,int slot) {
        auto* out=host+slot*tile_rows*stride;
        table.gather(rows,n,out);
        return out;
    }
    const unsigned char* gather(Context& state,const int* ids,int n,int slot) {
        uint32_t rows[tile_rows*24];
        hash(state,ids,n,rows);
        return read(rows,n,slot);
    }
    void apply(float* r,const unsigned char* rows,int n,hipStream_t stream) {
        if (!rows) throw std::runtime_error("missing causal Engram rows");
        if (n>1) HIP_OK(hipMemcpyAsync(device,rows,n*stride,hipMemcpyHostToDevice,stream));
        graft.apply(r,n==1?rows:device,n,stream);
    }
};
} // namespace nemo::engram
