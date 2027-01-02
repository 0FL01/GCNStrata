#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstddef>
#include <string>
#include <stdexcept>
#include <initializer_list>

namespace agnes {
inline void check(hipError_t err) {
    if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}
constexpr int H=2560, HC=10240, V=248320, FF=640, K=10, MAX_BATCH=256;
// The HF tokenizer covers exactly [0,248089). Keep padded head rows for KL only.
constexpr int TokensUsed=248089;
// All activations are row-major [n, channels], FP32. Weights [out,in].
struct Mat {
    const void* data;
    int out, in;
    int bits; // 8 = symmetric INT8 with FP32 scales [out,in/64] AFTER contiguous codes; 16 = raw BF16
};
struct Weights {
    const void* impl;
    std::string prefix;
    Mat mat(const std::string& key) const;
    const float* vec(const std::string& key) const; // FP32 expanded, no bias added
};
struct Arena {
    char* ptr;
    size_t left;
    template<typename T=float> T* take(size_t count) {
        if (count > left / sizeof(T)) throw std::runtime_error("scratch space exhausted");
        size_t used=(count*sizeof(T)+255)&~size_t(255);
        if (used>left) throw std::runtime_error("unaligned arena");
        auto p=reinterpret_cast<T*>(ptr); ptr+=used; left-=used; return p;
    }
};
struct Marks {
    enum Phase { Begin,AttnHC,Attention,MlpHC,Routing,Experts,Shared,Phases };
    hipEvent_t event[Phases]{};
    void at(Phase phase,hipStream_t stream) { check(hipEventRecord(event[phase],stream)); }
};
struct Run {
    hipStream_t stream;
    Arena tmp; // scratch by value, safe for nested launches on this stream
    int pos, n;
    bool verify; // n<=8, preserve every prefix, else only terminal position required
    int earlier=0; // previous verified-but-uncommitted rows in this window
    Marks* marks=nullptr;
    void mark(Marks::Phase phase) const { if(marks) marks->at(phase,stream); }
};
void linear(Run r, Mat w, const float* x, float* y);
struct Projection { Mat w; float* y; };
void fan(Run r,const float* x,std::initializer_list<Projection> targets);
// w.prefix ends at layers.<logical or canonical>. (including trailing dot)
// State buffer is initially zero. After verification any next start pos in
// [pos,pos+n] is legal; any state needed in that case must still be valid.
size_t gdn_bytes();
void gdn(Run r, Weights w, void* state, const float* x, float* y);
size_t qsa_bytes(int capacity);
void qsa_tail(int prefix,size_t& offset,size_t& bytes);
void qsa(Run r, Weights w, void* state, int capacity, const float* x, float* y);
}
