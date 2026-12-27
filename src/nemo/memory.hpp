#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <sys/mman.h>
#include <dlfcn.h>
#include <sys/statvfs.h>
#include <sys/socket.h>
#include <linux/if_alg.h>
#include <unistd.h>
#include <poll.h>
#include <algorithm>
#include <future>
#include <thread>
#include <map>
#include <mutex>
#include <condition_variable>
#include <csignal>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <utility>
#include "model.hpp"

namespace nemo {
constexpr int width = 3072, wide = width * 3, vocab = 262144;
// Chosen once, including when stage constructors run in parallel. This is
// independent of the model profile; neither may change on a live session.
inline bool mi50_plan() {
    static const bool enabled=[] {
        const char* p=std::getenv("NEMO_DECODE_PLAN");
        const std::string_view name=p?p:"stock";
        if(name=="stock") return false;
        if(name=="mi50") return true;
        throw std::runtime_error("invalid NEMO_DECODE_PLAN");
    }();
    return enabled;
}
void check(hipError_t err, const char* op) {
    if (err != hipSuccess) throw std::runtime_error(std::string(op) + ": " + hipGetErrorString(err));
}
#define HIP_OK(call) check((call), #call)

// State is small, mutable and fully snapshotted. Cache is append-only up to
// the logical token cursor; only the suffix can be overwritten after restore.
struct Span { float* ptr; size_t count; };
void repack_plane(void*, size_t bytes, size_t in, size_t out);
constexpr int tile_rows=256; // capacity, not the diagnostic micro-batch override
constexpr size_t scratch_words = size_t(25) << 20; // 100 MiB (MXFP4 staging needs ~99.0 MiB)
#include "q8i.hpp"
struct Layer {
    Model& model;
    std::string prefix;
    int ctx;
    std::vector<void*> owned;
    std::vector<Span> states, caches;
    float* scratch;
    Layer(Model& m, std::string p, int c, float* ptr=nullptr): model(m), prefix(std::move(p)), ctx(c), scratch(ptr) {}
    float* workspace(size_t count) {
        if (!scratch || count>scratch_words) throw std::runtime_error("invalid workspace request");
        return scratch;
    }
    Layer(const Layer&) = delete;
    ~Layer() { for (auto p : owned) (void)hipFree(p); }
    void* reserve(size_t bytes) {
        owned.push_back(nullptr);
        HIP_OK(hipMalloc(&owned.back(), bytes));
        return owned.back();
    }
    unsigned char* q8_next = nullptr;
    size_t q8_left = 0;
    void* matrix(size_t bytes) {
        if (prefix.empty()) return reserve(bytes);
        if (!q8_next) {
            q8_left = model.block_q8_bytes(prefix, q8i::skew_shared() ? q8i::gap_bytes : 0);
            q8_next = static_cast<unsigned char*>(reserve(q8_left));
        }
        if (bytes%256 || bytes>q8_left) throw std::runtime_error("unexpected Q8 block extent");
        q8_left -= bytes;
        auto* p=q8_next;
        q8_next+=bytes;
        return p;
    }
    const void* get(const std::string& suffix) {
        auto key = prefix + suffix;
        const size_t n = model.bytes(key);
        if (model.is_q8(key) && key != "token_embd.weight" && key != "output.weight") {
            const auto& shape = model.shape(key);
            if (shape.size() != 2) throw std::runtime_error("expected Q8 matrix: " + key);
            const bool skew = Model::shared_ffn(suffix) && q8i::skew_shared();
            const auto v = q8i::convert(model.data(key), n, shape[0], shape[1], skew);
            void* p = matrix(v.size());
            HIP_OK(hipMemcpy(p, v.data(), v.size(), hipMemcpyHostToDevice));
            return p;
        }
        void* p = reserve(n);
        HIP_OK(hipMemcpy(p, model.data(key), n, hipMemcpyHostToDevice));
        if (key == "output.weight") {
            const auto& shape = model.shape(key);
            if (shape.size() != 2) throw std::runtime_error("expected Q8 matrix: " + key);
            repack_plane(p, n, shape[0], shape[1]);
        }
        return p;
    }
    const float* f32(const std::string& suffix) { return static_cast<const float*>(get(suffix)); }
    float* alloc(size_t count) {
        auto* p = static_cast<float*>(reserve(count * sizeof(float)));
        HIP_OK(hipMemset(p, 0, count * sizeof(float)));
        return p;
    }
    float* state(size_t count) {
        states.push_back({alloc(count), count});
        return states.back().ptr;
    }
    float* cache(size_t stride) {
        caches.push_back({alloc(stride * ctx), stride});
        return caches.back().ptr;
    }
};

struct QBlock { __half d; signed char q[32]; };
static_assert(sizeof(QBlock) == 34);
#include "q8_plane.hpp"
#include "q8_batch.hpp"
void q8(const void* w, const float* x, float* y, int in, int out, hipStream_t s) {
    q8i::project(w,x,y,in,out,1,s);
}

} // namespace nemo
