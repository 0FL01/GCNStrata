// Native linear prefix oracle for the optional MICRO recurrent checkpoint.
// Three distinct layers are interleaved by group, as in the actual verifier.
#include "strata/core/qwen4_micro_pipeline.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace C = strata::core;
namespace K = strata::kernels;
namespace {
constexpr int N = 8, CH = 8192, HK = 16, HV = 32, V = 4096;
constexpr size_t SW = size_t(128) * HV * 128, QB = size_t(V / 32) * 36;
size_t checked = 0;
int cases = 0, groups = 0;
void need(bool x, const char* why) { if (!x) throw std::runtime_error(why); }
void ck(cudaError_t x, const char* why) {
    if (x != cudaSuccess) throw std::runtime_error(std::string(why) + ": " + cudaGetErrorString(x));
}
struct Buffer {
    uint8_t* allocation = nullptr;
    uint8_t* p = nullptr;
    size_t bytes;
    explicit Buffer(size_t n) : bytes(n) {
        ck(cudaMalloc((void**)&allocation, n + 512), "allocate"); p = allocation + 256;
        ck(cudaMemset(allocation, 0xa7, n + 512), "guards");
        ck(cudaStreamSynchronize(nullptr), "publish guards to nonblocking stream");
    }
    ~Buffer() { if (allocation) cudaFree(allocation); }
    Buffer(const Buffer&) = delete;
    template<class T> T* as() const { return reinterpret_cast<T*>(p); }
    template<class T> void put(const std::vector<T>& x) {
        need(x.size() * sizeof(T) == bytes, "upload extent");
        ck(cudaMemcpy(p, x.data(), bytes, cudaMemcpyHostToDevice), "upload");
        ck(cudaStreamSynchronize(nullptr), "publish upload to nonblocking stream");
    }
    template<class T> void object(const T& x) {
        need(sizeof(T) == bytes, "object extent");
        ck(cudaMemcpy(p, &x, bytes, cudaMemcpyHostToDevice), "upload scalar");
        ck(cudaStreamSynchronize(nullptr), "publish scalar to nonblocking stream");
    }
    void poison(cudaStream_t s) { ck(cudaMemsetAsync(p, 0xcd, bytes, s), "poison"); }
    std::vector<uint8_t> get(size_t off = 0, size_t n = 0) const {
        if (!n) n = bytes - off;
        need(off + n <= bytes, "read extent");
        std::vector<uint8_t> x(n);
        ck(cudaMemcpy(x.data(), p + off, n, cudaMemcpyDeviceToHost), "readback");
        return x;
    }
    void same(size_t off, const Buffer& ref, size_t roff, size_t n, const char* why) const {
        need(get(off, n) == ref.get(roff, n), why); checked += n;
    }
    void exact(const void* ref, size_t n, const char* why) const {
        auto x = get(0, n); need(!std::memcmp(x.data(), ref, n), why); checked += n;
    }
    void poison_check(size_t off, size_t n, const char* why) const {
        if (!n) return;
        for (auto b : get(off, n)) need(b == 0xcd, why);
        checked += n;
    }
    void guard() const {
        std::array<uint8_t, 512> x;
        ck(cudaMemcpy(x.data(), allocation, 256, cudaMemcpyDeviceToHost), "front guard");
        ck(cudaMemcpy(x.data() + 256, p + bytes, 256, cudaMemcpyDeviceToHost), "back guard");
        for (auto b : x) need(b == 0xa7, "allocation guard overwritten");
        checked += 512;
    }
};
std::vector<float> vals(size_t n, uint32_t seed, float scale, float bias = 0) {
    std::vector<float> x(n);
    for (auto& v : x) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        v = float(int(seed % 20001u) - 10000) / 10000 * scale + bias;
    }
    return x;
}
struct Layer {
    Buffer state{SW * 4}, history{CH * 3 * 4}, weight{CH * 4 * 4}, gamma{128 * 4};
    Buffer qkv{N * CH * 4}, gate{N * HV * 4}, beta{N * HV * 4}, z{N * V * 4};
    Buffer h{N * CH * 4}, y{N * V * 4}, checkpoint{SW * 4}, q81{N * QB};
    Buffer ref_h{N * CH * 4}, ref_y{N * V * 4}, ref_state{SW * 4}, ref_q81{N * QB};
    Buffer full_qkv{N * CH * 4}, full_gate{N * HV * 4}, full_beta{N * HV * 4}, full_z{N * V * 4};
    Buffer keep{4};
    std::vector<float> st, hi;
    void payload(int epoch, int layer) {
        uint32_t s = 1009 + epoch * 271 + layer * 1307;
        st = vals(SW, s, 0.07f); hi = vals(CH * 3, s + 1, 0.7f);
        state.put(st); history.put(hi); weight.put(vals(CH * 4, s + 6, 0.3f));
        gamma.put(vals(128, s + 7, 0.4f, 1));
        full_qkv.put(vals(N * CH, s + 2, 0.8f));
        full_gate.put(vals(N * HV, s + 3, 1.3f, -1.6f));
        full_beta.put(vals(N * HV, s + 4, 0.4f, 0.5f));
        full_z.put(vals(N * V, s + 5, 1.2f));
    }
    void reset(cudaStream_t s) {
        for (auto* p : {&qkv, &gate, &beta, &z, &h, &y, &checkpoint, &q81}) p->poison(s);
    }
    void upload_rows(int first, int count, cudaStream_t s) {
        for (auto item : {std::pair<Buffer*, Buffer*>(&qkv, &full_qkv),
                          {&gate, &full_gate}, {&beta, &full_beta}, {&z, &full_z}}) {
            size_t stride = item.first->bytes / N;
            ck(cudaMemcpyAsync(item.first->p + first * stride, item.second->p + first * stride,
                               count * stride, cudaMemcpyDeviceToDevice, s), "publish group inputs");
        }
    }
    void reference(int n, cudaStream_t s) {
        K::gdn_conv_l2_multi(history.as<float>(), full_qkv.as<float>(), weight.as<float>(),
                            ref_h.as<float>(), CH, 2 * HK, 1e-6f, n, s);
        K::gdn_step_norm_multi(state.as<float>(), ref_h.as<float>(), CH, full_gate.as<float>(),
                              full_beta.as<float>(), full_z.as<float>(), gamma.as<float>(), 1e-6f,
                              ref_y.as<float>(), HK, HV, n, nullptr, s);
        K::native_quantize_q8_1(ref_y.as<float>(), ref_q81.p, V, n, s);
    }
    void state_at(int count, cudaStream_t s) {
        keep.object(int32_t(count));
        ck(cudaMemcpyAsync(ref_state.p, state.p, state.bytes, cudaMemcpyDeviceToDevice, s), "reset state oracle");
        K::gdn_step_norm_multi(ref_state.as<float>(), ref_h.as<float>(), CH, full_gate.as<float>(),
                              full_beta.as<float>(), full_z.as<float>(), gamma.as<float>(), 1e-6f,
                              ref_y.as<float>(), HK, HV, count, keep.as<int32_t>(), s, count);
    }
    void rows(int n, int first, int count, bool fused, bool carry, cudaStream_t s) {
        K::gdn_conv_l2_multi(history.as<float>(), qkv.as<float>(), weight.as<float>(), h.as<float>(),
                            CH, 2 * HK, 1e-6f, count, s, first);
        if (carry)
            K::gdn_step_norm_micro_carry(state.as<float>(), checkpoint.as<float>(), h.as<float>(), CH,
                                        gate.as<float>(), beta.as<float>(), z.as<float>(), gamma.as<float>(),
                                        1e-6f, y.as<float>(), HK, HV, n, first, count, s, fused ? q81.p : nullptr);
        else
            K::gdn_step_norm_multi(state.as<float>(), h.as<float>(), CH, gate.as<float>(), beta.as<float>(),
                                  z.as<float>(), gamma.as<float>(), 1e-6f, y.as<float>(), HK, HV,
                                  first + count, nullptr, s, first, fused ? q81.p : nullptr);
        if (!fused) K::native_quantize_q8_1(y.as<float>() + first * V, q81.p, V, count, s);
    }
    void verify(int n, int first, int count, int last_saved) {
        int end = first + count;
        h.same(0, ref_h, 0, size_t(end) * CH * 4, "group convolution mismatch");
        y.same(0, ref_y, 0, size_t(end) * V * 4, "group output mismatch");
        h.poison_check(size_t(end) * CH * 4, size_t(N - end) * CH * 4, "future convolution written");
        y.poison_check(size_t(end) * V * 4, size_t(N - end) * V * 4, "future output written");
        q81.same(0, ref_q81, size_t(first) * QB, size_t(count) * QB, "complete local Q8_1 image mismatch");
        q81.poison_check(size_t(count) * QB, size_t(N - count) * QB, "local Q8_1 overflow");
        if (last_saved > 0) checkpoint.same(0, ref_state, 0, SW * 4, "checkpoint differs from native accepted-prefix state");
        else checkpoint.poison_check(0, checkpoint.bytes, "single group wrote unneeded checkpoint");
        state.exact(st.data(), state.bytes, "canonical state modified");
        history.exact(hi.data(), history.bytes, "canonical convolution history modified");
        for (auto* p : {&state, &history, &qkv, &gate, &beta, &z, &h, &y, &checkpoint, &q81}) p->guard();
        need(end <= n, "group exceeds window");
    }
};
using Layers = std::array<std::unique_ptr<Layer>, 3>;
double timing(Layers& layers, int n, int cap, bool fused, bool carry, cudaStream_t s) {
    for (auto& l : layers) { l->reset(s); l->upload_rows(0, n, s); }
    ck(cudaStreamSynchronize(s), "timing inputs join");
    const int ng = C::qwen4_micro_pipeline_groups(n, cap);
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
    for (int g = 0; g < ng; ++g) {
        const int first = C::qwen4_micro_pipeline_begin(n, ng, g);
        const int count = C::qwen4_micro_pipeline_begin(n, ng, g + 1) - first;
        for (auto& l : layers) l->rows(n, first, count, fused, carry, s);
    }
    ck(cudaStreamEndCapture(s, &graph), "end capture");
    ck(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "instantiate");
    for (int i = 0; i < 10; ++i) ck(cudaGraphLaunch(executable, s), "warm graph");
    cudaEvent_t begin, end;
    ck(cudaEventCreate(&begin), "event begin"); ck(cudaEventCreate(&end), "event end");
    ck(cudaEventRecord(begin, s), "begin record");
    constexpr int repetitions = 200;
    for (int i = 0; i < repetitions; ++i) ck(cudaGraphLaunch(executable, s), "timed graph");
    ck(cudaEventRecord(end, s), "end record"); ck(cudaEventSynchronize(end), "timing join");
    float ms = 0; ck(cudaEventElapsedTime(&ms, begin, end), "elapsed");
    ck(cudaEventDestroy(begin), "destroy begin"); ck(cudaEventDestroy(end), "destroy end");
    ck(cudaGraphExecDestroy(executable), "destroy executable"); ck(cudaGraphDestroy(graph), "destroy graph");
    return double(ms) * 1000 / repetitions;
}
}
int main(int argc, char** argv) try {
    const int device = argc > 1 ? std::stoi(argv[1]) : 0;
    need(argc <= 2 && device >= 0 && device < 4, "usage: probe [logical_device]");
    ck(cudaSetDevice(device), "device");
    cudaDeviceProp props{}; ck(cudaGetDeviceProperties(&props, device), "properties");
    need(std::string(props.gcnArchName).rfind("gfx906", 0) == 0 && props.warpSize == 64, "requires gfx906 wave64");
    cudaStream_t s; ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    Layers layers; for (auto& l : layers) l = std::make_unique<Layer>();
    for (int epoch : {0, 1, 0}) {
        for (int l = 0; l < 3; ++l) layers[l]->payload(epoch, l);
        for (int n = 2; n <= 8; ++n) {
            for (auto& l : layers) l->reference(n, s);
            ck(cudaStreamSynchronize(s), "reference join");
            for (int cap : {2, 4}) for (bool fused : {false, true}) {
                const int ng = C::qwen4_micro_pipeline_groups(n, cap);
                for (auto& l : layers) l->reset(s);
                int last_saved = 0;
                for (int g = 0; g < ng; ++g) {
                    const int first = C::qwen4_micro_pipeline_begin(n, ng, g);
                    const int count = C::qwen4_micro_pipeline_begin(n, ng, g + 1) - first;
                    if (first + count < n) last_saved = first + count;
                    for (auto& l : layers) {
                        l->q81.poison(s); l->upload_rows(first, count, s);
                        l->rows(n, first, count, fused, true, s);
                        if (last_saved) l->state_at(last_saved, s);
                        ck(cudaStreamSynchronize(s), "group join");
                        l->verify(n, first, count, last_saved);
                    }
                    ++groups;
                }
                ++cases;
            }
        }
    }
    std::printf("{\"status\":\"PASS_MICRO_GDN_CARRY_COMPONENT\",\"cases\":%d,\"groups\":%d,"
                "\"layers\":3,\"checked_bytes\":%zu,\"payload_sequence\":\"A-B-A\",\"timings\":[",
                cases, groups, checked);
    bool comma = false;
    for (int n : {4, 6, 8}) for (bool fused : {false, true}) {
        std::vector<double> baseline, candidate;
        for (int repeat = 0; repeat < 5; ++repeat) {
            if (repeat & 1) {
                candidate.push_back(timing(layers, n, 4, fused, true, s));
                baseline.push_back(timing(layers, n, 4, fused, false, s));
            } else {
                baseline.push_back(timing(layers, n, 4, fused, false, s));
                candidate.push_back(timing(layers, n, 4, fused, true, s));
            }
        }
        std::sort(baseline.begin(), baseline.end()); std::sort(candidate.begin(), candidate.end());
        std::printf("%s{\"tokens\":%d,\"fused\":%s,\"native_prefix_us\":%.6f,\"carry_us\":%.6f,\"ratio\":%.9f}",
                    comma ? "," : "", n, fused ? "true" : "false", baseline[2], candidate[2], candidate[2] / baseline[2]);
        comma = true;
    }
    std::printf("],\"timing_scope\":\"median of five alternating 200-replay GPU graphs, three layers, convolution plus recurrence plus complete Q8_1; excludes projections and communication\"}\n");
    ck(cudaStreamDestroy(s), "stream destroy");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL_MICRO_GDN_CARRY: %s\n", e.what()); return 1;
}
