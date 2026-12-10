// Device oracle for the additive Qwen4 tree recurrence.  Each tree node is
// compared against the UNCHANGED native kernels on its independently gathered
// linear parent path.  This is arithmetic/state proof on deterministic finite
// inputs, not an actual-model speed or target-logit qualification.
#include "strata/core/qwen4_token_tree.hpp"
#include "strata/kernels/qwen4_tree_gdn.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata;
namespace {
constexpr int S = 128, HK = 16, HV = 32, C = 8192, V = HV * S, MT = 8;
constexpr size_t SW = size_t(S) * HV * S;
uint64_t compared = 0;
uint64_t untouched = 0;
void ck(cudaError_t e, const char* where) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(e));
}
template<class T> struct Device {
    T* p = nullptr; size_t n;
    explicit Device(size_t count): n(count) { ck(cudaMalloc((void**) &p, n * sizeof(T)), "malloc"); }
    ~Device() { if (p) cudaFree(p); }
    Device(const Device&) = delete;
    void put(const T* v, size_t count) { if (count > n) throw std::runtime_error("put extent"); ck(cudaMemcpy(p, v, count * sizeof(T), cudaMemcpyHostToDevice), "put"); ck(cudaStreamSynchronize(nullptr), "publish upload to nonblocking probe stream"); }
    void put(const std::vector<T>& v) { put(v.data(), v.size()); }
    std::vector<T> get(size_t count = 0) const { if (!count) count = n; if (count > n) throw std::runtime_error("get extent"); std::vector<T> v(count); ck(cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost), "get"); return v; }
};
std::vector<float> values(size_t n, uint32_t seed, float scale, float bias = 0) {
    std::vector<float> v(n);
    for (auto& x : v) { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        x = (float(int(seed % 20001u) - 10000) / 10000.0f) * scale + bias; }
    return v;
}
void exact(const float* a, const float* b, size_t n, const std::string& what) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t x, y; std::memcpy(&x, a + i, 4); std::memcpy(&y, b + i, 4);
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || x != y) {
            char buf[256]; std::snprintf(buf, sizeof buf, "%s word=%zu got=%08x expected=%08x", what.c_str(), i, x, y);
            throw std::runtime_error(buf);
        }
    }
    compared += n;
}
std::vector<float> gather(const std::vector<float>& x, int width, const std::vector<int>& path) {
    std::vector<float> y;
    for (int t : path) y.insert(y.end(), x.begin() + size_t(t) * width, x.begin() + size_t(t + 1) * width);
    return y;
}
void poison_untouched(const float* words, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits; std::memcpy(&bits, words + i, sizeof(bits));
        if (bits != 0x7f7f7f7fu) throw std::runtime_error("DFS wrote a non-fork checkpoint");
    }
    untouched += n;
}
struct Timing { int shape, n, forks, mode; float ms; };
}

int main(int argc, char** argv) try {
    int device = 0, shard = 0, shards = 1, timing_iterations = 0;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) throw std::runtime_error("missing option value");
        const std::string key = argv[i]; const int value = std::stoi(argv[i + 1]);
        if (key == "--device") device = value;
        else if (key == "--shard") shard = value;
        else if (key == "--shards") shards = value;
        else if (key == "--timing-iterations") timing_iterations = value;
        else throw std::runtime_error("unknown option");
    }
    if (device < 0 || shards < 1 || shards > 16 || shard < 0 || shard >= shards ||
        timing_iterations < 0 || timing_iterations > 10000)
        throw std::runtime_error("invalid device/shard/timing extent");
    ck(cudaSetDevice(device), "device");
    cudaStream_t stream; ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    Device<float> state(SW), hist(C * 3), weight(C * 4), qkv(MT * C), h(MT * C), gate(MT * HV), beta(MT * HV),
        z(MT * V), gamma(S), y(MT * V), checkpoint(MT * SW), ref_state(SW), ref_hist(C * 3),
        ref_qkv(MT * C), ref_h(MT * C), ref_gate(MT * HV), ref_beta(MT * HV), ref_z(MT * V), ref_y(MT * V);
    Device<int32_t> keep(1);
    Device<core::Qwen4TokenTree> plan(1);
    std::array<std::array<cudaGraphExec_t, MT + 1>, 2> graphs{};
    std::vector<Timing> timings;
    const auto w = values(C * 4, 2, 0.3f), gm = values(S, 3, 0.4f, 1.0f);
    weight.put(w); gamma.put(gm);
    std::vector<std::vector<int32_t>> shapes;
    for (int n = 1; n <= MT; ++n) { std::vector<int32_t> p(n); for (int j = 0; j < n; ++j) p[j] = j - 1; shapes.push_back(p); }
    shapes.push_back({-1,0,0,0,0,0,0,0});
    shapes.push_back({-1,0,0,1,2,1,4,3});
    shapes.push_back({-1,0,1,0,3,1,4,5});
    shapes.push_back({-1,0,0,2,3,4,1,6});
    shapes.push_back({-1,0,0,0});
    shapes.push_back({-1,0,0,1});
    shapes.push_back({-1,0,0,1,1,2,2,3});
    shapes.push_back({-1,0,0,1,2,3,4,5});
    int cases = 0, nodes = 0;
    // A -> B -> A changes all mutable payloads at the SAME fixed allocations;
    // the last repeat detects retained checkpoint/stale-load dependence.
    for (int epoch : {0, 1, 0}) {
        const auto st = values(SW, 101 + epoch, 0.07f), hi = values(C * 3, 211 + epoch, 0.7f),
            x = values(MT * C, 307 + epoch, 0.8f), g = values(MT * HV, 409 + epoch, 1.3f, -1.6f),
            b = values(MT * HV, 503 + epoch, 0.4f, 0.5f), zz = values(MT * V, 601 + epoch, 1.2f);
        state.put(st); hist.put(hi); qkv.put(x); gate.put(g); beta.put(b); z.put(zz);
        for (size_t shape = 0; shape < shapes.size(); ++shape) {
            if (int(shape % shards) != shard) continue;
            const auto& parents = shapes[shape];
          for (int mode : {0, 1}) {
            const int n = parents.size();
            int32_t tokens[MT]; for (int t = 0; t < MT; ++t) tokens[t] = 100 + t;
            const auto tree = core::qwen4_token_tree(parents.data(), tokens, n);
            plan.put(&tree, 1);
            auto& exec = graphs[mode][n];
            if (!exec) {
                ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture begin");
                kernels::qwen4_tree_gdn_conv(hist.p, qkv.p, weight.p, h.p, C, 2 * HK, 1e-6f, plan.p, n, stream);
                kernels::qwen4_tree_gdn_step(state.p, h.p, C, gate.p, beta.p, z.p, gamma.p, 1e-6f, y.p, HK, HV,
                                             plan.p, n, checkpoint.p, stream, mode != 0);
                cudaGraph_t graph;
                ck(cudaStreamEndCapture(stream, &graph), "capture end");
                ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
                ck(cudaGraphDestroy(graph), "destroy graph");
            }
            ck(cudaMemsetAsync(checkpoint.p, 0x7f, checkpoint.n * sizeof(float), stream), "poison checkpoints");
            ck(cudaGraphLaunch(exec, stream), "tree graph launch");
            ck(cudaStreamSynchronize(stream), "tree sync");
            const auto tree_h = h.get(n * C), tree_y = y.get(n * V), tree_states = checkpoint.get(n * SW);
            exact(state.get().data(), st.data(), SW, "committed state untouched");
            exact(hist.get().data(), hi.data(), hi.size(), "committed history untouched");
            for (int row = 0; row < n; ++row) {
                std::vector<int> path;
                for (int p = row; p >= 0; p = parents[p]) path.insert(path.begin(), p);
                const int np = path.size();
                ref_state.put(st); ref_hist.put(hi);
                ref_qkv.put(gather(x, C, path)); ref_gate.put(gather(g, HV, path));
                ref_beta.put(gather(b, HV, path)); ref_z.put(gather(zz, V, path));
                kernels::gdn_conv_l2_multi(ref_hist.p, ref_qkv.p, weight.p, ref_h.p, C, 2 * HK, 1e-6f, np, stream);
                kernels::gdn_step_norm_multi(ref_state.p, ref_h.p, C, ref_gate.p, ref_beta.p, ref_z.p, gamma.p,
                                              1e-6f, ref_y.p, HK, HV, np, nullptr, stream);
                ck(cudaStreamSynchronize(stream), "reference verify sync");
                const auto rh = ref_h.get(np * C), ry = ref_y.get(np * V);
                exact(tree_h.data() + size_t(row) * C, rh.data() + size_t(np - 1) * C, C, "node conv");
                exact(tree_y.data() + size_t(row) * V, ry.data() + size_t(np - 1) * V, V, "node output");
                // Separate old commit path: it recomputes state from retained
                // linear inputs and is independent of the tree checkpoint loads.
                const int32_t nkeep = np; keep.put(&nkeep, 1);
                kernels::gdn_step_norm_multi(ref_state.p, ref_h.p, C, ref_gate.p, ref_beta.p, ref_z.p, gamma.p,
                                              1e-6f, ref_y.p, HK, HV, np, keep.p, stream, np);
                kernels::gdn_conv_commit(ref_hist.p, ref_qkv.p, C, keep.p, stream);
                ck(cudaStreamSynchronize(stream), "reference commit sync");
                const auto rs = ref_state.get();
                if (!mode || (tree.gdn_checkpoint_mask & (1u << row)))
                    exact(tree_states.data() + size_t(row) * SW, rs.data(), SW, "node recurrent state");
                else poison_untouched(tree_states.data() + size_t(row) * SW, SW);
                auto expected_hist = hi;
                for (int c = 0; c < C; ++c) {
                    std::array<float, 3> tail{hi[c * 3], hi[c * 3 + 1], hi[c * 3 + 2]};
                    for (int p : path) tail = {tail[1], tail[2], x[size_t(p) * C + c]};
                    std::copy(tail.begin(), tail.end(), expected_hist.begin() + c * 3);
                }
                exact(ref_hist.get().data(), expected_hist.data(), expected_hist.size(), "canonical conv commit");
                ++nodes;
            }
            if (timing_iterations && epoch == 1) {
                cudaEvent_t begin, end;
                ck(cudaEventCreate(&begin), "timing begin create");
                ck(cudaEventCreate(&end), "timing end create");
                for (int warm = 0; warm < 5; ++warm) ck(cudaGraphLaunch(exec, stream), "warm graph");
                ck(cudaEventRecord(begin, stream), "timing begin");
                for (int it = 0; it < timing_iterations; ++it) ck(cudaGraphLaunch(exec, stream), "timed graph");
                ck(cudaEventRecord(end, stream), "timing end");
                ck(cudaEventSynchronize(end), "timing synchronize");
                float ms = 0; ck(cudaEventElapsedTime(&ms, begin, end), "timing elapsed");
                ck(cudaEventDestroy(begin), "timing begin destroy");
                ck(cudaEventDestroy(end), "timing end destroy");
                int forks = 0;
                for (int row = 0; row < n; ++row) forks += (tree.gdn_checkpoint_mask >> row) & 1u;
                timings.push_back({int(shape), n, forks, mode, ms / timing_iterations});
            }
            ++cases;
          }
        }
    }
    for (auto& modes : graphs)
        for (auto graph : modes) if (graph) ck(cudaGraphExecDestroy(graph), "destroy exec");
    ck(cudaStreamDestroy(stream), "destroy stream");
    std::printf("{\"status\":\"TREE_GDN_DFS_PARENT_PATH_EXACT_PASS\",\"device\":%d,\"shard\":%d,\"shards\":%d,\"cases\":%d,\"nodes\":%d,\"compared_words\":%llu,\"untouched_words\":%llu,\"payload_sequence\":\"A-B-A\",\"scope\":\"both all-node and DFS fork-only graphs; native per-path conv/output/fork-state oracle; deterministic finite inputs; local timing is not full-model TG\",\"timing_iterations\":%d,\"timings\":[",
                device, shard, shards, cases, nodes, (unsigned long long) compared,
                (unsigned long long) untouched, timing_iterations);
    for (size_t i = 0; i < timings.size(); ++i) {
        const auto& t = timings[i];
        std::printf("%s{\"shape\":%d,\"nodes\":%d,\"fork_checkpoints\":%d,\"dfs\":%d,\"mean_graph_ms\":%.9f}",
                    i ? "," : "", t.shape, t.n, t.forks, t.mode, t.ms);
    }
    std::printf("]}\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "TREE_GDN_FAIL: %s\n", e.what()); return 1;
}
