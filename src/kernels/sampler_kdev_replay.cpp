// Lab-only gfx906 replay of the coupled draft sampler. Builds and times both graph variants in one process.
#include "strata/kernels/sampler.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <random>
#include <vector>

namespace {
using strata::kernels::SamplerParams;
constexpr int kBlock = 4096, kMaxList = 64, kSubset = 58963, kVocab = 248320, kHistory = 8;

[[noreturn]] void fail(const char* message) {
    std::fprintf(stderr, "sampler_kdev_replay: %s\n", message);
    std::exit(1);
}

void check(hipError_t error, const char* operation) {
    if (error != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(error));
        std::exit(1);
    }
}

template<class T> struct Device {
    T* data = nullptr;
    explicit Device(size_t count) { check(hipMalloc(&data, count * sizeof(T)), "allocate device buffer"); }
    ~Device() { check(hipFree(data), "free device buffer"); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void upload(const T* src, size_t count) {
        check(hipMemcpy(data, src, count * sizeof(T), hipMemcpyHostToDevice), "upload");
    }
};

struct Graph {
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    Graph() = default;
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    ~Graph() {
        if (exec) check(hipGraphExecDestroy(exec), "destroy executable graph");
        if (graph) check(hipGraphDestroy(graph), "destroy graph");
    }
    void instantiate() { check(hipGraphInstantiateWithFlags(&exec, graph, 0), "instantiate graph"); }
    void launch(hipStream_t stream) const { check(hipGraphLaunch(exec, stream), "replay graph"); }

    void repeat(const Graph& unit, int count) {
        check(hipGraphCreate(&graph, 0), "create timing graph");
        hipGraphNode_t previous = nullptr;
        for (int i = 0; i < count; ++i) {
            hipGraphNode_t next;
            check(hipGraphAddChildGraphNode(&next, graph, i ? &previous : nullptr, i ? 1 : 0, unit.graph),
                  "append timing replay");
            previous = next;
        }
        instantiate();
    }
};

struct Arm {
    Graph full, merge;
    void* merge_function = nullptr;

    void isolate_merge() {
        check(hipGraphClone(&merge.graph, full.graph), "clone coupled graph");
        std::array<hipGraphNode_t, 3> nodes{};
        size_t count = 0;
        check(hipGraphGetNodes(merge.graph, nullptr, &count), "count coupled nodes");
        if (count != nodes.size()) fail("expected penalty, split and merge nodes");
        check(hipGraphGetNodes(merge.graph, nodes.data(), &count), "get coupled nodes");
        for (hipGraphNode_t node : nodes) {
            hipGraphNodeType type;
            hipKernelNodeParams params{};
            check(hipGraphNodeGetType(node, &type), "get node type");
            if (type != hipGraphNodeTypeKernel) fail("expected a kernel node");
            check(hipGraphKernelNodeGetParams(node, &params), "get kernel params");
            if (params.blockDim.x == 32 && params.gridDim.x == 1) {
                if (merge_function != nullptr) fail("multiple merge nodes");
                merge_function = params.func;
            } else {
                check(hipGraphDestroyNode(node), "remove preparation node");
            }
        }
        if (merge_function == nullptr) fail("no merge node");
        merge.instantiate();
    }
};

// Read the raw words: equality includes every bit of the reported float gate probability.
struct Pick {
    int32_t token = -1, saved = -1;
    uint32_t probability = 0;
    bool operator==(const Pick& other) const {
        return token == other.token && saved == other.saved && probability == other.probability;
    }
};

void replay(const char* name, const std::vector<float>& row, const std::vector<int32_t>& ids, bool bench) {
    const int nv = (int) row.size(), blocks = (nv + kBlock - 1) / kBlock, stride = std::min(nv, kMaxList);
    std::vector<int32_t> inverse(kVocab, -1);
    for (int i = 0; i < nv; ++i) {
        const int id = ids[i];
        if (id < 0 || id >= kVocab || inverse[id] >= 0) fail("bad subset token ID");
        inverse[id] = i;
    }
    Device<float> logits(nv), probability(1);
    Device<int32_t> subset(nv), to_subset(kVocab), step(4), ring(kHistory + 1), token(1);
    Device<SamplerParams> params(1);
    const size_t bytes = strata::kernels::coupled_draft_scratch_bytes(nv);
    if (bytes == 0) fail("unsupported coupled vocabulary width");
    Device<uint32_t> scratch(bytes / sizeof(uint32_t));
    subset.upload(ids.data(), nv);
    to_subset.upload(inverse.data(), kVocab);

    hipStream_t stream;
    check(hipStreamCreate(&stream), "create stream");
    Arm arms[2];
    for (int live = 0; live < 2; ++live) {
        if (setenv("STRATA_COUPLED_KDEV_LIVE", live ? "1" : "0", 1) != 0) fail("cannot set merge variant");
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "begin capture");
        strata::kernels::coupled_draft_sample(logits.data, nv, subset.data, to_subset.data, kVocab, params.data,
                                             ring.data, kHistory, 0, step.data, scratch.data, token.data,
                                             probability.data, stream);
        check(hipStreamEndCapture(stream, &arms[live].full.graph), "end capture");
        arms[live].full.instantiate();
        arms[live].isolate_merge();
    }
    if (arms[0].merge_function == arms[1].merge_function) fail("capture did not switch the merge kernel");

    auto read_pick = [&](const Graph& graph) {
        check(hipMemset(token.data, 0xff, sizeof(int32_t)), "poison token");
        check(hipMemset(ring.data + kHistory, 0xff, sizeof(int32_t)), "poison saved token");
        check(hipMemset(probability.data, 0xff, sizeof(float)), "poison probability");
        graph.launch(stream);
        check(hipStreamSynchronize(stream), "finish parity replay");
        Pick pick;
        check(hipMemcpy(&pick.token, token.data, sizeof(pick.token), hipMemcpyDeviceToHost), "read token");
        check(hipMemcpy(&pick.saved, ring.data + kHistory, sizeof(pick.saved), hipMemcpyDeviceToHost), "read saved token");
        check(hipMemcpy(&pick.probability, probability.data, sizeof(pick.probability), hipMemcpyDeviceToHost), "read probability");
        if (pick.token < 0 || pick.token >= kVocab || inverse[pick.token] < 0 || pick.saved != pick.token ||
            pick.probability == 0 || pick.probability > 0x3f800000u) fail("invalid replay output");
        return pick;
    };

    const int32_t history[kHistory] = {-1, -1, -1, -1, -1, ids.front(), ids.front(), ids.back()};
    std::vector<uint32_t> lists(bytes / sizeof(uint32_t));
    int comparisons = 0;
    for (int top_k : {0, 1, 20, 31, 32, 33, 63, 64, 65}) {
        const int k = top_k > 0 && top_k < kMaxList ? std::min(top_k, nv) : stride;
        for (bool gumbel : {false, true}) {
            SamplerParams p;
            p.top_k = top_k;
            p.gumbel = gumbel;
            p.seed = gumbel ? 12345 : 777;
            p.min_p = gumbel ? 0.0f : 0.03f;
            p.penalty_last_n = gumbel ? 0 : kHistory;
            p.penalty_repeat = 1.2f;
            p.penalty_freq = 0.25f;
            params.upload(&p, 1);
            const int32_t cell[4] = {4096 + top_k, 0, 0, 0};
            step.upload(cell, 4);
            ring.upload(history, kHistory);
            Pick baseline;
            for (int live = 0; live < 2; ++live) {
                const int fill = live ? 0x71 : 0x52;
                check(hipMemset(scratch.data, fill, bytes), "poison block lists");
                logits.upload(row.data(), nv); // the penalty kernel mutates its input
                const Pick pick = read_pick(arms[live].full);
                if (live == 0) baseline = pick;
                if (!(pick == baseline) || !(read_pick(arms[live].merge) == baseline)) {
                    std::fprintf(stderr, "%s: top_k=%d gumbel=%d live=%d\n", name, top_k, int(gumbel), live);
                    fail("pick, probability or ring differs");
                }
                check(hipMemcpy(lists.data(), scratch.data, bytes, hipMemcpyDeviceToHost), "read block lists");
                for (int b = 0; b < blocks; ++b) {
                    for (int i = 0; i < stride; ++i) {
                        const uint32_t id = lists[2 * (b * stride + i)];
                        const uint32_t value = lists[2 * (b * stride + i) + 1];
                        const uint32_t poison = 0x01010101u * (uint32_t) fill;
                        if (i >= k) {
                            if (id != poison || value != poison) fail("split overwrote the unused stride tail");
                        } else if (id == (uint32_t) nv) {
                            if (value != 0xff800000u) fail("invalid split sentinel");
                        } else if (id < (uint32_t) (b * kBlock) || id >= (uint32_t) std::min(nv, (b + 1) * kBlock)) {
                            fail("uninitialized or invalid live entry");
                        }
                    }
                }
            }
            comparisons += 3;
        }
    }
    std::printf("%s nv=%d: %d bitwise replay comparisons passed\n", name, nv, comparisons);

    if (bench) {
        constexpr int replays_per_graph = 64, launches = 8;
        hipEvent_t start, end;
        check(hipEventCreate(&start), "create timing start");
        check(hipEventCreate(&end), "create timing end");
        for (bool merge_only : {true, false}) {
            Graph batches[2];
            for (int live = 0; live < 2; ++live)
                batches[live].repeat(merge_only ? arms[live].merge : arms[live].full, replays_per_graph);
            for (int top_k : {20, 64}) {
                SamplerParams p;
                p.top_k = top_k;
                p.gumbel = true;
                p.seed = 12345;
                params.upload(&p, 1);
                logits.upload(row.data(), nv);
                std::printf("  k=%d %s us/replay A B B A:", top_k, merge_only ? "merge" : "full ");
                for (int live : {0, 1, 1, 0}) {
                    arms[live].full.launch(stream); // initialize the identical shortlist before an isolated merge
                    const Graph& batch = batches[live];
                    batch.launch(stream); // 64 warm replays, including the graph's first launch
                    check(hipEventRecord(start, stream), "record timing start");
                    for (int i = 0; i < launches; ++i) batch.launch(stream);
                    check(hipEventRecord(end, stream), "record timing end");
                    check(hipEventSynchronize(end), "finish timing");
                    float ms = 0;
                    check(hipEventElapsedTime(&ms, start, end), "measure replay time");
                    std::printf(" %.3f", 1000.0 * ms / (replays_per_graph * launches));
                }
                std::putchar('\n');
            }
        }
        check(hipEventDestroy(start), "destroy timing start");
        check(hipEventDestroy(end), "destroy timing end");
    }
    check(hipStreamDestroy(stream), "destroy stream");
}

template<class T> std::vector<T> read_row(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = file.tellg();
    if (bytes <= 0 || bytes > (std::streamoff) kVocab * (std::streamoff) sizeof(T) || bytes % sizeof(T) != 0)
        fail("invalid raw input file size");
    std::vector<T> row((size_t) bytes / sizeof(T));
    if (!file.seekg(0) || !file.read(reinterpret_cast<char*>(row.data()), bytes)) fail("cannot read raw input file");
    return row;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 1 && argc != 3) {
        std::fprintf(stderr, "usage: sampler_kdev_replay [LOGITS_F32 SUBSET_IDS_I32]\n");
        return 2;
    }
    if (setenv("STRATA_COUPLED_KDEV", "1", 1) != 0 || setenv("STRATA_COUPLED_GATE", "top1", 1) != 0 ||
        setenv("STRATA_COUPLED_DT", "1", 1) != 0) fail("cannot set coupled sampling controls");
    std::mt19937 random(906);
    for (int nv : {5, kBlock + 1, kSubset}) {
        std::vector<float> row(nv);
        std::vector<int32_t> ids(nv);
        for (int i = 0; i < nv; ++i) {
            ids[i] = (9217 * i + 37) % kVocab; // non-identity, injective at these widths
            row[i] = (int(random() % 2049) - 1024) / 256.0f;
        }
        if (nv == kBlock + 1) {
            row[0] = row[kBlock] = 5.0f; // ties across blocks; the last block contributes just one real ID
            row[1] = std::numeric_limits<float>::quiet_NaN();
            row[2] = -std::numeric_limits<float>::infinity();
        }
        replay("fixture", row, ids, nv == kSubset && argc == 1);
    }
    if (argc == 3) {
        const auto row = read_row<float>(argv[1]);
        const auto ids = read_row<int32_t>(argv[2]);
        if (row.size() != ids.size()) fail("logits and subset must have the same width");
        replay("recorded", row, ids, true);
    }
}
