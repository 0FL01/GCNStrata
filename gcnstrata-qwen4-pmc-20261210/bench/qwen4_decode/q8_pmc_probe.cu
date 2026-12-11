// Bounded PMC discriminator: actual shared-down Q8 weights and canonical Q8_1
// input reconstructed by the production shared_expert_multi implementation.
// Exactly eight measured target dispatches. Allocation, setup, warmup and an
// L2-sized eviction read are outside the ROCTx selected region.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/shared_expert.hpp"
#include <cuda_runtime.h>
#include <rocprofiler-sdk-roctx/roctx.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace K = strata::kernels;
namespace {
constexpr int N = 2048, FF = 512, Dispatches = 8, EvictThreads = 128 * 256;
constexpr size_t EvictBytes = 64u << 20;
[[noreturn]] void fail(const std::string& s) { throw std::runtime_error(s); }
void ck(cudaError_t e, const char* op) { if (e != cudaSuccess) fail(std::string(op) + ": " + cudaGetErrorString(e)); }
void rc(int value, const char* op) { if (value != 0) fail(std::string(op) + " failed"); }
void provider(const char* key, const char* symbol) {
    void* address = dlsym(RTLD_DEFAULT, symbol); Dl_info info{};
    if (!address || !dladdr(address, &info) || !info.dli_fname || std::strchr(info.dli_fname, '"') ||
        std::strchr(info.dli_fname, '\\')) fail(std::string("unresolved live provider: ") + key);
    std::printf("{\"kind\":\"provider\",\"key\":\"%s\",\"symbol\":\"%s\",\"path\":\"%s\"}\n", key, symbol, info.dli_fname);
}
int number(const char* s, int lo, int hi) {
    char* e = nullptr; const long v = std::strtol(s, &e, 10);
    if (!s[0] || !e || *e || v < lo || v > hi) fail("invalid integer"); return int(v);
}
std::vector<std::string> shards(const std::string& s) {
    std::vector<std::string> r; std::istringstream in(s); std::string v;
    while (std::getline(in, v, ',')) { if (v.empty()) fail("empty shard"); r.push_back(v); }
    if (r.empty() || s.back() == ',') fail("empty shard list"); return r;
}
struct Buffer {
    uint8_t *allocation = nullptr, *data = nullptr; size_t bytes;
    explicit Buffer(size_t n) : bytes(n) {
        ck(cudaMalloc((void**)&allocation, n + 512), "allocate"); data = allocation + 256;
        ck(cudaMemset(allocation, 0xa7, n + 512), "fill guards");
    }
    ~Buffer() { if (allocation) (void)cudaFree(allocation); }
    Buffer(const Buffer&) = delete;
    template<class T> T* as() const { return reinterpret_cast<T*>(data); }
    void put(const void* x, size_t n) { if (n != bytes) fail("upload extent"); ck(cudaMemcpy(data, x, n, cudaMemcpyHostToDevice), "upload"); }
    std::vector<uint8_t> get() const { std::vector<uint8_t> r(bytes); ck(cudaMemcpy(r.data(), data, bytes, cudaMemcpyDeviceToHost), "download"); return r; }
    void guards() const {
        std::array<uint8_t, 512> g{};
        ck(cudaMemcpy(g.data(), allocation, 256, cudaMemcpyDeviceToHost), "front canary");
        ck(cudaMemcpy(g.data() + 256, data + bytes, 256, cudaMemcpyDeviceToHost), "back canary");
        for (const auto v : g) if (v != 0xa7) fail("canary changed");
    }
};
struct Frame {
    std::array<int64_t, 17> h{}; std::vector<float> x;
    explicit Frame(const char* path, int T) {
        std::ifstream f(path, std::ios::binary); char magic[8]{};
        if (!f.read(magic, 8) || std::memcmp(magic, "Q4MOCAP1", 8) || !f.read(reinterpret_cast<char*>(h.data()), sizeof(h))) fail("capture header");
        if (h[0] != 1 || h[4] < 0 || h[4] >= 40 || h[5] < T || h[5] > 8 || h[6] != N || h[7] != 8 ||
            h[10] < h[5] || h[10] > 8 || h[11] != 1 || !(h[12] & 65536) || h[13] != 256 || h[14] != FF || h[16] < 1) fail("capture geometry/residency");
        x.resize(size_t(T) * N);
        if (!f.read(reinterpret_cast<char*>(x.data()), x.size() * sizeof(float))) fail("capture X extent");
        for (float v : x) if (!std::isfinite(v)) fail("nonfinite capture X");
    }
};
struct Weight {
    const void* host; int k, m; Buffer data;
    Weight(const strata::GgufModel& model, const std::string& name, int K, int M)
        : host(nullptr), k(K), m(M), data(size_t(K / 32) * 34 * M) {
        size_t shard = 0; const auto* tensor = model.find(name, &shard);
        if (!tensor || tensor->type != 8 || tensor->shape != std::vector<uint64_t>{uint64_t(K), uint64_t(M)}) fail("actual Q8 geometry differs: " + name);
        const auto& file = model.shard(shard);
        if (tensor->offset > file.file_size() - file.data_start() || data.bytes > file.file_size() - file.data_start() - tensor->offset) fail("weight extent");
        host = file.tensor_data(*tensor); data.put(host, data.bytes);
    }
    void unchanged() const { if (std::memcmp(data.get().data(), host, data.bytes)) fail("weight mutation"); data.guards(); }
};
struct Stream {
    cudaStream_t s = nullptr; cudaEvent_t begin = nullptr, end = nullptr;
    Stream() { ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream"); ck(cudaEventCreate(&begin), "event begin"); ck(cudaEventCreate(&end), "event end"); }
    ~Stream() { if (s) (void)cudaStreamSynchronize(s); if (begin) (void)cudaEventDestroy(begin); if (end) (void)cudaEventDestroy(end); if (s) (void)cudaStreamDestroy(s); }
};
struct Graph {
    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr; cudaStream_t s;
    template<class F> Graph(cudaStream_t stream, F&& call) : s(stream) {
        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture begin");
        for (int i = 0; i < Dispatches; ++i) call();
        ck(cudaStreamEndCapture(s, &graph), "capture end");
        size_t nodes = 0; ck(cudaGraphGetNodes(graph, nullptr, &nodes), "graph nodes");
        if (nodes != Dispatches) fail("expected exactly eight target kernel nodes");
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
    }
    ~Graph() { if (exec) (void)cudaGraphExecDestroy(exec); if (graph) (void)cudaGraphDestroy(graph); }
    void run() { ck(cudaGraphLaunch(exec, s), "graph launch"); }
};
__global__ void q8_pmc_evict_kernel(const uint32_t* source, uint32_t* sink, size_t words) {
    const int tid = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x); uint32_t sum = uint32_t(tid);
    for (size_t i = size_t(tid); i < words; i += EvictThreads) sum ^= __ldg(source + i);
    sink[tid] = sum;
}
} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        if (argc != 7) { std::fprintf(stderr, "usage: q8_pmc_probe shards actual_capture device T R LDS\n"); return 2; }
        const int device = number(argv[3], 0, 3), T = number(argv[4], 1, 8), R = number(argv[5], 1, 4), lds = number(argv[6], 0, 1);
        if (R != 1 && R != 2 && R != 4) fail("R must be 1, 2 or 4");
        // Explicit only for the diagnostic, never a production environment control.
        rc(roctxProfilerPause(0), "initial profiler pause");
        ck(cudaSetDevice(device), "device"); cudaDeviceProp prop{}; ck(cudaGetDeviceProperties(&prop, device), "properties");
        if (prop.warpSize != 64 || std::strncmp(prop.gcnArchName, "gfx906", 6)) fail("wave64 gfx906 required");
        provider("hip", "hipGetDevice"); provider("hsa", "hsa_init"); provider("comgr", "amd_comgr_get_version");
        provider("libc", "getenv"); provider("roctx", "roctxProfilerResume");
        if (prop.l2CacheSize > 0 && EvictBytes < 4 * size_t(prop.l2CacheSize)) fail("eviction read too small for reported L2");
        const Frame frame(argv[2], T); const strata::GgufModel model(shards(argv[1]));
        const std::string layer = "blk." + std::to_string(frame.h[4]) + ".";
        Weight gate(model, layer + "ffn_gate_shexp.weight", N, FF), up(model, layer + "ffn_up_shexp.weight", N, FF),
               down(model, layer + "ffn_down_shexp.weight", FF, N);
        Buffer x(size_t(T) * N * 4), q(K::native_q8_1_bytes(N, T)), sg(size_t(T) * FF * 4), su(size_t(T) * FF * 4),
               truth(size_t(T) * N * 4), actual(size_t(T) * N * 4), evict(EvictBytes), sink(EvictThreads * 4);
        x.put(frame.x.data(), x.bytes); Stream stream;
        K::NativeSharedWeights nw; nw.gate_type = nw.up_type = nw.down_type = 8;
        nw.gate_data = gate.data.data; nw.up_data = up.data.data; nw.down_data = down.data.data; nw.q8_1 = q.data;
        // This exact production path leaves the canonical down-projection Q8_1
        // input in q. Defer only the separate scalar gate; its scale is after
        // the operator under test and cannot change these activation bytes.
        K::shared_expert_multi(T, x.as<float>(), nullptr, nw, nullptr, sg.as<float>(), su.as<float>(), nullptr,
                               truth.as<float>(), N, FF, stream.s, nullptr, 1);
        ck(cudaStreamSynchronize(stream.s), "canonical shared-down input");
        const auto expected = truth.get(), quantized = q.get();
        const auto launch = [&] {
            if (!K::native_qwen4_q8_rows_variant(down.data.data, q.data, actual.as<float>(), FF, N, N, T, R, lds != 0, stream.s)) fail("explicit Q8 variant rejected");
        };
        launch(); ck(cudaStreamSynchronize(stream.s), "eager variant");
        if (actual.get() != expected) fail("eager fullword parity");
        Graph graph(stream.s, launch); graph.run(); graph.run();
        ck(cudaStreamSynchronize(stream.s), "warm graph");
        if (actual.get() != expected) fail("warm graph fullword parity");
        q8_pmc_evict_kernel<<<128,256,0,stream.s>>>(evict.as<uint32_t>(), sink.as<uint32_t>(), EvictBytes / 4);
        ck(cudaGetLastError(), "eviction read launch"); ck(cudaStreamSynchronize(stream.s), "eviction completion");
        const std::string region = "qwen4-shared-down-K512-M2048-T" + std::to_string(T) + "-R" + std::to_string(R) + "-LDS" + std::to_string(lds);
        std::printf("{\"kind\":\"identity\",\"layer\":%lld,\"capture_T\":%lld,\"T\":%d,\"K\":512,\"M\":2048,\"R\":%d,\"LDS\":%d,\"device\":%d,\"weight_bytes\":%zu,\"reported_l2_bytes\":%d,\"eviction_read_bytes\":%zu,\"selected_dispatches\":8,\"region\":\"%s\",\"input\":\"unchanged shared_expert_multi on leading actual capture rows; no tiling\",\"cache_scope\":\"first after eviction then seven reuses; inspect per-dispatch traffic\"}\n",
                    (long long)frame.h[4], (long long)frame.h[5], T, R, lds, device, down.data.bytes, prop.l2CacheSize, EvictBytes, region.c_str());
        rc(roctxProfilerResume(0), "profiler resume");
        if (roctxRangePushA(region.c_str()) < 0) fail("region push");
        ck(cudaEventRecord(stream.begin, stream.s), "ROI begin"); graph.run();
        ck(cudaEventRecord(stream.end, stream.s), "ROI end"); ck(cudaEventSynchronize(stream.end), "ROI completion");
        if (roctxRangePop() < 0) fail("region pop");
        rc(roctxProfilerPause(0), "profiler pause");
        float ms = 0; ck(cudaEventElapsedTime(&ms, stream.begin, stream.end), "ROI diagnostic timing");
        if (actual.get() != expected || q.get() != quantized || std::memcmp(x.get().data(), frame.x.data(), x.bytes)) fail("ROI fullword/input parity");
        for (const Buffer* p : {&x, &q, &sg, &su, &truth, &actual, &evict, &sink}) p->guards();
        gate.unchanged(); up.unchanged(); down.unchanged();
        std::printf("{\"kind\":\"closure\",\"status\":\"PASS\",\"selected_dispatches\":8,\"compared_output_words\":%d,\"diagnostic_roi_ms\":%.9g,\"clean_tg_claim\":false}\n", T * N, double(ms));
        return 0;
    } catch (const std::exception& e) {
        (void)roctxProfilerPause(0); std::fprintf(stderr, "q8_pmc_probe: %s\n", e.what()); return 1;
    }
}
