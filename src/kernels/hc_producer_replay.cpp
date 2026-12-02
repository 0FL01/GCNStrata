// gfx906 standalone replay of K=10 combine + the next attention hyper-connection read.
#include "hc_producer_replay.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/native_moe.hpp"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::kernels {
// The isolated fused_gr TU references this, but this replay passes no stamp buffer.
void gpu_stamp(unsigned long long*, int, void*) { std::abort(); }
}

namespace {
namespace K = strata::kernels;
constexpr auto geometry = strata::core::kCompiledGeometry;
constexpr int N = geometry.n_embd, HC = geometry.hc, D = HC * N, LR = geometry.hc_lr;
constexpr int KExperts = geometry.n_expert_used, NormWarps = 8;
static_assert(N == 2560 && HC == 4 && LR == 320 && KExperts == 10);

void check(hipError_t error, const char* what) {
    if (error != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(error));
}
#define HIP(call) check((call), #call)

template <typename T>
struct Device {
    T* p = nullptr;
    const size_t count;
    explicit Device(size_t count) : count(count) { HIP(hipMalloc(reinterpret_cast<void**>(&p), count * sizeof(T))); }
    ~Device() { hipFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void put(const std::vector<T>& data) {
        if (data.size() != count) throw std::runtime_error("wrong device input size");
        HIP(hipMemcpy(p, data.data(), count * sizeof(T), hipMemcpyHostToDevice));
    }
    void fill(int byte) { HIP(hipMemset(p, byte, count * sizeof(T))); }
    std::vector<T> get() const {
        std::vector<T> result(count);
        HIP(hipMemcpy(result.data(), p, count * sizeof(T), hipMemcpyDeviceToHost));
        return result;
    }
};

struct Pack {
    struct Entry { int kind; std::streamoff offset; size_t bytes; };
    std::ifstream dense;
    std::map<std::string, Entry> entries;
    explicit Pack(const std::string& dir) : dense(dir + "/dense.bin", std::ios::binary) {
        std::ifstream index(dir + "/index.txt");
        if (!dense || !index) throw std::runtime_error("cannot open B3 pack at " + dir);
        for (std::string line; std::getline(index, line);) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream row(line);
            std::string name;
            int bank;
            Entry e{};
            if (!(row >> name >> bank >> e.kind >> e.offset >> e.bytes)) throw std::runtime_error("invalid pack index: " + line);
            if (bank == 0) entries.emplace(name, e);
        }
    }
    template <typename T>
    void load(const std::string& name, int kind, Device<T>& dst) {
        const auto it = entries.find(name);
        if (it == entries.end()) throw std::runtime_error("pack is missing " + name);
        const auto& e = it->second;
        if (e.kind != kind || e.bytes != dst.count * sizeof(T)) throw std::runtime_error("wrong pack kind or shape: " + name);
        std::vector<T> data(dst.count);
        if (!dense.seekg(e.offset).read(reinterpret_cast<char*>(data.data()), e.bytes))
            throw std::runtime_error("cannot read " + name);
        dst.put(data);
    }
};

struct Weights {
    Device<float> norm{D};
    Device<uint16_t> down{LR * D}, up{D * LR}, inject{HC * D};
    Weights(Pack& pack, int layer) {
        const std::string stem = "blk." + std::to_string(layer) + ".hc_attn_";
        pack.load(stem + "norm.weight", 2, norm);
        pack.load(stem + "down.weight", 4, down);
        pack.load(stem + "up.weight", 4, up);
        pack.load(stem + "inject.weight", 4, inject);
    }
};

struct Work {
    const int t;
    Device<float> r, rout, bo, xn, partials, rs, lo, inject, mixed;
    Device<float> parts, weights, shared, prev;
    std::vector<float> initial_r;

    Work(int t, unsigned seed)
        : t(t), r(t * D), rout(t * D), bo(t * N), xn(t * D), partials(t * HC * NormWarps),
          rs(t * HC), lo(t * LR), inject(t * HC), mixed(t * N), parts(t * KExperts * N),
          weights(t * KExperts), shared(t * N), prev(t * HC), initial_r(r.count) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal;
        std::uniform_real_distribution<float> positive(0.01f, 1.0f);
        for (float& v : initial_r) v = normal(rng);
        initial_r[0] = -0.0f;
        for (const auto dst : {&parts, &shared, &prev}) {
            std::vector<float> values(dst->count);
            const float scale = dst == &prev ? 3.0f : 0.5f;
            for (float& v : values) v = normal(rng) * scale;
            dst->put(values);
        }
        std::vector<float> coeff(weights.count);
        for (int row = 0; row < t; ++row) {
            float sum = 0.0f;
            for (int expert = 0; expert < KExperts; ++expert) {
                const float value = positive(rng);
                coeff[row * KExperts + expert] = value;
                sum += value;
            }
            for (int expert = 0; expert < KExperts; ++expert) coeff[row * KExperts + expert] /= sum;
        }
        weights.put(coeff);
        reset();
    }

    void reset() {
        r.put(initial_r);
        for (auto* dst : {&rout, &bo, &xn, &partials, &rs, &lo, &inject, &mixed}) dst->fill(0xff);
    }

    void pair(const Weights& w, hipStream_t stream, unsigned* sync, bool prepared, bool alias) const {
        std::array<K::FusedGrArgs, 2> args{};
        for (int i = 0; i < t; ++i) {
            auto& a = args[i];
            a.R = r.p + i * D;
            a.R_out = (alias ? r.p : rout.p) + i * D;
            a.apply = true;
            a.bo_prev = bo.p + i * N;
            a.inj_prev = prev.p + i * HC;
            a.w_norm = w.norm.p;
            a.w_down = w.down.p;
            a.w_up = w.up.p;
            a.w_inject = w.inject.p;
            a.eps = static_cast<float>(geometry.rms_eps);
            a.lo = lo.p + i * LR;
            a.rs = rs.p + i * HC;
            a.inject_out = inject.p + i * HC;
            a.mixed = mixed.p + i * N;
        }
        if (prepared) {
            K::hc_producer::prepare(args.data(), t, parts.p, weights.p, shared.p, bo.p, xn.p, partials.p, stream);
            HIP(hipGetLastError());
            K::hc_producer::read_prepared(args.data(), t, xn.p, partials.p, sync, stream);
        } else {
            if (t == 1) K::native_moe_combine(parts.p, weights.p, shared.p, bo.p, N, KExperts, stream);
            else K::native_moe_combine_multi(parts.p, weights.p, shared.p, bo.p, N, KExperts, t, stream);
            K::fused_gr_read_multi(args.data(), t, xn.p, stream, nullptr, 0, sync);
        }
        HIP(hipGetLastError());
    }

    static constexpr const char* names[] = {"R", "R_out", "bo", "xn", "rs", "lo", "inject", "mixed"};
    using Output = std::array<std::vector<float>, std::size(names)>;
    Output read() const {
        return {r.get(), rout.get(), bo.get(), xn.get(), rs.get(), lo.get(), inject.get(), mixed.get()};
    }
};

struct Graph {
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    Graph() = default;
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    ~Graph() {
        if (exec) hipGraphExecDestroy(exec);
        if (graph) hipGraphDestroy(graph);
    }
    template <typename Launch>
    void capture(hipStream_t stream, Launch launch, size_t expected_nodes) {
        HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        launch();
        HIP(hipStreamEndCapture(stream, &graph));
        size_t nodes = 0;
        HIP(hipGraphGetNodes(graph, nullptr, &nodes));
        if (nodes != expected_nodes) throw std::runtime_error("unexpected graph node count: " + std::to_string(nodes));
        HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    }
};

void parity(const Weights& w, Work& single, Work& multi, const Device<unsigned>& sync, hipStream_t stream, int layer) {
    constexpr int replays = 3;
    for (bool alias : {false, true}) {
        auto run = [&](bool prepared, bool graph) {
            single.reset();
            multi.reset();
            const auto launch = [&] {
                single.pair(w, stream, sync.p, prepared, alias);
                multi.pair(w, stream, sync.p, prepared, alias);
            };
            Graph g;
            if (graph) g.capture(stream, launch, 4);
            for (int i = 0; i < replays; ++i) {
                if (graph) HIP(hipGraphLaunch(g.exec, stream));
                else launch();
            }
            HIP(hipStreamSynchronize(stream));
            const auto words = sync.get();
            if (std::any_of(words.begin(), words.end(), [](unsigned x) { return x != 0; }))
                throw std::runtime_error("reader sync counters were not reset");
            return std::array{single.read(), multi.read()};
        };
        const auto reference = run(false, false);
        for (int arm = 0; arm < 3; ++arm) {
            const bool prepared = arm != 0, graph = arm != 1;
            const auto actual = run(prepared, graph);
            for (size_t row = 0; row < reference.size(); ++row) {
                for (size_t field = 0; field < reference[row].size(); ++field) {
                    const auto& a = reference[row][field];
                    const auto& b = actual[row][field];
                    for (size_t i = 0; i < a.size(); ++i) {
                        if (std::memcmp(&a[i], &b[i], sizeof(float)) == 0) continue;
                        char failure[256];
                        std::snprintf(failure, sizeof(failure),
                                      "PARITY FAIL layer=%d T=%zu alias=%d prepared=%d graph=%d %s[%zu]: %08x vs %08x",
                                      layer, row + 1, alias, prepared, graph, Work::names[field], i,
                                      std::bit_cast<unsigned>(a[i]), std::bit_cast<unsigned>(b[i]));
                        throw std::runtime_error(failure);
                    }
                }
            }
        }
    }
    std::printf("PARITY OK layer=%d T1/T2 byte-exact direct and graph, in-place and out-of-place\n", layer);
}

double percentile(std::vector<double> samples, int p) {
    std::sort(samples.begin(), samples.end());
    return samples[(samples.size() - 1) * p / 100];
}

void timing(const std::vector<std::unique_ptr<Weights>>& weights, const Work& work, const Device<unsigned>& sync,
            hipStream_t stream, int sets, int replays, int rounds, hipEvent_t start, hipEvent_t stop) {
    const int pairs = sets * std::max(2, (16 + sets - 1) / sets);
    Graph graphs[2];
    for (int arm = 0; arm < 2; ++arm) {
        graphs[arm].capture(stream, [&] {
            for (int i = 0; i < pairs; ++i) work.pair(*weights[i % sets], stream, sync.p, arm != 0, false);
        }, 2 * pairs);
    }
    std::vector<double> samples[2], savings;
    for (int round = 0; round < rounds; ++round) {
        double sum[2] = {};
        for (int sample = 0; sample < 4; ++sample) {
            const int arm = (sample == 1 || sample == 2) ^ (round % 2);
            for (int i = 0; i < 2; ++i) HIP(hipGraphLaunch(graphs[arm].exec, stream));
            HIP(hipEventRecord(start, stream));
            for (int i = 0; i < replays; ++i) HIP(hipGraphLaunch(graphs[arm].exec, stream));
            HIP(hipEventRecord(stop, stream));
            HIP(hipEventSynchronize(stop));
            float ms = 0.0f;
            HIP(hipEventElapsedTime(&ms, start, stop));
            const double us = 1000.0 * ms / (replays * pairs);
            sum[arm] += us;
            samples[arm].push_back(us);
        }
        savings.push_back((sum[0] - sum[1]) / 2);
    }
    std::printf("PAIR T=%d sets=%d pairs_per_graph=%d replays=%d rounds=%d nodes_per_pair=2 (us/pair)\n",
                work.t, sets, pairs, replays, rounds);
    std::printf("  stock     p50=%.3f p90=%.3f\n", percentile(samples[0], 50), percentile(samples[0], 90));
    std::printf("  prepared  p50=%.3f p90=%.3f\n", percentile(samples[1], 50), percentile(samples[1], 90));
    std::printf("  stock - prepared, paired ABBA savings  p10=%+.3f p50=%+.3f p90=%+.3f\n",
                percentile(savings, 10), percentile(savings, 50), percentile(savings, 90));
}

int integer(const char* text, int lo, int hi) {
    int value = 0;
    const char* end = text + std::strlen(text);
    const auto parsed = std::from_chars(text, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value < lo || value > hi)
        throw std::runtime_error("invalid argument: " + std::string(text));
    return value;
}

void expect_env(const char* key, const char* value) {
    const char* actual = std::getenv(key);
    if (actual && std::strcmp(actual, value) != 0)
        throw std::runtime_error(std::string("unset ") + key + " or set it to " + value);
}

}  // namespace

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2 || argc > 5)
        throw std::runtime_error("usage: hc_producer_replay B3_PACK_DIR [cold_sets=16] [graph_replays=32] [abba_rounds=7]");
    const int sets = argc > 2 ? integer(argv[2], 2, 24) : 16;
    const int replays = argc > 3 ? integer(argv[3], 1, 512) : 32;
    const int rounds = argc > 4 ? integer(argv[4], 2, 50) : 7;
    expect_env("STRATA_HC_SPLIT", "4");
    expect_env("STRATA_GR_NORM_FAST", "1");
    expect_env("STRATA_GR_V3", "0");
    expect_env("STRATA_GR_SPLIT", "0");
    expect_env("STRATA_HC_ONE_UPT", "1");
    expect_env("STRATA_HC_ONE_UCOL", "1");

    HIP(hipSetDevice(0));
    hipDeviceProp_t prop{};
    HIP(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx906", 6) != 0 || prop.warpSize != 64)
        throw std::runtime_error("expected a wave64 gfx906 GPU at visible device 0");
    std::printf("GPU %s %s %d CUs; B3 pack weights, deterministic synthetic FP32 activations\n",
                prop.name, prop.gcnArchName, prop.multiProcessorCount);
    K::fused_gr_set_fast(1);
    K::fused_gr_check();
    if (K::fused_gr_variant() != 5) throw std::runtime_error("stock HC self-check did not select the one-kernel path");
    K::hc_producer::print_resources(1);
    K::hc_producer::print_resources(2);

    hipStream_t stream{};
    HIP(hipStreamCreate(&stream));
    Device<unsigned> sync(K::kFusedGrSyncWords);
    sync.fill(0);
    Pack pack(argv[1]);
    std::vector<int> layers;
    for (int l = 2; l < geometry.n_layers; ++l) {
        if (l != 10 && l != 23 && l != 36) layers.push_back(l);  // same-stage B3 PP4 edges; layer 1 (PLE) is excluded
    }
    std::vector<std::unique_ptr<Weights>> weights;
    for (int i = 0; i < sets; ++i) {
        const int layer = layers[i * layers.size() / sets];
        weights.emplace_back(std::make_unique<Weights>(pack, layer));
        Work single(1, 9001 + 17 * i), multi(2, 9002 + 17 * i);
        parity(*weights.back(), single, multi, sync, stream, layer);
    }

    hipEvent_t start{}, stop{};
    HIP(hipEventCreate(&start));
    HIP(hipEventCreate(&stop));
    for (int t : {1, 2}) {
        Work work(t, 9117 + t);
        for (int count : {1, sets}) timing(weights, work, sync, stream, count, replays, rounds, start, stop);
    }
    HIP(hipEventDestroy(start));
    HIP(hipEventDestroy(stop));
    HIP(hipStreamDestroy(stream));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
