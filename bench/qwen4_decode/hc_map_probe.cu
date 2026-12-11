// Exact remapping experiment. Reuse 87cc59f4's capture/pack reader and graph
// comparator, not its arithmetic. Build this TU alone to share private HC bodies.
#include "../../src/kernels/cuda/fused_gr.cu"
#include <array>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace strata::kernels {
namespace {
// Same residency target and producer prefix as gr_one_kernel<T,true,1,true>.
// Consecutive T CTAs stream the same 8 BF16 rows (128 KiB) for different
// tokens. LocalNorm further removes the all-token barrier: each token's first
// four CTAs publish its four channels. No extra waits or new dependency edges:
// producers all precede pure consumers and publish before waiting, as selected.
template <int T, bool LocalNorm> __global__ void __launch_bounds__(THREADS, STRATA_HC_ONE_WPE) gr_down_col(GrMulti m) {
    extern __shared__ __align__(16) float4 hbuf[];
    unsigned *sy = m.sync;
    const int b = blockIdx.x;
    if (b < ONE_ND * T) {
        const int row = b / T, token = b % T;
        unsigned *ready = sy + (LocalNorm ? token : 0);
        if (b < HC * T) {
            norm_split_fast_body(m, LocalNorm ? token : b / HC, LocalNorm ? row : b % HC);
            one_signal(ready);
        }
        one_wait(ready, LocalNorm ? HC : HC * T);
        down_staged_body<1, true>(m, hbuf, row, token);
        one_signal(sy + 16 + token);
        return;
    }
    const int u = b - ONE_ND * T;
    float *sm = reinterpret_cast<float *>(hbuf);
    up_fast_body<true, 1>(m, u / T, sm, sm + LR, sy + 16 + u % T, ONE_ND, u % T);
    // Last up arrival implies every token has passed both waits. The next
    // graph node is stream ordered after this CTA, including these resets.
    if (threadIdx.x == 0 &&
        __hip_atomic_fetch_add(sy + 32, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == UPM_BLOCKS * T - 1) {
        one_reset(sy);
        if constexpr (LocalNorm)
            for (int k = 1; k < T; ++k)
                __hip_atomic_store(sy + k, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

template <int T> void mapped(const FusedGrArgs *args, float *xn, unsigned *sync, hipStream_t stream, int mode) {
    GrMulti m{};
    m.T = T;
    m.xn = xn;
    m.sync = sync;
    for (int i = 0; i < T; ++i)
        m.a[i] = args[i];
    constexpr int blocks = (ONE_ND + UPM_BLOCKS) * T, bytes = 2 * H_TILE * sizeof(float);
    if (mode == 0)
        gr_one_kernel<T, true, 1, true><<<blocks, THREADS, bytes, stream>>>(m);
    else if (mode == 1)
        gr_down_col<T, false><<<blocks, THREADS, bytes, stream>>>(m);
    else
        gr_down_col<T, true><<<blocks, THREADS, bytes, stream>>>(m);
}
} // namespace
} // namespace strata::kernels

namespace {
constexpr int N = 2048, HC = 4, D = N * HC, LR = 256;
void need(bool x, const std::string &why) {
    if (!x)
        throw std::runtime_error(why);
}
void ck(hipError_t x, const char *why) {
    if (x != hipSuccess)
        throw std::runtime_error(std::string(why) + ": " + hipGetErrorString(x));
}
uint64_t hash(const void *ptr, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const auto *p = static_cast<const unsigned char *>(ptr);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}
template <class T> struct Buffer {
    T *p = nullptr;
    size_t n = 0;
    explicit Buffer(size_t count) : n(count) {
        ck(hipMalloc(reinterpret_cast<void **>(&p), n * sizeof(T)), "buffer allocate");
    }
    ~Buffer() {
        if (p)
            (void)hipFree(p);
    }
    void put(const T *x, size_t count) {
        need(count <= n, "upload extent");
        ck(hipMemcpy(p, x, count * sizeof(T), hipMemcpyHostToDevice), "upload");
    }
    std::vector<T> get(size_t count) const {
        need(count <= n, "read extent");
        std::vector<T> x(count);
        ck(hipMemcpy(x.data(), p, count * sizeof(T), hipMemcpyDeviceToHost), "readback");
        return x;
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
};
const char *arm_name(int mode) { return mode == 0 ? "selected" : mode == 1 ? "down-col" : "down-col-token-norm"; }
struct Frame {
    std::array<int64_t, 18> h{};
    std::array<std::vector<float>, 9> f;
    std::vector<int32_t> ids;
    explicit Frame(const char *path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        need(bool(in), "actual HC frame");
        const auto bytes = in.tellg();
        need(bytes > 152 && bytes < 4000000, "bounded HC frame size");
        std::vector<unsigned char> raw(static_cast<size_t>(bytes));
        in.seekg(0);
        need(bool(in.read(reinterpret_cast<char *>(raw.data()), raw.size())), "HC frame read");
        need(std::memcmp(raw.data(), "Q4HCCAP1", 8) == 0, "HC frame magic");
        std::memcpy(h.data(), raw.data() + 8, 144);
        need(h[0] == 1 && h[6] >= 1 && h[6] <= 8 && h[7] == N && h[8] == HC && h[9] == LR && h[4] >= 0 && h[4] < 40 &&
                 (h[5] == 0 || h[5] == 1) && h[15] >= 0 && h[15] <= 1,
             "HC frame geometry");
        constexpr int widths[] = {D, N, HC, D, LR, HC, HC, N, D};
        size_t at = 152;
        for (int a = 0; a < 9; ++a) {
            const size_t n = size_t(widths[a]) * (a == 8 ? 1 : size_t(h[6]));
            need(at + n * 4 <= raw.size(), "HC frame array extent");
            f[a].resize(n);
            std::memcpy(f[a].data(), raw.data() + at, n * 4);
            at += n * 4;
            for (float x : f[a])
                need(std::isfinite(x), "finite HC frame");
        }
        ids.resize(size_t(h[6]));
        need(at + ids.size() * 4 == raw.size(), "HC frame exact extent");
        std::memcpy(ids.data(), raw.data() + at, ids.size() * 4);
        std::printf("{\"kind\":\"actual_frame\",\"layer\":%lld,\"half\":%lld,\"captured_T\":%lld,\"position\":%lld,"
                    "\"window\":%lld,\"bytes\":%zu,\"fnv\":\"%016llx\"}\n",
                    (long long)h[4], (long long)h[5], (long long)h[6], (long long)h[11], (long long)h[10], raw.size(),
                    (unsigned long long)hash(raw.data(), raw.size()));
    }
    float eps() const {
        uint32_t b = uint32_t(h[16]);
        float f;
        std::memcpy(&f, &b, 4);
        return f;
    }
};
struct Pack {
    struct Tensor {
        int file, kind;
        uint64_t offset, bytes, k, m;
    };
    std::filesystem::path root;
    std::map<std::string, Tensor> tensors;
    explicit Pack(const char *path) : root(path) {
        std::ifstream in(root / "index.txt");
        need(bool(in), "native pack index");
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#')
                continue;
            std::istringstream s(line);
            std::vector<std::string> f;
            std::string x;
            while (s >> x)
                f.push_back(x);
            if (f.size() < 9)
                continue;
            need(tensors
                     .emplace(f[0], Tensor{std::stoi(f[1]), std::stoi(f[2]), std::stoull(f[3]), std::stoull(f[4]),
                                           std::stoull(f[7]), std::stoull(f[8])})
                     .second,
                 "unique pack tensors");
        }
    }
    std::vector<uint16_t> bf16(const std::string &name, int k, int m) {
        const auto it = tensors.find(name);
        need(it != tensors.end(), "missing " + name);
        const auto &t = it->second;
        need((t.file == 0 || t.file == 3) && (t.kind == 4 || t.kind == 1) && t.k == uint64_t(k) &&
                 std::max<uint64_t>(1, t.m) == uint64_t(m),
             "original BF16 shape " + name);
        const size_t n = size_t(k) * m;
        need(t.bytes == n * (t.kind == 4 ? 2 : 4), "original tensor bytes");
        std::ifstream in(root / (t.file == 0 ? "dense.bin" : "extra.bin"), std::ios::binary | std::ios::ate);
        need(bool(in) && t.offset <= uint64_t(in.tellg()) && t.bytes <= uint64_t(in.tellg()) - t.offset,
             "pack tensor range");
        in.seekg(t.offset);
        std::vector<uint8_t> raw(size_t(t.bytes));
        need(bool(in.read(reinterpret_cast<char *>(raw.data()), raw.size())), "pack tensor read");
        std::vector<uint16_t> out(n);
        if (t.kind == 4)
            std::memcpy(out.data(), raw.data(), raw.size());
        else
            for (size_t i = 0; i < n; ++i) {
                uint32_t x;
                std::memcpy(&x, raw.data() + 4 * i, 4);
                need(!(x & 65535), "exact BF16 source");
                out[i] = uint16_t(x >> 16);
            }
        std::printf("{\"kind\":\"weight\",\"name\":\"%s\",\"original_bytes\":%llu,\"runtime_bytes\":%zu,\"bf16_fnv\":"
                    "\"%016llx\"}\n",
                    name.c_str(), (unsigned long long)t.bytes, out.size() * 2,
                    (unsigned long long)hash(out.data(), out.size() * 2));
        return out;
    }
};
struct Weights {
    std::vector<uint16_t> down, up, inject;
    Buffer<uint16_t> d_down{size_t(LR) * D}, d_up{size_t(D) * LR}, d_inject{size_t(HC) * D};
    Weights(Pack &p, const Frame &f) {
        const std::string stem = "blk." + std::to_string(f.h[4]) + "." + (f.h[5] ? "hc_ffn_" : "hc_attn_");
        down = p.bf16(stem + "down.weight", D, LR);
        up = p.bf16(stem + "up.weight", LR, D);
        inject = p.bf16(stem + "inject.weight", D, HC);
        d_down.put(down.data(), down.size());
        d_up.put(up.data(), up.size());
        d_inject.put(inject.data(), inject.size());
    }
};
struct Snapshot {
    std::array<std::vector<float>, 5> f;
};
void exact(const Snapshot &a, const Snapshot &b, const char *why) {
    for (int i = 0; i < 5; ++i)
        need(a.f[i].size() == b.f[i].size() && std::memcmp(a.f[i].data(), b.f[i].data(), a.f[i].size() * 4) == 0, why);
}
struct Op {
    int mode, T, repeats;
    Weights &w;
    hipStream_t stream = nullptr;
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    hipEvent_t begin = nullptr, end = nullptr;
    Buffer<float> R{8 * D}, R_after{8 * D}, bo{8 * N}, inj{8 * HC}, norm{D}, xn{8 * D}, lo{8 * LR}, rs{8 * HC},
        inject_out{8 * HC}, mixed{8 * N};
    Buffer<unsigned> sync{strata::kernels::kFusedGrSyncWords};
    unsigned apply_mask;
    bool inject;
    float eps;
    Op(int m, int t, int count, Weights &weights, const Frame &f) : mode(m), T(t), repeats(count), w(weights) {
        ck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "HC stream");
        ck(hipEventCreate(&begin), "HC begin event");
        ck(hipEventCreate(&end), "HC end event");
        ck(hipMemset(sync.p, 0, sync.n * 4), "HC sync init");
        ck(hipMemset(inject_out.p, 0, inject_out.n * 4), "empty inject output init");
        apply_mask = unsigned(f.h[14]);
        inject = f.h[15];
        eps = f.eps();
        bind(f);
        execute();
        ck(hipStreamSynchronize(stream), "HC eager warm");
        ck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "HC capture begin");
        for (int i = 0; i < repeats; ++i)
            execute();
        ck(hipStreamEndCapture(stream, &graph), "HC capture end");
        ck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "HC graph instantiate");
    }
    ~Op() {
        if (stream)
            (void)hipStreamSynchronize(stream);
        if (exec)
            (void)hipGraphExecDestroy(exec);
        if (graph)
            (void)hipGraphDestroy(graph);
        if (begin)
            (void)hipEventDestroy(begin);
        if (end)
            (void)hipEventDestroy(end);
        if (stream)
            (void)hipStreamDestroy(stream);
    }
    void bind(const Frame &f) {
        need(f.h[6] >= T, "actual frame prefix");
        R.put(f.f[0].data(), T * D);
        R_after.put(f.f[0].data(), T * D);
        bo.put(f.f[1].data(), T * N);
        inj.put(f.f[2].data(), T * HC);
        norm.put(f.f[8].data(), D);
    }
    void execute(bool alias = false) {
        std::array<strata::kernels::FusedGrArgs, 8> q{};
        for (int t = 0; t < T; ++t) {
            auto &x = q[t];
            x.R = R.p + size_t(t) * D;
            x.R_out = (alias ? R.p : R_after.p) + size_t(t) * D;
            x.apply = (apply_mask >> t) & 1u;
            x.bo_prev = bo.p + size_t(t) * N;
            x.inj_prev = inj.p + t * HC;
            x.w_norm = norm.p;
            x.w_down = w.d_down.p;
            x.w_up = w.d_up.p;
            x.w_inject = inject ? w.d_inject.p : nullptr;
            x.eps = eps;
            x.lo = lo.p + t * LR;
            x.rs = rs.p + t * HC;
            x.inject_out = inject_out.p + t * HC;
            x.mixed = mixed.p + t * N;
        }
        if (T == 2)
            strata::kernels::mapped<2>(q.data(), xn.p, sync.p, stream, mode);
        else
            strata::kernels::mapped<3>(q.data(), xn.p, sync.p, stream, mode);
        ck(hipGetLastError(), "HC launch");
    }
    double run() {
        ck(hipEventRecord(begin, stream), "HC mark begin");
        ck(hipGraphLaunch(exec, stream), "HC graph replay");
        ck(hipEventRecord(end, stream), "HC mark end");
        ck(hipStreamSynchronize(stream), "HC complete drain");
        float ms = 0;
        ck(hipEventElapsedTime(&ms, begin, end), "HC elapsed");
        return double(ms) * 1000. / repeats;
    }
    Snapshot snapshot() const {
        for (unsigned word : sync.get(33))
            need(word == 0, "HC counter not reset");
        Snapshot s;
        s.f = {R_after.get(T * D), lo.get(T * LR), rs.get(T * HC), inject_out.get(T * HC), mixed.get(T * N)};
        for (const auto &a : s.f)
            for (float x : a)
                need(std::isfinite(x), "finite full HC output");
        return s;
    }
    void alias_check(const Frame &first, const Frame &second, const Snapshot &expected_a, const Snapshot &expected_b) {
        need(mode == 1 || mode == 2, "candidate alias check");
        hipGraph_t alias_graph = nullptr;
        hipGraphExec_t alias_exec = nullptr;
        ck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "in-place capture begin");
        execute(true);
        ck(hipStreamEndCapture(stream, &alias_graph), "in-place capture end");
        ck(hipGraphInstantiate(&alias_exec, alias_graph, nullptr, nullptr, 0), "in-place graph instantiate");
        for (int i = 0; i < 3; ++i) {
            bind(i == 1 ? second : first);
            ck(hipGraphLaunch(alias_exec, stream), "in-place graph replay");
            ck(hipStreamSynchronize(stream), "in-place HC drain");
            auto got = snapshot();
            got.f[0] = R.get(T * D);
            exact(got, i == 1 ? expected_b : expected_a, "own in-place A/B/A differs");
        }
        bind(first);
        execute(true);
        ck(hipStreamSynchronize(stream), "in-place eager drain");
        auto got = snapshot();
        got.f[0] = R.get(T * D);
        exact(got, expected_a, "own in-place eager/graph differs");
        ck(hipGraphExecDestroy(alias_exec), "in-place graph exec destroy");
        ck(hipGraphDestroy(alias_graph), "in-place graph destroy");
        bind(first);
        std::printf("{\"kind\":\"in_place_gate\",\"arm\":\"%s\",\"T\":%d,\"half\":%lld,\"apply_mask\":%u,\"pending_"
                    "injection_exercised\":%s,\"same_graph_ABA_rebind\":true,\"eager_graph_exact\":true,\"all5_visible_"
                    "arrays_exact\":true}\n",
                    arm_name(mode), T, (long long)first.h[5], apply_mask,
                    (apply_mask & ((1u << T) - 1u)) ? "true" : "false");
    }
};
double percentile(std::vector<double> x, double q) {
    std::sort(x.begin(), x.end());
    return x[std::min(x.size() - 1, size_t(q * double(x.size() - 1)))];
}
__global__ void stamp(unsigned long long *b, int i) { b[i] = wall_clock64() * 40ull; }
} // namespace
namespace strata::kernels {
void gpu_stamp(unsigned long long *b, int i, void *stream) {
    stamp<<<1, 1, 0, reinterpret_cast<hipStream_t>(stream)>>>(b, i);
}
} // namespace strata::kernels

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        need(argc >= 5 && argc <= 7, "usage: hc_map_probe PACK FRAME_A FRAME_B CYCLES [DEVICE0] [GRAPH_REPEATS32]");
        const int cycles = std::stoi(argv[4]), dev = argc > 5 ? std::stoi(argv[5]) : 0,
                  repeats = argc > 6 ? std::stoi(argv[6]) : 32;
        need(cycles >= 3 && cycles <= 64 && dev >= 0 && dev < 4 && repeats >= 1 && repeats <= 80, "bounded HC run");
        ck(hipSetDevice(dev), "HC device");
        Frame a(argv[2]), b(argv[3]);
        for (int i : {4, 5, 6, 7, 8, 9, 14, 15, 16})
            need(a.h[i] == b.h[i], "matching actual A/B frames");
        need(a.f[8] == b.f[8] && a.f[0] != b.f[0], "matching norm and distinct actual residual");
        need(a.h[6] == 2 || a.h[6] == 3, "actual T2/T3 captures only");
        Pack pack(argv[1]);
        Weights weights(pack, a);
        strata::kernels::fused_gr_check();
        need(strata::kernels::fused_gr_variant() == 5 && strata::kernels::one_upt() == 1 &&
                 !std::getenv("STRATA_HC_ONE_UCOL"),
             "require default selected HC5");

        std::printf("{\"kind\":\"identity\",\"selected_hc_variant\":5,\"graph_repeats\":%d}\n", repeats);
        const int t = int(a.h[6]);
        std::array<std::unique_ptr<Op>, 3> op;
        std::array<Snapshot, 3> own;
        for (int mode = 0; mode < 3; ++mode) {
            op[mode] = std::make_unique<Op>(mode, t, repeats, weights, a);
            op[mode]->run();
            own[mode] = op[mode]->snapshot();
        }
        Snapshot captured_a, captured_b;
        for (int i = 0; i < 5; ++i) {
            captured_a.f[i] = a.f[i + 3];
            captured_b.f[i] = b.f[i + 3];
        }
        exact(own[0], captured_a, "selected A differs from capture");
        op[0]->bind(b);
        op[0]->run();
        exact(op[0]->snapshot(), captured_b, "selected B differs from capture");
        op[0]->bind(a);
        for (int mode = 1; mode <= 2; ++mode) {
            auto &native = *op[mode];
            exact(own[mode], own[0], "candidate A differs from selected");
            native.bind(b);
            native.run();
            const auto own_b = native.snapshot();
            exact(own_b, captured_b, "candidate B differs from capture");
            native.bind(a);
            native.run();
            exact(native.snapshot(), own[mode], "own A/B/A differs");
            native.alias_check(a, b, own[mode], own_b);
            native.execute();
            ck(hipStreamSynchronize(native.stream), "own eager drain");
            exact(native.snapshot(), own[mode], "own eager/graph differs");
        }
        for (int warm = 0; warm < 3; ++warm)
            for (auto &arm : op)
                arm->run();
        std::array<std::vector<double>, 3> samples;
        for (int c = 0; c < cycles; ++c)
            for (int slot : {0, 1, 2, 2, 1, 0}) {
                const int mode = (c & 1) && slot ? 3 - slot : slot;
                const double cost = op[mode]->run();
                samples[mode].push_back(cost);
                std::printf("{\"kind\":\"sample\",\"T\":%d,\"cycle\":%d,\"arm\":\"%s\",\"complete_HC_us\":%.6f}\n", t,
                            c, arm_name(mode), cost);
            }
        for (int mode = 0; mode < 3; ++mode)
            exact(op[mode]->snapshot(), own[mode], "timed own output differs");
        for (int mode = 1; mode <= 2; ++mode)
            std::printf("{\"kind\":\"cost\",\"arm\":\"%s\",\"T\":%d,\"samples_per_arm\":%zu,\"selected_p50_us\":%.6f,"
                        "\"native_p50_us\":%.6f,\"selected_p95_us\":%.6f,\"native_p95_us\":%.6f,\"ratio\":%.9f,\"own_"
                        "ABA_eager_graph\":true,\"selected_and_capture_AB_exact\":true,\"alias_ABA_exact\":true,"
                        "\"native_kernels_per_HC\":%d,\"actual_width\":%s}\n",
                        arm_name(mode), t, samples[0].size(), percentile(samples[0], .5), percentile(samples[mode], .5),
                        percentile(samples[0], .95), percentile(samples[mode], .95),
                        percentile(samples[mode], .5) / percentile(samples[0], .5), 1, "true");
        std::puts("{\"kind\":\"closure\",\"status\":\"PASS_REAL_HC_MAP_SCREEN\",\"runtime_dispatch_changed\":false,"
                  "\"AgentOps_qualified\":false}");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "hc_map_probe: %s\n", e.what());
        return 1;
    }
}
