// Fixed T2 HC5 experiment. Reuse 0087429e's capture/pack reader and graph
// comparator, not its arithmetic. Build this TU alone to share private HC bodies.
#include "../../src/kernels/cuda/fused_gr.cu"
#include "strata/kernels/q8_1_finite.hpp"
#include <array>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace strata::kernels {
namespace {
#ifdef HC_MIX7
#include "r7_mix.cuh"
#elif !defined(HC_FUSE9)
#include "r7_pair.cuh"
#endif
void mapped(const FusedGrArgs *args, float *xn, unsigned *sync, hipStream_t stream, int mode) {
    GrMulti m{};
    m.T = 2;
    m.xn = xn;
    m.sync = sync;
    m.a[0] = args[0];
    m.a[1] = args[1];
    constexpr int bytes = 2 * H_TILE * sizeof(float);
    if (!mode) gr_one_kernel<2, true, 1, true><<<322, 256, bytes, stream>>>(m);
#ifdef HC_MIX7
    else if (mode == 1) gr_mix7<2, true, 1, true, false><<<322, 256, bytes, stream>>>(m);
    else gr_mix7<2, true, 1, true, true><<<322, 256, bytes, stream>>>(m);
#elif defined(HC_FUSE9)
    else if (mode == 1) gr_one_kernel<2, true, 1, true, 1><<<194, 256, bytes, stream>>>(m);
    else gr_one_kernel<2, true, 1, true, 2><<<322, 256, bytes, stream>>>(m);
#else
    else if (mode == 1) gr_exact7<256><<<66 + 256, 256, bytes, stream>>>(m);
    else gr_exact7<128><<<65 + 512, 128, bytes, stream>>>(m);
#endif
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
#ifdef HC_MIX7
const char *arm_name(int mode) { return mode == 0 ? "selected" : mode == 1 ? "mix-down-inject" : "mix-all"; }
#elif defined(HC_FUSE9)
const char *arm_name(int mode) { return mode == 0 ? "selected" : mode == 1 ? "tile32" : "neighbor"; }
#else
const char *arm_name(int mode) { return mode == 0 ? "selected" : mode == 1 ? "pair-up256" : "pair-both128"; }
#endif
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
#ifdef HC_MIX7
    Buffer<uint16_t> h_down{size_t(LR)*D}, h_up{size_t(D)*LR}, h_inject{size_t(HC)*D};
    static void upload(Buffer<uint16_t> &dst, const std::vector<uint16_t> &src, const char *projection) {
        std::vector<uint16_t> bits(src.size());
        size_t sub = 0;
        for (size_t i = 0; i < src.size(); ++i) {
            uint32_t raw = uint32_t(src[i]) << 16, back;
            float x;
            std::memcpy(&x, &raw, 4);
            _Float16 h = static_cast<_Float16>(x);
            float y = static_cast<float>(h);
            std::memcpy(&back, &y, 4);
            if (!std::isfinite(x) || back != raw) throw std::runtime_error("lossy FP16 weight");
            std::memcpy(&bits[i], &h, 2);
            unsigned mag = bits[i] & 0x7fff;
            sub += mag != 0 && mag < 1024;
        }
        dst.put(bits.data(), bits.size());
        std::printf(R"({"kind":"mix7_upload","projection":"%s","exact":%zu,"subnormal":%zu})" "\n",
                    projection, bits.size(), sub);
    }
#endif
    Weights(Pack &p, const Frame &f) {
        const std::string stem = "blk." + std::to_string(f.h[4]) + "." + (f.h[5] ? "hc_ffn_" : "hc_attn_");
        down = p.bf16(stem + "down.weight", D, LR);
        up = p.bf16(stem + "up.weight", LR, D);
        inject = p.bf16(stem + "inject.weight", D, HC);
        d_down.put(down.data(), down.size());
        d_up.put(up.data(), up.size());
        d_inject.put(inject.data(), inject.size());
#ifdef HC_MIX7
        upload(h_down, down, "down");
        upload(h_inject, inject, "inject");
        upload(h_up, up, "up");
#endif
    }
};
// Same first consumer as native_quantize_q8_1_kernel, no PDL on gfx906.
__global__ void hc_consume(const float *mixed, strata::kernels::GrQ81 *out) {
  int i = blockIdx.x * 256 + threadIdx.x;
  float x = mixed[i], peak = fabsf(x), sum = x;
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    sum += __shfl_xor(sum, d, 32);
  }
  float scale = strata::kernels::q8_1_finite(peak / 127.f);
  out[i / 32].qs[i % 32] = strata::kernels::q8_1_quant(x, scale, peak);
  if (!(i % 32))
    out[i / 32].ds = strata::kernels::q8_1_ds(scale, sum);
}
struct Snapshot {
    std::vector<unsigned char> image;
    std::vector<float> xn;
    std::array<std::vector<float>, 5> f;
};
void exact(const Snapshot &a, const Snapshot &b, const char *why) {
    if (!b.image.empty()) {
        need(a.image == b.image, "consumer Q8_1 image differs");
        need(a.xn.size() == b.xn.size() && !std::memcmp(a.xn.data(), b.xn.data(), b.xn.size()*4), "XN differs");
    }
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
    Buffer<unsigned char> image{2 * (N/32) * sizeof(strata::kernels::GrQ81)};
#ifdef HC_FUSE9
    Buffer<unsigned> cnt{N/32};
#endif
    Buffer<unsigned> sync{strata::kernels::kFusedGrSyncWords};
    unsigned apply_mask;
    bool inject;
    float eps;
    Op(int m, int t, int count, Weights &weights, const Frame &f) : mode(m), T(t), repeats(count), w(weights) {
        ck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "HC stream");
        ck(hipEventCreate(&begin), "HC begin event");
        ck(hipEventCreate(&end), "HC end event");
#ifdef HC_FUSE9
        ck(hipMemsetAsync(cnt.p, 0, cnt.n * sizeof(unsigned), stream), "neighbor init");
#endif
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
        for (auto *buf : {&xn, &lo, &rs, &inject_out, &mixed})
            ck(hipMemsetAsync(buf->p, 0xff, buf->n * 4, stream), "poison HC producers");
        ck(hipMemsetAsync(image.p, 0xff, image.n, stream), "poison consumer");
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
#ifdef HC_MIX7
            if (mode) {
                x.w_down = w.h_down.p;
                x.w_inject = w.h_inject.p;
                if (mode == 2) x.w_up = w.h_up.p;
            }
#endif
            x.eps = eps;
            x.lo = lo.p + t * LR;
            x.rs = rs.p + t * HC;
            x.inject_out = inject_out.p + t * HC;
            x.mixed = mixed.p + t * N;
#ifdef HC_FUSE9
            if (mode) {
                x.q8_cnt = cnt.p;
                x.q8_mixed = image.p + t * (N/32) * sizeof(strata::kernels::GrQ81);
            }
#endif
        }
        strata::kernels::mapped(q.data(), xn.p, sync.p, stream, mode);
        ck(hipGetLastError(), "HC launch");
#ifdef HC_FUSE9
        if (mode) return;
#endif
        hc_consume<<<T*N/256, 256, 0, stream>>>(mixed.p, reinterpret_cast<strata::kernels::GrQ81 *>(image.p));
        ck(hipGetLastError(), "consumer launch");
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
#ifdef HC_FUSE9
        for (unsigned word : cnt.get(cnt.n)) need(!word, "neighbor not reset");
#endif
        for (unsigned word : sync.get(33))
            need(word == 0, "HC counter not reset");
        Snapshot s;
        s.image = image.get(image.n);
        s.xn = xn.get(T*D);
        for (float x : s.xn) need(std::isfinite(x), "finite XN");
        for (size_t i = 0; i < image.n; i += sizeof(strata::kernels::GrQ81))
            for (int j : {1, 3}) need((s.image[i+j] & 0x7c) != 0x7c, "finite consumer scale/sum");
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
        need(argc >= 5 && argc <= 7, "usage: hc_exact7 PACK FRAME_A FRAME_B CYCLES [DEVICE0] [GRAPH_REPEATS32]");
        const int cycles = std::stoi(argv[4]), dev = argc > 5 ? std::stoi(argv[5]) : 0,
                  repeats = argc > 6 ? std::stoi(argv[6]) : 32;
        need(cycles >= 3 && cycles <= 64 && dev >= 0 && dev < 4 && repeats >= 1 && repeats <= 80, "bounded HC run");
        ck(hipSetDevice(dev), "HC device");
        Frame a(argv[2]), b(argv[3]);
        for (int i : {4, 5, 6, 7, 8, 9, 14, 15, 16})
            need(a.h[i] == b.h[i], "matching actual A/B frames");
        need(a.f[8] == b.f[8] && a.f[0] != b.f[0], "matching norm and distinct actual residual");
        need(a.h[6] == 2 && a.h[15] == 1, "actual T2 with injection only");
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
        const auto selected_b = op[0]->snapshot();
        exact(selected_b, captured_b, "selected B differs from capture");
        op[0]->bind(a);
        for (int mode = 1; mode <= 2; ++mode) {
            auto &native = *op[mode];
            exact(own[mode], own[0], "candidate A differs from selected");
            native.bind(b);
            native.run();
            const auto own_b = native.snapshot();
            exact(own_b, selected_b, "candidate B differs from selected");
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
                std::printf("{\"kind\":\"sample\",\"T\":%d,\"cycle\":%d,\"arm\":\"%s\",\"complete_HC_plus_Q8_us\":%.6f}\n", t,
                            c, arm_name(mode), cost);
            }
        for (int mode = 0; mode < 3; ++mode)
            exact(op[mode]->snapshot(), own[mode], "timed own output differs");
#ifdef HC_FUSE9
        constexpr int launches = 1;
#else
        constexpr int launches = 2;
#endif
        for (int mode = 1; mode <= 2; ++mode)
            std::printf("{\"kind\":\"cost\",\"arm\":\"%s\",\"T\":%d,\"samples_per_arm\":%zu,\"selected_p50_us\":%.6f,"
                        "\"native_p50_us\":%.6f,\"selected_p95_us\":%.6f,\"native_p95_us\":%.6f,\"ratio\":%.9f,\"own_"
                        "ABA_eager_graph\":true,\"selected_and_capture_AB_exact\":true,\"alias_ABA_exact\":true,"
                        "\"kernels_per_HC_plus_Q8\":%d,\"actual_width\":%s}\n",
                        arm_name(mode), t, samples[0].size(), percentile(samples[0], .5), percentile(samples[mode], .5),
                        percentile(samples[0], .95), percentile(samples[mode], .95),
                        percentile(samples[mode], .5) / percentile(samples[0], .5), launches, "true");
#ifdef HC_MIX7
        std::puts(R"({"kind":"mix7_gate","status":"PASS_MIX7_T2","visible_arrays":5,"xn_exact":true,"q8_exact":true})");
#endif
#ifdef HC_FUSE9
        std::puts(R"({"kind":"fuse9_gate","status":"PASS_FUSE9_T2","visible_arrays":5,"xn_exact":true,"q8_exact":true})");
#else
        std::puts("{\"kind\":\"closure\",\"status\":\"PASS_REAL_HC_EXACT7_SCREEN\",\"runtime_dispatch_changed\":false,"
                  "\"AgentOps_qualified\":false}");
#endif
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "hc_exact7: %s\n", e.what());
        return 1;
    }
}
