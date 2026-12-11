// Actual-frame comparator adapted from 0087429e hc_map_probe. The selected
// specialization and the new arithmetic build in one standalone TU.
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
template <int T>
void mapped(const FusedGrArgs *args, float *xn, unsigned *sync,
            hipStream_t stream) {
  GrMulti m{};
  m.T = T;
  m.xn = xn;
  m.sync = sync;
  for (int i = 0; i < T; ++i)
    m.a[i] = args[i];
  constexpr int blocks = (ONE_ND + UPM_BLOCKS) * T,
                bytes = 2 * H_TILE * sizeof(float);
  gr_one_kernel<T, true, 1, true><<<blocks, THREADS, bytes, stream>>>(m);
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
    ck(hipMalloc(reinterpret_cast<void **>(&p), n * sizeof(T)),
       "buffer allocate");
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
    ck(hipMemcpy(x.data(), p, count * sizeof(T), hipMemcpyDeviceToHost),
       "readback");
    return x;
  }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
};
#include "hc_w8a16.cuh"
const char *arm_name(int mode) {
  constexpr const char *names[] = {"selected",    "A8_A16",     "A16_A16",
                                   "single",      "tile",       "stripe",
                                   "stripe_pair", "stripe_last"};
  return names[mode];
}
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
    need(bool(in.read(reinterpret_cast<char *>(raw.data()), raw.size())),
         "HC frame read");
    need(std::memcmp(raw.data(), "Q4HCCAP1", 8) == 0, "HC frame magic");
    std::memcpy(h.data(), raw.data() + 8, 144);
    need(h[0] == 1 && h[6] >= 1 && h[6] <= 8 && h[7] == N && h[8] == HC &&
             h[9] == LR && h[4] >= 0 && h[4] < 40 && (h[5] == 0 || h[5] == 1) &&
             h[15] >= 0 && h[15] <= 1,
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
    std::printf("{\"kind\":\"actual_frame\",\"layer\":%lld,\"half\":%lld,"
                "\"captured_T\":%lld,\"position\":%lld,"
                "\"window\":%lld,\"bytes\":%zu,\"fnv\":\"%016llx\"}\n",
                (long long)h[4], (long long)h[5], (long long)h[6],
                (long long)h[11], (long long)h[10], raw.size(),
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
               .emplace(f[0], Tensor{std::stoi(f[1]), std::stoi(f[2]),
                                     std::stoull(f[3]), std::stoull(f[4]),
                                     std::stoull(f[7]), std::stoull(f[8])})
               .second,
           "unique pack tensors");
    }
  }
  std::vector<uint16_t> bf16(const std::string &name, int k, int m) {
    const auto it = tensors.find(name);
    need(it != tensors.end(), "missing " + name);
    const auto &t = it->second;
    need((t.file == 0 || t.file == 3) && (t.kind == 4 || t.kind == 1) &&
             t.k == uint64_t(k) && std::max<uint64_t>(1, t.m) == uint64_t(m),
         "original BF16 shape " + name);
    const size_t n = size_t(k) * m;
    need(t.bytes == n * (t.kind == 4 ? 2 : 4), "original tensor bytes");
    std::ifstream in(root / (t.file == 0 ? "dense.bin" : "extra.bin"),
                     std::ios::binary | std::ios::ate);
    need(bool(in) && t.offset <= uint64_t(in.tellg()) &&
             t.bytes <= uint64_t(in.tellg()) - t.offset,
         "pack tensor range");
    in.seekg(t.offset);
    std::vector<uint8_t> raw(size_t(t.bytes));
    need(bool(in.read(reinterpret_cast<char *>(raw.data()), raw.size())),
         "pack tensor read");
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
    std::printf("{\"kind\":\"weight\",\"name\":\"%s\",\"original_bytes\":%llu,"
                "\"runtime_bytes\":%zu,\"bf16_fnv\":"
                "\"%016llx\"}\n",
                name.c_str(), (unsigned long long)t.bytes, out.size() * 2,
                (unsigned long long)hash(out.data(), out.size() * 2));
    return out;
  }
};
struct Original {
  std::vector<int8_t> codes;
  std::vector<_Float16> scales;
  void append(const std::string &name, int n) {
    std::ifstream index("q8.offsets");
    std::string key;
    uint64_t offset, bytes;
    while (index >> key >> offset >> bytes && key != name) {
    }
    need(index && key == name && bytes == size_t(n / 32) * 34,
         "GGUF index " + name);
    std::ifstream in("trunk40.gguf", std::ios::binary);
    in.seekg(offset);
    std::vector<char> raw(bytes);
    need(bool(in.read(raw.data(), bytes)), "GGUF Q8_0 read");
    size_t base = codes.size();
    codes.resize(base + n);
    scales.resize((base + n) / 32);
    for (int i = 0; i < n / 32; ++i) {
      memcpy(&scales[base / 32 + i], raw.data() + 34 * i, 2);
      need(std::isfinite(float(scales[base / 32 + i])), "finite Q8_0 scale");
      memcpy(&codes[base + 32 * i], raw.data() + 34 * i + 2, 32);
    }
    printf("{\"kind\":\"GGUF_Q8_0\",\"name\":\"%s\",\"fnv\":\"%016llx\"}\n",
           name.c_str(), (unsigned long long)hash(raw.data(), bytes));
  }
  float dot(int row, const float *x, int n) const {
    float sum = 0;
    for (int j = 0; j < n; ++j) {
      int i = row * n + j;
      sum = std::fma(float(codes[i]) * float(scales[i / 32]), x[j], sum);
    }
    return sum;
  }
};
struct Source {
  Original down, up;
  explicit Source(const Frame &f) {
    std::string stem =
        "blk." + std::to_string(f.h[4]) + (f.h[5] ? ".hc_ffn_" : ".hc_attn_");
    down.append(stem + "down.weight", LR * D);
    down.append(stem + "inject.weight", HC * D);
    up.append(stem + "up.weight", D * LR);
  }
};
struct DeviceBank {
  Buffer<int8_t> codes;
  Buffer<_Float16> scales;
  explicit DeviceBank(const Original &w)
      : codes(w.codes.size()), scales(w.scales.size()) {
    codes.put(w.codes.data(), codes.n);
    scales.put(w.scales.data(), scales.n);
  }
  Bank view() const {
    return {reinterpret_cast<const int *>(codes.p), scales.p};
  }
};
struct Weights {
  DeviceBank qdown, qup, striped;
  static Original stripe(const Original &w) {
    Original out = w;
    for (int row = 0; row < LR + HC; ++row)
      for (int g = 0; g < D / 32; ++g)
        for (int b = 0; b < 2; ++b)
          memcpy(out.codes.data() + row * D + b * (D / 2) + g * 16,
                 w.codes.data() + row * D + g * 32 + b * 16, 16);
    return out;
  }
  std::vector<uint16_t> down, up, inject;
  Buffer<uint16_t> d_down{size_t(LR) * D}, d_up{size_t(D) * LR},
      d_inject{size_t(HC) * D};
  Weights(Pack &p, const Frame &f, const Source &s)
      : qdown(s.down), qup(s.up), striped(stripe(s.down)) {
    const std::string stem = "blk." + std::to_string(f.h[4]) + "." +
                             (f.h[5] ? "hc_ffn_" : "hc_attn_");
    down = p.bf16(stem + "down.weight", D, LR);
    up = p.bf16(stem + "up.weight", LR, D);
    inject = p.bf16(stem + "inject.weight", D, HC);
    d_down.put(down.data(), down.size());
    d_up.put(up.data(), up.size());
    d_inject.put(inject.data(), inject.size());
  }
};
struct Snapshot {
  std::vector<unsigned char> q8;
  std::array<std::vector<float>, 5> f;
};
// Independent FP32 projection reference, starting at captured post-update
// residual and RMS factors (reported separately against each implementation).
Snapshot reference(const Frame &f, const Source &w) {
  Snapshot ref;
  for (int i = 0; i < 5; ++i)
    ref.f[i] = f.f[i + 3];
  for (int t = 0; t < f.h[6]; ++t) {
    float x[D];
    for (int j = 0; j < D; ++j)
      x[j] = f.f[3][t * D + j] * f.f[8][j] * f.f[5][t * HC + j / N];
    float *lo = ref.f[1].data() + t * LR;
    for (int j = 0; j < LR; ++j) {
      float z = w.down.dot(j, x, D) * .25f;
      lo[j] = z / (1.f + std::exp(-z));
    }
    for (int c = 0; c < HC; ++c)
      ref.f[3][t * HC + c] = w.down.dot(LR + c, x, D);
    for (int i = 0; i < N; ++i) {
      float y = 0;
      for (int c = 0; c < HC; ++c) {
        int j = c * N + i;
        y += x[j] / (1.f + std::exp(-w.up.dot(j, lo, LR)));
      }
      ref.f[4][t * N + i] = y * .25f;
    }
  }
  return ref;
}
void errors(const Snapshot &got, const Snapshot &ref, const Frame &frame,
            const char *arm) {
  const char *names[] = {"residual", "lo", "rs", "inject", "mixed"};
  int T = frame.h[6];
  for (int k = 0; k < 5; ++k)
    for (int t = 0; t < T; ++t) {
      double e = 0, n = 0, peak = 0;
      int width = ref.f[k].size() / T;
      for (int i = t * width; i < (t + 1) * width; ++i) {
        double x = ref.f[k][i], d = got.f[k][i] - x;
        e += d * d;
        n += x * x;
        peak = std::max(peak, std::abs(d));
      }
      need(std::isfinite(e) && std::isfinite(n), "finite reference/error");
      printf("{\"kind\":\"error\",\"arm\":\"%s\",\"window\":%lld,\"row\":%d,"
             "\"array\":\"%s\",\"rel_l2\":%.9g,\"max_abs\":%.9g}\n",
             arm, (long long)frame.h[10], t, names[k],
             sqrt(e / std::max(n, 1e-30)), peak);
    }
}
void exact(const Snapshot &a, const Snapshot &b, const char *why) {
  need(a.q8 == b.q8, why);
  for (int i = 0; i < 5; ++i)
    need(a.f[i].size() == b.f[i].size() &&
             std::memcmp(a.f[i].data(), b.f[i].data(), a.f[i].size() * 4) == 0,
         why);
}
struct Op {
  int mode, T, repeats;
  Weights &w;
  hipStream_t stream = nullptr;
  hipGraph_t graph = nullptr;
  hipGraphExec_t exec = nullptr;
  hipEvent_t begin = nullptr, end = nullptr;
  Buffer<float> R{8 * D}, R_after{8 * D}, bo{8 * N}, inj{8 * HC}, norm{D},
      xn{8 * D}, lo{8 * LR}, rs{8 * HC}, inject_out{8 * HC}, mixed{8 * N};
  Buffer<unsigned> sync{strata::kernels::kFusedGrSyncWords};
  Buffer<int8_t> low{3 * D}, high{3 * D}, hlow{3 * LR}, hhigh{3 * LR};
  Buffer<float> scales{3 * HC}, hscales{3};
  Buffer<unsigned char> image{3 * (N / 32) * sizeof(strata::kernels::GrQ81)};
  unsigned apply_mask;
  bool inject;
  float eps;
  Op(int m, int t, int count, Weights &weights, const Frame &f)
      : mode(m), T(t), repeats(count), w(weights) {
    ck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "HC stream");
    ck(hipEventCreate(&begin), "HC begin event");
    ck(hipEventCreate(&end), "HC end event");
    ck(hipMemset(sync.p, 0, sync.n * 4), "HC sync init");
    ck(hipMemset(inject_out.p, 0, inject_out.n * 4),
       "empty inject output init");
    apply_mask = unsigned(f.h[14]);
    inject = f.h[15];
    eps = f.eps();
    bind(f);
    execute();
    ck(hipStreamSynchronize(stream), "HC eager warm");
    ck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal),
       "HC capture begin");
    for (int i = 0; i < repeats; ++i)
      execute();
    ck(hipStreamEndCapture(stream, &graph), "HC capture end");
    ck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
       "HC graph instantiate");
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
  template <int K> void candidate(bool alias) {
    Native a{mode >= 5 ? w.striped.view() : w.qdown.view(),
             w.qup.view(),
             {low.p, high.p, scales.p},
             {hlow.p, hhigh.p, hscales.p},
             R.p,
             bo.p,
             inj.p,
             norm.p,
             alias ? R.p : R_after.p,
             rs.p,
             xn.p,
             lo.p,
             inject_out.p,
             mixed.p,
             apply_mask,
             eps};
    switch (mode) {
    case 1:
      launch_native<K, false, true>(a, stream);
      break;
    case 2:
      launch_native<K, true, true>(a, stream);
      break;
    case 3:
      launch_r1<K, 3>(a, sync.p, stream);
      break;
    case 4:
      launch_r1<K, 4>(a, sync.p, stream);
      break;
    case 5:
      launch_r1<K, 5>(a, sync.p, stream);
      break;
    case 6:
      launch_r1<K, 6>(a, sync.p, stream);
      break;
    case 7:
      launch_r1<K, 7>(a, sync.p, stream);
      break;
    default:
      throw std::runtime_error("unexpected native arm");
    }
  }
  void execute(bool alias = false) {
    if (mode) {
      if (T == 2)
        candidate<2>(alias);
      else
        candidate<3>(alias);
    } else {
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
        strata::kernels::mapped<2>(q.data(), xn.p, sync.p, stream);
      else
        strata::kernels::mapped<3>(q.data(), xn.p, sync.p, stream);
    }
    hc_consume<<<T * N / 256, 256, 0, stream>>>(
        mixed.p, reinterpret_cast<strata::kernels::GrQ81 *>(image.p));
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
    s.q8 = image.get(T * (N / 32) * sizeof(strata::kernels::GrQ81));
    for (size_t i = 0; i < s.q8.size(); i += 36) {
      uint16_t ds[2];
      memcpy(ds, &s.q8[i], 4);
      for (auto v : ds)
        need((v & 0x7c00) != 0x7c00, "finite Q8_1 image");
    }
    s.f = {R_after.get(T * D), lo.get(T * LR), rs.get(T * HC),
           inject_out.get(T * HC), mixed.get(T * N)};
    for (const auto &a : s.f)
      for (float x : a)
        need(std::isfinite(x), "finite full HC output");
    return s;
  }
  void alias_check(const Frame &first, const Frame &second,
                   const Snapshot &expected_a, const Snapshot &expected_b) {
    need(mode > 0, "candidate alias check");
    hipGraph_t alias_graph = nullptr;
    hipGraphExec_t alias_exec = nullptr;
    ck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal),
       "in-place capture begin");
    execute(true);
    ck(hipStreamEndCapture(stream, &alias_graph), "in-place capture end");
    ck(hipGraphInstantiate(&alias_exec, alias_graph, nullptr, nullptr, 0),
       "in-place graph instantiate");
    for (int i = 0; i < 3; ++i) {
      bind(i == 1 ? second : first);
      ck(hipGraphLaunch(alias_exec, stream), "in-place graph replay");
      ck(hipStreamSynchronize(stream), "in-place HC drain");
      auto got = snapshot();
      got.f[0] = R.get(T * D);
      exact(got, i == 1 ? expected_b : expected_a,
            "own in-place A/B/A differs");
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
    std::printf("{\"kind\":\"in_place_gate\",\"arm\":\"%s\",\"T\":%d,\"half\":%"
                "lld,\"apply_mask\":%u,\"pending_"
                "injection_exercised\":%s,\"same_graph_ABA_rebind\":true,"
                "\"eager_graph_exact\":true,\"all5_visible_"
                "arrays_exact\":true}\n",
                arm_name(mode), T, (long long)first.h[5], apply_mask,
                (apply_mask & ((1u << T) - 1u)) ? "true" : "false");
  }
};
double percentile(std::vector<double> x, double q) {
  std::sort(x.begin(), x.end());
  return x[std::min(x.size() - 1, size_t(q * double(x.size() - 1)))];
}
__global__ void stamp(unsigned long long *b, int i) {
  b[i] = wall_clock64() * 40ull;
}
} // namespace
namespace strata::kernels {
void gpu_stamp(unsigned long long *b, int i, void *stream) {
  stamp<<<1, 1, 0, reinterpret_cast<hipStream_t>(stream)>>>(b, i);
}
} // namespace strata::kernels

int main(int argc, char **argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  try {
    need(argc >= 5 && argc <= 7, "usage: hc_w8a16_probe PACK FRAME_A FRAME_B "
                                 "CYCLES [DEVICE0] [GRAPH_REPEATS32]");
    const int cycles = std::stoi(argv[4]),
              dev = argc > 5 ? std::stoi(argv[5]) : 0,
              repeats = argc > 6 ? std::stoi(argv[6]) : 32;
    need(cycles >= 3 && cycles <= 64 && dev >= 0 && dev < 4 && repeats >= 1 &&
             repeats <= 80,
         "bounded HC run");
    ck(hipSetDevice(dev), "HC device");
    Frame a(argv[2]), b(argv[3]);
    for (int i : {4, 5, 6, 7, 8, 9, 14, 15, 16})
      need(a.h[i] == b.h[i], "matching actual A/B frames");
    need(a.f[8] == b.f[8] && a.f[0] != b.f[0],
         "matching norm and distinct actual residual");
    need(a.h[6] == 2 || a.h[6] == 3, "actual T2/T3 captures only");
    Pack pack(argv[1]);
    need(a.h[15] == 1, "Inject required");
    Source source(a);
    auto ref_a = reference(a, source), ref_b = reference(b, source);
    Weights weights(pack, a, source);
    strata::kernels::fused_gr_check();
    need(strata::kernels::fused_gr_variant() == 5 &&
             strata::kernels::one_upt() == 1 &&
             !std::getenv("STRATA_HC_ONE_UCOL"),
         "require default selected HC5");

    std::printf("{\"kind\":\"identity\",\"selected_hc_variant\":5,\"graph_"
                "repeats\":%d}\n",
                repeats);
    const int t = int(a.h[6]);
    constexpr int arms = 8;
    Snapshot wide_b;
    std::array<std::unique_ptr<Op>, arms> op;
    std::array<Snapshot, arms> own;
    for (int mode = 0; mode < arms; ++mode) {
      op[mode] = std::make_unique<Op>(mode, t, repeats, weights, a);
      auto &arm = *op[mode];
      arm.run();
      own[mode] = arm.snapshot();
      errors(own[mode], ref_a, a, arm_name(mode));
      arm.bind(b);
      arm.run();
      auto own_b = arm.snapshot();
      errors(own_b, ref_b, b, arm_name(mode));
      if (mode == 2)
        wide_b = own_b;
      if (mode > 2) {
        exact(own[mode], own[2], "r1 A vs native A16");
        exact(own_b, wide_b, "r1 B vs native A16");
      }
      if (!mode) {
        for (int i = 0; i < 5; ++i)
          need(own[0].f[i] == a.f[i + 3] && own_b.f[i] == b.f[i + 3],
               "HC5 control vs capture");
      }
      arm.bind(a);
      arm.run();
      exact(arm.snapshot(), own[mode], "own A/B/A differs");
      if (mode)
        arm.alias_check(a, b, own[mode], own_b);
      arm.execute();
      ck(hipStreamSynchronize(arm.stream), "own eager drain");
      exact(arm.snapshot(), own[mode], "own eager/graph differs");
    }
    for (int warm = 0; warm < 3; ++warm)
      for (auto &arm : op)
        arm->run();
    std::array<std::vector<double>, arms> samples;
    for (int c = 0; c < cycles; ++c)
      for (int i = 0; i < 2 * arms; ++i) {
        int slot = i < arms ? i : 2 * arms - 1 - i;
        int mode = (slot + c) % arms;
        double cost = op[mode]->run();
        samples[mode].push_back(cost);
        printf("{\"kind\":\"sample\",\"T\":%d,\"cycle\":%d,\"arm\":\"%s\",\"hc_"
               "plus_q8_us\":%.6f}\n",
               t, c, arm_name(mode), cost);
      }
    for (int mode = 0; mode < arms; ++mode) {
      exact(op[mode]->snapshot(), own[mode], "timed own output differs");
      double med = percentile(samples[mode], .5);
      printf(
          "{\"kind\":\"cost\",\"arm\":\"%s\",\"T\":%d,\"samples\":%zu,\"hc_"
          "plus_q8_p50_us\":%.6f,\"p95_us\":%.6f,\"ratio_to_selected\":%.9f}\n",
          arm_name(mode), t, samples[mode].size(), med,
          percentile(samples[mode], .95), med / percentile(samples[0], .5));
    }
    puts("{\"kind\":\"closure\",\"status\":\"PASS_OWN_REPLAY\",\"AgentOps_"
         "qualified\":false}");
    return 0;
  } catch (const std::exception &e) {
    fprintf(stderr, "hc_w8a16_probe: %s\n", e.what());
    return 1;
  }
}
