// Actual paired body comparator. Frame/pack and event harness from 2909a6f9.
#include "../../src/kernels/cuda/fused_gr.cu"
#include "../../src/kernels/cuda/qwen4_hc_native_pair.cuh"
#include "hc_pair_oracle.cuh"
#include <array>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>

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
using strata::kernels::PairBank;
const char *arm_name(int mode) {
  constexpr const char *names[] = {"FLOW3", "paired_down", "paired_both",
      "early_up", "local_norm", "down2", "comp_high8", "comp_down", "comp_up", "comp_up2"};
  return names[mode];
}
constexpr bool correct_down(int mode) { return mode == 6 || mode == 7; }
constexpr bool correct_up(int mode) { return mode == 6 || mode >= 8; }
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
  std::vector<uint8_t> residual;
  std::vector<_Float16> correction;
  int nibble(int i) const {
    int n = (residual[(i/32)*16 + i%16] >> ((i & 16) ? 4 : 0)) & 15;
    return n >= 8 ? n - 16 : n;
  }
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
    residual.resize(codes.size()/2);
    correction.resize(scales.size());
    double norm = 0, raw_err = 0, comp_err = 0, worst = 0;
    for (size_t g = base/32; g < scales.size(); ++g) {
      float e[32], peak = 0;
      for (int j = 0; j < 32; ++j) {
        float x = float(codes[32*g+j]) * float(scales[g]);
        float y = strata::kernels::f32_from_bf16(strata::kernels::bf16_from_f32(x));
        e[j] = y - x;
        norm += double(y)*y;
        raw_err += double(e[j])*e[j];
        peak = std::max(peak, fabsf(e[j]));
      }
      correction[g] = _Float16(4096.f * peak / 7.f);
      float dr = float(correction[g]) / 4096.f;
      need(std::isfinite(dr) && (peak == 0 || dr > 0), "W4 scale range");
      for (int j = 0; j < 32; ++j) {
        int r = dr ? std::clamp(int(nearbyintf(e[j]/dr)), -7, 7) : 0;
        residual[g*16+j%16] |= uint8_t((r & 15) << (j < 16 ? 0 : 4));
        need(nibble(32*g+j) == r, "W4 round trip");
        double delta = double(e[j]) - double(r)*dr;
        comp_err += delta*delta;
        worst = std::max(worst, fabs(delta));
      }
    }
    printf("{\"kind\":\"bf16_weight_error\",\"name\":\"%s\",\"n\":%d,"
           "\"norm2\":%.17g,\"raw_err2\":%.17g,\"comp_err2\":%.17g,\"max_abs\":%.9g}\n",
           name.c_str(), n, norm, raw_err, comp_err, worst);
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
  Buffer<uint8_t> residual;
  Buffer<_Float16> correction;
  explicit DeviceBank(const Original &w)
      : codes(w.codes.size()), scales(w.scales.size()),
        residual(w.residual.size()), correction(w.correction.size()) {
    residual.put(w.residual.data(), residual.n);
    correction.put(w.correction.data(), correction.n);
    codes.put(w.codes.data(), codes.n);
    scales.put(w.scales.data(), scales.n);
  }
  PairBank view(bool comp) const {
    return {reinterpret_cast<const int *>(codes.p), scales.p,
            comp ? reinterpret_cast<const unsigned*>(residual.p) : nullptr,
            comp ? correction.p : nullptr};
  }
};
struct Weights {
  DeviceBank qdown, qup;
  std::vector<uint16_t> down, up, inject;
  Buffer<uint16_t> d_down{size_t(LR) * D}, d_up{size_t(D) * LR},
      d_inject{size_t(HC) * D};
  Weights(Pack &p, const Frame &f, const Source &s)
      : qdown(s.down), qup(s.up) {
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
  std::vector<float> xn;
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
            const char *arm, bool projected_only = false) {
  const char *names[] = {"residual", "lo", "rs", "inject", "mixed"};
  int T = frame.h[6];
  for (int k = 0; k < 5; ++k)
    for (int t = 0; t < T; ++t) {
      if (projected_only && (k == 0 || k == 2)) continue; // host uses captured R_after and rs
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
void exact(const Snapshot &a, const Snapshot &b, const char *why,
           const char *arm = "unknown", long long window = -1) {
  auto compare = [&](const char* name, const auto& lhs, const auto& rhs) {
    need(lhs.size() == rhs.size(), why);
    constexpr size_t bytes = sizeof(lhs[0]);
    static_assert(bytes == 1 || bytes == 4);
    if (!memcmp(lhs.data(), rhs.data(), bytes * lhs.size())) return;
    for (size_t i = 0; i < lhs.size(); ++i) {
      uint32_t x = 0, y = 0;
      memcpy(&x, &lhs[i], bytes);
      memcpy(&y, &rhs[i], bytes);
      if (x == y) continue;
      fprintf(stderr, "{\"kind\":\"first_mismatch\",\"gate\":\"%s\",\"arm\":\"%s\","
              "\"window\":%lld,\"array\":\"%s\",\"index\":%zu,\"lhs_bits\":\"%08x\","
              "\"rhs_bits\":\"%08x\",\"lhs\":%.9g,\"rhs\":%.9g}\n",
              why, arm, window, name, i, x, y, double(lhs[i]), double(rhs[i]));
      throw std::runtime_error(why);
    }
  };
  compare("residual", a.f[0], b.f[0]);
  compare("rs", a.f[2], b.f[2]);
  compare("xn", a.xn, b.xn);
  compare("lo", a.f[1], b.f[1]);
  compare("inject", a.f[3], b.f[3]);
  compare("mixed", a.f[4], b.f[4]);
  compare("q8_byte", a.q8, b.q8);
}
#include "hc_pair_cpu.cuh"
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
  Buffer<int8_t> low{2 * D}, high{2 * D};
  Buffer<int> oracle_codes{2 * D};
  Buffer<float> scales{2 * HC};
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
    need(f.h[6] == T, "actual frame width");
    // Rebinding must not inherit any live output of a previous frame. For
    // apply=0 the contract is to retain R, not write a second residual.
    for (auto *buf : {&xn, &lo, &rs, &inject_out, &mixed})
      ck(hipMemset(buf->p, 0xff, buf->n*sizeof(float)), "poison HC output");
    ck(hipMemset(image.p, 0xff, image.n), "poison HC Q8");
    R.put(f.f[0].data(), T * D);
    R_after.put(f.f[0].data(), T * D);
    for (int t = 0; t < T; ++t)
      if ((apply_mask >> t) & 1u)
        ck(hipMemset(R_after.p+t*D,0xff,D*sizeof(float)), "poison updated R");
    bo.put(f.f[1].data(), T * N);
    inj.put(f.f[2].data(), T * HC);
    norm.put(f.f[8].data(), D);
  }
  void execute(bool alias = false, bool oracle = false, unsigned long long* ticks = nullptr) {
    namespace k = strata::kernels;
    k::GrMulti m{};
    m.T = T;
    m.xn = xn.p;
    m.sync = sync.p;
    {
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
      for (int t = 0; t < T; ++t) {
        m.a[t] = q[t];
        m.a[t].q8_mixed = image.p + t * (N / 32) * sizeof(k::GrQ81);
      }
    }
    k::PairData p{w.qdown.view(correct_down(mode)), w.qup.view(correct_up(mode)), {low.p, high.p, scales.p}};
    if (oracle) {
      k::staged_pair(m, p, mode >= 2, oracle_codes.p, scales.p, stream);
      k::native_quantize_q8_1(mixed.p, image.p, N, T, stream);
    } else if (!mode) {
      k::launch_tile32(m, stream);
    } else if (ticks) {
      need(mode == 2 && k::launch_pair<2,true>(m,p,stream,ticks), "trace admission");
    } else {
      bool ok = false;
      switch (mode) {
        case 1: ok = k::launch_pair<1>(m,p,stream); break;
        case 2: ok = k::launch_pair<2>(m,p,stream); break;
        case 3: ok = k::launch_pair<3>(m,p,stream); break;
        case 4: ok = k::launch_pair<4>(m,p,stream); break;
        case 5: ok = k::launch_pair<5>(m,p,stream); break;
        case 6: ok = k::launch_pair<6>(m,p,stream); break;
        case 7: ok = k::launch_pair<7>(m,p,stream); break;
        case 8: ok = k::launch_pair<8>(m,p,stream); break;
        case 9: ok = k::launch_pair<9>(m,p,stream); break;
      }
      need(ok, "paired admission");
    }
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
  Snapshot snapshot(bool alias = false) const {
    for (unsigned word : sync.get(33))
      need(word == 0, "HC counter not reset");
    Snapshot s;
    s.xn = xn.get(T * D);
    for (float v : s.xn) need(std::isfinite(v), "finite XN");
    s.q8 = image.get(T * (N / 32) * sizeof(strata::kernels::GrQ81));
    for (size_t i = 0; i < s.q8.size(); i += 36) {
      uint16_t ds[2];
      memcpy(ds, &s.q8[i], 4);
      for (auto v : ds)
        need((v & 0x7c00) != 0x7c00, "finite Q8_1 image");
    }
    s.f = {(alias ? R : R_after).get(T * D), lo.get(T * LR), rs.get(T * HC),
           inject_out.get(T * HC), mixed.get(T * N)};
    for (const auto &a : s.f)
      for (float x : a)
        need(std::isfinite(x), "finite full HC output");
    Buffer<unsigned char> check(s.q8.size());
    strata::kernels::quantize_q8_1_rows(mixed.p,T,N,check.p,stream);
    ck(hipStreamSynchronize(stream), "standalone MoE Q8 drain");
    need(check.get(check.n) == s.q8, "MoE Q8 mismatch");
    return s;
  }
  void alias_check(const Frame &first, const Frame &second,
                   const Snapshot &expected_a, const Snapshot &expected_b) {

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
      auto got = snapshot(true);
      exact(got, i == 1 ? expected_b : expected_a,
            "own in-place A/B/A differs");
    }
    bind(first);
    execute(true);
    ck(hipStreamSynchronize(stream), "in-place eager drain");
    auto got = snapshot(true);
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
template<int Mode, bool Trace = false> void admit(int cu) {
  namespace k = strata::kernels;
  int count = 0;
  ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&count,k::pair_grid<Mode,Trace>,256,0),
     "pair occupancy");
  need(count * cu >= (Mode >= 2 ? k::pair_down+k::pair_up : 3*cu),
       "insufficient pair occupancy");
  printf("{\"kind\":\"admission\",\"arm\":\"%s\",\"trace\":%d,\"resident_ctas\":%d}\n",
         arm_name(Mode), Trace, count*cu);
}
// Thread-zero landmarks from a distinct diagnostic dispatch. Not event
// timings: last producer computation excludes its fence/counter publication.
void trace_r0(Op& op, const Snapshot& expected) {
  namespace k = strata::kernels;
  using Tick = k::PairTick;
  Buffer<Tick> ticks(4*(k::pair_down+k::pair_up));
  for (int rep = 0; rep < 5; ++rep) {
    ck(hipMemsetAsync(ticks.p,0,ticks.n*sizeof(Tick),op.stream), "clear trace");
    op.execute(false,false,ticks.p);
    ck(hipStreamSynchronize(op.stream), "trace drain");
    auto t = ticks.get(ticks.n);
    exact(op.snapshot(),expected,"trace changes result");
    Tick start = t[0], norm = 0, down = 0, up = 0, acquired = 0, packed = 0;
    std::vector<double> pack_us, dot_tail_us;
    for (int i = 0; i < k::pair_down+k::pair_up; ++i) {
      auto* a = t.data()+4*i;
      need(a[0] && a[0]<=a[2] && a[2]<=a[3], "trace order");
      start = std::min(start,a[0]);
      if (i < 8 || i >= k::pair_down)
        need(a[0]<=a[1] && a[1]<=a[2], "trace middle order");
      if (i < 8) norm = std::max(norm,a[1]);
      if (i < k::pair_down) down = std::max(down,a[3]);
      else {
        acquired = std::max(acquired,a[1]);
        packed = std::max(packed,a[2]);
        up = std::max(up,a[3]);
        pack_us.push_back((a[2]-a[1])*.04);
        dot_tail_us.push_back((a[3]-a[2])*.04);
      }
    }
    printf("{\"kind\":\"r0_landmarks_us\",\"rep\":%d,\"last_norm\":%.3f,"
           "\"last_down\":%.3f,\"last_acquire\":%.3f,\"last_pack\":%.3f,\"last_q8\":%.3f,"
           "\"cta_pack_p50\":%.3f,\"cta_pack_max\":%.3f,\"cta_up_tail_p50\":%.3f}\n",
           rep,(norm-start)*.04,(down-start)*.04,(acquired-start)*.04,(packed-start)*.04,
           (up-start)*.04,percentile(pack_us,.5),percentile(pack_us,1),percentile(dot_tail_us,.5));
  }
}
} // namespace

int main(int argc, char **argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  try {
    need(argc >= 5 && argc <= 7, "usage: hc_native_pair PACK FRAME_A FRAME_B "
                                 "CYCLES [DEVICE0] [GRAPH_REPEATS32]");
    const int cycles = std::stoi(argv[4]),
              dev = argc > 5 ? std::stoi(argv[5]) : 0,
              repeats = argc > 6 ? std::stoi(argv[6]) : 32;
    need(cycles >= 3 && cycles <= 64 && dev >= 0 && dev < 4 && repeats >= 1 &&
             repeats <= 80,
         "bounded HC run");

    Frame a(argv[2]), b(argv[3]);
    for (int i : {4, 5, 6, 7, 8, 9, 14, 15, 16})
      need(a.h[i] == b.h[i], "matching actual A/B frames");
    need(a.f[8] == b.f[8] && a.f[0] != b.f[0],
         "matching norm and distinct actual residual");
    need(a.h[10] != b.h[10] && a.h[6] == 2 && a.h[14] >= 0 && a.h[14] <= 3 && a.eps() > 0 &&
         std::isfinite(a.eps()), "actual T2 body captures only");
    Pack pack(argv[1]);
    need(a.h[15] == 1, "Inject required");
    Source source(a);
    auto ref_a = reference(a, source), ref_b = reference(b, source);
    for (int mode : {4,6,7,8}) {
      cpu_check(a, pack, source, mode);
      cpu_check(b, pack, source, mode);
    }
    if (std::getenv("HC_CPU_ONLY")) {
      puts("{\"kind\":\"closure\",\"status\":\"CPU_ONLY\"}");
      return 0;
    }
    need(std::getenv("HC_PAIR_GPU") && !strcmp(std::getenv("HC_PAIR_GPU"), "1"),
         "GPU execution requires explicit HC_PAIR_GPU=1");
    ck(hipSetDevice(dev), "HC device");
    hipDeviceProp_t prop{};
    ck(hipGetDeviceProperties(&prop,dev), "device properties");
    need(prop.warpSize == 64 && prop.multiProcessorCount == 60 &&
         !strncmp(prop.gcnArchName, "gfx906", 6), "require Vega20 60 CU");
    const int cu = prop.multiProcessorCount;
    admit<1>(cu); admit<2>(cu); admit<3>(cu); admit<4>(cu); admit<5>(cu); admit<6>(cu);
    admit<7>(cu); admit<8>(cu); admit<9>(cu);
    const bool trace = std::getenv("HC_PAIR_TRACE") && !strcmp(std::getenv("HC_PAIR_TRACE"),"1");
    if (trace) admit<2,true>(cu);
    Weights weights(pack, a, source);
    strata::kernels::fused_gr_check();
    need(strata::kernels::fused_gr_variant() == 5 &&
             strata::kernels::one_upt() == 1 &&
             strata::kernels::fused_gr_tile32_requested() &&
             strata::kernels::g_tile_checked[dev].load() &&
             std::getenv("STRATA_HC_FORWARD_DIRECT") &&
             !strcmp(std::getenv("STRATA_HC_FORWARD_DIRECT"), "1") &&
             !std::getenv("STRATA_HC_ONE_UCOL"),
         "require default selected HC5");

    std::printf("{\"kind\":\"identity\",\"selected_hc_variant\":5,\"graph_"
                "repeats\":%d}\n",
                repeats);
    const int t = int(a.h[6]);
    constexpr int arms = 10;
    Snapshot r0_b, flow_b, full_b, up_b;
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
      if (!mode) flow_b = own_b;
      if (mode == 2) r0_b = own_b;
      if (mode == 6) full_b = own_b;
      if (mode == 8) up_b = own_b;
      if (mode == 9) {
        exact(own[mode], own[8], "early complete Up differs on A", arm_name(mode), a.h[10]);
        exact(own_b, up_b, "early complete Up differs on B", arm_name(mode), b.h[10]);
      }
      if (mode == 7 || mode == 8) {
        const Snapshot& ref = mode == 7 ? own[6] : own[2];
        const Snapshot& ref_b = mode == 7 ? full_b : r0_b;
        for (int i : {1, 3}) {
          need(!memcmp(own[mode].f[i].data(), ref.f[i].data(), ref.f[i].size()*4) &&
               !memcmp(own_b.f[i].data(), ref_b.f[i].data(), ref_b.f[i].size()*4),
               "partial Down/Inject does not match component control");
        }
      }
      if (mode == 4 || mode >= 6) {
        auto label = std::string(arm_name(mode)) + "_vs_FLOW3";
        errors(own[mode], own[0], a, label.c_str());
        errors(own_b, flow_b, b, label.c_str());
        int qs = 0, ds = 0;
        for (int n = 0; n < 2; ++n) {
          const auto& control = n ? flow_b : own[0];
          const auto& candidate = n ? own_b : own[mode];
          need(control.xn == candidate.xn && control.f[0] == candidate.f[0] &&
               control.f[2] == candidate.f[2], "norm/residual differs from FLOW3");
          const auto& base = control.q8;
          const auto& native = candidate.q8;
          need(base.size() == native.size(), "Q8 image extent");
          for (size_t i = 0; i < base.size(); i += 36) {
            ds += memcmp(base.data()+i,native.data()+i,4) != 0;
            for (int j = 4; j < 36; ++j) qs += base[i+j] != native[i+j];
          }
        }
        printf("{\"kind\":\"native_vs_FLOW3\",\"arm\":\"%s\",\"changed_qs_of_8192\":%d,"
               "\"changed_ds_of_256\":%d}\n",arm_name(mode),qs,ds);
      }
      if (mode > 2 && mode < 6) {
        exact(own[mode],own[2],"r1 differs from r0 on A");
        exact(own_b,r0_b,"r1 differs from r0 on B");
      }
      if (mode) {
        for (auto *frame : {&a, &b}) {
          arm.bind(*frame);
          arm.execute(false, true);
          ck(hipStreamSynchronize(arm.stream), "staged oracle drain");
          exact(arm.snapshot(), frame == &a ? own[mode] : own_b,
                "independent staged oracle mismatch", arm_name(mode), frame->h[10]);
        }
      }
      if (!mode) {
        for (int i = 0; i < 5; ++i)
          need(own[0].f[i] == a.f[i + 3] && own_b.f[i] == b.f[i + 3],
               "HC5 control vs capture");
      }
      arm.bind(a);
      arm.run();
      exact(arm.snapshot(), own[mode], "own A/B/A differs");
      arm.alias_check(a, b, own[mode], own_b);
      arm.bind(a);
      arm.execute();
      ck(hipStreamSynchronize(arm.stream), "own eager drain");
      exact(arm.snapshot(), own[mode], "own eager/graph differs");
    }
    puts("{\"kind\":\"gate\",\"staged_exact_AB\":true,\"alias_ABA\":true,\"xn_and_q8\":true}");
    if (trace) trace_r0(*op[2], own[2]);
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
    fprintf(stderr, "hc_native_pair: %s\n", e.what());
    return 1;
  }
}
