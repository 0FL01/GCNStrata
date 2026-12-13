// BF16 HC5 comparator. Adapted from the actual-frame harness at 201ba02a.
#include "../../src/kernels/cuda/fused_gr.cu"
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
const char *arm_name(int mode) {
  constexpr const char *names[] = {"FLOW3", "rolling96", "lds128"};
  return names[mode];
}
namespace k = strata::kernels;
template<int Rows> constexpr size_t shared_bytes() {
  return Rows == 128 ? (LR + 128)*sizeof(float) + 4*256*sizeof(uint4)
                     : 2*k::H_TILE*sizeof(float);
}
template<int Rows> void admit() {
  int count = 0;
  ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&count,
      k::gr_one_kernel<2,true,1,true,true,true,Rows>,256,shared_bytes<Rows>()), "occupancy");
  need(count >= 3, "require three resident CTAs/CU like FLOW3");
  printf("{\"kind\":\"admission\",\"rows\":%d,\"blocks_per_cu\":%d}\n", Rows, count);
}
template<int Rows> void launch(const k::GrMulti &m, hipStream_t stream) {
  constexpr int blocks = (k::ONE_ND + k::UPM_BLOCKS / 2) * 2;
  k::gr_one_kernel<2,true,1,true,true,true,Rows><<<blocks,256,shared_bytes<Rows>(),stream>>>(m);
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
struct HostWeights {
  std::vector<uint16_t> down, up, inject;
  HostWeights(Pack &p, const Frame &f) {
    const std::string stem = "blk." + std::to_string(f.h[4]) + "." +
                             (f.h[5] ? "hc_ffn_" : "hc_attn_");
    down = p.bf16(stem + "down.weight", D, LR);
    up = p.bf16(stem + "up.weight", LR, D);
    inject = p.bf16(stem + "inject.weight", D, HC);
  }
};
// Host indexing/tree witness, not a GPU oracle. Compare the canonical
// 32-lane reduction with the striped octets using the captured Down output.
void check_up(const Frame &f, const HostWeights &w) {
  std::array<float, 2 * D> reference{}, striped{};
  for (int tok = 0; tok < 2; ++tok) {
    auto chunk = [&](int row, int lane) {
      float sum = 0;
      for (int i = 8*lane; i < 8*lane + 8; ++i) {
        uint32_t bits = uint32_t(w.up[row*LR+i]) << 16;
        float value;
        std::memcpy(&value, &bits, 4);
        sum = std::fma(value, f.f[4][tok*LR+i], sum);
      }
      return sum;
    };
    auto reduce = [](float *x, int n) {
      for (int d = n/2; d; d /= 2)
        for (int i = 0; i < d; ++i) x[i] += x[i+d];
      return x[0];
    };
    for (int row = 0; row < D; ++row) {
      float dots[32];
      for (int i = 0; i < 32; ++i) dots[i] = chunk(row, i);
      reference[tok*D+row] = reduce(dots, 32);
    }
    for (int bx = 0; bx < N/32; ++bx)
      for (int grp = 0; grp < 32; ++grp)
        for (int r = 0; r < 4; ++r) {
          int row = (grp/16)*N + 32*bx + grp%16 + (r&1)*2*N + (r>>1)*16;
          float dots[8];
          for (int j = 0; j < 8; ++j) {
            float pair[2]{};
            for (int step = 0; step < 4; ++step) {
              int q = (step&1)*2 + (step>>1);
              float v = chunk(row, j + 8*q);
              if (step&1) pair[step/2] += v;
              else pair[step/2] = v;
            }
            dots[j] = pair[0] + pair[1];
          }
          int gate = 32*r + grp;
          int out = (gate%64)/16*N + 32*bx + (gate/64)*16 + gate%16;
          need(out == row, "gate layout");
          striped[tok*D+out] = reduce(dots, 8);
        }
  }
  need(!std::memcmp(reference.data(), striped.data(), reference.size()*4), "Up tree mismatch");
  printf("{\"kind\":\"cpu_up_exact\",\"rows\":%zu,\"fnv\":\"%016llx\"}\n",
         reference.size(), (unsigned long long)hash(reference.data(), reference.size()*4));
}
struct Weights {
  Buffer<uint16_t> d_down{size_t(LR) * D}, d_up{size_t(D) * LR},
      d_inject{size_t(HC) * D};
  explicit Weights(const HostWeights &w) {
    d_down.put(w.down.data(), w.down.size());
    d_up.put(w.up.data(), w.up.size());
    d_inject.put(w.inject.data(), w.inject.size());
  }
};
struct Snapshot {
  std::vector<float> xn;
  std::vector<unsigned char> q8;
  std::array<std::vector<float>, 5> f;
};
void exact(const Snapshot &a, const Snapshot &b, const char *why) {
  need(a.q8 == b.q8 && a.xn.size() == b.xn.size() &&
       !memcmp(a.xn.data(), b.xn.data(), a.xn.size()*4), why);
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
  void execute(bool alias = false) {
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
    if (!mode) k::launch_tile32(m, stream);
    else if (mode == 1) launch<96>(m, stream);
    else launch<128>(m, stream);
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
} // namespace

int main(int argc, char **argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  try {
    need(argc >= 5 && argc <= 7, "usage: hc_up_stripes PACK FRAME_A FRAME_B "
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
    HostWeights host(pack, a);
    check_up(a, host);
    check_up(b, host);
    if (std::getenv("HC_CPU_ONLY")) {
      puts("{\"kind\":\"closure\",\"status\":\"CPU_ONLY\"}");
      return 0;
    }
    need(std::getenv("HC_UP_GPU") && !strcmp(std::getenv("HC_UP_GPU"), "1"),
         "GPU execution requires explicit HC_UP_GPU=1");
    ck(hipSetDevice(dev), "HC device");
    hipDeviceProp_t prop{};
    ck(hipGetDeviceProperties(&prop,dev), "device properties");
    need(prop.warpSize == 64 && prop.multiProcessorCount == 60 &&
         !strncmp(prop.gcnArchName, "gfx906", 6), "require Vega20 60 CU");
    admit<0>(); admit<96>(); admit<128>();
    Weights weights(host);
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
    constexpr int arms = 3;
    Snapshot flow_b;
    std::array<std::unique_ptr<Op>, arms> op;
    std::array<Snapshot, arms> own;
    for (int mode = 0; mode < arms; ++mode) {
      op[mode] = std::make_unique<Op>(mode, t, repeats, weights, a);
      auto &arm = *op[mode];
      arm.run();
      own[mode] = arm.snapshot();
      arm.bind(b);
      arm.run();
      auto own_b = arm.snapshot();
      if (!mode) flow_b = own_b;
      else {
        exact(own[mode], own[0], "BF16 FLOW3 mismatch A");
        exact(own_b, flow_b, "BF16 FLOW3 mismatch B");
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
    puts("{\"kind\":\"gate\",\"flow3_exact_AB\":true,\"alias_ABA\":true,\"xn_and_q8\":true}");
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
    fprintf(stderr, "hc_up_stripes: %s\n", e.what());
    return 1;
  }
}
