// CPU-only fixture and integer arithmetic preflight. Use captured RMS/residual
// (not a claim that host exp matches gfx906). Never call HIP in this path.
void cpu_check(const Frame& f, Pack& pack, const Source& w) {
  const std::string stem = "blk." + std::to_string(f.h[4]) +
                           (f.h[5] ? ".hc_ffn_" : ".hc_attn_");
  auto compare = [&](const char* name, const Original& bank, int k, int m, int offset) {
    auto words = pack.bf16(stem + name + ".weight", k, m);
    for (int i = 0; i < k*m; ++i) {
      int j = offset + i;
      float x = float(bank.codes[j]) * float(bank.scales[j/32]);
      need(strata::kernels::bf16_from_f32(x) == words[i], "Swift pack vs GGUF");
    }
  };
  compare("down", w.down, D, LR, 0);
  compare("inject", w.down, D, HC, LR*D);
  compare("up", w.up, LR, D, 0);
  for (int q = -32639; q <= 32639; ++q) {
    int h = (q + 32896) / 256 - 128, l = q - h * 256;
    need(h >= -128 && h <= 127 && l >= -128 && l <= 127 && 256*h+l == q, "planes");
  }
  auto project = [](const Original& bank, const float* x, int rows, int channels, int width) {
    int lanes = width / 32;
    std::vector<int> q(width * channels);
    float d[HC] = {};
    for (int c = 0; c < channels; ++c) {
      for (int i = 0; i < width; ++i) d[c] = std::max(d[c], fabsf(x[c*width+i]));
      d[c] /= 32639.f;
      for (int i = c*width; i < (c+1)*width; ++i)
        q[i] = d[c] ? int(nearbyintf(x[i]/d[c])) : 0;
    }
    std::vector<float> out(rows);
    for (int r = 0; r < rows; ++r) {
      float v[64] = {};
      for (int c = 0; c < channels; ++c) {
        for (int lane = 0; lane < lanes; ++lane) {
          int g = (r*channels+c)*lanes + lane, exact = 0, hi = 0, lo = 0;
          for (int j = 0; j < 32; ++j) {
            int a = q[c*width+32*lane+j], b = bank.codes[32*g+j];
            int h = (a + 32896)/256 - 128;
            exact += a*b;
            hi += h*b;
            lo += int(int8_t(a-h*256))*b;
          }
          need(exact == 256*hi+lo, "scalar vs plane dot");
          float z = float(exact)*float(bank.scales[g]);
          v[lane] = channels == 1 ? z : std::fma(z, d[c], v[lane]);
        }
      }
      for (int k = lanes/2; k; k >>= 1)
        for (int j = 0; j < k; ++j) v[j] += v[j+k];
      out[r] = channels == 1 ? v[0]*d[0] : v[0];
      need(std::isfinite(out[r]), "finite own reference");
    }
    return out;
  };
  for (int t = 0; t < 2; ++t) {
    float x[D], mixed[N] = {};
    for (int i = 0; i < D; ++i)
      x[i] = f.f[3][t*D+i] * f.f[8][i] * f.f[5][t*HC+i/N];
    auto lo = project(w.down, x, LR+HC, HC, N);
    for (int i = 0; i < LR; ++i) {
      float z = lo[i]*.25f;
      lo[i] = z/(1.f+expf(-z));
    }
    auto up = project(w.up, lo.data(), D, 1, LR);
    for (int i = 0; i < D; ++i) mixed[i%N] += x[i]*(1.f/(1.f+expf(-up[i])));
    for (auto& v : mixed) v *= .25f;
    printf("{\"kind\":\"cpu_planes_checked\",\"row\":%d,\"mixed_fnv\":\"%016llx\"}\n",
           t,(unsigned long long)hash(mixed,sizeof mixed));
  }
}
