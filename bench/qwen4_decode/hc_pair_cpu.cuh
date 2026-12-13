// CPU-only fixture and integer arithmetic preflight. Use captured RMS/residual
// (not a claim that host exp matches gfx906). Never call HIP in this path.
void cpu_check(const Frame& f, Pack& pack, const Source& w, int mode) {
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
  auto project = [](bool comp, const Original& bank, const float* x, int rows, int channels, int width) {
    int lanes = width / 32;
    std::vector<int> q(width * channels);
    float d[HC] = {};
    for (int c = 0; c < channels; ++c) {
      for (int i = 0; i < width; ++i) {
        need(std::isfinite(x[c*width+i]), "nonfinite plane input");
        d[c] = std::max(d[c], fabsf(x[c*width+i]));
      }
      d[c] /= 32639.f;
      for (int i = c*width; i < (c+1)*width; ++i)
        q[i] = d[c] ? std::clamp(int(nearbyintf(x[i]/d[c])), -32639, 32639) : 0;
    }
    std::vector<float> out(rows);
    int changed_pairs = 0, changed_up = 0;
    for (int r = 0; r < rows; ++r) {
      float v[64] = {}, raw[4] = {};
      for (int c = 0; c < channels; ++c) {
        for (int lane = 0; lane < lanes; ++lane) {
          int g = (r*channels+c)*lanes + lane, exact = 0, hi = 0, lo = 0, corr = 0, packed = 0;
          for (int j = 0; j < 32; ++j) {
            int a = q[c*width+32*lane+j], b = bank.codes[32*g+j];
            int h = (a + 32896)/256 - 128;
            if (comp) {
              corr += h*bank.nibble(32*g+j);
              uint8_t r = bank.residual[16*g+j%16];
              packed += h*int8_t((j < 16 ? r << 4 : r) & 0xf0);
            }
            exact += a*b;
            hi += h*b;
            lo += int(int8_t(a-h*256))*b;
          }
          need(exact == 256*hi+lo, "scalar vs plane dot");
          if (channels == 1 && lane < 4) raw[lane] = float(exact);
          float z = float(exact)*float(bank.scales[g]);
          if (comp) {
            need(packed == 16*corr, "signed nibble vs byte plane");
            z = std::fma(float(corr), float(bank.correction[g])/16.f, z);
          }
          v[lane] = channels == 1 ? z : std::fma(z, d[c], v[lane]);
        }
      }
      if (!comp && channels == 1) {
        // Reproduce the failed oracle's split rounding on the same host
        // activations, then use the R19 fused low lane for the actual result.
        float split = ((v[0]+v[4]) + (v[2]+v[6])) + ((v[1]+v[5]) + (v[3]+v[7]));
        for (int j = 0; j < 4; ++j) {
          float fused = std::fma(raw[j], float(bank.scales[8*r+j]), v[j+4]);
          changed_pairs += fused != v[j]+v[j+4];
          v[j] = fused;
        }
        float fused = (v[0]+v[2]) + (v[1]+v[3]);
        changed_up += split*d[0] != fused*d[0];
      }
      for (int k = !comp && channels == 1 ? 2 : lanes/2; k; k >>= 1)
        for (int j = 0; j < k; ++j) v[j] += v[j+k];
      out[r] = channels == 1 ? v[0]*d[0] : v[0];
      need(std::isfinite(out[r]), "finite own reference");
    }
    if (!comp && channels == 1)
      printf("{\"kind\":\"cpu_up_contraction\",\"changed_pairs\":%d,\"changed_up\":%d}\n",
             changed_pairs, changed_up);
    return out;
  };
  Snapshot got, flow;
  for (int i = 0; i < 5; ++i) got.f[i] = flow.f[i] = f.f[i+3];
  const char* arm = arm_name(mode);
  for (int t = 0; t < 2; ++t) {
    float x[D], mixed[N] = {};
    for (int i = 0; i < D; ++i)
      x[i] = f.f[3][t*D+i] * f.f[8][i] * f.f[5][t*HC+i/N];
    auto lo = project(correct_down(mode), w.down, x, LR+HC, HC, N);
    for (int i = 0; i < LR; ++i) {
      float z = lo[i]*.25f;
      lo[i] = z/(1.f+expf(-z));
    }
    std::copy_n(lo.data(),LR,got.f[1].data()+t*LR);
    std::copy_n(lo.data()+LR,HC,got.f[3].data()+t*HC);
    auto up = project(correct_up(mode), w.up, lo.data(), D, 1, LR);
    for (int i = 0; i < D; ++i) mixed[i%N] += x[i]*(1.f/(1.f+expf(-up[i])));
    for (auto& v : mixed) {
      v *= .25f;
      need(std::isfinite(v), "nonfinite CPU mix");
    }
    std::copy_n(mixed,N,got.f[4].data()+t*N);
    // Host diagnostic, not native Q8 byte parity. Report sensitivity to the
    // actual consumer's G32 rounding boundaries relative to captured FLOW3.
    int changed = 0;
    float sm = 0, peak = 0;
    double delta = 0, norm = 0;
    for (int i = 0; i < N; i += 32) {
      const float* base = f.f[7].data() + t*N + i;
      float a = 0, b = 0, z = 0;
      for (int j = 0; j < 32; ++j) {
        a = std::max(a,fabsf(base[j]));
        b = std::max(b,fabsf(mixed[i+j]));
        z += mixed[i+j];
        double e = double(mixed[i+j])-base[j];
        delta += e*e;
        norm += double(base[j])*base[j];
      }
      peak = std::max(peak,b);
      sm = std::max(sm,fabsf(z));
      auto code = [](float x,float p) {
        return p == 0 ? 0.f : std::clamp(roundf(x/std::min(p/127.f,65504.f)), -127.f,127.f);
      };
      for (int j = 0; j < 32; ++j) changed += code(base[j],a) != code(mixed[i+j],b);
    }
    printf("{\"kind\":\"cpu_sensitivity\",\"arm\":\"%s\",\"changed_qs\":%d,\"peak\":%.9g,"
           "\"max_abs_sum\":%.9g,\"rel_vs_flow3\":%.9g}\n",arm,changed,peak,sm,
           sqrt(delta/std::max(norm,1e-30)));
    printf("{\"kind\":\"cpu_planes_checked\",\"arm\":\"%s\",\"row\":%d,\"mixed_fnv\":\"%016llx\"}\n",
           arm,t,(unsigned long long)hash(mixed,sizeof mixed));
  }
  auto label = std::string("cpu_") + arm + "_vs_FLOW3";
  errors(got, flow, f, label.c_str(), true);
}
