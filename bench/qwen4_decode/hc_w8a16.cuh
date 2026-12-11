// Probe-only G32 weights, one activation scale per channel (Down/Inject)
// or token (Up). Fixed wave64 reductions. No cross-CTA polling.
struct Bank {
  const int *codes;
  const _Float16 *scales;
};
struct Act {
  int8_t *low, *high;
  float *scale;
};
struct Native {
  Bank down, up;
  Act x, hidden;
  const float *r, *bo, *ip, *norm;
  float *out, *rs, *xn, *lo, *inject, *mixed;
  unsigned mask;
  float eps;
};

// Invalid arithmetic poisons the scale so the finite-output check fails.
template <bool Wide> __device__ void encode(Act a, int i, float v, float d) {
  constexpr int limit = Wide ? 32639 : 127;
  int q = d > 0 && isfinite(v) ? int(nearbyintf(v / d)) : 0;
  q = max(-limit, min(limit, q));
  int h = Wide ? ((q + 128 + 32768) / 256 - 128) : 0;
  if constexpr (Wide)
    a.high[i] = int8_t(h);
  a.low[i] = int8_t(q - 256 * h);
}

// All 256 lanes participate; only lane 0 of each wave publishes.
template <bool Max> __device__ float reduce256(float x) {
  __shared__ float part[4];
#pragma unroll
  for (int d = 32; d; d >>= 1) {
    float y = __shfl_xor(x, d, 64);
    x = Max ? fmaxf(x, y) : x + y;
  }
  if (!(threadIdx.x & 63))
    part[threadIdx.x >> 6] = x;
  __syncthreads();
  return Max ? fmaxf(fmaxf(part[0], part[1]), fmaxf(part[2], part[3]))
             : (part[0] + part[1]) + (part[2] + part[3]);
}

template <bool Wide, bool Striped = false>
__global__ void hc_prepare(Native a) {
  int b = blockIdx.x, t = b / HC, j = threadIdx.x;
  bool apply = (a.mask >> t) & 1;
  float gain = apply ? 2.f / (1.f + __expf(-a.ip[b] * .25f)) : 0.f;
  float v[8], ss = 0, peak = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    int col = j + 256 * k, i = b * N + col;
    float r = a.r[i];
    if (apply)
      r = fmaf(gain, a.bo[t * N + col], r);
    a.out[i] = r;
    ss = fmaf(r, r, ss);
    v[k] = r * a.norm[i % D];
    peak = fmaxf(peak, fabsf(v[k]));
  }
  float s = reduce256<false>(ss);
  float rs = isfinite(s) ? rsqrtf(s / N + a.eps) : NAN;
  float d = reduce256<true>(peak) * rs / (Wide ? 32639.f : 127.f);
  if (!j) {
    a.rs[b] = rs;
    a.x.scale[b] = d;
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    int i = b * N + j + 256 * k;
    float x = v[k] * rs;
    a.xn[i] = x;
    // [token][G32 half][group][byte] matches the offline bank. Only
    // the store address changes; RMS and max reductions are identical.
    int at = Striped ? t * D + ((i >> 4) & 1) * (D / 2) + ((i % D) >> 5) * 16 +
                           (i & 15)
                     : i;
    encode<Wide>(a.x, at, x, d);
  }
}

template <int T, bool Wide, int Width, int Stride>
__device__ __forceinline__ void project(Bank bank, int g, Act a, int group,
                                        float (&s)[T]) {
  int w[8];
#pragma unroll
  for (int k = 0; k < 8; ++k)
    w[k] = bank.codes[g * 8 + k];
  float scale = float(bank.scales[g]);
#pragma unroll
  for (int t = 0; t < T; ++t) {
    int i = (group + t * (Stride / 32)) * 8;
    int h = 0, l = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      l = __builtin_amdgcn_sdot4(
          w[k], reinterpret_cast<const int *>(a.low)[i + k], l, false);
      if constexpr (Wide)
        h = __builtin_amdgcn_sdot4(
            w[k], reinterpret_cast<const int *>(a.high)[i + k], h, false);
    }
    float v = float(256 * h + l) * scale;
#pragma unroll
    for (int d = Width / 2; d; d >>= 1)
      v += __shfl_xor(v, d, Width);
    s[t] = v;
  }
}

// 260 rows including Inject. One wave per channel, weights shared across T.
template <int T, bool Wide> __global__ void hc_down(Native a) {
  int j = threadIdx.x, row = blockIdx.x;
  __shared__ float partial[T][HC];
  float s[T];
  project<T, Wide, 64, D>(a.down, row * 256 + j, a.x, j, s);
  if (!(j & 63)) {
#pragma unroll
    for (int t = 0; t < T; ++t)
      partial[t][j / 64] = s[t] * a.x.scale[t * HC + j / 64];
  }
  __syncthreads();
  if (j < T) {
    float *p = partial[j];
    float v = (p[0] + p[1]) + (p[2] + p[3]);
    if (row >= LR)
      a.inject[j * HC + row - LR] = v;
    else {
      v *= .25f;
      a.lo[j * LR + row] = v / (1.f + __expf(-v));
    }
  }
}

template <bool Wide> __global__ void hc_hidden(Native a) {
  int t = blockIdx.x, i = t * LR + threadIdx.x;
  float v = a.lo[i];
  float peak = reduce256<true>(isfinite(v) ? fabsf(v) : INFINITY);
  float d = peak / (Wide ? 32639.f : 127.f);
  if (!threadIdx.x)
    a.hidden.scale[t] = d;
  encode<Wide>(a.hidden, i, v, d);
}

// Split by token, not by K. Adjacent CTAs share the same weight row via
// cache. Pay T times the issued weight reads, but never hold multiple tokens.
template <int T> __global__ void hc_single(Native a) {
  int t = blockIdx.x % T, row = blockIdx.x / T, j = threadIdx.x;
  float s[1];
  project<1, true, 64, D>(a.down, row * 256 + j, a.x, j + t * 256, s);
  __shared__ float p[HC];
  if (!(j & 63))
    p[j / 64] = s[0] * a.x.scale[t * HC + j / 64];
  __syncthreads();
  if (!j) {
    float v = (p[0] + p[1]) + (p[2] + p[3]);
    if (row >= LR)
      a.inject[t * HC + row - LR] = v;
    else {
      v *= .25f;
      a.lo[t * LR + row] = v / (1.f + __expf(-v));
    }
  }
}

// One release per LR row after lane zero wrote *all* tokens. The final
// arrival acquires the release sequence and hands visibility to the CTA via
// a block barrier. No wait on an unscheduled producer. Inject is independent.
template <int T>
__device__ __forceinline__ void last_pack(Native a, unsigned *counter) {
  __shared__ int last;
  if (!threadIdx.x) {
    last = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL,
                                  __HIP_MEMORY_SCOPE_AGENT) == LR - 1;
    if (last)
      __hip_atomic_store(counter, 0u, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_AGENT);
  }
  __syncthreads();
  if (!last)
    return;
#pragma unroll
  for (int t = 0; t < T; ++t) {
    int i = t * LR + threadIdx.x;
    float v = reinterpret_cast<volatile float *>(a.lo)[i];
    float peak = reduce256<true>(isfinite(v) ? fabsf(v) : INFINITY);
    float d = peak / 32639.f;
    if (!threadIdx.x)
      a.hidden.scale[t] = d;
    encode<true>(a.hidden, i, v, d);
    // reduce256 reuses four LDS slots. Don't let an early wave overwrite.
    if (t + 1 < T)
      __syncthreads();
  }
}

// Work on 16 contiguous bytes at a time; each wave reads a dense 1 KiB
// from each striped bank. Keep the two integer accumulators independent,
// combining only after both halves. A pair of rows reuses every X load.
template <int T, int Rows, bool Striped, bool Last>
__global__ void hc_tile(Native a, unsigned *counter) {
  static_assert(!Last || Rows == 1);
  // All three code buffers come from hipMalloc. Preserve global AS through
  // the scalar-base constraint, otherwise clang falls back to FLAT loads.
  using Global = const int __attribute__((address_space(1))) *;
  unsigned j = threadIdx.x, base = blockIdx.x * Rows;
  __shared__ float partial[Rows][T][HC];
  int l[Rows][T] = {}, h[Rows][T] = {};
#pragma unroll
  for (unsigned b = 0; b < 2; ++b) {
    unsigned offset = Striped ? j * 4 : j * 8;
    unsigned half = Striped ? b * 1024 : b * 4;
    int w[Rows][4];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      Global weights = (Global)a.down.codes + (base + r) * 2048 + half;
      asm("" : "+s"(weights));
#pragma unroll
      for (int k = 0; k < 4; ++k)
        w[r][k] = weights[offset + k];
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
      // Keep uniform per-plane bases scalar. Only the lane offset needs a
      // VGPR, not six pairs of 64-bit addresses live across the DOTs.
      Global low = (Global)a.x.low + t * 2048 + half;
      Global high = (Global)a.x.high + t * 2048 + half;
      asm("" : "+s"(low), "+s"(high));
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        int x = low[offset + k];
        int y = high[offset + k];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          l[r][t] = __builtin_amdgcn_sdot4(w[r][k], x, l[r][t], false);
          h[r][t] = __builtin_amdgcn_sdot4(w[r][k], y, h[r][t], false);
        }
      }
      // A compiler-only boundary: finish the current token's 16-byte
      // planes before fetching the next. No hardware wait or fence.
#pragma unroll
      for (int r = 0; r < Rows; ++r)
        asm volatile("" : "+v"(l[r][t]), "+v"(h[r][t]) : : "memory");
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    float scale = float(a.down.scales[(base + r) * 256 + j]);
#pragma unroll
    for (int t = 0; t < T; ++t) {
      float v = float(256 * h[r][t] + l[r][t]) * scale;
#pragma unroll
      for (int d = 32; d; d >>= 1)
        v += __shfl_xor(v, d, 64);
      if (!(j & 63))
        partial[r][t][j / 64] = v * a.x.scale[t * HC + j / 64];
    }
  }
  __syncthreads();
  if (!j) {
#pragma unroll
    for (int r = 0; r < Rows; ++r)
#pragma unroll
      for (int t = 0; t < T; ++t) {
        float *p = partial[r][t];
        float v = (p[0] + p[1]) + (p[2] + p[3]);
        if (base + r >= LR)
          a.inject[t * HC + base + r - LR] = v;
        else {
          v *= .25f;
          a.lo[t * LR + base + r] = v / (1.f + __expf(-v));
        }
      }
  }
  if constexpr (Last)
    if (base < LR)
      last_pack<T>(a, counter);
}

// Eight columns per CTA; four waves cover the four channels.
template <int T, bool Wide> __global__ void hc_up(Native a) {
  int j = threadIdx.x, c = j / 64, col = blockIdx.x * 8 + (j % 64) / 8,
      row = c * N + col;
  __shared__ float mix[T][HC][8];
  float s[T];
  project<T, Wide, 8, LR>(a.up, row * 8 + j % 8, a.hidden, j % 8, s);
  if (!(j & 7)) {
#pragma unroll
    for (int t = 0; t < T; ++t)
      mix[t][c][col % 8] =
          a.xn[t * D + row] / (1.f + __expf(-s[t] * a.hidden.scale[t]));
  }
  __syncthreads();
  if (j < T * 8) {
    int t = j / 8, k = j % 8;
    a.mixed[t * N + blockIdx.x * 8 + k] =
        .25f * ((mix[t][0][k] + mix[t][1][k]) + (mix[t][2][k] + mix[t][3][k]));
  }
}

template <int T, bool Down, bool Up>
void launch_native(Native a, hipStream_t stream) {
  hc_prepare<Down><<<T * HC, 256, 0, stream>>>(a);
  hc_down<T, Down><<<LR + HC, 256, 0, stream>>>(a);
  hc_hidden<Up><<<T, 256, 0, stream>>>(a);
  hc_up<T, Up><<<N / 8, 256, 0, stream>>>(a);
}

template <int T, int Mode>
void launch_r1(Native a, unsigned *counter, hipStream_t stream) {
  constexpr bool striped = Mode >= 5;
  constexpr bool last = Mode == 7;
  constexpr int rows = Mode == 6 ? 2 : 1;
  hc_prepare<true, striped><<<T * HC, 256, 0, stream>>>(a);
  if constexpr (Mode == 3)
    hc_single<T><<<(LR + HC) * T, 256, 0, stream>>>(a);
  else
    hc_tile<T, rows, striped, last>
        <<<(LR + HC) / rows, 256, 0, stream>>>(a, counter);
  if constexpr (!last)
    hc_hidden<true><<<T, 256, 0, stream>>>(a);
  hc_up<T, true><<<N / 8, 256, 0, stream>>>(a);
}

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
