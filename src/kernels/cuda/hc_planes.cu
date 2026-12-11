#include "strata/core/hc_planes.hpp"
#include <hip/hip_runtime.h>
#include "strata/kernels/q8_1_finite.hpp"
#include <atomic>
#include <cstdio>

namespace strata::core::hc_planes {
namespace {
constexpr int HC=4, N=2048, D=HC*N, LR=256;
// Adapted from hc_w8a16.cuh (2909a6f9, plain stripe).
// G32 weights, one activation scale per channel (Down/Inject)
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
  Bank down, inj, up;
  Act x, hidden;
  const float *r, *bo, *ip, *norm;
  float *out, *rs, *lo, *inject, *mixed;
  uint16_t *bf;
  _Float16 *fp16;
  bool apply;
  float eps;
};

// A nonfinite lane poisons the shared scale (below), not an integer
// conversion. Keep NaNs visible to the normal #879 logits guard.
__device__ void encode(Act a, int i, float v, float d) {
  float qf = d > 0 && isfinite(v) ? nearbyintf(v / d) : 0.f;
  int q = int(fmaxf(-32639.f, fminf(32639.f, qf)));
  int h = (q + 128 + 32768) / 256 - 128;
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

__global__ void hc_prepare(Native a) {
  int b = blockIdx.x, t = b / HC, j = threadIdx.x;
  bool apply = a.apply;
  float gain = apply ? (isfinite(a.ip[b]) ? 2.f / (1.f + __expf(-a.ip[b] * .25f)) : NAN) : 0.f;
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
    peak = isfinite(v[k]) ? fmaxf(peak, fabsf(v[k])) : INFINITY;
  }
  float s = reduce256<false>(ss);
  float rs = isfinite(s) ? rsqrtf(s / N + a.eps) : NAN;
  float max_x = reduce256<true>(peak) * rs;
  float d = isfinite(max_x) ? max_x / 32639.f : NAN;
  if (!j) {
    a.rs[b] = rs;
    a.x.scale[b] = d;
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    int i = b * N + j + 256 * k;
    float x = v[k] * rs;
    encode(a.x, stripe(i), x, d);
  }
}

template <int T, int Width, int Stride>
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

// Plain stripe from 2909a6f9: one CTA per row and T-token group. The
// Inject rows live in a separate bank. blockIdx.y is local to this launch.
template <int T> __global__ void hc_down_stripe(Native a) {
  using Global = const int __attribute__((address_space(1))) *;
  unsigned j = threadIdx.x, row = blockIdx.x, first = blockIdx.y * T;
  Bank bank = row < LR ? a.down : a.inj;
  unsigned local = row < LR ? row : row - LR;
  __shared__ float partial[T][HC];
  int l[T] = {}, h[T] = {};
#pragma unroll
  for (unsigned b = 0; b < 2; ++b) {
    unsigned offset = j * 4, half = b * 1024;
    Global weights = (Global)bank.codes + local * 2048 + half;
    asm("" : "+s"(weights));
    int w[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = weights[offset + k];
#pragma unroll
    for (int t = 0; t < T; ++t) {
      Global low = (Global)a.x.low + (first + t) * 2048 + half;
      Global high = (Global)a.x.high + (first + t) * 2048 + half;
      asm("" : "+s"(low), "+s"(high));
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        l[t] = __builtin_amdgcn_sdot4(w[k], low[offset+k], l[t], false);
        h[t] = __builtin_amdgcn_sdot4(w[k], high[offset+k], h[t], false);
      }
      // Compiler-only live-range boundary, not a hardware fence.
      asm volatile("" : "+v"(l[t]), "+v"(h[t]) : : "memory");
    }
  }
  float scale = float(bank.scales[local * 256 + j]);
#pragma unroll
  for (int t = 0; t < T; ++t) {
    float v = float(256 * h[t] + l[t]) * scale;
#pragma unroll
    for (int d = 32; d; d >>= 1) v += __shfl_xor(v, d, 64);
    if (!(j & 63)) partial[t][j/64] = v * a.x.scale[(first+t)*HC+j/64];
  }
  __syncthreads();
  if (!j) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      float *p = partial[t];
      float v = (p[0] + p[1]) + (p[2] + p[3]);
      if (row >= LR) a.inject[(first+t)*HC+local] = isfinite(v) ? v : NAN;
      else {
        v *= .25f;
        a.lo[(first+t)*LR+local] = v / (1.f + __expf(-v));
      }
    }
  }
}

__global__ void hc_hidden(Native a) {
  int t = blockIdx.x, i = t * LR + threadIdx.x;
  float v = a.lo[i];
  float peak = reduce256<true>(isfinite(v) ? fabsf(v) : INFINITY);
  float d = isfinite(peak) ? peak / 32639.f : NAN;
  if (!threadIdx.x)
    a.hidden.scale[t] = d;
  encode(a.hidden, i, v, d);
}

// Eight columns per CTA; four waves cover the four channels.
template <int T> __global__ void hc_up(Native a) {
  int j = threadIdx.x, c = j / 64, col = blockIdx.x * 8 + (j % 64) / 8,
      row = c * N + col;
  __shared__ float mix[T][HC][8];
  float s[T];
  const int base=blockIdx.y*T;
  project<T, 8, LR>(a.up, row * 8 + j % 8, a.hidden, base*(LR/32)+j%8, s);
  if (!(j & 7)) {
#pragma unroll
    for (int t = 0; t < T; ++t)
      mix[t][c][col % 8] =
          (a.out[(base+t)*D+row] * a.norm[row] * a.rs[(base+t)*HC+c]) / (1.f + __expf(-s[t] * a.hidden.scale[base+t]));
  }
  __syncthreads();
  if (j < T * 8) {
    int t = j / 8, k = j % 8;
    int i=(base+t)*N+blockIdx.x*8+k;
    float x =
        .25f * ((mix[t][0][k] + mix[t][1][k]) + (mix[t][2][k] + mix[t][3][k]));
    a.mixed[i]=x;
    if (a.bf) {
      unsigned u=__float_as_uint(x);
      a.bf[i]=(u+0x7fffu+((u>>16)&1u))>>16;
    }
    if (a.fp16) a.fp16[i]=_Float16(kernels::q8_1_finite(x));
  }
}

bool launched(std::string& err) {
  const auto status=hipPeekAtLastError();
  if (status==hipSuccess) return true;
  err=std::string("HC planes launch: ")+hipGetErrorString(status);
  return false;
}

template<int T>
bool run(Native a, int groups, hipStream_t stream, std::string& err) {
  hc_prepare<<<T*groups*HC,256,0,stream>>>(a);
  if (!launched(err)) return false;
  hc_down_stripe<T><<<dim3(LR+HC,groups),256,0,stream>>>(a);
  if (!launched(err)) return false;
  hc_hidden<<<T*groups,256,0,stream>>>(a);
  if (!launched(err)) return false;
  hc_up<T><<<dim3(N/8,groups),256,0,stream>>>(a);
  return launched(err);
}

Bank bank(const WeightRef& w) {
  const auto* p=static_cast<const int*>(w.hc_planes);
  return {p,reinterpret_cast<const _Float16*>(p+(w.ne0*w.ne1)/4)};
}
} // namespace

bool read(const kernels::FusedGrArgs& a, const WeightRef& down, const WeightRef& inject,
          const WeightRef& up, float* scratch, int rows, Site site, uint16_t* bf,
          uint16_t* fp16, void* stream, std::string& err) {
  if (mode()!=A16 || rows<1 || rows>(site==Site::Prompt ? 4096 : 8) ||
      !a.R || a.R_out!=a.R || !a.w_norm || !a.rs || !a.lo || !a.inject_out || !a.mixed ||
      !scratch || (a.apply && (!a.bo_prev || !a.inj_prev)) || (site==Site::Prompt && !bf) ||
      !down.hc_planes || !inject.hc_planes || !up.hc_planes ||
      down.ne0!=D || down.ne1!=LR || inject.ne0!=D || inject.ne1!=HC || up.ne0!=LR || up.ne1!=D) {
    err="HC planes: missing bank or invalid contiguous read"; return false;
  }
  auto cs=static_cast<hipStream_t>(stream);
  for (int first=0; first<rows;) {
    const auto [width,groups,count]=next_group(rows-first);
    // Reuse only after the prior group's Up on this stream. No allocation,
    // synchronization or lazy device lookup in verifier graph capture.
    static_assert(2*(D+LR)+(HC+1)*sizeof(float)<=D*sizeof(float));
    auto* p=reinterpret_cast<int8_t*>(scratch);
    auto* scales=reinterpret_cast<float*>(p+count*2*(D+LR));
    Native b{bank(down),bank(inject),bank(up),
      {p,p+count*D,scales}, {p+count*2*D,p+count*(2*D+LR),scales+count*HC},
      a.R+first*D,a.apply?a.bo_prev+first*N:nullptr,a.apply?a.inj_prev+first*HC:nullptr,a.w_norm,
      a.R_out+first*D,a.rs+first*HC,a.lo+first*LR,a.inject_out+first*HC,a.mixed+first*N,
      bf?bf+first*N:nullptr,reinterpret_cast<_Float16*>(fp16?fp16+first*N:nullptr),a.apply,a.eps};
    bool ok=width==4 ? run<4>(b,groups,cs,err) : width==3 ? run<3>(b,groups,cs,err) :
            width==2 ? run<2>(b,groups,cs,err) : run<1>(b,groups,cs,err);
    if (!ok) return false;
    static std::atomic<unsigned> seen{0};
    unsigned bit=1u<<(4*int(site)+width-1);
    if (!(seen.load()&bit) && !(seen.fetch_or(bit)&bit))
      std::fprintf(stderr,"HC_PLANES_LAUNCH down=stripe hidden=separate math=%s site=%s rows=%d T=%d groups=%d\n",identity(),
                   site==Site::Prompt?"prompt":site==Site::Verify?"verify":"scalar",rows,width,groups);
    first+=count;
  }
  return true;
}
} // namespace strata::core::hc_planes
