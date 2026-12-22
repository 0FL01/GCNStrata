#pragma once

// Included inside namespace nemo. MTP has a single residual stream, not the
// target's three wide streams. Each cache row pairs hidden[t-1] with embed[t].
namespace mtp_detail {
__device__ __forceinline__ void rms(const float* x, const float* gain, float* out,
                                    float* sums, float* residual = nullptr) {
    const int tid = threadIdx.x;
    float a[width/256], ss = 0;
#pragma unroll
    for (int j = 0; j < width/256; ++j) {
        const int i = j*256 + tid;
        a[j] = x[i];
        if (residual) {
            a[j] += residual[i];
            residual[i] = a[j];
        }
        ss += a[j]*a[j];
    }
    for (int d = 32; d; d >>= 1) ss += __shfl_down(ss, d, 64);
    if (!(tid%64)) sums[tid/64] = ss;
    __syncthreads();
    const float inv = rsqrtf((sums[0]+sums[1]+sums[2]+sums[3])/width + 1e-5f);
#pragma unroll
    for (int j = 0; j < width/256; ++j) {
        const int i = j*256 + tid;
        out[i] = a[j]*inv*gain[i];
    }
}

__global__ void pair_norm(const float* embed, const float* hidden, const float* eg,
                          const float* hg, float* cat) {
    __shared__ float sums[4];
    const int row = blockIdx.x/2;
    const bool h = blockIdx.x%2;
    rms((h ? hidden : embed) + row*width, h ? hg : eg, cat + blockIdx.x*width, sums);
}

__global__ void row_norm(const float* x, const float* gain, float* out, float* residual) {
    __shared__ float sums[4];
    const int off = blockIdx.x*width;
    rms(x + off, gain, out + off, sums, residual ? residual + off : nullptr);
}

__global__ void __launch_bounds__(768)
pair_norm_d13_768(const float* __restrict__ embed, const float* __restrict__ hidden,
                  const float* __restrict__ eg, const float* __restrict__ hg, float* __restrict__ cat) {
    using wide_d13::Quad;
    __shared__ float sa[12][4][64];
    __shared__ float shared_inv;
    const bool h = blockIdx.x == 1;
    const int t = threadIdx.x, j = t >> 6, lane = t & 63;
    const Quad a = reinterpret_cast<const Quad*>(h ? hidden : embed)[t];
    __builtin_amdgcn_sched_barrier(0);
    const Quad g = reinterpret_cast<const Quad*>(h ? hg : eg)[t];
    __builtin_amdgcn_sched_barrier(0);
    sa[j][0][lane] = a[0]; sa[j][1][lane] = a[1]; sa[j][2][lane] = a[2]; sa[j][3][lane] = a[3];
    __syncthreads();
    if (t < 64) {
        const float inv = wide_d13::quad_reduce_inv_from([&](int jj, int c) { return sa[jj][c][lane]; });
        if (!lane) shared_inv = inv;
    }
    __syncthreads();
    reinterpret_cast<Quad*>(cat + blockIdx.x * width)[t] = wide_d13::scale4(a, shared_inv, g);
}

__global__ void __launch_bounds__(768)
dual_row_norm_d13_768(const float* __restrict__ x, const float* __restrict__ g0, float* __restrict__ out0,
                      const float* __restrict__ g1, float* __restrict__ out1) {
    using wide_d13::Quad;
    __shared__ float sa[12][4][64];
    __shared__ float shared_inv;
    const int t = threadIdx.x, j = t >> 6, lane = t & 63;
    const Quad a = reinterpret_cast<const Quad*>(x)[t];
    __builtin_amdgcn_sched_barrier(0);
    const Quad lg0 = reinterpret_cast<const Quad*>(g0)[t];
    const Quad lg1 = reinterpret_cast<const Quad*>(g1)[t];
    __builtin_amdgcn_sched_barrier(0);
    sa[j][0][lane] = a[0]; sa[j][1][lane] = a[1]; sa[j][2][lane] = a[2]; sa[j][3][lane] = a[3];
    __syncthreads();
    if (t < 64) {
        const float inv = wide_d13::quad_reduce_inv_from([&](int jj, int c) { return sa[jj][c][lane]; });
        if (!lane) shared_inv = inv;
    }
    __syncthreads();
    const float inv = shared_inv;
    reinterpret_cast<Quad*>(out0)[t] = wide_d13::scale4(a, inv, lg0);
    reinterpret_cast<Quad*>(out1)[t] = wide_d13::scale4(a, inv, lg1);
}

template<bool HasResidual>
__global__ void __launch_bounds__(768)
row_norm_d13_768(const float* __restrict__ x, const float* __restrict__ gain,
                 float* __restrict__ out, float* __restrict__ residual) {
    using wide_d13::Quad;
    __shared__ float sa[12][4][64];
    __shared__ float shared_inv;
    const int t = threadIdx.x, j = t >> 6, lane = t & 63;
    Quad a = reinterpret_cast<const Quad*>(x)[t];
    [[maybe_unused]] Quad res = {};
    if constexpr (HasResidual) res = reinterpret_cast<const Quad*>(residual)[t];
    else (void)residual;
    __builtin_amdgcn_sched_barrier(0);
    const Quad g = reinterpret_cast<const Quad*>(gain)[t];
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (HasResidual) {
        a = a + res;
        reinterpret_cast<Quad*>(residual)[t] = a;
    }
    sa[j][0][lane] = a[0]; sa[j][1][lane] = a[1]; sa[j][2][lane] = a[2]; sa[j][3][lane] = a[3];
    __syncthreads();
    if (t < 64) {
        const float inv = wide_d13::quad_reduce_inv_from([&](int jj, int c) { return sa[jj][c][lane]; });
        if (!lane) shared_inv = inv;
    }
    __syncthreads();
    reinterpret_cast<Quad*>(out)[t] = wide_d13::scale4(a, shared_inv, g);
}

__global__ void __launch_bounds__(256)
pair_norm_d13_256(const float* __restrict__ embed, const float* __restrict__ hidden,
                  const float* __restrict__ eg, const float* __restrict__ hg, float* __restrict__ cat) {
    __shared__ float sums[4];
    const bool h = blockIdx.x == 1;
    const float* src = h ? hidden : embed;
    const float* gp = h ? hg : eg;
    float* dst = cat + blockIdx.x * width;
    const int tid = threadIdx.x;
    float a[12], lg[12];
#pragma unroll
    for (int j = 0; j < 12; ++j) a[j] = src[j * 256 + tid];
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int j = 0; j < 12; ++j) lg[j] = gp[j * 256 + tid];
    __builtin_amdgcn_sched_barrier(0);
    float ss = 0;
#pragma unroll
    for (int j = 0; j < 12; ++j) ss += a[j] * a[j];
    ss = wide_d13::d13_wave_sum(ss);
    if (!(tid & 63)) sums[tid >> 6] = ss;
    __syncthreads();
    const float inv = rsqrtf((sums[0] + sums[1] + sums[2] + sums[3]) / width + 1e-5f);
#pragma unroll
    for (int j = 0; j < 12; ++j) dst[j * 256 + tid] = a[j] * inv * lg[j];
}

__global__ void __launch_bounds__(256)
dual_row_norm_d13_256(const float* __restrict__ x, const float* __restrict__ g0, float* __restrict__ out0,
                      const float* __restrict__ g1, float* __restrict__ out1) {
    __shared__ float sums[4];
    const int tid = threadIdx.x;
    float a[12], lg0[12], lg1[12];
#pragma unroll
    for (int j = 0; j < 12; ++j) a[j] = x[j * 256 + tid];
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = j * 256 + tid;
        lg0[j] = g0[i];
        lg1[j] = g1[i];
    }
    __builtin_amdgcn_sched_barrier(0);
    float ss = 0;
#pragma unroll
    for (int j = 0; j < 12; ++j) ss += a[j] * a[j];
    ss = wide_d13::d13_wave_sum(ss);
    if (!(tid & 63)) sums[tid >> 6] = ss;
    __syncthreads();
    const float inv = rsqrtf((sums[0] + sums[1] + sums[2] + sums[3]) / width + 1e-5f);
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = j * 256 + tid;
        out0[i] = a[j] * inv * lg0[j];
        out1[i] = a[j] * inv * lg1[j];
    }
}

template<bool HasResidual>
__global__ void __launch_bounds__(256)
row_norm_d13_256(const float* __restrict__ x, const float* __restrict__ gain,
                 float* __restrict__ out, float* __restrict__ residual) {
    __shared__ float sums[4];
    const int tid = threadIdx.x;
    float a[12], lg[12];
    [[maybe_unused]] float lr[HasResidual ? 12 : 1];
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = j * 256 + tid;
        a[j] = x[i];
        if constexpr (HasResidual) lr[j] = residual[i];
    }
    if constexpr (!HasResidual) (void)residual;
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int j = 0; j < 12; ++j) lg[j] = gain[j * 256 + tid];
    __builtin_amdgcn_sched_barrier(0);
    float ss = 0;
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        if constexpr (HasResidual) {
            a[j] += lr[j];
            residual[j * 256 + tid] = a[j];
        }
        ss += a[j] * a[j];
    }
    ss = wide_d13::d13_wave_sum(ss);
    if (!(tid & 63)) sums[tid >> 6] = ss;
    __syncthreads();
    const float inv = rsqrtf((sums[0] + sums[1] + sums[2] + sums[3]) / width + 1e-5f);
#pragma unroll
    for (int j = 0; j < 12; ++j) out[j * 256 + tid] = a[j] * inv * lg[j];
}
} // namespace mtp_detail

struct MTP {
    DSA dsa;
    MoE moe;
    const void *proj;
    const float *eg, *hg, *attn_gain, *sc_gain, *ffn_gain, *head_gain;
    float *cat, *r, *x, *shortcut, *y, *work;

    explicit MTP(Layer& l) : dsa(l), moe(l) {
        // hidden is exactly the target LM-head input, after output_norm.
        proj = l.get("eh_proj.weight");
        eg = l.f32("enorm.weight");
        hg = l.f32("hnorm.weight");
        attn_gain = l.f32("attn_norm.weight");
        sc_gain = l.f32("moe_sc_norm.weight");
        ffn_gain = l.f32("ffn_norm.weight");
        head_gain = l.f32("shared_head_norm.weight");
        cat = l.alloc(2*width);
        r = l.alloc(width);
        x = l.alloc(width);
        shortcut = l.alloc(width);
        y = l.alloc(width);
        work = l.workspace(tile_rows*3*width);
    }

    size_t single_calls=0;
    void step(const float* hidden, const float* embed, int pos, bool predict, hipStream_t s) {
        using namespace mtp_detail;
        if (const int mode = d13_residual(); mode > 0) {
            ++single_calls;
            const bool use768 = mode <= 2;
            if (use768) pair_norm_d13_768<<<2, 768, 0, s>>>(embed, hidden, eg, hg, cat);
            else pair_norm_d13_256<<<2, 256, 0, s>>>(embed, hidden, eg, hg, cat);
            q8(proj, cat, r, 2*width, width, s);
            if (!predict) {
                if (use768) row_norm_d13_768<false><<<1, 768, 0, s>>>(r, attn_gain, x, nullptr);
                else row_norm_d13_256<false><<<1, 256, 0, s>>>(r, attn_gain, x, nullptr);
                return dsa.append(x, pos, s);
            }
            if (use768) dual_row_norm_d13_768<<<1, 768, 0, s>>>(r, attn_gain, x, sc_gain, shortcut);
            else dual_row_norm_d13_256<<<1, 256, 0, s>>>(r, attn_gain, x, sc_gain, shortcut);
            dsa.run(x, y, pos, s);
            if (use768) row_norm_d13_768<true><<<1, 768, 0, s>>>(y, ffn_gain, x, r);
            else row_norm_d13_256<true><<<1, 256, 0, s>>>(y, ffn_gain, x, r);
            moe.run(shortcut, x, y, s);
            if (use768) row_norm_d13_768<true><<<1, 768, 0, s>>>(y, head_gain, x, r);
            else row_norm_d13_256<true><<<1, 256, 0, s>>>(y, head_gain, x, r);
            return;
        }
        pair_norm<<<2,256,0,s>>>(embed, hidden, eg, hg, cat);
        q8(proj, cat, r, 2*width, width, s);
        row_norm<<<1,256,0,s>>>(r, attn_gain, x, nullptr);
        if (!predict) return dsa.append(x, pos, s);

        // Router and latent experts see the pre-attention shortcut; only the
        // shared expert sees the post-attention FFN input.
        row_norm<<<1,256,0,s>>>(r, sc_gain, shortcut, nullptr);
        dsa.run(x, y, pos, s);
        row_norm<<<1,256,0,s>>>(y, ffn_gain, x, r);
        moe.run(shortcut, x, y, s);
        row_norm<<<1,256,0,s>>>(y, head_gain, x, r);
    }

    void append_batch(const float* hidden, const float* embed, int pos, int n, hipStream_t s) {
        using namespace dsa_detail;
        if (!n) return;
        if (n == 1) return step(hidden, embed, pos, false, s);
        // Reuse the concatenation buffer after projection. No DSA attention
        // or MoE batch runs here, so their shared workspace is available.
        float* projected = work + n*2*width;
        mtp_detail::pair_norm<<<2*n,256,0,s>>>(embed, hidden, eg, hg, work);
        q8_batch(proj, work, projected, 2*width, width, n, s);
        mtp_detail::row_norm<<<n,256,0,s>>>(projected, attn_gain, work, nullptr);
        float* k = work + n*width;
        float* v = k + n*dim;
        float* ik = v + n*dim;
        q8_batch(dsa.wk, work, k, width, dim, n, s);
        q8_batch(dsa.wv, work, v, width, dim, n, s);
        q8_batch(dsa.wik, work, ik, width, idim, n, s);
        store<<<dim3(5,n),64,0,s>>>(k, v, ik, dsa.kn, dsa.kb,
                                    dsa.cache + pos*kv_stride, dsa.index + pos*index_stride);
    }
};
