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

// Attention input and expert shortcut: one row under two gains.
__global__ void split_norm(const float* r, const float* attn_gain, const float* sc_gain,
                           float* x, float* shortcut) {
    __shared__ float sums[4];
    const bool sc = blockIdx.x;
    rms(r, sc ? sc_gain : attn_gain, sc ? shortcut : x, sums);
}
} // namespace mtp_detail

inline bool overlap_draft() {
    const static bool on=[] {
        const char* p=std::getenv("NEMO_D13_SPEED");
        if (!p) return false;
        if (std::string_view(p)!="mtp" || !mi50_plan() || !use_mtp)
            throw std::runtime_error("expected mtp overlap under mi50 with MTP");
        return true;
    }();
    return on;
}

struct MTP {
    DSA dsa;
    MoE moe;
    std::unique_ptr<dsa_detail::Front> front;
    size_t forked_runs = 0;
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
        if (overlap_draft()) front = std::make_unique<dsa_detail::Front>(l);
    }

    // The route needs the shortcut only, so it runs beside the attention as
    // in a target block. r stays with s: the shortcut is written before the
    // fork, and x is not reused before attention has joined K, V and Q.
    void forked(int pos, hipStream_t s, Fork& f) {
        using namespace mtp_detail;
        ++forked_runs;
        split_norm<<<2,256,0,s>>>(r, attn_gain, sc_gain, x, shortcut);
        HIP_OK(hipGetLastError());
        HIP_OK(hipEventRecord(f.ready, s));
        HIP_OK(hipStreamWaitEvent(f.stream, f.ready, 0));
        const bool sparse = pos >= dsa_detail::top;
        if (sparse) {
            dsa.branch(x,pos,f.stream);
            HIP_OK(hipGetLastError());
            HIP_OK(hipEventRecord(front->cached,f.stream));
        }
        // Both single-row paths own private buffers. Never use this fork for
        // append_batch: DSA and MoE share the stage batch workspace.
        moe.route(shortcut, f.stream);
        HIP_OK(hipGetLastError());
        HIP_OK(hipEventRecord(f.done, f.stream));
        if (sparse) dsa.run_front(x, y, pos, *front, s);
        else dsa.run(x, y, pos, s);
        row_norm<<<1,256,0,s>>>(y, ffn_gain, x, r);
        moe.finish(x, y, s, f.done);
        row_norm<<<1,256,0,s>>>(y, head_gain, x, r);
    }

    void step(const float* hidden, const float* embed, int pos, bool predict, hipStream_t s, Fork* fork = nullptr) {
        using namespace mtp_detail;
        pair_norm<<<2,256,0,s>>>(embed, hidden, eg, hg, cat);
        q8(proj, cat, r, 2*width, width, s);
        if (predict && fork) return forked(pos, s, *fork);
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
