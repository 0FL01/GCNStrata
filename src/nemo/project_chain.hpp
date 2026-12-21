#pragma once
// Inside nemo. All temporary buffers belong to the draft stream on GPU 0.
namespace project {
static_assert(width==channels);

// Feed back the first MoE delta, not the full residual. As on the first
// visit, the routed and shared experts have distinct normalization points.
__global__ void feedback(const float* before,const float* after,const float* delta,
                         const float* sc_gain,const float* ffn_gain,float* shortcut,float* ffn) {
    __shared__ float sums[4];
    const float* base=blockIdx.x ? after : before;
    float* out=blockIdx.x ? ffn : shortcut;
    for (int i=threadIdx.x;i<width;i+=256) out[i]=base[i]+0.25f*delta[i];
    mtp_detail::rms(out,blockIdx.x ? ffn_gain : sc_gain,out,sums);
}

// first = head_norm(r1+y1), bare = head_norm(r1), second = head_norm(r1+y2).
// Capture both contrasts or apply exactly one, before the single normal pick.
__global__ void readout(float* first,const float* bare,const float* second,
                        const float* weights,float* rows,float* dst) {
    const int i=blockIdx.x*256+threadIdx.x;
    const float x=first[i];
    if (rows) {
        rows[i]=x;
        rows[width+i]=x-bare[i];
        rows[2*width+i]=second[i]-x;
    } else {
        const float y=second ? second[i]-x : x-bare[i];
        dst[i]=x+(weights[i]*x+weights[width+i]*y+weights[2*width+i]);
    }
}

struct Chain {
    Config config;
    std::unique_ptr<Collector> collect;
    float *before=nullptr,*after=nullptr,*weights=nullptr,*rows=nullptr;
    explicit Chain(bool pipe):config(std::getenv("NEMO_PROJECT"),std::getenv("NEMO_PROJECT_PATH"),pipe) {}
    void init(Layer& l) {
        if (config.mode==Mode::Off) return;
        after=l.alloc(width);
        if (config.mode!=Mode::T1) before=l.alloc(width);
        if (config.mode==Mode::Collect) {
            collect=std::make_unique<Collector>();
            rows=l.alloc(3*width);
        } else {
            weights=l.alloc(3*width);
            Weights host{};
            if (config.mode!=Mode::Null) config.load(host);
            HIP_OK(hipMemcpy(weights,host.data(),sizeof(host),hipMemcpyHostToDevice));
        }
    }
    void finish(MTP& m,int pos,hipStream_t stream) {
        // Also disabled during session warmup, before init().
        if (!after) return m.finish(pos,true,stream);
        if (before) HIP_OK(hipMemcpyAsync(before,m.r,width*sizeof(float),hipMemcpyDeviceToDevice,stream));
        m.finish(pos,true,stream,after);
        // m.x must survive until pick. The pair projection's cat is dead;
        // use its two rows for the shared FFN input and the T1 control.
        float* bare=nullptr;
        if (!before || collect) {
            bare=m.cat+width;
            mtp_detail::row_norm<<<1,256,0,stream>>>(after,m.head_gain,bare,nullptr);
        }
        float* second=nullptr;
        if (before) {
            feedback<<<2,256,0,stream>>>(before,after,m.y,m.sc_gain,m.ffn_gain,m.shortcut,m.cat);
            m.moe.run(m.shortcut,m.cat,m.y,stream);
            second=m.r; // first residual is dead; add y2 to the saved post-attention row
            mtp_detail::row_norm<<<1,256,0,stream>>>(m.y,m.head_gain,second,after);
        }
        // Null pays for all kernels but routes the untouched first head input.
        float* dst=config.mode==Mode::Null ? m.y : m.x;
        readout<<<width/256,256,0,stream>>>(m.x,bare,second,weights,rows,dst);
        HIP_OK(hipGetLastError());
    }
    // B hit: move A's issued features into the eligible host slot before
    // B reuses the device slot. At C, verify() consumes them before retain().
    void retain(Lookahead& draft) {
        draft.owner.select();
        HIP_OK(hipMemcpyAsync(collect->rows.data(),rows,3*width*sizeof(float),hipMemcpyDeviceToHost,draft.stream));
        HIP_OK(hipStreamSynchronize(draft.stream));
    }
};
} // namespace project
