#pragma once
// Included by tail.hpp inside namespace nemo, after the hyperloop kernels.
//
// Lab only, NEMO_SEAM. The scaled tail runs every sublayer as separate
// launches: [add_route] scaled_update, wide_norm. A seam is one CTA doing all
// of the work between two sublayers of a single-token pass. No projection,
// expert, attention or recurrence kernel changes.
//
// Each step inside a fused kernel must round exactly as its own launch did.
// The store and reload between launches also stopped the compiler from
// contracting across them; opaque() is that boundary in a register. Without
// it bias+a*b here becomes a single FMA, and x*read may pair differently.
namespace hyperloop {
__device__ __forceinline__ float opaque(float v) {
    __asm__("" : "+v"(v));
    return v;
}

// The body of wide_norm on a residual already in registers. Keep the same
// expressions and loop shape: contraction is chosen per expression.
template<bool Dual>
__device__ __forceinline__ void norm_held(const float (&x)[12][3], const float* read, const float* gain,
        float* __restrict__ y, const float* sc_read, const float* sc_gain,
        float* __restrict__ shortcut, float* __restrict__ host) {
    __shared__ float sums[4], sc_sums[4];
    const int tid = threadIdx.x;
    float a[12], b[12], ss=0, sc=0;
#pragma unroll
    for (int j=0; j<12; ++j) {
        float x0=x[j][0], x1=x[j][1], x2=x[j][2];
        a[j] = read[0]*x0+read[1]*x1+read[2]*x2;
        ss += a[j]*a[j];
        if constexpr (Dual) {
            b[j] = sc_read[0]*x0+sc_read[1]*x1+sc_read[2]*x2;
            sc += b[j]*b[j];
        }
    }
    for (int d=32; d; d>>=1) {
        ss += __shfl_down(ss,d,64);
        if constexpr (Dual) sc += __shfl_down(sc,d,64);
    }
    if (!(tid%64)) {
        sums[tid/64]=ss;
        if constexpr (Dual) sc_sums[tid/64]=sc;
    }
    __syncthreads();
    float inv = rsqrtf((sums[0]+sums[1]+sums[2]+sums[3])/width + 1e-5f);
    float sc_inv=0;
    if constexpr (Dual) sc_inv = rsqrtf((sc_sums[0]+sc_sums[1]+sc_sums[2]+sc_sums[3])/width + 1e-5f);
#pragma unroll
    for (int j=0; j<12; ++j) {
        const int i = j*256+tid;
        const float v = a[j]*inv*gain[i];
        y[i]=v;
        if (host) host[i]=v;
        if constexpr (Dual) shortcut[i]=b[j]*sc_inv*sc_gain[i];
    }
}

// [add_route] + scaled_update + wide_norm [+ relay of the final hidden row].
// With host set this is the last seam of the pass and the residual is dead.
template<bool Dual, bool Route>
__global__ void __launch_bounds__(256) seam(float* __restrict__ r, const float* __restrict__ u,
        const float* __restrict__ routed, const float* write, const float* retain, const float* scale,
        const float* read, const float* gain, float* __restrict__ y,
        const float* sc_read, const float* sc_gain, float* __restrict__ shortcut, float* __restrict__ host) {
    const int t = threadIdx.x;
    float x[12][3], v[12], keep[3], lw[3], by[3];
    // Issue every load before the first use: one CTA is latency-bound.
#pragma unroll
    for (int j=0; j<12; ++j) {
        const int i = j*256+t;
        v[j]=u[i];
        if constexpr (Route) v[j]+=routed[i];
#pragma unroll
        for (int k=0; k<3; ++k) x[j][k]=r[i+k*width];
    }
#pragma unroll
    for (int k=0; k<3; ++k) {
        keep[k]=opaque(fmaf(logistic(-retain[k]),-0.1f,1.f));
        lw[k]=opaque(logistic(write[k]));
        by[k]=scale[k];
    }
#pragma unroll
    for (int j=0; j<12; ++j) {
        const float d = opaque(v[j]);
#pragma unroll
        for (int k=0; k<3; ++k) {
            const float z = blend_with(x[j][k],d,keep[k],lw[k]);
            x[j][k]=opaque(by[k]==1.f ? z : fmaf(by[k],z-x[j][k],x[j][k]));
            if (!host) r[k*width+j*256+t]=x[j][k];
        }
    }
    norm_held<Dual>(x,read,gain,y,sc_read,sc_gain,shortcut,host);
}

// update + amplitude + inject + wide_norm<true>: the entry of the tail.
__global__ void __launch_bounds__(256) enter(float* __restrict__ r, const float* __restrict__ u,
        const float* write, const float* retain, const float* __restrict__ w,
        const float* read, const float* gain, float* __restrict__ y,
        const float* sc_read, const float* sc_gain, float* __restrict__ shortcut) {
    __shared__ float square[3][4], product[3][4];
    const int t = threadIdx.x;
    float x[12][3], p[12][3], dir[12][3], v[12];
#pragma unroll
    for (int j=0; j<12; ++j) {
        const int i = j*256+t;
        v[j]=u[i];
#pragma unroll
        for (int k=0; k<3; ++k) {
            x[j][k]=r[i+k*width];
            p[j][k]=w[i+k*width];
            dir[j][k]=w[wide+i+k*width];
        }
    }
    float score = w[2*wide];
#pragma unroll
    for (int k=0; k<3; ++k) {
        const float keep = opaque(fmaf(logistic(-retain[k]),-0.1f,1.f)), lw = opaque(logistic(write[k]));
        float ss=0, dot=0;
#pragma unroll
        for (int j=0; j<12; ++j) {
            const float a = opaque(blend_with(x[j][k],v[j],keep,lw));
            x[j][k]=a;
            ss=fmaf(a,a,ss);
            dot=fmaf(a,p[j][k],dot);
        }
        ss=plane_detail::reduce_first(ss);
        dot=plane_detail::reduce_first(dot);
        if (!(t&63)) { square[k][t>>6]=ss; product[k][t>>6]=dot; }
    }
    __syncthreads();
#pragma unroll
    for (int k=0; k<3; ++k) {
        const float a = square[k][0]+square[k][1]+square[k][2]+square[k][3];
        const float b = product[k][0]+product[k][1]+product[k][2]+product[k][3];
        // inject reads this back from memory: it must not contract into the sum.
        score+=opaque(b*rsqrtf(a/width+1e-5f));
    }
    score=opaque(score);
#pragma unroll
    for (int j=0; j<12; ++j) {
#pragma unroll
        for (int k=0; k<3; ++k) {
            x[j][k]=opaque(fmaf(score,dir[j][k],x[j][k]));
            r[k*width+j*256+t]=x[j][k];
        }
    }
    norm_held<true>(x,read,gain,y,sc_read,sc_gain,shortcut,nullptr);
}
} // namespace hyperloop

struct Seams {
    // 0: separate launches. 1: fused seams. 2: also overlap the sparse front of
    // block 38 with its K/V/Q projection, as all DSA blocks outside the tail do.
    const int mode=[] {
        const char* p=std::getenv("NEMO_SEAM");
        const std::string_view v=p ? p : "0";
        if (v=="0") return 0;
        if (v=="1") return 1;
        if (v=="2") return 2;
        throw std::runtime_error("invalid NEMO_SEAM");
    }();
    using Blocks=std::vector<std::unique_ptr<Block>>;
    struct Join {
        const Residual* from;       // write and retain of the finished sublayer
        const float* scale;
        bool route;
        const float *read, *gain;   // norm of the next consumer
        float* y;
        const float *sc_read=nullptr, *sc_gain=nullptr;
        float* shortcut=nullptr;
    };
    int begin=0;                    // stage-local index of the first tail block
    const float* bridge=nullptr;
    std::vector<Join> plan;

    void join(const Join& e, float* r, const float* u, const float* routed, float* y, float* shortcut,
              float* host, hipStream_t s) const {
        using hyperloop::seam;
        auto k = e.sc_read ? (e.route ? seam<true,true> : seam<true,false>)
                           : (e.route ? seam<false,true> : seam<false,false>);
        k<<<1,256,0,s>>>(r,u,routed,e.from->write,e.from->retain,e.scale,e.read,e.gain,y,
                         e.sc_read,e.sc_gain,shortcut,host);
        HIP_OK(hipGetLastError());
    }
    void open(const Blocks& blocks, float* r, const float* u, float* y, float* shortcut, hipStream_t s) const {
        const auto& from=*blocks[begin-1]->mixer;
        const auto& to=*blocks[begin];
        hyperloop::enter<<<1,256,0,s>>>(r,u,from.write,from.retain,bridge,to.mixer->read,to.mixer->gain,y,
                                        to.sc_read,to.sc_gain,shortcut);
        HIP_OK(hipGetLastError());
    }

    // Single-token form of Tail::run. Leaves the normalized hidden row on the
    // device and, unless null, in pinned host memory for the split head.
    void step(Blocks& blocks, float* r, Pending& p, int pos, hipStream_t s, Fork* fork, float* host) const {
        if (plan.empty() || !p || p.routed) throw std::runtime_error("unexpected tail entry");
        open(blocks,r,p.u,blocks[begin]->x,blocks[begin]->shortcut,s);
        p=Pending{};
        size_t at=0;
        auto fold=[&](const float* u, const float* routed) {
            const auto& e=plan[at++];
            join(e,r,u,routed,e.y,e.shortcut,at==plan.size() ? host : nullptr,s);
        };
        for (size_t i=begin;i<blocks.size();++i) {
            auto& b=*blocks[i];
            if (b.mixer) { b.mix(pos,s,fork,mode==2); fold(b.y,nullptr); }
            if (b.ffn) { const float* routed=b.feed(s,fork); fold(b.y,routed); }
        }
    }

    void bind(Blocks& blocks, int first, const float* weights, const float* scales, const float* read,
              const float* gain, float* hidden, float* r, float* scores, hipStream_t s) {
        if (!mode) return;
        begin=first; bridge=weights;
        auto add=[&](const Residual& from, bool route, Block* to, bool ffn) {
            Join e{&from,scales+3*plan.size(),route,read,gain,hidden};
            if (to) {
                const auto& in=ffn ? *to->ffn : *to->mixer;
                e.read=in.read; e.gain=in.gain; e.y=to->x;
                if (!ffn && to->moe) { e.sc_read=to->sc_read; e.sc_gain=to->sc_gain; e.shortcut=to->shortcut; }
            }
            plan.push_back(e);
        };
        for (size_t i=begin;i<blocks.size();++i) {
            auto& b=*blocks[i];
            Block* next=i+1<blocks.size() ? blocks[i+1].get() : nullptr;
            const bool dense=next && !next->mixer;
            if (b.mixer) add(*b.mixer,false,b.ffn ? &b : next,b.ffn || dense);
            if (b.ffn) add(*b.ffn,bool(b.moe),next,dense);
        }
        if (plan.size()!=8) throw std::runtime_error("unexpected tail sublayers");
        verify(blocks,r,scores,s);
        std::cerr<<"seam mode="<<mode<<" verified="<<plan.size()+1<<"\n";
    }

    // Fail closed: before READY, compare both forms of every seam bit for bit
    // on the loaded gate, norm and bridge weights. Borrows idle stage rows.
    void verify(Blocks& blocks, float* r, float* scores, hipStream_t s) const {
        auto& b=*blocks[begin];
        float *fused=r+wide, *u=b.y, *routed=u+width, *sum=routed+width;
        std::mt19937 rng(38);
        std::normal_distribution<float> normal;
        std::vector<float> in(wide+2*width), out(2*wide), x(2*width), sc(2*width);
        for (int trial=0;trial<24;++trial) for (int k=-1;k<int(plan.size());++k) {
            for (size_t i=0;i<in.size();++i)
                in[i]=std::ldexp(normal(rng),i<size_t(wide) ? trial%8-2 : trial%5-3);
            HIP_OK(hipMemcpyAsync(r,in.data(),wide*4,hipMemcpyHostToDevice,s));
            HIP_OK(hipMemcpyAsync(fused,in.data(),wide*4,hipMemcpyHostToDevice,s));
            HIP_OK(hipMemcpyAsync(u,in.data()+wide,2*width*4,hipMemcpyHostToDevice,s));
            HIP_OK(hipMemcpyAsync(sum,u,width*4,hipMemcpyDeviceToDevice,s));
            HIP_OK(hipMemsetAsync(b.x,0,2*width*4,s));
            HIP_OK(hipMemsetAsync(b.shortcut,0,2*width*4,s));
            if (k<0) {
                const auto& from=*blocks[begin-1]->mixer;
                update<<<dim3(12,1),256,0,s>>>(r,sum,from.write,from.retain);
                hyperloop::amplitude<<<3,256,0,s>>>(r,bridge,scores);
                hyperloop::inject<<<dim3(wide/256,1),256,0,s>>>(r,bridge,scores);
                wide_norm<true><<<1,256,0,s>>>(r,b.mixer->read,b.mixer->gain,b.x,b.sc_read,b.sc_gain,b.shortcut);
                open(blocks,fused,u,b.x+width,b.shortcut+width,s);
            } else {
                const auto& e=plan[k];
                if (e.route) moe_detail::add_route<<<width/256,256,0,s>>>(routed,sum);
                scaled_update<<<dim3(12,1),256,0,s>>>(r,sum,e.from->write,e.from->retain,e.scale);
                if (e.sc_read) wide_norm<true><<<1,256,0,s>>>(r,e.read,e.gain,b.x,e.sc_read,e.sc_gain,b.shortcut);
                else wide_input(r,e.read,e.gain,b.x,s,1);
                join(e,fused,u,routed,b.x+width,b.shortcut+width,nullptr,s);
            }
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpyAsync(out.data(),r,2*wide*4,hipMemcpyDeviceToHost,s));
            HIP_OK(hipMemcpyAsync(x.data(),b.x,2*width*4,hipMemcpyDeviceToHost,s));
            HIP_OK(hipMemcpyAsync(sc.data(),b.shortcut,2*width*4,hipMemcpyDeviceToHost,s));
            HIP_OK(hipStreamSynchronize(s));
            auto differ=[](const std::vector<float>& v) {
                const size_t n=v.size()/2;
                return !std::all_of(v.begin(),v.begin()+n,[](float f) { return std::isfinite(f); }) ||
                       std::memcmp(v.data(),v.data()+n,n*sizeof(float));
            };
            const char* where=differ(out) ? " residual" : differ(x) ? " norm" : differ(sc) ? " shortcut" : nullptr;
            if (where) throw std::runtime_error("NEMO_SEAM: join "+std::to_string(k)+where+" is not bitwise equal");
        }
    }
};
