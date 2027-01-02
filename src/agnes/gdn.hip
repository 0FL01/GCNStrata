#include "gdn.hpp"

namespace agnes {
namespace gdn_detail {
constexpr int D=128, NK=16, NV=48, Q=NK*D, C=NV*D, RAW=2*Q+C;
constexpr int VERIFY=8, TAPE=2*VERIFY, HISTORY=VERIFY+3;
constexpr int WAVES=C/4;

// One matrix, not nine. During verification keep the matrix at the start
// and record the FP32 operands of each rank-one update. At the next call
// fold only the accepted updates into the initial register tile. Old reads
// [pos-8,pos) and new writes [pos,pos+8) cannot alias even across waves.
struct Update {
    float k[Q], decay[NV], delta[C];
};
struct alignas(256) State {
    float4 matrix[C*D/4]; // [value head, value channel, key channel]
    Update tape[TAPE];
    float history[HISTORY][RAW];
    int base;
};
struct Snapshot {
    float4 matrix[C*D/4];
    float history[3][RAW]; // chronological; the fourth tap is the new input
};
static_assert(sizeof(State) <= 5*1024*1024);

__device__ __forceinline__ float sum16(float x) {
#if defined(__gfx906__)
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),0x140,15,15,false));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),0x141,15,15,false));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),0x4e,15,15,false));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),0xb1,15,15,false));
#else
    for (int mask=8; mask; mask>>=1) x += __shfl_xor(x,mask,16);
#endif
    return x;
}
__device__ __forceinline__ float sum64(float x) {
    x=sum16(x);
    x+=__shfl_xor(x,16,64);
    return x+__shfl_xor(x,32,64);
}
__device__ __forceinline__ float sigmoid(float x) { return 1.f/(1.f+expf(-x)); }

// One wave per 128-channel head. The extra wave per token handles the
// scalar gates; no expensive transcendental functions in the matrix loop.
template<bool Verify>
__global__ void prepare(State* state, int pos, const float* raw, const float* taps,
                        const float* a, const float* b, const float* bias, const float* log_a,
                        float* qkv, float2* rates) {
    const int t=blockIdx.y, lane=threadIdx.x, head=blockIdx.x;
    Update& u=state->tape[(pos+t)%TAPE];
    if (head==RAW/D) {
        if (lane<NV) {
            const int i=t*NV+lane;
            const float p=a[i]+bias[lane];
            const float dt=p>20.f ? p : log1pf(expf(p));
            const float decay=expf(-expf(log_a[lane])*dt);
            rates[i]=make_float2(decay,sigmoid(b[i]));
            if constexpr (Verify) u.decay[lane]=decay;
        }
        return;
    }
    float z[2];
#pragma unroll
    for (int j=0;j<2;++j) {
        const int c=head*D+lane+64*j;
        float y=0;
#pragma unroll
        for (int s=0;s<4;++s) {
            const int row=t+s-3;
            const float x=row<0 ? state->history[(pos+HISTORY+row)%HISTORY][c] : raw[row*RAW+c];
            y=fmaf(x,taps[c*4+s],y);
        }
        z[j]=y*sigmoid(y);
    }
    if (head<2*NK) {
        const float inv=rsqrtf(sum64(z[0]*z[0]+z[1]*z[1])+1.e-6f);
#pragma unroll
        for (int j=0;j<2;++j) {
            z[j]*=inv;
            if (head<NK) z[j]*=0.08838834764831844f; // 1/sqrt(128)
            else if constexpr (Verify) u.k[(head-NK)*D+lane+64*j]=z[j];
        }
    }
    const int i=t*RAW+head*D+lane;
    qkv[i]=z[0];
    qkv[i+64]=z[1];
}

// Each DPP row holds a full 128-element column of HF's [k,v] state.
// Two aligned vector transactions per lane, independent dot partials.
struct Tile {
    float4 lo,hi;
    __device__ __forceinline__ void load(const float4* p) {
        lo=p[0]; hi=p[16];
    }
    __device__ __forceinline__ void store(float4* p) const {
        p[0]=lo; p[16]=hi;
    }
    __device__ __forceinline__ void scale(float d) {
        lo.x*=d; lo.y*=d; lo.z*=d; lo.w*=d;
        hi.x*=d; hi.y*=d; hi.z*=d; hi.w*=d;
    }
    __device__ __forceinline__ void add(const Tile& k,float d) {
        lo.x=fmaf(k.lo.x,d,lo.x); lo.y=fmaf(k.lo.y,d,lo.y);
        lo.z=fmaf(k.lo.z,d,lo.z); lo.w=fmaf(k.lo.w,d,lo.w);
        hi.x=fmaf(k.hi.x,d,hi.x); hi.y=fmaf(k.hi.y,d,hi.y);
        hi.z=fmaf(k.hi.z,d,hi.z); hi.w=fmaf(k.hi.w,d,hi.w);
    }
    __device__ __forceinline__ float dot(const Tile& k) const {
        const float x=fmaf(lo.x,k.lo.x,hi.x*k.hi.x);
        const float y=fmaf(lo.y,k.lo.y,hi.y*k.hi.y);
        const float z=fmaf(lo.z,k.lo.z,hi.z*k.hi.z);
        const float w=fmaf(lo.w,k.lo.w,hi.w*k.hi.w);
        return sum16((x+y)+(z+w));
    }
};

__device__ __forceinline__ Tile prefix(const State* state,int pos,int v,int col) {
    Tile s;
    s.load(state->matrix+v*(D/4)+col);
    const int h=v/D;
    for (int p=state->base;p<pos;++p) {
        const Update& u=state->tape[p%TAPE];
        Tile k;
        k.load(reinterpret_cast<const float4*>(u.k)+(h/3)*(D/4)+col);
        s.scale(u.decay[h]);
        s.add(k,u.delta[v]);
    }
    return s;
}

template<bool Verify>
__global__ void recur(State* state,int pos,int n,const float* qkv,const float2* rates,float* out,int earlier) {
    const int v=blockIdx.x*4+threadIdx.x/16, col=threadIdx.x%16, h=v/D;
    Tile s=prefix(state,pos,v,col);
    float4* dst=state->matrix+v*(D/4)+col;
    // A second packet reads the first through prefix(), but the original
    // matrix must remain available if verification rejects the first packet.
    if constexpr (Verify) { if(!earlier) s.store(dst); }
    for (int t=0;t<n;++t) {
        const float* row=qkv+t*RAW;
        const float4* qptr=reinterpret_cast<const float4*>(row)+(h/3)*(D/4)+col;
        Tile k,q;
        k.load(qptr+Q/4);
        q.load(qptr);
        const float value=row[2*Q+v];
        const float2 rate=rates[t*NV+h];
        s.scale(rate.x);
        const float delta=(value-s.dot(k))*rate.y;
        s.add(k,delta);
        const float y=s.dot(q);
        if (!col) {
            out[t*C+v]=y;
            if constexpr (Verify) state->tape[(pos+t)%TAPE].delta[v]=delta;
        }
    }
    if constexpr (!Verify) s.store(dst);
}

// Publish the base and raw taps only after all old reads have finished.
// This also permits arbitrarily many history wraps during a long prefill.
__global__ void finish(State* state,int base,int end,int n,const float* raw,
                       const float* z,const float* weight,float* out) {
    const int wave=blockIdx.x, lane=threadIdx.x;
    if (wave>=n*NV) {
        const int i=(wave-n*NV)*64+lane;
        if (!i) state->base=base;
        const int p=end-1-i/RAW, c=i%RAW;
        state->history[p%HISTORY][c]=raw[(p-end+n)*RAW+c];
        return;
    }
    const int i=wave*D+lane;
    const float x=out[i], y=out[i+64];
    const float g=sigmoid(z[i]), h=sigmoid(z[i+64]);
    const float inv=rsqrtf(sum64(x*x+y*y)*(1.f/D)+1.e-6f);
    // AgnesProTextRMSNormGated: actual gamma, no +1, sigmoid (not SiLU).
    out[i]=(x*inv)*weight[lane]*g;
    out[i+64]=(y*inv)*weight[lane+64]*h;
}

template<bool Restore>
__global__ void checkpoint(State* state,int pos,Snapshot* snap) {
    const int wave=blockIdx.x, lane=threadIdx.x;
    if (wave<WAVES) {
        const int v=wave*4+lane/16, col=lane%16, i=v*(D/4)+col;
        if constexpr (Restore) {
            Tile s;
            s.load(snap->matrix+i);
            s.store(state->matrix+i);
        } else prefix(state,pos,v,col).store(snap->matrix+i);
    } else {
        const int i=(wave-WAVES)*64+lane, j=i/RAW, c=i%RAW;
        float& tap=state->history[(pos+HISTORY-3+j)%HISTORY][c];
        if constexpr (Restore) {
            if (!i) state->base=pos;
            tap=snap->history[j][c];
        } else snap->history[j][c]=tap;
    }
}
} // namespace gdn_detail

size_t gdn_bytes() { return sizeof(gdn_detail::State); }
size_t gdn_snapshot_bytes() { return sizeof(gdn_detail::Snapshot); }

void gdn_save(hipStream_t stream,int pos,const void* state,void* snapshot) {
    using namespace gdn_detail;
    checkpoint<false><<<WAVES+3*RAW/64,64,0,stream>>>(
        static_cast<State*>(const_cast<void*>(state)),pos,static_cast<Snapshot*>(snapshot));
    check(hipGetLastError());
}
void gdn_restore(hipStream_t stream,int pos,void* state,const void* snapshot) {
    using namespace gdn_detail;
    checkpoint<true><<<WAVES+3*RAW/64,64,0,stream>>>(
        static_cast<State*>(state),pos,static_cast<Snapshot*>(const_cast<void*>(snapshot)));
    check(hipGetLastError());
}

void gdn(Run r,Weights w,void* buffer,const float* x,float* y) {
    using namespace gdn_detail;
    const int n=r.n;
    if (n<1 || n>MAX_BATCH || r.pos<0 || (r.verify && n+r.earlier>VERIFY))
        throw std::invalid_argument("invalid Agnes DeltaNet window");
    auto* state=static_cast<State*>(buffer);
    auto* raw=r.tmp.take(n*RAW);
    auto* z=r.tmp.take(n*C);
    auto* a=r.tmp.take(n*NV);
    auto* b=r.tmp.take(n*NV);
    auto* qkv=r.tmp.take(n*RAW);
    auto* rates=r.tmp.take<float2>(n*NV);
    auto* out=r.tmp.take(n*C);
    w.prefix+="linear_attn.";
    linear(r,w.mat("in_proj_qkv.weight"),x,raw);
    linear(r,w.mat("in_proj_z.weight"),x,z);
    linear(r,w.mat("in_proj_a.weight"),x,a);
    linear(r,w.mat("in_proj_b.weight"),x,b);
    const auto* taps=w.vec("conv1d.weight");
    const auto* bias=w.vec("dt_bias");
    const auto* log_a=w.vec("A_log");
    const auto* norm=w.vec("norm.weight");
    const dim3 grid(RAW/D+1,n);
    if (r.verify) {
        prepare<true><<<grid,64,0,r.stream>>>(state,r.pos,raw,taps,a,b,bias,log_a,qkv,rates);
        recur<true><<<WAVES,64,0,r.stream>>>(state,r.pos,n,qkv,rates,out,r.earlier);
    } else {
        prepare<false><<<grid,64,0,r.stream>>>(state,r.pos,raw,taps,a,b,bias,log_a,qkv,rates);
        recur<false><<<WAVES,64,0,r.stream>>>(state,r.pos,n,qkv,rates,out,r.earlier);
    }
    const int keep=r.verify || n<3 ? n : 3;
    finish<<<n*NV+keep*RAW/64,64,0,r.stream>>>(state,r.verify?r.pos-r.earlier:r.pos+n,r.pos+n,n,raw,z,norm,out);
    check(hipGetLastError());
    linear(r,w.mat("out_proj.weight"),out,y);
}
} // namespace agnes
