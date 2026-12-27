#pragma once
// Included inside nemo::moe_detail. One independent FFN row on the target.
inline bool quad_ffn() {
    static const bool enabled=[] {
        const char* p=std::getenv("NEMO_D19_FFN");
        if (!p || std::string_view(p)=="0") return false;
        if (std::string_view(p)=="1") return true;
        throw std::runtime_error("invalid NEMO_D19_FFN");
    }();
    return enabled;
}

// A quad reads a complete G32: lane j owns float4 j and j+4. This shares
// the reciprocal across both words and needs no cross-quad max exchange.
__device__ __forceinline__ void quad_digits(q8i::F a, q8i::F b, unsigned& lo, unsigned& hi, float& scale) {
    float m=0.f;
#pragma unroll
    for (int i=0;i<4;++i) m=fmaxf(m,fmaxf(fabsf(a[i]),fabsf(b[i])));
    m=fmaxf(m,q8i::dpp<0xb1>(m));
    m=fmaxf(m,q8i::dpp<0x4e>(m));
    const float inv=m>0.f ? 127.f/m : 0.f;
    scale=m/127.f;
    lo=q8i::pack_bytes(a,inv);
    hi=q8i::pack_bytes(b,inv);
}

// Sixteen output rows amortize one activation tile. Keep low/high LDS
// planes separate so neighboring G32s are one int4 apart, not two. Dense
// Down streams three independent 128-block tiles through the same CTA.
template<int K, int M, class Op>
__global__ void __launch_bounds__(512)
quad_rows(const q8i::I* __restrict__ w, const q8i::F* __restrict__ x, float* __restrict__ y) {
    using q8i::I;
    constexpr int B=K==96 ? 96 : 128, P=B/32, S=M*K;
    static_assert(K%B==0 && M%16==0);
    __shared__ I panel[2*B];
    __shared__ float factor[B];
    const int t=threadIdx.x, lane=t%32, row=blockIdx.x*16+t/32;
    const auto* scales=reinterpret_cast<const __half*>(w+2*S);
    float z=0.f;
#pragma unroll 1
    for (int first=0;first<K;first+=B) {
        if (first) __syncthreads(); // previous tile's readers before reuse
        q8i::F a={}, b={};
        if (t<4*B) {
            const int i=8*(first+t/4)+t%4;
            a=x[i]; b=x[i+4];
        }
        I lo[P], hi[P];
        __half d[P];
#pragma unroll
        for (int p=0;p<P;++p) {
            const int j=row*K+first+lane+32*p;
            lo[p]=w[j]; hi[p]=w[S+j]; d[p]=scales[j];
        }
        __builtin_amdgcn_sched_barrier(0);
        if (t<4*B) {
            unsigned u,v;
            float s;
            quad_digits(a,b,u,v,s);
            reinterpret_cast<unsigned*>(panel)[t]=u;
            reinterpret_cast<unsigned*>(panel+B)[t]=v;
            if (!(t%4)) factor[t/4]=s;
        }
        __syncthreads();
#pragma unroll
        for (int p=0;p<P;++p) {
            const int k=lane+32*p;
            z=q8i::update(lo[p],hi[p],__half2float(d[p]),panel[k],panel[B+k],factor[k],z);
        }
        if (first+B<K) __builtin_amdgcn_sched_barrier(0);
    }
    z=q8i::leader_sum<true>(z);
    if (!lane) y[row]=Op::out(z);
}

template<int H>
void quad_pair(const void* up, const void* down, const float* x, float* h, float* y, hipStream_t s) {
    static_assert(H==dense || H==hidden);
    quad_rows<embed/32,H,Activated><<<H/16,512,0,s>>>(
        static_cast<const q8i::I*>(up),reinterpret_cast<const q8i::F*>(x),h);
    HIP_OK(hipGetLastError());
    quad_rows<H/32,embed,q8i::Plain><<<embed/16,512,0,s>>>(
        static_cast<const q8i::I*>(down),reinterpret_cast<const q8i::F*>(h),y);
    HIP_OK(hipGetLastError());
}
