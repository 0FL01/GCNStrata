// R20 B8 experiment. Each subgroup owns R rows and holds an 8-column
// accumulator. Keep activations in the vector cache instead of staging and
// reloading them via LDS on each 2048-column tile. No cross-wave dependencies.
template<int L, int R, int KB>
__global__ void __launch_bounds__(128) swift20_ffn(
        const int4* __restrict__ wq, const __half* __restrict__ wd,
        const int4* __restrict__ xq, const float* __restrict__ xd,
        const int* __restrict__ xs, float* __restrict__ y) {
    const int lane = threadIdx.x % L, first = (blockIdx.x * (128/L) + threadIdx.x/L) * R;
    float acc[R][8] = {};
    constexpr int mask = 0x0f0f0f0f;
#pragma unroll 2
    for (int b = lane; b < KB; b += L) {
        int4 a0[R], a1[R]; float ws[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int i = (first+r)*KB+b;
            const int4 a = wq[i];
            a0[r] = make_int4(a.x & mask, a.y & mask, a.z & mask, a.w & mask);
            a1[r] = make_int4((a.x >> 4) & mask, (a.y >> 4) & mask, (a.z >> 4) & mask, (a.w >> 4) & mask);
            ws[r] = __half2float(wd[i]);
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int i=m*KB+b;
            const int4 x0=xq[i*2], x1=xq[i*2+1];
#pragma unroll
            for (int r=0; r<R; ++r) {
                int d=__builtin_amdgcn_sdot4(a0[r].x,x0.x,-8*xs[i],false);
                d=__builtin_amdgcn_sdot4(a0[r].y,x0.y,d,false);
                d=__builtin_amdgcn_sdot4(a0[r].z,x0.z,d,false);
                d=__builtin_amdgcn_sdot4(a0[r].w,x0.w,d,false);
                d=__builtin_amdgcn_sdot4(a1[r].x,x1.x,d,false);
                d=__builtin_amdgcn_sdot4(a1[r].y,x1.y,d,false);
                d=__builtin_amdgcn_sdot4(a1[r].z,x1.z,d,false);
                d=__builtin_amdgcn_sdot4(a1[r].w,x1.w,d,false);
                acc[r][m]+=float(d)*(ws[r]*xd[i]);
            }
        }
    }
#pragma unroll
    for (int r=0;r<R;++r) {
#pragma unroll
        for (int m=0;m<8;++m) {
            float v=acc[r][m];
            if constexpr (L==16) v+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x128,15,15,false));
            v+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x104,15,15,false));
            v+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x04e,15,15,false));
            v+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x0b1,15,15,false));
            if (lane==0) y[m*(KB==64?kFF:kWidth)+first+r]=v;
        }
    }
}

template<int L, int R, int KB>
void swift20_launch(Packed w, Quant a, float* dst, cudaStream_t st) {
    constexpr int rows=KB==64?kFF:kWidth;
    static_assert(rows%(128/L*R)==0);
    swift20_ffn<L,R,KB><<<rows/(128/L*R),128,0,st>>>(w.codes,w.scales,
        reinterpret_cast<const int4*>(a.q),a.d,a.sum,dst);
}
