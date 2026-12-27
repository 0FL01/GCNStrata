#pragma once

// Included inside nemo::gdp_detail. Only input projections share x; the
// output projection must wait for recurrence and gate normalization.
// Pad the two short matrices so a 16-row CTA never straddles matrices.
constexpr int decay_span = ((heads + 15) / 16) * 16;
constexpr int beta_span = ((steps * heads + 15) / 16) * 16;
constexpr int integer_rows = channels + decay_span + beta_span + nv;
static_assert(nq % 32 == 0 && nk % 32 == 0 && (steps * nv) % 32 == 0 && nv % 32 == 0);

// A CTA consumes exactly one float4 per thread: 768 threads / 24 rows
// on input, 384 / 12 on output. No second encoding trip, idle pack waves
// or padded scalar CTAs. Keep the resident Q8I planes used by prefill.
template<int K>
__device__ __forceinline__ void one_pack(const void* weights, const float* x,
                                          float* y, int count, int base) {
    using q8i::I;
    static_assert(K==96 || K==48);
    const int tid=threadIdx.x, lane=tid%32, row=base+tid/32;
    const int j=row*K+lane, span=count*K;
    const I* w=static_cast<const I*>(weights);
    const auto* scales=reinterpret_cast<const __half*>(w+2*span);
    const auto v=reinterpret_cast<const q8i::F*>(x)[tid];
    // Start just one G32 load before encoding, not three live weight
    // pairs across the barrier on the concurrent expert route.
    const I lo=w[j], hi=w[j+span];
    const __half dw=scales[j];
    __builtin_amdgcn_sched_barrier(0);
    unsigned code;
    float scale;
    q8i::digits(v,code,scale);
    // Split halves: consecutive lanes read consecutive 16-byte vectors
    // instead of every other vector for each of the two LDS reads.
    // Shift the high plane by 16 dwords: the 4+4 word stores of four
    // consecutive G32 blocks cover all 32 banks once per half-wave.
    __shared__ I a[2][K+4];
    __shared__ float sc[K];
    reinterpret_cast<unsigned*>(a[(tid/4)%2])[4*(tid/8)+tid%4]=code;
    if (!(tid%8)) sc[tid/8]=scale;
    __syncthreads();
    float z=q8i::update(lo,hi,__half2float(dw),a[0][lane],a[1][lane],sc[lane],0.f);
#pragma unroll
    for (int k=lane+32;k<K;k+=32) {
        const int idx=row*K+k;
        z=q8i::update(w[idx],w[idx+span],__half2float(scales[idx]),a[0][k],a[1][k],sc[k],z);
    }
    // Only lane zero of each half-wave is published. After XOR16, rotate
    // by 8 and left-shift by 4 give XOR8 and XOR4 on the surviving lanes.
    z+=__int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(z),(16<<10)|31));
    z+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z),0x128,15,15,false));
    z+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z),0x104,15,15,false));
    z+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z),0x4e,15,15,false));
    z+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z),0xb1,15,15,false));
    if (!lane) y[row]=z;
}

static_assert(nq%24==0 && nk%24==0 && (steps*nv)%24==0 && nv%24==0 && heads==24);
constexpr int packed_rows=channels+heads+steps*heads+nv;

template<bool packed>
__global__ void project(const void* wq, const void* wk, const void* wv,
                        const void* wd, const void* wb, const void* wg,
                        const float* __restrict__ x,
                        float* qkv, float* decay, float* beta, float* gate) {
    constexpr int drows=packed ? heads : decay_span;
    constexpr int brows=packed ? steps*heads : beta_span;
    int base = blockIdx.x * (packed ? 24 : q8i::fused_rows);
    const void* w;
    float* y;
    int count;
    if (base < nq) {
        w = wq; y = qkv; count = nq;
    } else if (base < nq + nk) {
        w = wk; y = qkv + nq; count = nk; base -= nq;
    } else if (base < channels) {
        w = wv; y = qkv + nq + nk; count = steps * nv; base -= nq + nk;
    } else if (base < channels + drows) {
        w = wd; y = decay; count = heads; base -= channels;
    } else if (base < channels + drows + brows) {
        w = wb; y = beta; count = steps * heads; base -= channels + drows;
    } else {
        w = wg; y = gate; count = nv; base -= channels + drows + brows;
    }

    if constexpr (packed) one_pack<96>(w,x,y,count,base);
    else q8i::fused(w, x, y, count, base);
}

__global__ void packed_out(const void* w, const float* x, float* y) {
    static_assert(nv==48*32 && 3072%12==0);
    one_pack<48>(w,x,y,3072,blockIdx.x*12);
}
