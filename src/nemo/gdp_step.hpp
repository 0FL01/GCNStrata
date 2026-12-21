#pragma once
// One 1024-thread CTA per head, four rows per wave.
__global__ void quad_step(const float* state, const float* __restrict__ qkv,
                          const float* decay, const float* beta, float* output,
                          float* dst, const float* gate, const float* weight) {
    const int r=threadIdx.x/16, row=blockIdx.x*dv+r, h=row/64;
    int l=threadIdx.x%16;
#if defined(__gfx906__)
    l=dpp_column(l);
#endif
    const int i=row*dk+l;
    // Fetch gate operands before the recurrence's dependent FMA chains.
    float gv=0, gw=0;
    if(threadIdx.x<64) {
        int j=h*64+threadIdx.x;
        gv=gate[j]; gw=weight[j];
    }
    float a[8];
#pragma unroll
    for(int j=0;j<8;j++) a[j]=state[i+16*j]*decay[h];
    float out=0;
#pragma unroll
    for(int u=0;u<=steps;u++) {
        int t=h*steps+u;
        const float* p=qkv+(u==steps?h*dk:nq+t*dk)+l;
        float k[8],x[4];
#pragma unroll
        for(int j=0;j<8;j++) k[j]=p[j*16];
#pragma unroll
        for(int j=0;j<4;j++) x[j]=fmaf(a[j],k[j],a[j+4]*k[j+4]);
        float z=(x[0]+x[2])+(x[1]+x[3]);
#if defined(__gfx906__)
#define K_ADD(P) z+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z),P,15,15,false))
        K_ADD(0x140); K_ADD(0x141); K_ADD(0x4e); K_ADD(0xb1);
#undef K_ADD
#else
        for(int m=8;m;m>>=1) z+=__shfl_xor(z,m,16);
#endif
        if(u==steps) out=z;
        else {
            float d=beta[t]*(qkv[nq+nk+t*dv+row%64]-z);
#pragma unroll
            for(int j=0;j<8;j++) a[j]=fmaf(k[j],d,a[j]);
        }
    }
#pragma unroll
    for(int j=0;j<8;j++) dst[i+16*j]=a[j];
    __shared__ float rows[64];
    if(!l) rows[r]=out;
    __syncthreads();
    if(threadIdx.x<64) {
        int j=h*64+threadIdx.x;
        float z=rows[threadIdx.x]*(gv*sigmoid(gv));
        output[j]=z*rsqrtf(sum64(z*z)/64+1e-5f)*gw;
    }
}

// Logical columns XOR 8, 4, 2, 1 under dpp_column, as in quad_step.
__device__ __forceinline__ float column_sum(float z) {
#if defined(__gfx906__)
    z += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z), 0x140, 15, 15, false));
    z += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z), 0x141, 15, 15, false));
    z += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z), 0x4e, 15, 15, false));
    z += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z), 0xb1, 15, 15, false));
#else
    for (int m = 8; m; m >>= 1) z += __shfl_xor(z, m, 16);
#endif
    return z;
}

// One 1024-thread CTA per head; preserve quad_step reduction order.
//
// The recurrence moves under 2 MB but sits on the critical path, and it runs
// beside the expert route, where a global load costs several times its idle
// latency. So every global operand is requested before any is used: one round
// trip, after which K and Q come from LDS.
__global__ void __launch_bounds__(1024)
head_step(const float* state, const float* __restrict__ qkv, const float* __restrict__ decay,
          const float* __restrict__ beta, float* output, float* dst,
          const float* __restrict__ gate, const float* __restrict__ weight) {
    static_assert(dv == 64 && dk == 128 && steps == 3);
    constexpr int threads = 1024, words = (steps + 1) * dk;
    constexpr int loads = (words + threads - 1) / threads;
    __shared__ float kq[words];
    const int t = threadIdx.x, h = blockIdx.x, r = t / 16;
    int l = t % 16;
#if defined(__gfx906__)
    l = dpp_column(l);
#endif
    const int i = (h * dv + r) * dk + l;
    float gv = 0, gw = 0;
    if (t < 64) { gv = gate[h * dv + t]; gw = weight[h * dv + t]; }
    float part[loads] = {}, a[8], v[steps], b[steps];
#pragma unroll
    for (int n = 0; n < loads; ++n) {
        const int j = t + n * threads;
        if (j < words) part[n] = *(j < steps * dk ? qkv + nq + h * steps * dk + j : qkv + h * dk + (j - steps * dk));
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) a[j] = state[i + 16 * j];
#pragma unroll
    for (int u = 0; u < steps; ++u) {
        v[u] = qkv[nq + nk + (h * steps + u) * dv + r];
        b[u] = beta[h * steps + u];
    }
    const float keep = decay[h];
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int n = 0; n < loads; ++n) {
        const int j = t + n * threads;
        if (j < words) kq[j] = part[n];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) a[j] = a[j] * keep;
    __syncthreads();
    float out = 0;
#pragma unroll
    for (int u = 0; u <= steps; ++u) {
        float k[8], x[4];
#pragma unroll
        for (int j = 0; j < 8; ++j) k[j] = kq[u * dk + l + 16 * j];
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = fmaf(a[j], k[j], a[j + 4] * k[j + 4]);
        const float z = column_sum((x[0] + x[2]) + (x[1] + x[3]));
        if (u == steps) out = z;
        else {
            const float d = b[u] * (v[u] - z);
#pragma unroll
            for (int j = 0; j < 8; ++j) a[j] = fmaf(k[j], d, a[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) dst[i + 16 * j] = a[j];
    __shared__ float rows[dv];
    if (!l) rows[r] = out;
    __syncthreads();
    if (t < 64) {
        float z = rows[t] * (gv * sigmoid(gv));
        output[h * dv + t] = z * rsqrtf(sum64(z * z) / 64 + 1e-5f) * gw;
    }
}
