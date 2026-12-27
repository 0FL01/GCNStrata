#pragma once

// Included inside nemo::dsa_detail. One E4M3 decode tile still spans four
// heads and 32 positions. Instead of one wave serializing all three phases,
// four waves divide the keys, then the heads, then the output channels.
// Only the ownership changes: no split dot, value or softmax accumulation.
__device__ __forceinline__ KV4 unpack_quartet(unsigned word, float scale) {
    KV4 result;
#pragma unroll
    for (int j=0; j<4; ++j) {
        const unsigned b = (word>>(8*j))&255u;
        const unsigned short bits = ((b&128u)<<8) | ((b&127u)<<7);
        _Float16 h;
        __builtin_memcpy(&h,&bits,2);
        result[j] = float(h)*(256.f*scale);
    }
    return result;
}

__global__ __launch_bounds__(256) void attend_cooperative(const float* __restrict__ q,
        const float* __restrict__ cache, const int* __restrict__ ids, float* __restrict__ partial) {
    constexpr int group = 4, tiles = top/tile, rounds = tile/4;
    static_assert(heads%group==0 && dim==256 && top==2048 && tile==32 && row_slots<true> == 132);
    const int t = threadIdx.x, wave = t>>6, lane = t&63, residue = lane>>4;
    const int part = blockIdx.y, h0 = group*blockIdx.x;
    int col = lane&15;
#if defined(__gfx906__)
    col = gdp_detail::dpp_column(col);
#endif
    q += h0*dim;
    ids += part*tile;
    partial += (h0*tiles+part)*stride;
    __shared__ KV4 query[group][4][16];
    __shared__ unsigned value[rounds][4][64];
    __shared__ float factor[rounds][2][4];
    __shared__ float logits[group][tile], prob[group][tile];

    // Each wave gathers eight complete E4M3 rows. Gather V while the row
    // address is live; transpose packed words through LDS rather than
    // issuing another indirect global gather after softmax. Load Q once.
    KV4 x, scales[2];
    unsigned key[2][4], packed[2][4];
    __builtin_memcpy(&x,q+4*t,sizeof(x));
#pragma unroll
    for (int u=0; u<2; ++u) {
        const int row = ids[4*(2*wave+u)+residue];
        const float* p = cache+row*row_slots<true>;
        __builtin_memcpy(&scales[u],p+128,sizeof(KV4));
#pragma unroll
        for (int j=0; j<4; ++j) {
            __builtin_memcpy(&key[u][j],p+16*j+col,4);
            __builtin_memcpy(&packed[u][j],p+64+16*j+col,4);
        }
    }
    query[wave][residue][lane&15] = x;
#pragma unroll
    for (int u=0; u<2; ++u) {
        const int r = 2*wave+u;
#pragma unroll
        for (int j=0; j<4; ++j) value[r][j][lane] = packed[u][j];
        if (!col) {
            factor[r][0][residue] = scales[u][2];
            factor[r][1][residue] = scales[u][3];
        }
    }
    __syncthreads();

    float dot[2][group] = {};
#pragma unroll
    for (int j=0; j<4; ++j) {
        KV4 k[2];
#pragma unroll
        for (int u=0; u<2; ++u) k[u] = unpack_quartet(key[u][j],scales[u][j/2]);
#pragma unroll
        for (int h=0; h<group; ++h) {
            const KV4 a = query[h][j][col];
#pragma unroll
            for (int z=0; z<4; ++z)
#pragma unroll
                for (int u=0; u<2; ++u) dot[u][h] += a[z]*k[u][z];
        }
    }
#pragma unroll
    for (int u=0; u<2; ++u) {
#pragma unroll
        for (int h=0; h<group; ++h) {
            // Physical DPP mirrors implement the original XOR 8,4,2,1.
            const float p = gdp_detail::column_sum(dot[u][h])*0.0625f;
            if (!col) logits[h][4*(2*wave+u)+residue] = p;
        }
    }
    __syncthreads();

    // One head per wave. Keep the eight ascending positions per residue,
    // then XOR 16 and 32 as in attend_mqa. No reciprocal or reassociation.
    float p[rounds], m = -3.402823466e38f;
#pragma unroll
    for (int r=0; r<rounds; ++r) {
        p[r] = logits[wave][4*r+residue];
        m = fmaxf(m,p[r]);
    }
    m = fmaxf(m,__shfl_xor(m,16,64));
    m = fmaxf(m,__shfl_xor(m,32,64));
    float mass = 0;
#pragma unroll
    for (int r=0; r<rounds; ++r) {
        p[r] = expf(p[r]-m);
        mass += p[r];
        if (!col) prob[wave][4*r+residue] = p[r];
    }
    mass += __shfl_xor(mass,16,64);
    mass += __shfl_xor(mass,32,64);
    if (!lane) {
        partial[wave*tiles*stride+dim] = m;
        partial[wave*tiles*stride+dim+1] = mass;
    }
    __syncthreads();

    // One 64-channel stripe per wave, all four heads sharing each decode.
    float acc[group][4] = {};
#pragma unroll
    for (int r=0; r<rounds; ++r) {
        const KV4 v = unpack_quartet(value[r][wave][lane],factor[r][wave/2][residue]);
#pragma unroll
        for (int h=0; h<group; ++h) {
            const float weight = prob[h][4*r+residue];
#pragma unroll
            for (int z=0; z<4; ++z) acc[h][z] += weight*v[z];
        }
    }
#pragma unroll
    for (int h=0; h<group; ++h) {
#pragma unroll
        for (int z=0; z<4; ++z) {
            float a = acc[h][z];
            a += __shfl_xor(a,16,64);
            a += __shfl_xor(a,32,64);
            if (!residue) partial[h*tiles*stride+64*wave+4*col+z] = a;
        }
    }
}
