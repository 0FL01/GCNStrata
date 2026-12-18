#pragma once

// Included inside nemo::dsa_detail. Independent of NEMO_DSA_TILE; only
// override batched binary16 scoring when explicitly requested.
const bool four_score = [] {
    const char* s = std::getenv("NEMO_DSA_SCORE4");
    return s && s[0] == '1' && !s[1];
}();

// Four waves share a 4-query (8 KiB) panel. Each wave computes 4 x 16
// scores, with two keys per octet. Keep K, not all 32 dots, across heads.
__global__ __launch_bounds__(256) void score_four(const float* __restrict__ index,
        const float* __restrict__ q, const float* __restrict__ weights,
        unsigned* __restrict__ keys, int first, int rows, int pitch) {
    using Q4 = float __attribute__((ext_vector_type(4)));
    constexpr int vectors = idim/4, stripes = vectors/8;
    __shared__ Q4 panel[4][ih][vectors];
    const int t = threadIdx.x, lane = t & 7, query = 4*blockIdx.x;
    const int end = query+4 < rows ? query+4 : rows;
    const int last = first + end - 2; // inclusive; don't read invalid cache capacity
    const int base = 64*blockIdx.y + 16*(t >> 6) + ((t >> 3) & 7);

    // Issue contiguous Q reads first, then independent K reads before
    // publishing Q. Even a partial query group fills the whole panel.
    Q4 x[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int a = query + (t >> 7) + 2*i;
        const int src = a < end ? a : end-1;
        __builtin_memcpy(&x[i], q + src*ih*idim + (t & 127)*4, sizeof(Q4));
    }
    H4 packed[stripes][2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = base + 8*r;
        const float* k = index + (row < last ? row : last)*index_stride;
        // One aligned 64-byte segment per octet per FP16 load. Preserve
        // lane ownership (4*lane + 32*i) for the DPP reduction below.
#pragma unroll
        for (int i = 0; i < stripes; ++i)
            packed[i][r] = load4(k + (lane + 8*i)*2*pair_slots);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
        panel[(t >> 7) + 2*i][(t >> 5) & 3][t & 31] = x[i];
    __syncthreads();

    Q4 k[stripes][2];
#pragma unroll
    for (int i = 0; i < stripes; ++i)
#pragma unroll
        for (int r = 0; r < 2; ++r)
            k[i][r] = __builtin_convertvector(packed[i][r], Q4);

    float value[4][2] = {};
#pragma unroll 1
    for (int h = 0; h < ih; ++h) {
        float dot[4][2] = {};
#pragma unroll
        for (int i = 0; i < stripes; ++i) {
            // Eight octets broadcast the same eight float4s from LDS.
            Q4 v[4];
#pragma unroll
            for (int a = 0; a < 4; ++a) v[a] = panel[a][h][8*i+lane];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int a = 0; a < 4; ++a) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) dot[a][r] += v[a][j] * k[i][r][j];
                }
            }
        }
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            const int src = query+a < end ? query+a : end-1;
            const float scale = weights[src*ih+h] * 0.04419417382415922f;
#pragma unroll
            for (int r = 0; r < 2; ++r)
                value[a][r] += fmaxf(sum_octet_leader(dot[a][r]), 0.f) * scale;
        }
    }
#pragma unroll
    for (int a = 0; a < 4; ++a) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = base + 8*r;
            if (!lane && query+a < end && row < first + query + a) {
                unsigned u = __float_as_uint(value[a][r]);
                if ((u << 1) == 0) u = 0;
                keys[(query+a)*pitch + row] = u ^ ((u >> 31) ? ~0u : 0x80000000u);
            }
        }
    }
}
