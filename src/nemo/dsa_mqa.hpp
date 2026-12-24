#pragma once

// Included inside nemo::dsa_detail. Only sparse rows: all tiles
// are full, and merge consumes the same per-head partials as attend<true>.
// weighted (t2-brief) adds this query's prior to the logits of its brief rows.
template<bool compressed, bool weighted>
__device__ __forceinline__ void attend_tile(const float* q, const float* cache, const int* ids, float* partial,
                                            const brief::Rows& opening, const float* prior) {
    constexpr int group = 4;
    static_assert(heads % group == 0 && dim == 256 && tile == 32 && top % tile == 0 && top > tile);
    constexpr int tiles = top/tile, rounds = tile/4;
    const int row = blockIdx.z, part = blockIdx.y, h0 = blockIdx.x * group;
    const int lane = threadIdx.x, d = (lane & 15)*4;
    ids += row*top + part*tile + (lane >> 4);
    q += (row*heads + h0)*dim;
    partial += ((row*heads + h0)*tiles + part)*stride;

    // Four 16-lane dots per head. Interleave independent heads, never
    // channels within a dot or keys within a value accumulation.
    int offsets[rounds];
    float p[rounds][group], mx[group];
#pragma unroll
    for (int h = 0; h < group; ++h) mx[h] = -3.402823466e38f;
#pragma unroll
    for (int r = 0; r < rounds; ++r) {
        offsets[r] = ids[4*r];
        float dot[group] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto k = read_kv<compressed>(cache,offsets[r],d+64*j);
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const float key = float(k[z]);
#pragma unroll
                for (int h = 0; h < group; ++h) dot[h] += q[h*dim+d+64*j+z] * key;
            }
        }
#pragma unroll
        for (int h = 0; h < group; ++h) {
            p[r][h] = sum<16>(dot[h]) * 0.0625f;
            if constexpr (weighted) p[r][h] += opening.has(offsets[r]) ? prior[row] : 0.f;
            mx[h] = fmaxf(mx[h], p[r][h]);
        }
    }
#pragma unroll
    for (int h = 0; h < group; ++h) {
        float m = mx[h];
        m = fmaxf(m, __shfl_xor(m, 16, 64));
        m = fmaxf(m, __shfl_xor(m, 32, 64));
        float mass = 0;
#pragma unroll
        for (int r = 0; r < rounds; ++r) {
            p[r][h] = expf(p[r][h] - m);
            mass += p[r][h];
        }
        mass += __shfl_xor(mass, 16, 64);
        mass += __shfl_xor(mass, 32, 64);
        if (!lane) {
            partial[h*tiles*stride+dim] = m;
            partial[h*tiles*stride+dim+1] = mass;
        }
    }

    // Keep only four output channels per head live through the eight
    // gathers. Each gathered vector is loaded and widened once per wave.
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        float acc[group][4] = {};
#pragma unroll
        for (int r = 0; r < rounds; ++r) {
            const auto v = read_kv<compressed>(cache,offsets[r],dim+d+64*j);
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const float value = float(v[z]);
#pragma unroll
                for (int h = 0; h < group; ++h) acc[h][z] += p[r][h] * value;
            }
        }
#pragma unroll
        for (int h = 0; h < group; ++h) {
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                float a = acc[h][z];
                a += __shfl_xor(a, 16, 64);
                a += __shfl_xor(a, 32, 64);
                if (lane < 16) partial[h*tiles*stride+d+64*j+z] = a;
            }
        }
    }
}

template<bool compressed>
__global__ __launch_bounds__(64) void attend_mqa(const float* q, const float* cache,
                                                 const int* ids, float* partial) {
    attend_tile<compressed,false>(q, cache, ids, partial, {}, nullptr);
}

// t2-brief: the prior of each query from its own selection, one wave per query.
__global__ __launch_bounds__(64) void brief_prior(const int* ids, brief::Rows opening, float* prior) {
    ids += blockIdx.x*top;
    int kept = 0;
    for (int i = threadIdx.x; i < top; i += 64) kept += opening.has(ids[i]);
#pragma unroll
    for (int i = 32; i; i >>= 1) kept += __shfl_xor(kept, i, 64);
    if (!threadIdx.x) prior[blockIdx.x] = brief::prior(kept, top);
}

template<bool compressed>
__global__ __launch_bounds__(64) void attend_brief(const float* q, const float* cache, const int* ids, float* partial,
                                                   brief::Rows opening, const float* prior) {
    attend_tile<compressed,true>(q, cache, ids, partial, opening, prior);
}
