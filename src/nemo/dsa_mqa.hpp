#pragma once

// Included inside nemo::dsa_detail. Only sparse rows: all tiles
// are full, and merge consumes the same per-head partials as attend<true>.
// gaps (NEMO_LOOP=asked): a negative ID is an empty seat without weight. A tile of them
// leaves the lowest peak and no mass, and a head without any row a merged zero.
template<bool compressed, bool gaps = false>
__global__ __launch_bounds__(64) void attend_mqa(const float* q, const float* cache,
                                                 const int* ids, float* partial) {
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
    bool empty[rounds]; // gaps only; the 16 lanes of a key agree
    float p[rounds][group], mx[group];
#pragma unroll
    for (int h = 0; h < group; ++h) mx[h] = -3.402823466e38f;
#pragma unroll
    for (int r = 0; r < rounds; ++r) {
        offsets[r] = ids[4*r];
        if constexpr (gaps) {
            empty[r] = offsets[r] < 0;
            if (empty[r]) offsets[r] = 0;
        }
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
            if constexpr (gaps) if (empty[r]) p[r][h] = -3.402823466e38f;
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
            if constexpr (gaps) if (empty[r]) p[r][h] = 0.f;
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
