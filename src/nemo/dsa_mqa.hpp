#pragma once

// Included inside nemo::dsa_detail. Only sparse batched rows: all tiles
// are full, and merge consumes the same per-head partials as attend<true>.
const int mqa_heads = [] {
    const char* s = std::getenv("NEMO_DSA_MQA");
    if (s && (s[0] == '2' || s[0] == '4') && !s[1]) return s[0] - '0';
    return 1;
}();

template<int group, bool paired = panel>
__global__ __launch_bounds__(64) void attend_mqa(const float* q, const float* cache,
                                                 const int* ids, float* partial) {
    static_assert(heads % group == 0 && dim == 256 && tile == 32 && top % tile == 0 && top > tile);
    constexpr int tiles = top/tile, rounds = tile/4;
    const int row = blockIdx.z, part = blockIdx.y, h0 = blockIdx.x * group;
    const int lane = threadIdx.x, d = (lane & 15)*4;
    ids += row*top + part*tile + (lane >> 4);
    q += (row*heads + h0)*dim;
    partial += ((row*heads + h0)*tiles + part)*stride;

    // Four 16-lane dots per head. Interleave independent heads, never
    // channels within a dot or keys within a value accumulation.
    constexpr int channels = paired ? 8 : 4;
    int offsets[rounds];
    float p[rounds][group], mx[group];
#pragma unroll
    for (int h = 0; h < group; ++h) mx[h] = -3.402823466e38f;
#pragma unroll
    for (int r = 0; r < rounds; ++r) {
        offsets[r] = ids[4*r]*kv_stride + (lane & 15)*(channels/2)*pair_slots;
        float dot[group] = {};
#pragma unroll
        for (int j = 0; j < 16; j += channels) {
            const auto k = load_kv<paired>(cache + offsets[r] + 8*j*pair_slots);
#pragma unroll
            for (int z = 0; z < channels; ++z) {
                const float key = float(k[z]);
#pragma unroll
                for (int h = 0; h < group; ++h) dot[h] += q[h*dim+d+64*((j+z)/4)+z%4] * key;
            }
        }
#pragma unroll
        for (int h = 0; h < group; ++h) {
            p[r][h] = sum<16>(dot[h]) * 0.0625f;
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

    // Keep one vector of output channels per head live through the eight
    // gathers. Each gathered vector is loaded and widened once per wave.
#pragma unroll 1
    for (int j = 0; j < 16; j += channels) {
        float acc[group][channels] = {};
#pragma unroll
        for (int r = 0; r < rounds; ++r) {
            const auto v = load_kv<paired>(cache + offsets[r] + (dim/2 + 8*j)*pair_slots);
#pragma unroll
            for (int z = 0; z < channels; ++z) {
                const float value = float(v[z]);
#pragma unroll
                for (int h = 0; h < group; ++h) acc[h][z] += p[r][h] * value;
            }
        }
#pragma unroll
        for (int h = 0; h < group; ++h) {
#pragma unroll
            for (int z = 0; z < channels; ++z) {
                float a = acc[h][z];
                a += __shfl_xor(a, 16, 64);
                a += __shfl_xor(a, 32, 64);
                if (lane < 16) partial[h*tiles*stride+d+64*((j+z)/4)+z%4] = a;
            }
        }
    }
}
