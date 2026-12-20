#pragma once

// Included in nemo::moe_detail. Keep the router reduction trees exact.
namespace gate_detail {
using Quad = float __attribute__((ext_vector_type(4)));
static_assert(embed == 3*4*256 && experts % 4 == 0);

// Only lane zero is consumed. After XOR32/16, row rotate 8 and row
// shift left 4 supply exactly XOR8/4 to the live low lanes of each row.
__device__ __forceinline__ float reduce(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (16 << 10) | 31));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x104, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 15, 15, false));
    return v;
}

// Four consecutive original threads live in a single lane. Each 16-lane
// row is one original wave. Only its low lane needs the complete sum.
template<int Op>
__device__ __forceinline__ float row_move(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), Op, 15, 15, false));
}

__device__ __forceinline__ float reduce_quads(Quad v) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // Original XOR32,16,8,4. Shift 4 equals XOR4 on live lanes 0..3.
        v[i] += row_move<0x128>(v[i]);
        v[i] += row_move<0x104>(v[i]);
        v[i] += row_move<0x4e>(v[i]);
        v[i] += row_move<0xb1>(v[i]);
    }
    // Original XOR2,1 within a quad, then (wave0+wave1)+(wave2+wave3).
    float r = (v[0]+v[2]) + (v[1]+v[3]);
    r += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(r), (16 << 10) | 31));
    return r + __shfl_xor(r, 32, 64);
}

// Broadcast the maximum to every lane. The mirrors exchange whole groups
// of four and eight after the quad butterflies (no inactive edge lanes).
__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, row_move<0xb1>(v));
    v = fmaxf(v, row_move<0x4e>(v));
    v = fmaxf(v, row_move<0x141>(v));
    v = fmaxf(v, row_move<0x140>(v));
    int r = __float_as_int(v);
    return fmaxf(fmaxf(__int_as_float(__builtin_amdgcn_readlane(r, 0)),
                       __int_as_float(__builtin_amdgcn_readlane(r, 16))),
                 fmaxf(__int_as_float(__builtin_amdgcn_readlane(r, 32)),
                       __int_as_float(__builtin_amdgcn_readlane(r, 48))));
}

} // namespace gate_detail
