#pragma once

// Included inside nemo::moe_detail after BatchScratch, packed path only.
// Each tile encodes the expert and the offset in group_order.
constexpr unsigned offset_bits = 23;
static_assert(batch_capacity*picks < (1u << offset_bits));
static_assert(experts <= (1u << (32-offset_bits)));
constexpr int mx_down_threads = 4*(hidden/32);
constexpr int mx_down_rows = 2*(mx_down_threads/64);

// Expert-major tiles of up to group_tokens picks. Slot order inside an expert
// is arbitrary: each pick's outputs are computed independently.
constexpr int group_tokens = 64;
constexpr int group_bound(int count) { return (count + group_tokens - 1) / group_tokens + experts; }

__global__ void mx_group_tiles(const int* ids, int* order, unsigned* tiles, int* counts, int count, int limit) {
    __shared__ int cursor[experts], used, slots;
    int t = threadIdx.x;
    cursor[t] = 0;
    if (!t) used = slots = 0;
    __syncthreads();
    for (int k = t; k < count; k += experts) atomicAdd(cursor + ids[k], 1);
    __syncthreads();
    int size = cursor[t], ntiles = (size + group_tokens - 1) / group_tokens;
    int base = ntiles ? atomicAdd(&used, ntiles) : 0;
    int offset = size ? atomicAdd(&slots, size) : 0;
    __syncthreads();
    cursor[t] = offset;
    for (int j = 0; j < ntiles; ++j) {
        tiles[base+j] = (unsigned(t) << offset_bits) | unsigned(offset + j*group_tokens);
        counts[base+j] = min(group_tokens, size - j*group_tokens);
    }
    for (int j = used + t; j < limit; j += experts) tiles[j] = ~0u;
    __syncthreads();
    for (int k = t; k < count; k += experts) order[atomicAdd(cursor + ids[k], 1)] = k;
}

// Up projection, weight-stationary: a lane decodes its 2 rows x 3 blocks once
// per tile, then streams the tile's picks one at a time. Per pick the int32
// sdot4 chains, float conversion, block order per lane and 8-lane xor tree
// match the small-batch projection.
__global__ void __launch_bounds__(128)
mx_ws_up(const void* __restrict__ weights, const unsigned* __restrict__ tiles, const int* __restrict__ counts,
         const int* __restrict__ order, const Packed* __restrict__ packed, float* __restrict__ y) {
    constexpr int rows = hidden, lanes = 8, blocks = latent/32, J = blocks/lanes, tile_rows = 32;
    unsigned tile = tiles[blockIdx.y];
    if (tile == ~0u) return;
    const int live = counts[blockIdx.y];
    const int first = tile & ((1u << offset_bits)-1);
    const int expert = tile >> offset_bits;
    const int lane = threadIdx.x % lanes;
    const int row = blockIdx.x*tile_rows + 2*(threadIdx.x/lanes);
    const int base = (expert*rows + row)*blocks;
    using Panel = ActivationRow<blocks>;
    auto* raw = static_cast<const unsigned char*>(weights);
    unsigned q[J][2][8];
    float scale[J][2];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int index = base + lane + j*lanes + r*blocks;
            Words payload = static_cast<const Words*>(weights)[index];
            unsigned e = raw[16*bank_blocks + index];
            scale[j][r] = __uint_as_float(e ? e << 23 : 0x00400000u);
#pragma unroll
            for (int k = 0; k < 8; ++k) q[j][r][k] = mx_single::unpack(payload[k&3] >> (k >= 4 ? 4 : 0));
        }
    const Panel* x = reinterpret_cast<const Panel*>(packed);
#pragma unroll 1
    for (int p = 0; p < live; ++p) {
        const int slot = order[first+p];
        const Panel& a = x[slot/picks];
        float v[2] = {};
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const int b = lane + j*lanes;
            Words digit[4];
#pragma unroll
            for (int d = 0; d < 4; ++d) digit[d] = a.digit[d][b];
            const float factor = a.scale[b];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int hi = 0, lo = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    hi = __builtin_amdgcn_sdot4(q[j][r][k], digit[k/4][k&3], hi, false);
                    lo = __builtin_amdgcn_sdot4(q[j][r][k], digit[2+k/4][k&3], lo, false);
                }
                float dot = float(hi*254 + lo) * factor;
                v[r] += scale[j][r] * (0.5f * dot);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float sum = mx_single::reduce<lanes>(v[r]);
            if (!lane) y[slot*rows + row+r] = activate(sum);
        }
    }
}

// Down projection, weight-stationary: each lane decodes its 2 rows x 2 blocks
// once per tile; picks stream from the packed hidden rows (8 waves share them
// through L1). Keep the 64-lane xor tree.
__global__ void __launch_bounds__(mx_down_threads)
mx_ws_down(const void* __restrict__ weights, const unsigned* __restrict__ tiles, const int* __restrict__ counts,
           const int* __restrict__ order, const Packed* __restrict__ packed, float* __restrict__ y) {
    constexpr int rows = latent, lanes = 64, blocks = hidden/32, J = blocks/lanes, tile_rows = mx_down_rows;
    unsigned tile = tiles[blockIdx.y];
    if (tile == ~0u) return;
    const int live = counts[blockIdx.y];
    const int first = tile & ((1u << offset_bits)-1);
    const int expert = tile >> offset_bits;
    const int lane = threadIdx.x % lanes;
    const int row = blockIdx.x*tile_rows + 2*(threadIdx.x/lanes);
    const int base = (expert*rows + row)*blocks;
    using Panel = ActivationRow<blocks>;
    auto* raw = static_cast<const unsigned char*>(weights);
    unsigned q[J][2][8];
    float scale[J][2];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int index = base + lane + j*lanes + r*blocks;
            Words payload = static_cast<const Words*>(weights)[index];
            unsigned e = raw[16*bank_blocks + index];
            scale[j][r] = __uint_as_float(e ? e << 23 : 0x00400000u);
#pragma unroll
            for (int k = 0; k < 8; ++k) q[j][r][k] = mx_single::unpack(payload[k&3] >> (k >= 4 ? 4 : 0));
        }
    const Panel* x = reinterpret_cast<const Panel*>(packed);
#pragma unroll 1
    for (int p = 0; p < live; ++p) {
        const int slot = order[first+p];
        const Panel& a = x[slot];
        float v[2] = {};
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const int b = lane + j*lanes;
            Words digit[4];
#pragma unroll
            for (int d = 0; d < 4; ++d) digit[d] = a.digit[d][b];
            const float factor = a.scale[b];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int hi = 0, lo = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    hi = __builtin_amdgcn_sdot4(q[j][r][k], digit[k/4][k&3], hi, false);
                    lo = __builtin_amdgcn_sdot4(q[j][r][k], digit[2+k/4][k&3], lo, false);
                }
                float dot = float(hi*254 + lo) * factor;
                v[r] += scale[j][r] * (0.5f * dot);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float sum = mx_single::reduce<lanes>(v[r]);
            if (!lane) y[slot*rows + row+r] = sum;
        }
    }
}

// mx_ws_up / mx_ws_down with plane exponents (mx_planes.hpp). Same tiles,
// workgroups and token loop; only the block scales are loaded differently.
template<bool Up>
__global__ void __launch_bounds__(Up ? 128 : mx_down_threads)
mx_ws_planes(const Words* __restrict__ bank, const unsigned char* __restrict__ raw, const unsigned* __restrict__ tiles,
             const int* __restrict__ counts, const int* __restrict__ order, const Packed* __restrict__ packed,
             float* __restrict__ y, unsigned bias) {
    constexpr int threads = Up ? 128 : mx_down_threads;
    constexpr int rows = Up ? hidden : latent, lanes = Up ? 8 : 64, blocks = (Up ? latent : hidden)/32;
    constexpr int J = blocks/lanes, tile_rows = 2*threads/lanes;
    const unsigned tile = uniform_load(&tiles[blockIdx.y]);
    if (tile == ~0u) return;
    const int live = counts[blockIdx.y];
    const int first = tile & ((1u << offset_bits)-1);
    const int expert = tile >> offset_bits;
    const int lane = threadIdx.x % lanes;
    const int row = blockIdx.x*tile_rows + 2*(threadIdx.x/lanes);
    const int base = (expert*rows + row)*blocks;
    const int wave = blockIdx.x*(threads/64) + __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    using Panel = ActivationRow<blocks>;
    const auto planes = wave_planes<Up>(bank, expert*mx_planes::Shape<Up>::waves + wave);
    Words w[J][2];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int r = 0; r < 2; ++r) w[j][r] = bank[base + lane + j*lanes + r*blocks];
    float scale[J][2];
    wave_scales<Up>(planes, raw, threadIdx.x % 64, bias, scale);
    unsigned q[J][2][8];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int k = 0; k < 8; ++k) q[j][r][k] = mx_single::unpack(w[j][r][k&3] >> (k >= 4 ? 4 : 0));
    const Panel* x = reinterpret_cast<const Panel*>(packed);
#pragma unroll 1
    for (int p = 0; p < live; ++p) {
        const int slot = order[first+p];
        const Panel& a = x[Up ? slot/picks : slot];
        float v[2] = {};
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const int b = lane + j*lanes;
            Words digit[4];
#pragma unroll
            for (int d = 0; d < 4; ++d) digit[d] = a.digit[d][b];
            const float factor = a.scale[b];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int hi = 0, lo = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    hi = __builtin_amdgcn_sdot4(q[j][r][k], digit[k/4][k&3], hi, false);
                    lo = __builtin_amdgcn_sdot4(q[j][r][k], digit[2+k/4][k&3], lo, false);
                }
                float dot = float(hi*254 + lo) * factor;
                v[r] += scale[j][r] * (0.5f * dot);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float sum = mx_single::reduce<lanes>(v[r]);
            if (!lane) y[slot*rows + row+r] = Up ? activate(sum) : sum;
        }
    }
}

template<bool Up>
void launch_ws_planes(const MxBank& w, BatchScratch& b, float* y, int glimit, hipStream_t s) {
    constexpr int threads = Up ? 128 : mx_down_threads;
    constexpr int tiles = Up ? hidden/32 : latent/mx_down_rows;
    mx_ws_planes<Up><<<dim3(tiles, glimit), threads, 0, s>>>(static_cast<const Words*>(w.data), w.raw,
        b.group_tiles, b.group_counts, b.group_order, b.packed, y, w.bias);
}

// Weight-stationary prefill Down on the D14 tiled single-element layout.
// Processes up to 8 picks per pass: skips physical element loads that are zero
// across all picks in the pass, skips zero quartets per pick, reads activations
// via wave-uniform scalar loads, and preserves the exact L0..L6 FP32 tree.
__global__ void __launch_bounds__(512)
mx_ws_down_tiled(const Words* __restrict__ bank, const unsigned char* __restrict__ raw,
                 const unsigned* __restrict__ tiles, const int* __restrict__ counts,
                 const int* __restrict__ order, const Packed* __restrict__ packed,
                 float* __restrict__ y, unsigned bias) {
    using D = mx_planes::DownTiled;
    using Panel = ActivationRow<D::blocks>;
    constexpr int Waves = 8, Pass = 8;
    const unsigned tile = uniform_load(&tiles[blockIdx.y]);
    if (tile == ~0u) return;
    const int live = uniform_load(&counts[blockIdx.y]);
    const int first = tile & ((1u << offset_bits) - 1);
    const int expert = tile >> offset_bits;
    const int rt = blockIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    const unsigned char* tile_base = reinterpret_cast<const unsigned char*>(bank)
                                   + D::byte_offset(expert, rt, 0, 0, 0);
    const Panel* x = reinterpret_cast<const Panel*>(packed);
    __shared__ float partial[Pass][Waves][2][D::lanes];

#pragma unroll 1
    for (int base_p = 0; base_p < live; base_p += Pass) {
        const int np = min(Pass, live - base_p);
        int slots[Pass];
#pragma unroll
        for (int p = 0; p < Pass; ++p)
            slots[p] = p < np ? uniform_load(&order[first + base_p + p]) : 0;

        float s0[Pass][2] = {}, s1[Pass][2] = {}, s2[Pass][2] = {};
#pragma unroll 1
        for (int step = 0; step < 8; ++step) {
            const int l = wave + D::bitrev3_8(step);
            unsigned or_w[2][8] = {};
            unsigned any_side[2] = {};
#pragma unroll
            for (int side = 0; side < 2; ++side) {
                const int b = l + side * D::block_pairs;
#pragma unroll
                for (int p = 0; p < Pass; ++p) {
                    if (p >= np) break;
                    const Panel& a = x[slots[p]];
                    const Words h0 = uniform_load(&a.digit[0][b]);
                    const Words h1 = uniform_load(&a.digit[1][b]);
                    const Words l0 = uniform_load(&a.digit[2][b]);
                    const Words l1 = uniform_load(&a.digit[3][b]);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        or_w[side][c]     |= h0[c] | l0[c];
                        or_w[side][c + 4] |= h1[c] | l1[c];
                    }
                }
                unsigned any = 0;
#pragma unroll
                for (int q = 0; q < 8; ++q) any |= or_w[side][q];
                any_side[side] = any;
            }

            float v_pair[Pass][2] = {};
            if (any_side[0] | any_side[1]) {
                const auto planes = wave_planes<false>(bank, D::scale_wave(expert, rt, l));
                float scale[2][2];
                bool scales_ready = false;
#pragma unroll
                for (int side = 0; side < 2; ++side) {
                    if (!any_side[side]) continue;
                    const int b = l + side * D::block_pairs;
                    const unsigned char* block_base = tile_base + (size_t(b) << 11);
                    unsigned q0[8] = {}, q1[8] = {};
                    unsigned q_active = 0;
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const unsigned m4 = mx_planes::nz_mask4(or_w[side][q]);
                        if (m4) {
                            q_active |= 1u << q;
                            const unsigned e0 = unsigned(q) * 4u;
                            const unsigned b0 = (m4 & 1u) ? (block_base + ((e0 + 0u) << 6))[lane] : 0u;
                            const unsigned b1 = (m4 & 2u) ? (block_base + ((e0 + 1u) << 6))[lane] : 0u;
                            const unsigned b2 = (m4 & 4u) ? (block_base + ((e0 + 2u) << 6))[lane] : 0u;
                            const unsigned b3 = (m4 & 8u) ? (block_base + ((e0 + 3u) << 6))[lane] : 0u;
                            const unsigned w = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                            q0[q] = mx_single::unpack(w);
                            q1[q] = mx_single::unpack(w >> 4);
                        }
                    }
                    if (!scales_ready) {
                        wave_scales<false>(planes, raw, lane, bias, scale);
                        scales_ready = true;
                    }
#pragma unroll
                    for (int p = 0; p < Pass; ++p) {
                        if (p >= np) break;
                        const Panel& a = x[slots[p]];
                        const Words h0 = uniform_load(&a.digit[0][b]);
                        const Words h1 = uniform_load(&a.digit[1][b]);
                        const Words l0 = uniform_load(&a.digit[2][b]);
                        const Words l1 = uniform_load(&a.digit[3][b]);
                        const float factor = uniform_load(&a.scale[b]);
                        int hi0 = 0, lo0 = 0, hi1 = 0, lo1 = 0;
#pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            if ((q_active >> q) & 1u) {
                                const unsigned ah = (q < 4) ? h0[q] : h1[q - 4];
                                const unsigned al = (q < 4) ? l0[q] : l1[q - 4];
                                if (ah | al) {
                                    hi0 = __builtin_amdgcn_sdot4(q0[q], ah, hi0, false);
                                    lo0 = __builtin_amdgcn_sdot4(q0[q], al, lo0, false);
                                    hi1 = __builtin_amdgcn_sdot4(q1[q], ah, hi1, false);
                                    lo1 = __builtin_amdgcn_sdot4(q1[q], al, lo1, false);
                                }
                            }
                        }
                        const float dot0 = float(hi0 * 254 + lo0) * factor;
                        const float dot1 = float(hi1 * 254 + lo1) * factor;
                        v_pair[p][0] += scale[side][0] * (0.5f * dot0);
                        v_pair[p][1] += scale[side][1] * (0.5f * dot1);
                    }
                }
            }

#pragma unroll
            for (int p = 0; p < Pass; ++p) {
                if (p >= np) break;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (step == 0) s0[p][r] = v_pair[p][r];
                    else if (step == 1) s0[p][r] = s0[p][r] + v_pair[p][r];
                    else if (step == 2) s1[p][r] = v_pair[p][r];
                    else if (step == 3) s0[p][r] = s0[p][r] + (s1[p][r] + v_pair[p][r]);
                    else if (step == 4) s1[p][r] = v_pair[p][r];
                    else if (step == 5) s1[p][r] = s1[p][r] + v_pair[p][r];
                    else if (step == 6) s2[p][r] = v_pair[p][r];
                    else s0[p][r] = s0[p][r] + (s1[p][r] + (s2[p][r] + v_pair[p][r]));
                }
            }
        }

#pragma unroll
        for (int p = 0; p < Pass; ++p) {
            if (p >= np) break;
#pragma unroll
            for (int r = 0; r < 2; ++r) partial[p][wave][r][lane] = s0[p][r];
        }
        __syncthreads();
        if (wave < np) {
            const int out_slot = uniform_load(&order[first + base_p + wave]);
            float out[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float l4[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) l4[i] = partial[wave][i][r][lane] + partial[wave][i + 4][r][lane];
                out[r] = (l4[0] + l4[2]) + (l4[1] + l4[3]);
            }
            reinterpret_cast<float2*>(y + out_slot * latent + rt * D::tile_rows)[lane] = make_float2(out[0], out[1]);
        }
        if (base_p + Pass < live) __syncthreads();
    }
}

void launch_ws_down_tiled(const MxBank& w, BatchScratch& b, float* y, int glimit, hipStream_t s) {
    using D = mx_planes::DownTiled;
    mx_ws_down_tiled<<<dim3(D::row_tiles, glimit), 512, 0, s>>>(
        static_cast<const Words*>(w.data), w.raw,
        b.group_tiles, b.group_counts, b.group_order, b.packed, y, w.bias);
}

void mx_batch_pair(const MxBank& up, const MxBank& down, BatchScratch& b, int n, hipStream_t s) {
    const int count = n*picks;
    pack<latent/32><<<n*latent/64, 64, 0, s>>>(b.z, b.packed);
    HIP_OK(hipGetLastError());
    const int glimit = group_bound(count);
    mx_group_tiles<<<1, experts, 0, s>>>(b.ids, b.group_order, b.group_tiles, b.group_counts, count, glimit);
    HIP_OK(hipGetLastError());
    if (up.raw) launch_ws_planes<true>(up, b, b.h, glimit, s);
    else mx_ws_up<<<dim3(hidden/32, glimit), 128, 0, s>>>(up.data, b.group_tiles, b.group_counts, b.group_order, b.packed, b.h);
    HIP_OK(hipGetLastError());
    pack<hidden/32><<<count*hidden/64, 64, 0, s>>>(b.h, b.packed);
    HIP_OK(hipGetLastError());
    if (down.tiled) launch_ws_down_tiled(down, b, b.rows, glimit, s);
    else if (down.raw) launch_ws_planes<false>(down, b, b.rows, glimit, s);
    else mx_ws_down<<<dim3(latent/mx_down_rows, glimit), mx_down_threads, 0, s>>>(
        down.data, b.group_tiles, b.group_counts, b.group_order, b.packed, b.rows);
    HIP_OK(hipGetLastError());
}
