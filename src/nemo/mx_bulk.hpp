#pragma once

// Included inside nemo::moe_detail from mx_batch.hpp. Lab arms for the grouped
// H5MX1 projections (n >= 64), selected by NEMO_D13_BULK. Banks, tiles, int32
// block sums, block order per lane and xor trees are those of mx_ws_planes.
//
// lean:  same reads. One reduce-scatter per bundle of picks, so activation and
//        store run once per output; 24-bit digit merge; pick list loaded one
//        bundle ahead; Down in 4-wave instead of 8-wave workgroups.
// share: lean, and one activation read serves more rows. Up stages a bundle in
//        LDS for its 16 row pairs. Down owns four rows per lane, not two.
enum class BulkArm { Control, Lean, Share };
struct BulkPlan {
    BulkArm up = BulkArm::Control, down = BulkArm::Control;
    bool selected = false;
};
inline const char* bulk_name(BulkArm arm) {
    return arm == BulkArm::Control ? "control" : arm == BulkArm::Lean ? "lean" : "share";
}
// ARM for both projections or UP+DOWN.
inline BulkPlan parse_bulk(std::string_view text) {
    const auto arm = [](std::string_view name) {
        for (BulkArm a : {BulkArm::Control, BulkArm::Lean, BulkArm::Share})
            if (name == bulk_name(a)) return a;
        throw std::runtime_error("invalid NEMO_D13_BULK");
    };
    const auto split = text.find('+');
    const BulkArm up = arm(text.substr(0, split));
    return {up, split == text.npos ? up : arm(text.substr(split+1)), true};
}
inline const BulkPlan& bulk_plan() {
    static const BulkPlan plan = [] {
        const char* p = std::getenv("NEMO_D13_BULK");
        return p ? parse_bulk(p) : BulkPlan{};
    }();
    return plan;
}

// Pairs launched on H5MX1 banks. Stock banks never reach an arm or a counter.
struct BulkUse { std::atomic<unsigned long long> pairs{0}, full{0}, tokens{0}; };
inline BulkUse bulk_use;
inline void bulk_count(int n) {
    bulk_use.pairs.fetch_add(1, std::memory_order_relaxed);
    if (n == batch_capacity) bulk_use.full.fetch_add(1, std::memory_order_relaxed);
    bulk_use.tokens.fetch_add(n, std::memory_order_relaxed);
}
// Cumulative. Called after a prompt forward: the engine leaves through _Exit,
// so a destructor would not report.
inline void bulk_report() {
    const auto& plan = bulk_plan();
    if (!plan.selected) return;
    std::ostringstream line;
    line << "d13 bulk up=" << bulk_name(plan.up) << " down=" << bulk_name(plan.down)
         << " pairs=" << bulk_use.pairs << " full=" << bulk_use.full << " tokens=" << bulk_use.tokens << '\n';
    std::cerr << line.str();
}

// Outputs which one bundle scatters over a lane group.
constexpr int bulk_values = 8;
// The pick list is read up to two bundles past a tile, inside BatchScratch.
static_assert(offsetof(BatchScratch, packed) > offsetof(BatchScratch, group_order) &&
              sizeof(BatchScratch::packed) >= 2*bulk_values*sizeof(int));

// |sum of 32 products| <= 32*12*127. State the 24-bit range so that the
// product is v_mul_i32_i24 instead of a multi-cycle v_mul_lo_u32.
__device__ __forceinline__ int times254(int v) { return (int(unsigned(v) << 8) >> 8) * 254; }

template<int D>
__device__ __forceinline__ float lane_xor(float v) {
    if constexpr (D == 32) return __shfl_xor(v, 32, 64);
    else if constexpr (D == 8) return gate_detail::row_move<0x128>(v);
    else if constexpr (D == 2) return gate_detail::row_move<0x4e>(v);
    else if constexpr (D == 1) return gate_detail::row_move<0xb1>(v);
    else {
        static_assert(D == 16 || D == 4);
        return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (D << 10) | 31));
    }
}

// mx_single::reduce for H values on G lanes: partners G/2, ..., 1 in the same
// order, but each half of the group continues with half of the values. Lane l
// ends with value l*H/G (Down: valid on every eighth lane only).
template<int G, int H>
__device__ __forceinline__ float bulk_scatter(float* v, int lane) {
    if constexpr (G == 1) return v[0];
    else if constexpr (H == 1) {
        static_assert(G == 8);
        return mx_single::reduce<8>(v[0]);
    } else {
        const bool upper = lane & (G/2);
#pragma unroll
        for (int i = 0; i < H/2; ++i) {
            const float keep = upper ? v[i+H/2] : v[i], send = upper ? v[i] : v[i+H/2];
            v[i] = keep + lane_xor<G/2>(send);
        }
        return bulk_scatter<G/2, H/2>(v, lane);
    }
}

// One pick against R decoded rows. The high-digit chain times 254 seeds the
// low-digit chain: the same int32 as hi*254 + lo. Digits load just before use
// to leave the scheduler room below the next VGPR step.
template<int Lanes, int J, int R, int Blocks>
__device__ __forceinline__ void bulk_pick(const ActivationRow<Blocks>& a, int lane, const unsigned (&q)[J][R][8],
                                          const float (&scale)[J][R], float* v) {
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int b = lane + j*Lanes;
        int sum[R] = {};
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const Words digit = a.digit[d][b];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (d == 2) sum[r] = times254(sum[r]);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    sum[r] = __builtin_amdgcn_sdot4(q[j][r][4*(d&1)+k], digit[k], sum[r], false);
            }
        }
        const float factor = a.scale[b];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float dot = float(sum[r]) * factor;
            v[r] += scale[j][r] * (0.5f * dot);
        }
    }
}

template<int J, int R>
__device__ __forceinline__ void bulk_unpack(const Words (&w)[J][R], unsigned (&q)[J][R][8]) {
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int k = 0; k < 8; ++k) q[j][r][k] = mx_single::unpack(w[j][r][k&3] >> (k >= 4 ? 4 : 0));
}

template<int N>
__device__ __forceinline__ void bulk_slots(const int* list, int (&slot)[N]) {
#pragma unroll
    for (int i = 0; i < N; ++i) slot[i] = uniform_load(list + i);
}
// Lane-dependent choice from a wave-uniform bundle, without a waterfall loop.
template<int N>
__device__ __forceinline__ int bulk_slot(const int (&slot)[N], int i) {
    int v = slot[0];
#pragma unroll
    for (int k = 1; k < N; ++k) v = i == k ? slot[k] : v;
    return v;
}

// Thread t moves 16-byte word t of each activation row: one coalesced read per
// pick and wave where direct reads return every word to eight lanes.
template<int N, class Panel>
__device__ __forceinline__ void bulk_fetch(const Panel* x, const int (&slot)[N], int left, int t, Words (&next)[N]) {
    if (t < int(sizeof(Panel)/sizeof(Words))) {
#pragma unroll
        for (int i = 0; i < N; ++i)
            if (i < left) next[i] = reinterpret_cast<const Words*>(x + slot[i]/picks)[t];
    }
}
template<int N, class Panel>
__device__ __forceinline__ void bulk_stage(const Words (&next)[N], int left, int t, Panel (&panel)[N]) {
    if (t < int(sizeof(Panel)/sizeof(Words))) {
#pragma unroll
        for (int i = 0; i < N; ++i)
            if (i < left) reinterpret_cast<Words*>(panel + i)[t] = next[i];
    }
}

template<bool Stage>
__global__ void __launch_bounds__(128)
bulk_up(const Words* __restrict__ bank, const unsigned* __restrict__ tiles, const int* __restrict__ counts,
        const int* __restrict__ order, const Packed* __restrict__ packed, float* __restrict__ y) {
    constexpr int rows = hidden, lanes = 8, blocks = latent/32, J = blocks/lanes, R = 2, bundle = bulk_values/R;
    using Panel = ActivationRow<blocks>;
    static_assert(sizeof(Panel) % sizeof(Words) == 0 && sizeof(Panel) <= 128*sizeof(Words));
    [[maybe_unused]] __shared__ Panel panel[bundle]; // 6.4 KiB, Stage only
    const unsigned tile = uniform_load(tiles + blockIdx.y);
    if (tile == ~0u) return;
    const int live = uniform_load(counts + blockIdx.y);
    const int* list = order + (tile & ((1u << offset_bits)-1));
    const int expert = tile >> offset_bits;
    const int t = threadIdx.x, lane = threadIdx.x % lanes;
    const int row = blockIdx.x*32 + R*(threadIdx.x / lanes);
    const int base = (expert*rows + row)*blocks + lane;
    const int wave = blockIdx.x*2 + __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const Panel* x = reinterpret_cast<const Panel*>(packed);

    int slot[bundle];
    bulk_slots(list, slot);
    [[maybe_unused]] Words next[bundle];
    if constexpr (Stage) bulk_fetch(x, slot, live, t, next);
    const auto pairs = wave_planes<true>(bank, expert*mx_planes::Shape<true>::waves + wave);
    Words w[J][R];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r) w[j][r] = bank[base + j*lanes + r*blocks];
    if constexpr (Stage) {
        // Weight reads are in flight before the first wait on activations.
        __builtin_amdgcn_sched_barrier(0);
        bulk_stage(next, live, t, panel);
        __builtin_amdgcn_sched_barrier(0);
    }
    float scale[J][R];
    wave_scales<true>(pairs, nullptr, threadIdx.x % 64, 0, scale);
    unsigned q[J][R][8];
    bulk_unpack(w, q);
    if constexpr (Stage) __syncthreads();
#pragma unroll 1
    for (int p = 0;;) {
        int ahead[bundle];
        bulk_slots(list + p + bundle, ahead);
        float v[bulk_values] = {};
#pragma unroll
        for (int i = 0; i < bundle; ++i)
            if (p + i < live) {
                if constexpr (Stage) bulk_pick<lanes>(panel[i], lane, q, scale, v + R*i);
                else bulk_pick<lanes>(x[slot[i]/picks], lane, q, scale, v + R*i);
            }
        // Lane l owns row l%2 of pick l/2.
        const float out = activate(bulk_scatter<lanes, bulk_values>(v, lane));
        if (p + lane/R < live) y[bulk_slot(slot, lane/R)*rows + row + lane%R] = out;
        p += bundle;
        if (p >= live) break;
#pragma unroll
        for (int i = 0; i < bundle; ++i) slot[i] = ahead[i];
        if constexpr (Stage) {
            bulk_fetch(x, slot, live - p, t, next);
            __syncthreads(); // both waves have consumed the previous bundle
            bulk_stage(next, live - p, t, panel);
            __syncthreads();
        }
    }
}

// R = 4 halves activation reads per row. Its decoded weights alone take 64
// VGPRs; past 128 in total only one wave fits a SIMD and the arm is pointless.
template<int R>
__global__ void __launch_bounds__(256)
bulk_down(const Words* __restrict__ bank, const unsigned char* __restrict__ raw, const unsigned* __restrict__ tiles,
          const int* __restrict__ counts, const int* __restrict__ order, const Packed* __restrict__ packed,
          float* __restrict__ y, unsigned bias) {
    using Shape = mx_planes::Shape<false>;
    constexpr int rows = latent, lanes = 64, blocks = hidden/32, J = blocks/lanes, bundle = bulk_values/R;
    static_assert(Shape::wave_rows == 2 && Shape::steps == J && (R == 2 || R == 4));
    const unsigned tile = uniform_load(tiles + blockIdx.y);
    if (tile == ~0u) return;
    const int live = uniform_load(counts + blockIdx.y);
    const int* list = order + (tile & ((1u << offset_bits)-1));
    const int expert = tile >> offset_bits;
    const int lane = threadIdx.x % lanes;
    const int row = blockIdx.x*(4*R) + R*__builtin_amdgcn_readfirstlane(threadIdx.x / lanes);
    const int base = (expert*rows + row)*blocks + lane;
    const auto* x = reinterpret_cast<const ActivationRow<blocks>*>(packed);

    int slot[bundle];
    bulk_slots(list, slot);
    // A mask record covers two rows; its escape stays independent.
    WavePlanes<false> planes[R/2];
#pragma unroll
    for (int m = 0; m < R/2; ++m) planes[m] = wave_planes<false>(bank, expert*Shape::waves + row/2 + m);
    Words w[J][R];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r) w[j][r] = bank[base + j*lanes + r*blocks];
    float scale[J][R];
#pragma unroll
    for (int m = 0; m < R/2; ++m) {
        float part[J][2];
        wave_scales<false>(planes[m], raw, lane, bias, part);
#pragma unroll
        for (int j = 0; j < J; ++j) {
            scale[j][2*m] = part[j][0];
            scale[j][2*m+1] = part[j][1];
        }
    }
    unsigned q[J][R][8];
    bulk_unpack(w, q);
#pragma unroll 1
    for (int p = 0;;) {
        int ahead[bundle];
        bulk_slots(list + p + bundle, ahead);
        float v[bulk_values] = {};
#pragma unroll
        for (int i = 0; i < bundle; ++i)
            if (p + i < live) bulk_pick<lanes>(x[slot[i]], lane, q, scale, v + R*i);
        const float out = bulk_scatter<lanes, bulk_values>(v, lane);
        // Lane 8*k owns row k%R of pick k/R.
        const int k = lane/8;
        if (!(lane%8) && p + k/R < live) y[bulk_slot(slot, k/R)*rows + row + k%R] = out;
        p += bundle;
        if (p >= live) break;
#pragma unroll
        for (int i = 0; i < bundle; ++i) slot[i] = ahead[i];
    }
}

// Released kernels for stock banks (no raw pointer) and for control.
void launch_up(const MxBank& w, BatchScratch& b, int glimit, hipStream_t s, BulkArm arm) {
    if (!w.raw) {
        mx_ws_up<<<dim3(hidden/32, glimit), 128, 0, s>>>(w.data, b.group_tiles, b.group_counts, b.group_order, b.packed, b.h);
    } else if (arm == BulkArm::Control) launch_ws_planes<true>(w, b, b.h, glimit, s);
    else {
        (arm == BulkArm::Share ? bulk_up<true> : bulk_up<false>)<<<dim3(hidden/32, glimit), 128, 0, s>>>(
            static_cast<const Words*>(w.data), b.group_tiles, b.group_counts, b.group_order, b.packed, b.h);
    }
    HIP_OK(hipGetLastError());
}

void launch_down(const MxBank& w, BatchScratch& b, int glimit, hipStream_t s, BulkArm arm) {
    if (!w.raw) {
        mx_ws_down<<<dim3(latent/mx_down_rows, glimit), mx_down_threads, 0, s>>>(
            w.data, b.group_tiles, b.group_counts, b.group_order, b.packed, b.rows);
    } else if (arm == BulkArm::Control) launch_ws_planes<false>(w, b, b.rows, glimit, s);
    else {
        const int height = arm == BulkArm::Share ? 16 : 8;
        (arm == BulkArm::Share ? bulk_down<4> : bulk_down<2>)<<<dim3(latent/height, glimit), 256, 0, s>>>(
            static_cast<const Words*>(w.data), w.raw, b.group_tiles, b.group_counts, b.group_order, b.packed, b.rows, w.bias);
    }
    HIP_OK(hipGetLastError());
}
