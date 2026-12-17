// Included in moe_mmq.cu's private namespace, before the bucket kernels.
#include "../kernels/cuda/plane63_unpack.cuh"

int plane63_mmq_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_PLANE63");
        if (v && !std::strcmp(v, "1")) return 1;
        if (v && !std::strcmp(v, "2")) return 2;
        GGML_ASSERT(!v || !std::strcmp(v, "0"));
        return 0;
    }();
    return mode;
}

// Select distinct kernels so neither unpack path affects the stock MMQ VGPR budget.
template<ggml_type T, class Launch>
void launch_qwen4_layout(int rows, int bpr, Launch launch) {
    if constexpr (T == GGML_TYPE_Q8_0) {
        GGML_ASSERT((rows == 1024 && bpr == 64) || (rows == 2048 && bpr == 16));
        const int mode = plane63_mmq_mode();
        if (mode == 1) return launch.template operator()<1>();
        if (mode == 2) return launch.template operator()<2>();
    }
    launch.template operator()<0>();
}

// One resident tile keeps the original 128-block stride. Only its first
// 3328 bytes are live; 16 stripes each cover 256 consecutive columns.
struct Plane63MmqTile {
    uint2 core[256];
    uint32_t patch[256];
    half2 d[64];
    uint8_t padding[1024];
};
static_assert(offsetof(Plane63MmqTile, patch) == 2048 && offsetof(Plane63MmqTile, d) == 3072);
static_assert(sizeof(Plane63MmqTile) == 128 * sizeof(block_q8_0));

// Adapted from ggml-cuda/mmq.cuh and mmq-load-tiles.cuh, MIT license
// Copyright (c) 2023-2026 The ggml authors (see third_party/ggml/LICENSE).
// Same gfx906 DP4A shared tiles, K order, dot and writeback. The two 8-byte halves
// feed one 256-wide MMQ tile. No half-line reread in the next K iteration.
template<int J, int Mode>
__device__ __forceinline__ void plane63_tile(const void* weights, int row, const int* y,
        const int* ids, float* dst, int total, int ld, int left, int bpr) {
    constexpr auto T = GGML_TYPE_Q8_0;
    constexpr int I = ggml_cuda_mmq_get_I(T, J, false);
    constexpr int nth = ggml_cuda_mmq_get_nthreads(T, J, false);
    constexpr auto txs = mmq_get_dp4a_tile_x_sizes(T, I);
    constexpr auto dot = ggml_cuda_mmq_get_vec_dot<T, J, false>();
    constexpr auto write = ggml_cuda_mmq_get_write_back<T, J, false>();
    constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);
    static_assert(I == 128 && MMQ_TILE_NE_K == 32 && QI8_0 == 8 && QK8_1_MMQ == 128);
    extern __shared__ int data_mul_mat_q[];
    int* ty = data_mul_mat_q + J;
    int* tx = ty + GGML_PAD(J * MMQ_TILE_Y_K, nth);
    auto* df = reinterpret_cast<float*>(tx + txs.qs);
    const int tid = threadIdx.y * 64 + threadIdx.x;
    const auto* base = static_cast<const char*>(weights);
    // GU and Down have 8 and 2 stripes per row. Both divide 16, so K
    // never changes the resident tile. A thread's next row is a whole
    // number of tiles away for both products and both launch geometries.
    static_assert(nth == 256 || nth == 512);
    constexpr int qstep = nth / 16, dstep = nth / 4;
    const int qi = tid / 16, lane = tid % 16, di = tid / 4;
    const int qs = (row + qi) * (bpr / 8), ds = (row + di) * (bpr / 8);
    // Byte offsets within one expert (< 3 MiB) fit the 32-bit VGPR
    // offset of global_load; keep the uniform 64-bit bank base separate.
    static_assert(sizeof(uint2) == 8 && sizeof(half2) == 4);
    constexpr uint32_t pitch = sizeof(Plane63MmqTile);
    const uint32_t step = (qstep * bpr / 128) * pitch;
    const uint32_t qbase = (qs / 16) * pitch, dbase = (ds / 16) * pitch;
    constexpr int yfull = J * MMQ_TILE_Y_K / nth * nth;
    float sum[J * I / nth] = {};
    for (int k = 0; k < bpr; k += 8) {
        // Fixed trip counts matter: tid-based bounds can put each pair
        // of loads behind its own EXEC mask and wait on gfx906.
        const uint32_t p = ((qs & 15) + k / 8) * 16 + lane;
#pragma unroll
        for (int n = 0; n < I / qstep; ++n) {
            const int i = qi + n * qstep;
            const uint32_t off = qbase + n * step;
            const uint32_t core = off + p * 8;
            const uint32_t patch = off + offsetof(Plane63MmqTile, patch) + p * 4;
            const uint4 v = plane63::unpack<Mode>(*reinterpret_cast<const uint2*>(base + core),
                                                  *reinterpret_cast<const uint32_t*>(base + patch));
            tx[i * 65 + 2 * lane] = v.x;
            tx[i * 65 + 2 * lane + 1] = v.y;
            tx[i * 65 + 2 * lane + 32] = v.z;
            tx[i * 65 + 2 * lane + 33] = v.w;
        }
        const uint32_t d = ((ds & 15) + k / 8) * 4 + tid % 4;
#pragma unroll
        for (int n = 0; n < I / dstep; ++n) {
            const int i = di + n * dstep;
            const uint32_t off = dbase + n * 4 * step + offsetof(Plane63MmqTile, d) + d * 4;
            const half2 v = *reinterpret_cast<const half2*>(base + off);
            df[i * 8 + i / 4 + tid % 4] = __low2float(v);
            df[i * 8 + i / 4 + tid % 4 + 4] = __high2float(v);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int* by = y + total * (k / 4 + h) * sz;
#pragma unroll
            for (int t = 0; t < yfull; t += nth) ty[t + tid] = by[t + tid];
            if (yfull + tid < J * MMQ_TILE_Y_K) ty[yfull + tid] = by[yfull + tid];
            __syncthreads();
            dot(tx, ty, sum, h * MMQ_TILE_NE_K);
            __syncthreads();
        }
    }
    write(sum, ids, dst, nullptr, ld, I - 1, left - 1);
}

// Native Qwen4 resident pointer tables. The numerical tile body and its J
// selector are the same pinned GGML MMQ implementation as the gathered arm.
// K is 2048 or 512, so no tile reads beyond a matrix; no cache guard/shadow.
struct Qwen4TilePlan {
    int prefix[kGatherGroupMax + 1] = {};
    int n = 0;
    bool compact = false;
};
template<ggml_type T, int J, int Mode>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(T, J, false), ggml_cuda_mmq_get_occupancy(T, J, false))
__global__ void gfx906_qwen4_tab(WeightTab tab, Qwen4TilePlan plan, const int* xq, const int32_t* bounds,
                               const int32_t* ids, float* dst, int bpr,
                               int total, int rows, int ld) {
    constexpr int I = ggml_cuda_mmq_get_I(T, J, false);
    static_assert(I == 64 || I == 128);
    static_assert(ggml_cuda_mmq_get_K_vram(T, J, false) == 256);
    static_assert(!ggml_cuda_mmq_get_stream_k(T, J, false));
    int z = blockIdx.z, jt = blockIdx.y;
    if (plan.compact) {
        int lo = 0, hi = plan.n - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (plan.prefix[mid] <= jt) lo = mid; else hi = mid - 1;
        }
        z = lo;
        jt -= plan.prefix[z];
    }
    const int i = blockIdx.x * I;
    const int start = bounds[z] + jt * J;
    const int left = bounds[z + 1] - start;
    if (left <= 0) return;
    extern __shared__ int out_ids[];
    const int lane = threadIdx.y * 64 + threadIdx.x;
    if (lane < J) out_ids[lane] = lane < left ? ids[start + lane] : 0;
    __syncthreads();
    if constexpr (Mode != 0) {
        static_assert(T == GGML_TYPE_Q8_0);
        plane63_tile<J, Mode>(tab.p[z], i, xq + start * (sizeof(block_q8_1_mmq) / sizeof(int)),
                              out_ids, dst + i, total, ld, left, bpr);
    } else {
        mul_mat_q_process_tile<T, J, false, false>((const char*)tab.p[z], i * bpr,
            xq + start * (sizeof(block_q8_1_mmq) / sizeof(int)), out_ids, dst + i,
            nullptr, nullptr, bpr, total, ld, rows - i - 1, left - 1, 0, bpr);
    }
}

bool qwen4_tab_type(int type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
           type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ4_XS;
}

bool qwen4_tab_config(int type, int64_t rows, int64_t cols) {
    if (!qwen4_tab_type(type) || !((rows == 1024 && cols == 2048) ||
                                 (rows == 2048 && cols == 512))) return false;
    const auto& info = ggml_cuda_info();
    if (info.device_count <= 0) return false;
    for (int id = 0; id < info.device_count; ++id) {
        const auto& d = info.devices[id];
        if (d.cc != GGML_CUDA_CC_VEGA20 || d.warp_size != 64) return false;
        bool any = false;
        for (int j = 8; j <= 128; j += 8) {
            const auto c = ggml_cuda_mmq_get_config((ggml_type)type, j, false, d.cc);
            if (c.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(c, d.cc) > d.smpbo) continue;
            any = true;
            // Q8_0 also has four wide, non-fallback GCN tiles. Verify the
            // pinned launch geometry before either direct or sorted use.
            if (type == GGML_TYPE_Q8_0 && (c.type != type || c.I != 128 ||
                c.nthreads != (j == 16 ? 256 : 512) || c.occupancy != 2 ||
                c.sram_layout != GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0)) return false;
            if ((j > 64 && (type != GGML_TYPE_Q8_0 || j % 16)) || j == 56 || c.J != j || (c.I != 64 && c.I != 128) ||
                c.K_vram != 256 || (c.nthreads != 256 && c.nthreads != 512) ||
                c.stream_k || c.fallback || rows % c.I || cols % c.K_vram) return false;
        }
        if (!any) return false;
    }
    return true;
}

template<ggml_type T>
void run_qwen4_tab(const mmq_args& a, const WeightTab& tab, const int32_t* host_bounds,
                   LaunchReceipt* receipt, cudaStream_t s) {
    const auto& d = ggml_cuda_info().devices[ggml_cuda_get_device()];
    int best = 0, ntiles = INT_MAX;
    size_t shared = 0;
    // Exactly the first-minimum ncols_opt selector of mul_mat_q_switch_J.
    for (int j = 8; j <= 128 && ntiles > 1; j += 8) {
        const auto c = ggml_cuda_mmq_get_config(T, j, false, d.cc);
        if (c.type == GGML_TYPE_COUNT) continue;
        const size_t bytes = mmq_get_nbytes_shared(c, d.cc);
        const int n = (a.ncols_opt + c.J - 1) / c.J;
        if (bytes <= d.smpbo && n < ntiles) { best = j; ntiles = n; shared = bytes; }
    }
    GGML_ASSERT(best > 0);
    Qwen4TilePlan plan;
    plan.n = a.nchannels_y;
    plan.compact = qwen4_compact_requested();
    if (plan.compact) {
        GGML_ASSERT(host_bounds && plan.n > 0 && plan.n <= kGatherGroupMax);
        for (int z = 0; z < plan.n; ++z) {
            const int rows = host_bounds[z + 1] - host_bounds[z];
            GGML_ASSERT(rows >= 0 && rows <= a.ncols_max);
            plan.prefix[z + 1] = plan.prefix[z] + (rows + best - 1) / best;
        }
        GGML_ASSERT(plan.prefix[plan.n] > 0);
    }
    auto launch = [&]<int J>() {
        const auto c = ggml_cuda_mmq_get_config(T, J, false, d.cc);
        const dim3 grid(a.nrows_x / c.I,
            plan.compact ? plan.prefix[plan.n] : (a.ncols_max + J - 1) / J,
            plan.compact ? 1 : a.nchannels_y);
        const dim3 threads(64, c.nthreads / 64);
        launch_qwen4_layout<T>(a.nrows_x, a.stride_row_x, [&]<int Mode>() {
            gfx906_qwen4_tab<T, J, Mode><<<grid, threads, shared, s>>>(tab, plan, a.y, a.expert_bounds,
                a.ids_dst, a.dst, a.stride_row_x, a.ncols_y, a.nrows_x, a.nrows_dst);
        });
        if (receipt) {
            // Read only the caller's host mirror. No diagnostic GPU work or
            // synchronization; aggregate these after each owner chunk.
            GGML_ASSERT(host_bounds);
            uint64_t useful_columns = 0;
            for (int z = 0; z < plan.n; ++z) {
                const int rows = host_bounds[z + 1] - host_bounds[z];
                GGML_ASSERT(rows >= 0 && rows <= a.ncols_max);
                useful_columns += (rows + J - 1) / J;
            }
            receipt->i = c.I; receipt->j = J; receipt->threads = c.nthreads;
            receipt->compact = plan.compact; receipt->shared_bytes = shared;
            receipt->ctas = (uint64_t)grid.x * grid.y * grid.z;
            receipt->rectangular_ctas = (uint64_t)grid.x * ((a.ncols_max + J - 1) / J) * plan.n;
            receipt->useful_ctas = (uint64_t)grid.x * useful_columns;
        }
    };
#define QWEN4_TAB(J) case J: launch.template operator()<J>(); break
    if constexpr (T == GGML_TYPE_Q8_0) {
        if (best > 64) {
            switch (best) {
                QWEN4_TAB(80); QWEN4_TAB(96); QWEN4_TAB(112); QWEN4_TAB(128);
                default: GGML_ABORT("unexpected gfx906 Qwen4 Q8 pointer-table width");
            }
            return;
        }
    }
    switch (best) {
        QWEN4_TAB(8); QWEN4_TAB(16); QWEN4_TAB(24); QWEN4_TAB(32);
        QWEN4_TAB(40); QWEN4_TAB(48); QWEN4_TAB(64);
        default: GGML_ABORT("unexpected gfx906 Qwen4 pointer-table tile");
    }
#undef QWEN4_TAB
}
