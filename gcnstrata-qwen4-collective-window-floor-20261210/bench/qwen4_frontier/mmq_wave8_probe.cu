#include "mmq_wave8_probe.hpp"
#include "qwen4_wave8_mmq.cuh" // checked generated shadow; numerical body is byte-identical
#include <climits>

namespace strata::prefill::mmq::probe {
namespace {
__launch_bounds__(512,2)
__global__ void q4k_j64_wave8(WeightTab tab, const int* xq, const int32_t* bounds,
                           const int32_t* ids, float* dst, int bpr, int total, int rows, int ld) {
    constexpr ggml_type T = GGML_TYPE_Q4_K;
    constexpr int J = 64;
    constexpr auto c = ggml_cuda_mmq_get_config(T,J,false);
    // HIP also parses this body in its host pass, where __gfx906__ is absent.
    // The configuration contract is asserted in the actual device pass.
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    static_assert(c.type == T && c.I == 128 && c.J == 64 && c.nthreads == 512 && c.occupancy == 2);
    static_assert(c.K_vram == 256 && !c.stream_k && !c.fallback);
    static_assert(c.sram_layout == GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1 && !c.use_mma_data_layout());
    static_assert(ggml_cuda_get_physical_warp_size() == 64);
    static_assert(J*c.I/c.nthreads == 16); // original four-wave I128 has 32 independent output accumulators
#endif
    const int z = blockIdx.z;
    const int i = blockIdx.x*c.I;
    const int start = bounds[z] + blockIdx.y*J;
    const int left = bounds[z+1] - start;
    if(left <= 0) return;
    extern __shared__ int out_ids[];
    const int lane = threadIdx.y*64 + threadIdx.x;
    if(lane < J) out_ids[lane] = lane < left ? ids[start+lane] : 0;
    __syncthreads();
    mul_mat_q_process_tile<T,J,false,false>((const char*)tab.p[z],i*bpr,
        xq + start*(sizeof(block_q8_1_mmq)/sizeof(int)),out_ids,dst+i,
        nullptr,nullptr,bpr,total,ld,rows-i-1,left-1,0,bpr);
}

int original_selected_j(const Product& p, int cc, size_t smpbo) {
    int best = 0, tiles = INT_MAX;
    const int64_t hint = p.tile_hint > 0 ? p.tile_hint : p.max_rows;
    for(int j = 8; j <= 128 && tiles > 1; j += 8) {
        auto c = ggml_cuda_mmq_get_config(GGML_TYPE_Q4_K,j,false,cc);
        if(c.type == GGML_TYPE_COUNT) continue;
        // Select against the original four-wave table. Candidate Y padding
        // is larger, but it must not alter the selected J or any CTA coordinate.
        if(j == 64) c.nthreads = 256;
        const int n = (hint+c.J-1)/c.J;
        if(mmq_get_nbytes_shared(c,cc) <= smpbo && n < tiles) {best = j; tiles = n;}
    }
    return best;
}
} // namespace

bool try_run_q4k_wave8(const Product& p, void* stream) {
    if(p.type != GGML_TYPE_Q4_K || !p.qwen4_resident || !p.tab ||
       p.w_rows != 1024 || p.w_cols != 2048 || p.n <= 0 || p.max_rows <= 0) return false;
    const auto& d = ggml_cuda_info().devices[ggml_cuda_get_device()];
    GGML_ASSERT(d.cc == GGML_CUDA_CC_VEGA20 && d.warp_size == 64 &&
        p.n <= kGatherGroupMax && p.ld_dst == p.w_rows && !p.y_scale && !p.last_tile &&
        p.bounds && p.ids && p.xq && p.dst && p.host_bounds &&
        p.total_rows > 0 && p.total_rows <= INT_MAX && p.max_rows <= p.total_rows &&
        p.host_bounds[0] >= 0 && p.host_bounds[p.n] <= p.total_rows &&
        !qwen4_compact_requested() && qwen4_tab_fits(p.type,p.w_rows,p.w_cols));
    if(original_selected_j(p,d.cc,d.smpbo) != 64) return false;
    for(int z=0;z<p.n;z++) {
        GGML_ASSERT(p.tab->p[z] && reinterpret_cast<uintptr_t>(p.tab->p[z]) % 16 == 0 &&
            p.host_bounds[z+1] > p.host_bounds[z] &&
            p.host_bounds[z+1]-p.host_bounds[z] <= p.max_rows);
    }
    const auto c = ggml_cuda_mmq_get_config(GGML_TYPE_Q4_K,64,false,d.cc);
    const size_t shared = mmq_get_nbytes_shared(c,d.cc);
    GGML_ASSERT(c.I == 128 && c.J == 64 && c.nthreads == 512 && c.occupancy == 2 &&
        c.K_vram == 256 && !c.stream_k && !c.fallback && !c.use_mma_data_layout(d.cc) &&
        c.sram_layout == GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1 && shared == 30016 && shared <= d.smpbo);
    // This bench owns xq through mmq::q8_bytes: 128 complete 144-byte guard
    // blocks. The unchanged padded Y loop with 512 threads can read 10096
    // bytes beyond the logical matrix, within that 18432-byte guard.
    const dim3 grid(p.w_rows/128,(p.max_rows+63)/64,p.n), threads(64,8);
    q4k_j64_wave8<<<grid,threads,shared,(cudaStream_t)stream>>>(*p.tab,(const int*)p.xq,p.bounds,p.ids,p.dst,
        p.w_cols/ggml_blck_size(GGML_TYPE_Q4_K),p.total_rows,p.w_rows,p.ld_dst);
    const auto error = cudaGetLastError();
    if(error != cudaSuccess) GGML_ABORT("Q4_K J64/eight-wave micro launch: %s",cudaGetErrorString(error));
    if(p.launch_receipt) {
        GGML_ASSERT(p.host_bounds);
        auto& r = *p.launch_receipt; r = LaunchReceipt{};
        r.i = 128; r.j = 64; r.threads = 512; r.shared_bytes = shared;
        r.ctas = r.rectangular_ctas = (uint64_t)grid.x*grid.y*grid.z;
        for(int z=0;z<p.n;z++) {
            const int count = p.host_bounds[z+1]-p.host_bounds[z];
            GGML_ASSERT(count > 0 && count <= p.max_rows);
            r.useful_ctas += (uint64_t)grid.x*((count+63)/64);
        }
    }
    return true;
}
} // namespace strata::prefill::mmq::probe
