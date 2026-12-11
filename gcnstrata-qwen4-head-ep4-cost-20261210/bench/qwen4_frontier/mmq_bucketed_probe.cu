// Preserve each original 16-expert group's selected tile, merge equal-J
// groups into one useful-CTA grid. Compiled only by the explicit micro target.
#include "mmq_bucketed_probe.hpp"
#include "common.cuh"
#include "mmq.cuh"
#include <climits>
#include <cstdint>

namespace strata::prefill::mmq::probe {
namespace {
struct BucketPlan {
    const void* weights[kMaxExperts] = {};
    int prefix[kMaxExperts + 1] = {};
    uint8_t expert[kMaxExperts] = {};
    int n = 0;
};
static_assert(sizeof(BucketPlan) <= 3584, "leave room for all arguments within a 4-KiB kernarg payload");

template<ggml_type T, int J>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(T,J,false),ggml_cuda_mmq_get_occupancy(T,J,false))
__global__ void bucketed_mmq(BucketPlan plan, const int* xq, const int32_t* bounds,
                            const int32_t* ids, float* dst, int bpr, int total, int rows, int ld) {
    constexpr int I = ggml_cuda_mmq_get_I(T,J,false);
    static_assert(I == 64 || I == 128);
    static_assert(ggml_cuda_mmq_get_K_vram(T,J,false) == 256);
    static_assert(!ggml_cuda_mmq_get_stream_k(T,J,false));
    int lo = 0, hi = plan.n - 1;
    const int column = blockIdx.y;
    while(lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if(plan.prefix[mid] <= column) lo = mid; else hi = mid - 1;
    }
    const int e = plan.expert[lo];
    const int start = bounds[e] + (column - plan.prefix[lo]) * J;
    const int left = bounds[e + 1] - start;
    if(left <= 0) return;
    const int i = blockIdx.x * I;
    extern __shared__ int out_ids[];
    const int lane = threadIdx.y * 64 + threadIdx.x;
    if(lane < J) out_ids[lane] = lane < left ? ids[start + lane] : 0;
    __syncthreads();
    mul_mat_q_process_tile<T,J,false,false>((const char*)plan.weights[lo],i*bpr,
        xq + start * (sizeof(block_q8_1_mmq)/sizeof(int)),out_ids,dst+i,
        nullptr,nullptr,bpr,total,ld,rows-i-1,left-1,0,bpr);
}

int selected_j(ggml_type type, int rows, int cc, size_t smpbo) {
    int best = 0, tiles = INT_MAX;
    for(int j = 8; j <= 128 && tiles > 1; j += 8) {
        const auto c = ggml_cuda_mmq_get_config(type,j,false,cc);
        if(c.type == GGML_TYPE_COUNT) continue;
        const int n = (rows + c.J - 1)/c.J;
        if(mmq_get_nbytes_shared(c,cc) <= smpbo && n < tiles) {best = j; tiles = n;}
    }
    return best;
}

template<ggml_type T, int J>
void launch(const Product& p, const BucketPlan& plan, cudaStream_t stream, BucketReceipt* receipt) {
    const auto& d = ggml_cuda_info().devices[ggml_cuda_get_device()];
    const auto c = ggml_cuda_mmq_get_config(T,J,false,d.cc);
    const size_t shared = mmq_get_nbytes_shared(c,d.cc);
    GGML_ASSERT(!c.stream_k && !c.fallback && p.w_rows % c.I == 0 && p.w_cols % c.K_vram == 0);
    const dim3 grid(p.w_rows/c.I,plan.prefix[plan.n],1), threads(64,c.nthreads/64);
    bucketed_mmq<T,J><<<grid,threads,shared,stream>>>(plan,(const int*)p.xq,p.bounds,p.ids,p.dst,
        p.w_cols/ggml_blck_size(T),p.total_rows,p.w_rows,p.ld_dst);
    if(receipt) {++receipt->launches; receipt->ctas += (uint64_t)grid.x * grid.y;}
}

template<ggml_type T>
void run(const BucketRequest& request, cudaStream_t stream, BucketReceipt* receipt) {
    const auto& p = request.product;
    const auto& d = ggml_cuda_info().devices[ggml_cuda_get_device()];
    constexpr int widths[7] = {8,16,24,32,40,48,64};
    BucketPlan plans[7];
    int at = 0;
    for(int g = 0; g < request.group_count; ++g) {
        const auto& group = request.groups[g];
        GGML_ASSERT(group.first == at && group.n > 0 && group.n <= 16 && at+group.n <= p.n);
        const int best = selected_j(T,p.tile_hint > 0 ? p.tile_hint : group.max_rows,d.cc,d.smpbo);
        int wi = 0; while(wi < 7 && widths[wi] != best) ++wi;
        GGML_ASSERT(wi < 7);
        auto& plan = plans[wi];
        int max_rows = 0;
        for(int e = at; e < at + group.n; ++e) {
            const int count = p.host_bounds[e+1] - p.host_bounds[e];
            GGML_ASSERT(count > 0 && request.weights[e] && plan.n < kMaxExperts);
            if(count > max_rows) max_rows = count;
            const int z = plan.n++;
            plan.expert[z] = (uint8_t)e;
            plan.weights[z] = request.weights[e];
            plan.prefix[z+1] = plan.prefix[z] + (count + best - 1)/best;
        }
        GGML_ASSERT(max_rows == group.max_rows);
        if(receipt) {
            ++receipt->selected_j_groups[best];
            const auto c = ggml_cuda_mmq_get_config(T,best,false,d.cc);
            receipt->rectangular_ctas += (uint64_t)(p.w_rows/c.I)*group.n*((group.max_rows+best-1)/best);
        }
        at += group.n;
    }
    GGML_ASSERT(at == p.n);
    for(int wi = 0; wi < 7; ++wi) if(plans[wi].n) {
#define BUCKET(J) case J: launch<T,J>(p,plans[wi],stream,receipt); break
        switch(widths[wi]) {
            BUCKET(8); BUCKET(16); BUCKET(24); BUCKET(32); BUCKET(40); BUCKET(48); BUCKET(64);
            default: GGML_ABORT("unexpected Qwen4 bucket width");
        }
#undef BUCKET
    }
}
} // namespace

void run_bucketed(const BucketRequest& request, void* stream, BucketReceipt* receipt) {
    const auto& p = request.product;
    GGML_ASSERT(p.qwen4_resident && qwen4_tab_fits(p.type,p.w_rows,p.w_cols) &&
        p.n > 0 && p.n <= kMaxExperts && request.group_count > 0 && request.group_count <= kMaxGroups &&
        p.host_bounds && p.bounds && p.ids && p.xq && p.dst && !p.y_scale && !p.last_tile &&
        p.ld_dst == p.w_rows && p.host_bounds[0] == 0 && p.host_bounds[p.n] == p.total_rows);
    if(receipt) *receipt = BucketReceipt{};
    switch(p.type) {
        case GGML_TYPE_Q4_K: run<GGML_TYPE_Q4_K>(request,(cudaStream_t)stream,receipt); break;
        case GGML_TYPE_Q5_K: run<GGML_TYPE_Q5_K>(request,(cudaStream_t)stream,receipt); break;
        case GGML_TYPE_Q6_K: run<GGML_TYPE_Q6_K>(request,(cudaStream_t)stream,receipt); break;
        case GGML_TYPE_IQ4_XS: run<GGML_TYPE_IQ4_XS>(request,(cudaStream_t)stream,receipt); break;
        default: GGML_ABORT("unsupported Qwen4 bucket type");
    }
    const auto error = cudaGetLastError();
    if(error != cudaSuccess) GGML_ABORT("Qwen4 bucket launch: %s",cudaGetErrorString(error));
}
} // namespace strata::prefill::mmq::probe
