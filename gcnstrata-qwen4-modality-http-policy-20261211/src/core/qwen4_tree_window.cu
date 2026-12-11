#include "strata/core/qwen4_tree_window.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::core {
namespace {
void ck(cudaError_t e, const char* where) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("Qwen4 tree ") + where + ": " + cudaGetErrorString(e));
}
struct OnDevice {
    int old;
    explicit OnDevice(int d) { ck(cudaGetDevice(&old), "get device"); ck(cudaSetDevice(d), "set device"); }
    ~OnDevice() { (void) cudaSetDevice(old); }
};
struct RowPlane {
    float* rows;
    uint64_t row_words, scratch_words;
    uint32_t first_block, last_block;
};
constexpr int Block = 128, WordsPerBlock = Block * 4;

// Bitwise row permutations, with a disjoint scratch image before any source
// plane is overwritten. Plane bounds are block-aligned; no inter-CTA ordering
// is needed between the two stream-ordered kernels.
template<bool Gather>
__global__ void reorder(const RowPlane* planes, int n, const int32_t* path,
                         float* scratch, int rows) {
    const unsigned b = blockIdx.x;
    int lo = 0, hi = n;
    while (lo < hi) {
        const int m = (lo + hi) / 2;
        if (b < planes[m].last_block) hi = m;
        else lo = m + 1;
    }
    if (lo >= n) return;
    const RowPlane p = planes[lo];
    const uint64_t word = uint64_t(b - p.first_block) * WordsPerBlock + threadIdx.x * 4;
    if (word >= p.row_words * rows) return;
    const uint64_t row = word / p.row_words, col = word % p.row_words;
    if constexpr (Gather) {
        const float* src = p.rows + uint64_t(path[row]) * p.row_words + col;
        float* dst = scratch + p.scratch_words + word;
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    } else {
        const float* src = scratch + p.scratch_words + word;
        float* dst = p.rows + word;
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    }
}

__global__ void ple_parent(const Qwen4TokenTree* plan, int row, float* hist,
                            const float* prefix, const float* snapshots, size_t words) {
    const size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i >= words) return;
    const int parent = plan->parent[row];
    const float* src = parent < 0 ? prefix : snapshots + size_t(parent) * words;
    *reinterpret_cast<uint4*>(hist + i) = *reinterpret_cast<const uint4*>(src + i);
}
} // namespace

struct Qwen4TreeWindow::Impl {
    int device = -1, max_t = 0;
    int qsa_layers = 0, max_cells = 0;
    std::vector<void*> qsa_allocations;
    kernels::Qwen4QsaTreeIndexer indexer;
    std::vector<kernels::QsaAttnPools> nodes;
    int32_t* tables = nullptr;
    int32_t* node_steps = nullptr;
    int32_t* node_table = nullptr;
    uint32_t* error_device = nullptr;
    uint32_t* error_host = nullptr;
    int32_t* active_host = nullptr;
    int32_t* active_device = nullptr;
    size_t ple_words = 0, bytes = 0;
    uint32_t blocks = 0;
    int nplanes = 0;
    bool prepared = false, canonical = false;
    Qwen4TokenTree* host = nullptr;
    Qwen4TokenTree* plan = nullptr;
    int32_t* host_rows = nullptr;
    int32_t* path = nullptr;
    RowPlane* planes = nullptr;
    float* scratch = nullptr;
    float* checkpoint = nullptr;
    int gdn_first = 0, gdn_layers = 0, micro_cap = 0;
    Qwen4TreeMicroPlan* host_micro = nullptr;
    Qwen4TreeMicroPlan* micro = nullptr;
    float* ple_prefix = nullptr;
    cudaGraphExec_t gather = nullptr;

    ~Impl() {
        if (device < 0) return;
        int old = 0; (void) cudaGetDevice(&old); (void) cudaSetDevice(device);
        if (gather) cudaGraphExecDestroy(gather);
        for (void* p : {(void*) plan, (void*) path, (void*) planes, (void*) scratch,
                        (void*) checkpoint, (void*) ple_prefix, (void*) micro}) if (p) cudaFree(p);
        if (host) cudaFreeHost(host);
        if (host_rows) cudaFreeHost(host_rows);
        if (host_micro) cudaFreeHost(host_micro);
        for (void* q : qsa_allocations) cudaFree(q);
        if (error_host) cudaFreeHost(error_host);
        if (active_host) cudaFreeHost(active_host);
        (void) cudaSetDevice(old);
    }
};

Qwen4TreeWindow::Qwen4TreeWindow(int device, int max_t, const std::vector<Plane>& rows,
                                 size_t ple_words, int qsa_layers, int max_cells, cudaStream_t stream,
                                 int gdn_first, int gdn_layers, int micro_cap): p_(std::make_unique<Impl>()) {
    auto& p = *p_;
    if (device < 0 || max_t < 2 || max_t > 8 || rows.empty() || rows.size() > 64 ||
        ple_words % 4 || qsa_layers < 1 || qsa_layers > 16 || max_cells < 8 ||
        max_cells > 350000 || !stream) throw std::invalid_argument("Qwen4 tree: invalid scratch geometry");
    if (micro_cap && ((micro_cap != 2 && micro_cap != 4) || gdn_first < 0 ||
        gdn_layers < 1 || gdn_layers > 8 || gdn_first + gdn_layers > 30))
        throw std::invalid_argument("Qwen4 tree: invalid per-layer micro checkpoint geometry");
    p.device = device; p.max_t = max_t; p.ple_words = ple_words;
    p.gdn_first = gdn_first; p.gdn_layers = gdn_layers; p.micro_cap = micro_cap;
    const OnDevice on(device);
    std::vector<RowPlane> table;
    size_t words = 0;
    for (const auto& row : rows) {
        if (!row.rows || (uintptr_t(row.rows) & 15) || !row.row_words || row.row_words % 4 ||
            row.row_words > (1u << 24)) throw std::invalid_argument("Qwen4 tree: invalid canonical row plane");
        const size_t nb = (row.row_words * max_t + WordsPerBlock - 1) / WordsPerBlock;
        if (nb > std::numeric_limits<uint32_t>::max() - p.blocks)
            throw std::invalid_argument("Qwen4 tree: canonical plane grid overflow");
        table.push_back({row.rows, row.row_words, words, p.blocks, uint32_t(p.blocks + nb)});
        p.blocks += nb; words += row.row_words * max_t;
    }
    p.nplanes = table.size();
    ck(cudaHostAlloc((void**) &p.host, sizeof(Qwen4TokenTree), cudaHostAllocDefault), "plan host allocation");
    ck(cudaHostAlloc((void**) &p.host_rows, 8 * sizeof(int32_t), cudaHostAllocDefault), "path host allocation");
    *p.host = Qwen4TokenTree{}; std::fill_n(p.host_rows, 8, 0);
    ck(cudaMalloc((void**) &p.plan, sizeof(Qwen4TokenTree)), "plan allocation");
    ck(cudaMalloc((void**) &p.path, 8 * sizeof(int32_t)), "path allocation");
    ck(cudaMalloc((void**) &p.planes, table.size() * sizeof(RowPlane)), "plane allocation");
    ck(cudaMemcpy(p.planes, table.data(), table.size() * sizeof(RowPlane), cudaMemcpyHostToDevice), "plane upload");
    ck(cudaMalloc((void**) &p.scratch, words * sizeof(float)), "canonical scratch allocation");
    const size_t state_words = size_t(micro_cap ? gdn_layers * Qwen4TreeMicroPlan::kSlots : max_t) * 128 * 32 * 128;
    ck(cudaMalloc((void**) &p.checkpoint, state_words * sizeof(float)), "GDN checkpoint allocation");
    if (ple_words) ck(cudaMalloc((void**) &p.ple_prefix, ple_words * sizeof(float)), "PLE prefix allocation");
    p.bytes = (words + state_words + ple_words) * sizeof(float) + sizeof(Qwen4TokenTree) +
              8 * sizeof(int32_t) + table.size() * sizeof(RowPlane);
    if (micro_cap) {
        ck(cudaHostAlloc((void**) &p.host_micro, sizeof(Qwen4TreeMicroPlan), cudaHostAllocDefault), "micro plan host allocation");
        *p.host_micro = Qwen4TreeMicroPlan{};
        ck(cudaMalloc((void**) &p.micro, sizeof(Qwen4TreeMicroPlan)), "micro plan allocation");
        p.bytes += sizeof(Qwen4TreeMicroPlan);
    }
    p.qsa_layers=qsa_layers; p.max_cells=max_cells;
    const auto alloc=[&](size_t n) {
        void* q=nullptr;ck(cudaMalloc(&q,n),"QSA tree scratch allocation");
        p.qsa_allocations.push_back(q);p.bytes+=n;return q;
    };
    p.indexer.pooled=static_cast<float*>(alloc(8*3*128*4));
    p.indexer.tail=static_cast<float*>(alloc(8*3*128*4));
    p.indexer.dead=static_cast<float*>(alloc(128*4));
    p.indexer.block_pos=static_cast<int32_t*>(alloc(8*4));
    p.tables=static_cast<int32_t*>(alloc(size_t(8)*((max_cells+3)/4)*4));
    p.node_steps=static_cast<int32_t*>(alloc(8*kernels::kStepCount*4));
    p.node_table=static_cast<int32_t*>(alloc(2*4));
    p.error_device=static_cast<uint32_t*>(alloc(4));
    ck(cudaHostAlloc((void**)&p.error_host,4,cudaHostAllocDefault),"QSA status host allocation");
    *p.error_host=0;
    p.active_device=static_cast<int32_t*>(alloc(4));
    ck(cudaHostAlloc((void**)&p.active_host,4,cudaHostAllocDefault),"QSA commit control host allocation");
    *p.active_host=0;
    ck(cudaMemset(p.active_device,0,4),"QSA initial inactive control");
    int32_t node_steps[8*kernels::kStepCount]={},node_table[2]={0,1};
    for(int r=0;r<8;++r)kernels::qsa_step_fill(node_steps+r*kernels::kStepCount,r,kernels::qsa_real_shapes());
    ck(cudaMemcpy(p.node_steps,node_steps,sizeof(node_steps),cudaMemcpyHostToDevice),"node step upload");
    ck(cudaMemcpy(p.node_table,node_table,sizeof(node_table),cudaMemcpyHostToDevice),"node table upload");
    p.nodes.resize(qsa_layers);
    for(auto& node:p.nodes) {
        node.k_q=static_cast<int8_t*>(alloc(8*512));node.v_q=static_cast<int8_t*>(alloc(8*512));
        node.k_scale=static_cast<uint16_t*>(alloc(8*8*2));node.v_scale=static_cast<uint16_t*>(alloc(8*8*2));
        node.page_table=p.node_table;
    }
    cudaGraph_t graph = nullptr;
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "gather capture begin");
    bool capturing = true;
    try {
        ck(cudaMemcpyAsync(p.path, p.host_rows, 8 * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "capture accepted path");
        reorder<true><<<p.blocks, Block, 0, stream>>>(p.planes, p.nplanes, p.path, p.scratch, max_t);
        reorder<false><<<p.blocks, Block, 0, stream>>>(p.planes, p.nplanes, p.path, p.scratch, max_t);
        ck(cudaGetLastError(), "canonical gather capture kernels");
        const auto end = cudaStreamEndCapture(stream, &graph);
        capturing = false;
        ck(end, "gather capture end");
    } catch (...) {
        if (capturing) (void) cudaStreamEndCapture(stream, &graph);
        if (graph) cudaGraphDestroy(graph);
        throw;
    }
    const auto e = cudaGraphInstantiate(&p.gather, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph); ck(e, "gather instantiate");
    ck(cudaGraphUpload(p.gather, stream), "gather upload");
    ck(cudaStreamSynchronize(stream), "gather upload sync");
}
Qwen4TreeWindow::~Qwen4TreeWindow() = default;

void Qwen4TreeWindow::stage(const Qwen4TokenTree& tree) {
    auto& p = *p_;
    if (tree.n < 2 || tree.n > p.max_t || p.prepared)
        throw std::invalid_argument("Qwen4 tree: pending/uncommitted window or invalid extent");
    // Reconstruct all derived mappings. Caller-supplied ancestor/position fields
    // are never trusted, and host/device n is exactly the same validated value.
    *p.host = qwen4_token_tree(tree.parent, tree.token, tree.n);
    if (p.micro_cap) *p.host_micro = qwen4_tree_micro_plan(*p.host, p.micro_cap);
    p.prepared = true; p.canonical = false;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
const Qwen4TokenTree& Qwen4TreeWindow::host_plan() const { return *p_->host; }
const Qwen4TokenTree* Qwen4TreeWindow::device_plan() const { return p_->plan; }
bool Qwen4TreeWindow::prepared() const { return p_->prepared; }
bool Qwen4TreeWindow::canonical() const { return p_->canonical; }
void Qwen4TreeWindow::record_plan(cudaStream_t stream) {
    ck(cudaMemcpyAsync(p_->plan, p_->host, sizeof(Qwen4TokenTree), cudaMemcpyHostToDevice, stream), "record plan upload");
    if (p_->micro_cap)
        ck(cudaMemcpyAsync(p_->micro, p_->host_micro, sizeof(Qwen4TreeMicroPlan), cudaMemcpyHostToDevice, stream), "record micro plan upload");
    ck(cudaMemsetAsync(p_->error_device,0,4,stream),"clear tree status");
}
void Qwen4TreeWindow::record_status(cudaStream_t stream) {
    ck(cudaMemcpyAsync(p_->error_host,p_->error_device,4,cudaMemcpyDeviceToHost,stream),"record tree status");
}
void Qwen4TreeWindow::set_commit_active(bool active) {
    if(active&&(!p_->prepared||!p_->canonical))throw std::runtime_error("Qwen4 tree: active commit without canonical path");
    *p_->active_host=active?1:0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
void Qwen4TreeWindow::record_commit_control(cudaStream_t stream) {
    ck(cudaMemcpyAsync(p_->active_device,p_->active_host,4,cudaMemcpyHostToDevice,stream),"record commit control");
    ck(cudaMemsetAsync(p_->error_device,0,4,stream),"clear commit status");
}
const int32_t* Qwen4TreeWindow::commit_active() const { return p_->active_device; }
uint32_t Qwen4TreeWindow::error() const { return *p_->error_host; }
kernels::Qwen4QsaTreeView Qwen4TreeWindow::qsa_view(const int32_t* steps,int n) const {
    const auto* paths=reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(p_->plan)+offsetof(Qwen4TokenTree,at_depth));
    return {paths,steps,n,p_->max_cells};
}
kernels::Qwen4QsaTreeIndexer Qwen4TreeWindow::qsa_indexer() const { return p_->indexer; }
kernels::QsaAttnPools Qwen4TreeWindow::qsa_nodes(int layer) const { return p_->nodes.at(layer); }
int32_t* Qwen4TreeWindow::qsa_tables() const { return p_->tables; }
const int32_t* Qwen4TreeWindow::node_steps() const { return p_->node_steps; }
const int32_t* Qwen4TreeWindow::accepted_path() const { return p_->path; }
uint32_t* Qwen4TreeWindow::error_device() const { return p_->error_device; }
float* Qwen4TreeWindow::gdn_checkpoint() const {
    if(p_->micro_cap)throw std::logic_error("Qwen4 tree: micro checkpoints require an explicit layer owner");
    return p_->checkpoint;
}
bool Qwen4TreeWindow::micro_enabled() const { return p_->micro_cap != 0; }
const Qwen4TreeMicroPlan* Qwen4TreeWindow::micro_plan() const { return p_->micro; }
float* Qwen4TreeWindow::gdn_micro_checkpoint(int layer) const {
    if (!p_->micro_cap || layer < p_->gdn_first || layer >= p_->gdn_first + p_->gdn_layers)
        throw std::invalid_argument("Qwen4 tree: GDN micro layer is not owned");
    return p_->checkpoint + size_t(layer - p_->gdn_first) * Qwen4TreeMicroPlan::kSlots * 128 * 32 * 128;
}
float* Qwen4TreeWindow::ple_prefix() const { return p_->ple_prefix; }
void Qwen4TreeWindow::restore_ple(int row, float* hist, const float* snapshots, cudaStream_t stream) {
    if (row < 0 || row >= p_->max_t || !hist || !snapshots || !p_->ple_prefix)
        throw std::invalid_argument("Qwen4 tree: invalid PLE restore");
    ple_parent<<<(p_->ple_words + WordsPerBlock - 1) / WordsPerBlock, Block, 0, stream>>>(
        p_->plan, row, hist, p_->ple_prefix, snapshots, p_->ple_words);
    ck(cudaGetLastError(), "restore PLE parent");
}
void Qwen4TreeWindow::canonicalize(const int32_t* rows, int n_keep, cudaStream_t stream) {
    auto& p = *p_;
    if (!p.prepared || p.canonical || !rows || n_keep < 1 || n_keep > p.host->n || rows[0] != 0)
        throw std::invalid_argument("Qwen4 tree: invalid canonical commit phase/path");
    for (int i = 0; i < n_keep; ++i) {
        if (rows[i] < 0 || rows[i] >= p.host->n || (i && p.host->parent[rows[i]] != rows[i - 1]))
            throw std::invalid_argument("Qwen4 tree: commit is not one ancestor path");
        p.host_rows[i] = rows[i];
    }
    std::fill(p.host_rows + n_keep, p.host_rows + 8, 0);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    ck(cudaGraphLaunch(p.gather, stream), "canonical gather launch");
    p.canonical = true;
}
void Qwen4TreeWindow::finish_commit() {
    if (!p_->prepared || !p_->canonical) throw std::runtime_error("Qwen4 tree: incomplete commit phase");
    p_->prepared = false;
}
size_t Qwen4TreeWindow::scratch_bytes() const { return p_->bytes; }

} // namespace strata::core
