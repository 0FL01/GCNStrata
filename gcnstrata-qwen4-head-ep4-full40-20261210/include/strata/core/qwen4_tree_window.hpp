#pragma once

#include "strata/core/qwen4_token_tree.hpp"
#include "strata/core/qwen4_tree_micro.hpp"
#include "strata/kernels/qwen4_qsa_tree.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <memory>
#include <vector>

namespace strata::core {

// Private storage/control of an explicitly enabled token-tree verifier.  Every
// address captured by an owner graph lives until this object is destroyed.
// It owns scratch, never the session's authoritative GDN/PLE/QSA prefix.
class Qwen4TreeWindow {
public:
    struct Plane { float* rows; size_t row_words; };
    Qwen4TreeWindow(int device, int max_t, const std::vector<Plane>& canonical_planes,
                    size_t ple_words, int qsa_layers, int max_cells, cudaStream_t stream,
                    int gdn_first = 0, int gdn_layers = 0, int micro_cap = 0);
    ~Qwen4TreeWindow();
    Qwen4TreeWindow(const Qwen4TreeWindow&) = delete;
    Qwen4TreeWindow& operator=(const Qwen4TreeWindow&) = delete;

    void stage(const Qwen4TokenTree& tree);
    const Qwen4TokenTree& host_plan() const;
    const Qwen4TokenTree* device_plan() const;
    bool prepared() const;
    bool canonical() const;
    void record_plan(cudaStream_t stream);
    void record_status(cudaStream_t stream);
    void set_commit_active(bool active);
    void record_commit_control(cudaStream_t stream);
    const int32_t* commit_active() const;
    uint32_t error() const;
    kernels::Qwen4QsaTreeView qsa_view(const int32_t* steps, int n) const;
    kernels::Qwen4QsaTreeIndexer qsa_indexer() const;
    kernels::QsaAttnPools qsa_nodes(int layer) const;
    int32_t* qsa_tables() const;
    const int32_t* node_steps() const;
    const int32_t* accepted_path() const;
    uint32_t* error_device() const;
    float* gdn_checkpoint() const;
    bool micro_enabled() const;
    const Qwen4TreeMicroPlan* micro_plan() const;
    float* gdn_micro_checkpoint(int global_gdn_layer) const;
    float* ple_prefix() const;
    // Restore the node's parent post-state (or the immutable prefix for root)
    // before running the existing single-row PLE arithmetic.
    void restore_ple(int row, float* hist, const float* snapshots, cudaStream_t stream);
    // One captured gather/copy graph for every retained row plane.  After this
    // call the existing linear commit consumes rows[0..n_keep) in path order.
    // The caller drains or orders every owner before reusing its row storage.
    void canonicalize(const int32_t* accepted_rows, int n_keep, cudaStream_t stream);
    void finish_commit();
    size_t scratch_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

} // namespace strata::core
