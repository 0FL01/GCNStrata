#pragma once
#include "strata/core/qwen4_head_ep4_profile.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {
struct SessionStatus;
struct Qwen4HeadEp4SessionOptions {
    uint64_t memory_reserve_bytes=512ull<<20;
    uint64_t disk_reserve_bytes=64ull<<20;
    std::function<void(uint64_t,uint64_t)> progress;
    std::function<void(const char*,uint64_t)> phase;
};
struct Qwen4HeadEp4Options {
    std::string pack;
    std::vector<std::string> shards;
    std::string ple_shard;
    int max_context=350000;
    int bulk_rows=512;
    size_t reserve_bytes=768ull<<20;
    bool allow_diagnostic_verdict_fault=false;
    // Widths1..8 use the measured local R2 Q8 projections plus bounded commit.
    // Wider prompt windows retain the original bulk path. This is a distinct
    // numerical/session identity, including any narrow final prompt chunk.
    Qwen4HeadEp4GdnProfile gdn_profile=Qwen4HeadEp4GdnProfile::Legacy;
    // Immutable choice changes the bank census and the session math identity.
    Qwen4HeadEp4ExpertProfile expert_profile=Qwen4HeadEp4ExpertProfile::Phase8To31;
    // Transport preserves payloads and the fixed rank-tree reduction. Bulk
    // widths above8 keep the existing baseline exchange.
    Qwen4HeadEp4Transport transport=Qwen4HeadEp4Transport::Baseline;
    // Run the existing bitwise HC selector on every device before capture.
    // Its process-global result cannot be undone: unchecked/checked cost arms
    // must use separate processes. False retains the historical init omission.
    bool check_hc=false;
    // Research only: compact Original narrow T2/T3/T8 plans and launch grids.
    bool compact_routed=false;
};
struct Qwen4HeadEp4RoutedLayer {
    int gu_type=0,down_type=0;
    std::array<int,3> compact_grid{}; // T2/T3/T8; 0 means the retained dispatch
};
struct Qwen4HeadEp4Memory {
    std::array<size_t,4> weights{},canonical{},pending{},workspace{},transport{},total{};
    std::array<Qwen4HeadEp4RoutedLayer,40> routed{};
    size_t mapped_embedding=0;
    int max_context=0,bulk_rows=0;
};
enum class Qwen4HeadEp4Mode { VerifierG16, PromptG32 };
struct Qwen4HeadEp4Result {
    std::vector<int32_t> picks;
    int first_head_row=0;
    double body_us=0,host_us=0;
    uint64_t generation=0,serial=0;
};

// One serialized host caller. cancel() may be called concurrently. Destruction
// first requests cancellation, then waits for an already active caller and the
// four streams. The owner must prevent new API entries (including cancel)
// after destruction begins, as required by the object's C++ lifetime.
// A successful run is a pending transaction. Only commit(0..T) advances canonical
// state; no next run is admitted until that transaction is consumed, aborted or reset.
// All forty producer verdicts and the original head must pass before any rank
// canonical commit. Any execution error poisons the instance until a proven
// abort or drained reset rebuilds the captured transport arenas.
class Qwen4HeadEp4Runtime {
public:
    Qwen4HeadEp4Runtime();
    ~Qwen4HeadEp4Runtime();
    Qwen4HeadEp4Runtime(const Qwen4HeadEp4Runtime&)=delete;
    Qwen4HeadEp4Runtime& operator=(const Qwen4HeadEp4Runtime&)=delete;
    static bool memory_plan(const Qwen4HeadEp4Options&,Qwen4HeadEp4Memory&,std::string&);
    bool init(const Qwen4HeadEp4Options&,std::string&);
    bool reset(std::string&);
    bool run(const std::vector<int32_t>& tokens,Qwen4HeadEp4Mode,Qwen4HeadEp4Result&,std::string&);
    bool commit(int keep,std::string&);
    void cancel();
    // Drain and discard an uncommitted window, including after cancel(), while
    // preserving every previously accepted logical state. A failed device or
    // partially submitted canonical commit cannot be recovered by this API.
    bool abort(std::string&);
    // Explicit probe opt-in only. Changes one retained producer verdict, never
    // canonical state or a QSA transaction. Requires a healthy consumed window;
    // (-1,-1) disables the fault. Changing it invalidates the captured graphs.
    bool diagnostic_verdict_fault(int rank,int layer,std::string&);
    bool replay_in_flight() const;
    int64_t position() const;
    const Qwen4HeadEp4Memory& memory() const;
    // Accepted taps on device3 remain live until the next run/reset. The caller
    // orders a drafter read before either operation; only [0,accepted_rows) is valid.
    const float* accepted_taps(int& accepted_rows) const;
    const void* original_head(int& type,size_t& row_bytes) const;
    bool copy_logits(int row,std::vector<float>&,std::string&) const;
    bool state_digest(std::array<uint64_t,4>&,std::string&) const;
    std::vector<int32_t> accepted_tokens() const;
    bool usable() const;
    // SessionFile v1 and its existing numeric format IDs are retained. A new
    // model/config/layout identity binds the rank-major all40 canonical image.
    // SAVE streams each local QSA KV prefix without a full host KV clone.
    bool save_session(const std::string&,size_t&,SessionStatus&,std::string&,
                      const Qwen4HeadEp4SessionOptions& = {});
    // Complete file/identity/shape/value validation precedes any device write.
    // touched=true on a failed transfer is fatal: no partial restore is reused.
    bool restore_session(const std::string&,size_t&,SessionStatus&,bool& touched,
                         std::string&,const Qwen4HeadEp4SessionOptions& = {});
private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};
}
