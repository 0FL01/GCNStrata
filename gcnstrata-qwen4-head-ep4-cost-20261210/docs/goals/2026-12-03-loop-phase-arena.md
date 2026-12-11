# LOOP two-tier prefill arena, 2026-12-03

Status: default-off source prototype. CPU API/lifecycle checks passed. No HIP
build, device execution, speed claim or production qualification yet.
Base:476cbbfc5366313bedac036fb7abd5b46e078c21. Deployment remains d779cbb4.

Enable STRATA_LOOP_PREFILL_ARENA=512. Unset or0 retains the original owned
Prefill buffers and cache budgets. No new CMake definition is required.

## Root cause and hypothesis

Loop forces no_prefill_borrow and owns a4096-row main Prefill arena per GPU
throughout decode. T1 already uses cache-tail loans, including an optional
permanent small tail. Native LoopRows, verifier scratch, recurrent journals
and Session R have separate allocations and captured addresses.

This prototype lends only the main arena. A512-row tail is permanently hidden
from expert residency. Suffixes at most512 use it without temporary expert
refill. Larger prompts borrow enough extra tail for their rounded row capacity,
then restore those slots before decode. Adapter anchors/message remain4096
rows and are never part of the loan.

The intended benefit is fewer CPU expert misses in decode and more resident
experts during short agent turns. Long prompts pay a measurable refill cost.
Changing residency changes the CPU/GPU arithmetic mix; numerical qualification
and same-policy state witnesses are required.

## Source-backed byte ledger

Evidence run:

    /home/bench/strata-rd/qwen38-looped-20261201/mtp-serve-run-20261203-123904

cpu-stall/engine.log and00-A/engine.log use four16GiB gfx906 GPUs, B3,
bounds0/10/23/36/48, PP4096, INT8 KV393216/32768, primary cache3300,
reserve1600/2300MiB, four credits and nativeW2.

The profile is /home/bench/strata-rd/qwen38-v5-20261128/cfg/learned-v3.bin.
The pack is
/home/bench/models-nvme/orcarouter-Qwen3.8-Flash-Next-B3-Abliterated-Q4_0/strata-pack/native_experts.txt.
Layers0..5 have2,867,200-byte expert blobs; layers6..47 have2,764,800-byte
blobs. All48*512 experts total68,262,297,600 bytes (63.57421875GiB).

Recorded caches:

* Owner0:3346 slots;9,460,736,000 bytes.
* Owner1:3432 slots;9,488,793,600 bytes.
* Owner2:3331 slots;9,209,548,800 bytes.
* Owner3:3021 slots;8,352,460,800 bytes.

Total:13,130 slots (53.4261% physical experts),36,511,539,200 bytes
(53.4871% payload). This is capacity, not routed hit rate. An exact historical
T1 startup proving the often-mentioned77% was not recovered; this is not a
measured T1/Loop capacity comparison.

Main Prefill per-owner source counts, with Alloc::take guards/alignment:

* Actual removed owned4096 carve:2,429,080,576 bytes.
* Existing borrowed512 planner:952,378,112 bytes.
* Existing borrowed768 planner:1,024,329,472 bytes.
* Existing borrowed1024 planner:1,279,798,016 bytes.
* Existing borrowed2048 planner:1,672,320,000 bytes.
* Existing borrowed4096 planner:2,479,436,800 bytes.

Credit excludes the bo buffer that aliases emb, obsolete xn accounting,
planner8MiB slack, page-rounding estimates and still-owned token/KV identity
buffers. The owned ring is counted as one allocation, matching carve.
For the gated PP4096/ring96 layout these are raw requested bytes removed.

Before whole-slot rounding or allocation fallback, usable expert-space gain:

    4*(2,429,080,576-952,378,112)
      =5,906,809,856 bytes =5.501145GiB

At most one extra tail slot per owner is lost to rounding. Tail geometry uses
actual slot offsets. If the full credit fits, this arithmetic moves payload
capacity toward62.14%; hardware must establish actual decode_payload and hits.

Approximate temporary refill bytes across four owners:

* Suffix0..512:0.
* Suffix513..768:287,805,440 plus slot rounding.
* Layout1024:1,309,679,616 plus rounding.
* Layout2048:2,879,767,552 plus rounding.
* Layout4096:6,108,234,752 (5.689GiB) plus rounding.

Permanent512 scratch is not refilled. Startup retires the4096 loan once before
native capture. Existing fill_slot_queued uses default-stream copies from the
file source. Queue-all does not prove four-way overlap or cheap pageable DMA.

The512 tail is still large: full-context KV staging396MiB, QSA selection score
scratch about96MiB and GEMM scratch/workspace64/32MiB per owner. Reducing these
fixed costs is a separate design.

Other important amounts:

* LOOP_PIPE_BUFFERS=1,342,177,280 bytes is pinned HOST memory, not device memory.
* Attention and MoE scratch already alias: count their maximum once.
* Permanent Loop weights/workspace:281,198,592 bytes total.
* Separate full4096 Prefill LoopRows:1,133,273,088 bytes total; owner1
  840.258MiB, owner2 200.258MiB, owner3 40.258MiB.
* NativeW2 LoopRows total below1MiB, with separate verifier/journal/session
  allocations. Their addresses remain unchanged.

Dense/driver/context allocations and physical page granularity are not fully
attributed by this arithmetic. Reserve1600/2300MiB is a sizing guard; it is not
a claim that that much remains free after all late allocations.

## Ownership and ordering

Implementation: include/strata/program/loop_prefill_arena.hpp, generate.cpp
integration, Prefill::reclaimable_owned_bytes and drain_loop_arena.

Startup adds the removed raw carve once to the original ranked primary budget
and once to each secondary stage's room. no_prefill_borrow remains true:
original guards/ring policy remain, and the generic T1 loan path is not enabled.
Each owner permanently hides the512 tail and temporarily hides the extra4096
tail before Prefill::init can write it. After attach_loop, every temporary
expert is restored, Prefill is rebound to512 and residency is republished.
Only then are native Loop graphs captured.

Request transition:

1. Finish the previous MTP consumer; prove Prefill compute/copy/KV-copy streams
   idle. Calculate all four tail bounds before modifying a table.
2. Choose512 for remaining prompt rows<=512; otherwise round up to256 and cap
   at4096. Hide only entries from the corresponding logical owner's range,
   publish the full table to all devices and relayout.
3. Run the unchanged prompt itinerary, all credits and all on_chunk consumers.
   STOP still joins launched futures and retires the loan.
4. MTP idle and all Prefill streams drained; restore original blobs to original
   slots and wait for all copies. Rebind ALL Prefill objects to512 before
   publishing ANY restored resident entry.
5. Publish residency, then clear the stale prompt final_rows pointer. The
   first score reads Session R; later native rounds publish their own rows.

Actual relayout is necessary: mmq::iota writes m.T*K even when logical n=1.
Keeping m.T4096 while claiming512 ownership would corrupt resident weights.
Cache base/table addresses stay stable; native graphs read current d_res.
LoopRows, session, trial/verifier state and graph storage never alias this loan.

A failed drain/refill/publication does not authorize decode. Existing native
doorbell cleanup precedes fatal engine exit; failed arena cleanup uses _Exit.
Partial publication may leave different maps only on fatal exit, never on a
successful STOP or reported restore.

## Runtime gates and diagnostics

The gate requires serial four-owner/four-credit Loop serving, PP4096, nativeW2,
explicit positive cache, INT8 KV393216/32768, immutable native mmap, static
placement, existing CPU pool, no resident-budget I/O tier, adapt0/PCIe0, and
reserves at least1600/2300MiB. Existing Loop checks reject automatic splits,
pipeline windows, batching, elastic memory and auxiliary cache placements.

Generic STRATA_PREFILL_CPU_SHARE must be unset/0. Loop CPU-short policy can be
measured independently. Ring/stream overrides, STRATA_KV_STAGE_OWN and old HC
region reuse are rejected. Unbuffered/prefetch/stats I/O source modes and a
per-request native_verify=0 are rejected.

* LOOP_ARENA_CREDIT: raw removed bytes and retained reserve per owner.
* LOOP_ARENA_OWNER: physical_slots, permanent_slots/payload, decode_slots/
  decode_payload, small/wide byte spans and boundaries. Decode counts are
  computed AFTER permanent masking but BEFORE temporary startup masking.
* LOOP_ARENA_BEGIN: remaining prompt rows, selected chunk, temporary_slots and
  refill_bytes. A hot<=512 line must report zero temporary slots/bytes.
* LOOP_ARENA_REFILL: startup/request tag, layout, restored slots/bytes and ms.
  Successful return means every physical refill and map publication completed.

The helper introduces no device allocation. Host bookkeeping is bounded by
the four existing cache maps. Short requests currently republish the same
small map and rebind512; measure that constant overhead before adding a fast
path.

## Checks and minimal hardware harness

CPU command (no GPU, CUDA runtime, network or persistent scratch):

    python3 tools/test_loop_prefill_arena.py

The actual header compiles against real core declarations using a CUDA type
shim. A second build uses adversarial CPU stores to check variable-sized tails,
overlapping slot numbers across owners, whole-capacity writes, short zero
refill, wide restoration and injected drain/fill/sync/relayout/partial-publish
failures. It passed on nc-lab with g++/C++20. git diff --check passed.

Use the existing gfx906 v2 build options and root-owned lease. Physical cache
size is selected at startup, so compare separate baseline0/candidate512
processes on the same final ELF, keeping every other feature flag identical.

Suggested first screen:

1. Preserve startup logs and free-memory receipts. Compare physical and
   effective payload with baseline. Reject unexpected allocation fallback or
   low-memory behavior; do not change reserve guards.
2. Reuse the existing35-request witness infrastructure: immutable base10171,
   unique uncached extensions, full64-token continuations, own-policy
   live/remount and distinct branch markers. Screen32/141/405 suffixes; confirm
   zero temporary refill and exact baseline-repeat tokens.
3. Add one1024 suffix and one4096 prompt/layout, then return to the same short
   suffix from the immutable base. Inspect successful refill and next-request
   state. Exercise STOP during wide prefill, then a fresh request.
4. After safety passes, run clean A/B/B/A timing and natural-v2 semantics/tool
   calls. Report cold prefill, refill_ms, hot TTFT, decode and total task time
   separately; qualify long context and sustained decode before deployment.

Cross-policy token differences are numerical changes, not automatically a
state failure. Each policy still must pass its own repeat/remount witness.

Source anchors: generate.cpp no_prefill_borrow/stage_room/sized_slots/
run_loop_lab; Prefill::carve/bytes_needed_impl/relayout/run_loop_pipeline;
ExpertCache::fill_slot_queued/sync_queued; split_lend_slots; LoopRows::init;
normal T1 PfPart/STRATA_SPLIT_SMALL_OWN/lend/refill lifecycle.
