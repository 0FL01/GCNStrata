# Goal: identify actual expert execution and transfers during prefill

Status: complete
Source: user2026-09-11 section D, mandatory PP execution/transfer trace before any staging port; shared campaign constraints apply.

## Objective
Deliver a measured diagnosis of real expert operations at unchanged b/ub1024, not a PP optimization or imported staging stack. Keep accepted PLE, ranked112/2, graphs-off, MTP2, q4_0 target/draft and existing weights/placement. Same exact16k fixture (and64k if needed to resolve a context-dependent ambiguity); no unrelated benchmark.

## Required outcomes
- R1 actual execution/dispatch/routing/transfer evidence.
  - Source: D PP trace.
  - Acceptance/evidence: actual backend and kernel family for real expert MUL_MAT_ID; quant types, routing cardinality, transfer bytes, observed assignment decisions. Distinguish host-resident storage from CPU execution; do not assume one from the other.
  - Status: verified
- R2 memory and boundary interpretation.
  - Source: D allocation peak and callback/wait boundaries.
  - Acceptance/evidence: PCI-identified sampled peaks/host memory/swap, actual backend ranges and timings with overhead limitations. API/enqueue/wait sums are not independent critical-path costs.
  - Status: verified
- R3 measured diagnosis and remove diagnostic configuration.
  - Source: trace before staging; user documented results.
  - Acceptance/evidence: classify CPU compute, selected-expert transfers or GPU work from observations; identify remaining unknowns without claiming an unimplemented speedup. Healthy accepted normal runtime restored.
  - Status: verified

## Envelope / source facts
- Diagnostic LD_PRELOAD artifact only, shared with the later dummy mechanism run; no production source/kernel edits for tracing.
- `ggml-backend.cpp` calls public ggml_backend_offload_op only in the host-weight promotion branch, then returns the successful backend (`1.off`). Hook its actual result and explicit set_tensor_backend assignments; compare with executed backend ranges rather than inventing assignment reasons.
- Existing selected-expert copy groups consecutive IDs and calls ggml_backend_tensor_set_async with real byte offsets/sizes (including up-to512-byte padding). Hook these calls; do not estimate transferred bytes from full model size.
- Discrete gfx906 backend does not directly support ROCm_Host buffer type via supports_buft (that exemption is integrated-only). This is source context, not a replacement for execution/transfer observations.
- Prepared `20260911-dummy-mmvq/observe.cpp` records decode scope, executed expert ops, assignment decisions, transfer spans, MMVQ/MMQ/CPU route sets and HIP kernel event times. HIP event synchronization is intrusive; diagnostic requests are excluded from performance series. Shared profile starts ONLY after all dummy timing blocks, including borderline extension, finish.

## Current checkpoint
Corrected paired bulk PP traces completed in `20260911-dummy-mmvq/observe-sync.jsonl`, summarized by `pp-analysis.json`. Each covers16380/16384 prompt tokens (15×1024 +1020); a separate4-token call was excluded by the initial >=128 filter. All2304 observed expert operations execute MMQ onROCm0, with source-backed host-weight promotion (CPU/ROCm0 supports, ROCm0 offload yes), no explicit placement override. Same routes/copy spans in both arms; unique experts/op88–417, mean258.689. Actual256899 copy calls move444650950144 bytes, of which131065344 are padding; measured selected-slice payload444519884800 bytes. These are bulk PP observations, not a whole-prompt CPU/GPU claim yet.

Full trace completed: `observe-pp.jsonl`, `pp-complete.json`, `pp-full-analysis.json`. All16384 input tokens covered (15×1024,1020,4),512 output IDs unchanged. Bulk2304 expert ops remain ROCm0/MMQ with exactly the above bytes/copies. Tail144 expert ops execute CPU against ROCm_Host weights: both GPUs report support but decline offload for shape4; zero expert transfers. Tail unique experts/op23–38, mean28.125. Its CPU ranges containing expert operations sum188.607ms in this intrusive run, not exclusive matmul or end-to-end critical-path time. GPU kernels in the tail are other operations, not evidence of GPU expert execution.

Full diagnostic-request sampled peaks (PP plus generation): PCI05=12613922816B, PCI08=15697346560B; minimum MemAvailable32340200KiB, maximum Shmem90002672KiB, swap peak310320KiB,2 swap-in pages/0 swap-out. Sampling is1Hz, not an exact allocator peak. All profiling removed and normal accepted dummy/PLE/MTP2 restored before the independent release comparison. FEATURES.md on master320bec8ae documents the measured placement; no production PP code changed.

## Measured diagnosis / next boundary
- This is not a blanket CPU-prefill bottleneck. Large-batch expert compute and selected-weight staging concentrate on the first eligible GPU despite layer split; the final small tail follows a different policy.
- About414GiB transferred for this16k request and256899 copies justify studying exposed transfer cost/placement. Consecutive experts are already grouped; a proposed packing change must outperform that existing path, not claim grouping as new.
- GPU MMQ/repacking is already active. A future isolated PP experiment can examine owner-aware assignment/transfer amortization only after per-device workspace budget and critical-path effects are established. No speed prediction from API/event sums; no staging engine imported here.
- Limits: hipModuleLaunchKernel and peer activation-transfer byte attribution are not covered; observer synchronization perturbs overlap. The measured direct MMQ wrappers cover all2304 bulk expert ops, and CPU dispatch covers all144 tail ops. No64k/128k PP timing or generic workload improvement inferred from this diagnostic.

## Completion
R1–R3 verified: complete fixed-prompt execution/transfer evidence, scoped sampled memory/boundaries, documented diagnosis and restored normal runtime. No PP speedup or staging port claimed. Stop this diagnostic atom.
