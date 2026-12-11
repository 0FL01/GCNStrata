# Qwen4 decision ledger

Architectural reset, 2026-12-11. [Active goal](2026-12-09-qwen4-decode-frontier-gfx906.md) contains hardware, critical-path and architecture results; [EVIDENCE](../EVIDENCE.md) indexes exact source and historical receipts.

## Current decision

PP4 is the working production baseline, not a requirement. The next separate task seeks a substantially better multi-GPU architecture for ≥200 generated t/s single-stream with correct AgentOps results, useful TTCR, 350K and warm reuse. Ownership, scheduling, memory layout, verification and arithmetic may change. Keep the existing profiler, harness and stratactl.

e12 cache6 remains selected: direct warm 8/8, 115.587 t/s, 275.712 s. No newer candidate completed release qualification.

## Preserve under a changed architecture

- Full40 head-sharded EP4 source 6499676c and QSA WIP 9469558c: replacement expert banks, 80 exchanges and useful ownership/state proof. Faster than its prior EP4; not fully qualified or faster against production.
- Permanent ownership, helper EP/TP, MICRO, tree speculation and GDN carry: retain code and measured limits. Failure of an implementation is not a permanent ban on EP, TP or a new combination.
- Live-only DFlash/QSA observer/commit drain source 0efd89bc: host and compile complete; hardware pending.
- G16 bulk source c4c6a142: actual T512 component −25.0%, with scope restrictions; runtime/full-model pending.
- Arithmetic-preserving router/parallel commit: measured local gains, incomplete release gates. Preserve error-drain fix and failing-before/passing-after proof.

## Closed unchanged selections

- Phase warm 3/4: cache-audit turn budget and stream-usage TTCR 132.629 versus 22.164 s.
- Front32+Coeff16 and Coeff16: 3/4, retry-debug protected-file boundary. Front32 alone 4/4 but TTCR 203.163 versus 137.668 s.
- HC W8A8 and independent GDN W4A8: 2/4 warm tasks each; component speed did not preserve task quality.
- Snapshot DFlash caching: 4/4 but TTCR 138.162 versus 136.933 s; 3.74 GiB snapshot saves cost 2.386 s.
- MMVF rows tiling: no useful matched native gain.
- Historical Phase+QSA output: 117.35→115.14 t/s; Phase+FP32 router 4/8; full dense/HC/router 0/8; original-dense ablation 7/8.
- Helper EP/TP, 352/353-phase transport, tree/MICRO and linear-carry compositions have the specific negative/limited outcomes in the active goal. New ownership/dataflow hypotheses remain allowed.
- Vision, modality rebind, Resident Dual/host-one and legacy MTP compatibility are retired requirements.

[Current numerical/dataflow results](2026-12-11-native-frontier-evidence.json). [Full pre-reset ledger](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/goals/ledger.md) retains earlier decisions and receipt links.

## Evidence rules

Report task correctness, native generated tokens/time, TTCR, prefill and cache state separately. Bind claims to actual source/ELF/config. Component, synthetic transport and failed-run rates do not establish production gain. Own replay preserves committed results and stable prefix counters; arbitrary adaptive draft-counter equality is not a state oracle.

Cleanup is complete. No new experiments until the next architectural task.

## Research only — Full40 shared128 R0 (2026-12-11)

Base `9d5b0cce`, original R2 only, `--shared128` before the runtime probe mode or alongside `--original-one-block` on the cost probe. Narrow T1–8 share the mixed Q8_1 image, process 128 shared neurons/rank (paired GU, fused SwiGLU quantization, packed Down), then FMA the gated partial into local weighted top8 even on empty ranks. The same 80 exchanges carry the result; direct GR write replaces replicated post-tree add. Bulk remains replicated. New session math; no claim of old-target equality.

CPU only, amude `~/strata-rd/shared-r0`: gfx906 probes linked, 350000/512 plans off/on differ by exactly 11,141,120 weight bytes/rank; host materialization checked 16,384 Down slices against original trunk40 GGUF (layers 0 and 3). No GPU evidence or deployment. Gate both arms via `--check-original-r2` (T1–8, all 44 keep cases, logits/state, abort/recovery and bulk replay), then same-ELF off/on/on/off prefix32 cost blocks, fixed HC/transport and input, observer disabled. Compare complete host and GPU body by width, notably T2/T3. Trace separately to distinguish shared/routed/combine savings from exchange waits.
