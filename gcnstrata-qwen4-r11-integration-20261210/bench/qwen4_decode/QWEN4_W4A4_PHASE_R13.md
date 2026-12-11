# W4A4 phase profile — R13 complete candidate qualification

The explicit `qwen4-expert-affine-w4a4-g16-decode-g32-prefill-v3` target passed the complete own-target state, rollback, 350K capacity, real AgentOps quality and own replay gates. It delivered **127.661 generated tokens/s**, against selected production's 117.227 tokens/s, with **381.099 s total task TTCR**, against 478.499 s. This qualifies the measured candidate for a separately pinned installation; production selection and installed qualification remain pending.

The [qualification receipt](receipts/w4a4-phase-r13-qualification.json) records full identities, measurements, original hardware receipts, raw recomputation helpers and independent reviews. Runtime source is `96d59d2632657e5e281116c37a8bf837dcfd568c`; ELF is `53630831c0956da2bd10ab4e78a7d90582b2782001199be71ccb6a9f3e7b7707`; qualified config is `cb80b0b3c7beccfcd83fbe02f096ea2abdab24afe7e7bc4738d718f59ea54dfc`. The sole numerical control is `STRATA_Q4_W4A4=g16-g32pp`.

## Arithmetic and retained service shape

The target uses per16 activation quantization for verifier/decode and per32 quantization for bulk prompt processing over the same native DOT8 W4 expert bank. Bulk4 is selected from 16 prompt rows; the final prompt token follows the separately declared T1/decode path. This phase distinction is part of its own math identity. It does not inherit either predecessor's quality result.

The measured service retains adaptive DFlash2, minimum-two-row MICRO grouping, PP4 split 10/20/30, INT8 KV, configured context 350000, all 10240 resident experts, and the original target head. Its 6144 transformed expert banks add 2818572288 bytes; full bank validation reads 22968008704 bytes. The existing MTP1207 alternate keeps its own original identity and receives no phase qualification through this result.

## Full state and capacity

R13/040 completed 21 state requests and 570 full GDN layer witnesses. The typed reader covers all 30 canonical GDN layers on four owners, 65863680 recurrent and convolution bytes. Candidate T1, speculative execution and forced rejection agree at equal committed frontiers. The suite also exercised live append, remount, detour, STOP/decode, STOP/prefill and reset behavior. Normal coverage observed 179 accepted of 231 offered proposals; the forced arm rejected all 441 proposals across 63 windows. STOP snapshots with different frontiers are retained as distinct; the succeeding same-frontier controls and reset comparisons pass.

R13/041 consumed a real 349000-token fresh prompt and generated 16 tokens in each arm under the configured 350000 capacity. Both retained all experts with zero streamed experts. Selected prefill took 144159.5 ms; phase prefill took 146796.8 ms, a 1.83% increase. Decode took 968.2 and 871.2 ms respectively. The output trajectories differ by design; this capacity check does not use selected output IDs as its oracle.

The successful R12/045 short and R12/046 full64K checks were reused as immutable prerequisites with their closed campaign receipt. They were not re-executed. Two fresh 65536-token requests per arm gave pooled selected/phase prefill costs of 43300.4/44590.0 ms, **+2.98%**, within the prospective 1.05 maximum. This is a bounded prefill regression, not a prefill speedup claim.

## Real AgentOps tasks and measured work

Both live rounds passed the unchanged `stream-usage`, `admission`, `cache-audit` and `retry-debug` tasks: **8/8 PASS**, 52 HTTP requests. Held-out evaluators and protected task artifacts were unchanged. Candidate native DONE accounting totals 22174 generated tokens in 173693.9 ms, yielding **127.661 tokens/s**. Selected production generated 30504 tokens in 260213.1 ms, yielding **117.227 tokens/s**. The measured rate rose 8.90% and full task TTCR fell 20.36%.

The candidate produced less output work, so this is a task-level improvement and not an isolated fixed-output speedup. Task TTCR also varies by scenario. Pooled over two rounds:

- `stream-usage`: selected 67.669 s, phase 38.665 s.
- `admission`: selected 83.869 s, phase 104.213 s; this scenario is slower.
- `cache-audit`: selected 167.717 s, phase 81.879 s.
- `retry-debug`: selected 159.244 s, phase 156.342 s.

Actual live prefill throughput was 1513.716 tokens/s versus 1523.401 tokens/s, with different fresh input totals (157972 versus 175212). Candidate draft acceptance was 15760/20867, 75.526%; no reasoning recovery or reused-token work was recorded. The real workloads finish sooner overall, but 200 tokens/s has not been reached.

## Own replay and accounting

All 26 requests in the frozen own-target replay matched canonical application messages, usage, finish reason, fresh/reused/output token counts and native generated counts exactly. The prospectively declared adaptive-DFlash2 contract separately validates actual draft work without requiring wall-clock-dependent draft counters to match. It was fixed before this run.

The original generic replay receipt remains `MISMATCH`: draft counters changed on 22 rows. No original receipt was rewritten or relabeled. The explicit numerical contract passed with internally consistent raw history/native DONE accounting; its source evidence explains the timing-dependent scheduler. Native generated tokens remain the decode-rate numerator, separate from frontend emitted-token accounting.

## Evidence, review and deployment boundary

A CPU-only reparse rehashed 35 state/capacity evidence files and reconstructed all 21 state requests from raw logs. Another reparse rehashed 223 HTTP window files and seven worker files, recomputed all 52 live and 26 replay requests, and bound them to the same runtime, config, 64K result and full state/capacity closure. A separate agent executed both helpers and obtained byte-identical closures. The receipt records both independent review hashes.

All three R13 jobs exited 0 with null worker cleanup errors. Owned candidate containers, forwarding and task sandboxes closed cleanly; no owned GPU holders remained. The state/capacity/live wrappers and raw logs are immutable. The per32-v1 6/8 quality failure and full-G16 +8.10% prefill failure remain preserved.

Promotion must install the exact measured ELF/config with an independent installed check. The existing MTP alternate needs an explicit descriptor retaining its original e12 binary binding; a shared executable alias must not silently retarget it to the phase ELF. No production selection was performed by these experiments.
