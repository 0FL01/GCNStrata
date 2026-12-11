# Qwen4 gfx906 decode frontier

Updated for the owner execution reset, 2026-12-11 (UTC+3). **The ≥200 t/s goal remains open.** This file is the current execution context; the [pre-reset journal](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/goals/2026-12-09-qwen4-decode-frontier-gfx906.md) is historical evidence.

## Goal and owner requirements

Deliver **≥200 generated tokens/s single-stream on correctly completed real AgentOps tasks**, improve actual TTCR, and retain 350K continuation and production prefix reuse. Hardware is four Vega20 gfx906 GPUs, 16 GiB each, about 121 GiB usable host RAM. Use PP4 with all 10,240 experts resident.

Native arithmetic first: old MMQ output bits, reduction order and legacy session formats are not compatibility requirements. Vision, modality rebind, Resident Dual/host-one and legacy MTP1207 alternates are retired product obligations. A new target still needs its own coherent deterministic state, speculative commit/rollback, STOP/recovery and unchanged real-task oracles.

Use existing tools. Do not restart hardware discovery, invent controllers or add qualification frameworks. Reuse successful gates for unchanged runtime identities. The cleanup itself performs no performance R&D and does not promote a new arithmetic release.

## Running production: e12 cache6

- Source: `e12e899feb9d40353267c149f2876946aa184e56`.
- ELF SHA-256: `ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2`.
- Config on amude: `~/strata/configs/qwen4-35b-a3b-q4km-pp4-dflash-micro-min2-e12e899-cache6-20261211-v1.json`.
- Required cache policy: `--prompt-cache 6 --prompt-cache-every 16384 --conversation-cache-mib 0`.
- Current direct warm AgentOps reference: **8/8 PASS, 115.587 t/s, TTCR 275.712 s** (two reset rounds; 21,026 generated tokens). Natural warm continuations measured 116.266 t/s; pooled prefill 479.971 fresh tokens/s. [Reviewed evidence](2026-12-11-native-frontier-evidence.json).
- Historical reference: **115.612 t/s, TTCR 420.781 s**, own replay **28/28 PASS** for committed application results and stable work counters. The old relay added substantial non-native overhead; its TTCR is not comparable to the new direct endpoint. Adaptive draft counters can differ; the original raw replay mismatch is retained.
- Actual long OpenCode continuation demonstrated **98.3% warm prefix reuse**. Ordinary cache0 configs are inadmissible for serving or rollback.

See [warm baseline](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/20261211-production-warm-agentops-baseline.json), [actual OpenCode evidence](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/20261211-production-prefix-cache-opencode-independent.json), and [cache6 state/capacity](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/20261211-production-prefix-cache-native.json). Recovery observations are in [OPERATIONS](../OPERATIONS.md); the warm smoke after recovery is not a new task-performance baseline.

## Phase warm qualification: rejected

- Source: `96d59d2632657e5e281116c37a8bf837dcfd568c`.
- ELF SHA-256: `53630831c0956da2bd10ab4e78a7d90582b2782001199be71ccb6a9f3e7b7707`.
- Ready release: `~/strata/releases/gfx906-qwen4-phase-text-96d59d26-cache6-20261211-v1` on amude.
- Historical cold reference: **8/8 PASS, 127.661 t/s, TTCR 381.099 s**. It is not a measured warm production improvement.
- Cache6 own-state/rollback and actual 349,000-token input plus 16-token generation passed jobs **101/102**. Its own append reused 349,015 tokens and read one.
- A separate actual OpenCode loop from **43.5K to 61.6K** passed all 28 external oracle cases and all 12 warm-prefix boundaries.

The unchanged ready ELF now completed a matched direct warm screen: **3/4 PASS**, `cache-audit` failed the 12-turn budget. Its 25,713 generated tokens measured **110.524 t/s**, but this failed run has no aggregate TTCR or accepted speed claim. `stream-usage` needed 132.629 s versus 22.164 s for e12. Phase was **not promoted**; a second round and own replay were not run after the quality failure. Existing state/350K/OpenCode gates remain valid but do not override the failed live task. Do not retry this unchanged selection.

Raw current runs are on amude at `/home/radneon/strata-rd/native-frontier-20261211`; [reviewed evidence](2026-12-11-native-frontier-evidence.json) pins each actual runtime and run. e12 cache6 recovery completed successfully.

Evidence: [cold Phase release](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/w4a4-phase-r13-qualification.json), [Phase cache6 native](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/20261211-phase-cache6-native.json), [long OpenCode loop](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/20261211-phase-cache6-long-opencode.json).

## Measured budget

Current matched e12 warm native clean/timing/clean passed output-ID and prefix-counter parity. The two clean warm rates were **116.648 / 116.625 t/s**. Across 502 timed warm windows, average output was 3.100 tokens/window; **verifier 22.523 ms, drafter 3.112 ms, commit/emit 0.881 ms, staging 0.088 ms**. Raw adaptive widths/acceptance can differ while committed outputs agree. Commit overlap alone has only about 3.3% theoretical headroom in this measurement; prioritize verifier arithmetic and useful acceptance. This four-request native diagnostic is separate from task TTCR and full-state qualification.

Actual T2/T3 routed envelopes are **4.595 / 6.390 ms**, while the rest of the body costs **14.325 / 16.315 ms**. Experts alone cannot deliver the target; dense/mixer, verifier dataflow and useful speculative execution are material costs. These are measured window components, not an additive forecast of tokens/s.

The native arithmetic roof is already measured: approximately **77 TOPS INT4, 37.6 TOPS INT8 and 18.9 TFLOPS FDOT2 per card**. Do not repeat hardware discovery. [Budget and ownership evidence](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/QWEN4_PAIR_OWNERSHIP_BUDGET.md), [native roof](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/20261210-vega-native-arithmetic-roof.json).

## Useful unfinished implementations

- **Coeff16:** complete expert latency T2 −5.38%, T3 −3.73%, T512 −0.65%; calculated payload saving 2.25 GiB. T3 uses cyclic replay of actual T2 inputs; T512 uses synthetic common combine.
- **Front32:** T2 −35.87%, T3 −39.78%; T512 proxy −20.54%. The bulk result uses a layer10 routing/activation proxy.
- **Front32 + Coeff16:** integrated in main; full-model warm screen **3/4**, rejected because `retry-debug` changed protected task files. Separate **Coeff16 also 3/4** with the same boundary failure. Separate **Front32 passed 4/4 at 118.512 t/s**, but TTCR **203.163 s versus 137.668 s** for e12 round0; not useful for release. All three used unchanged cleanup ELF `b92dd7ea…` and separate text-only configs. No second rounds/state/350K gates were run after these failures. Component gains are not model gains. [Current results](2026-12-11-native-frontier-evidence.json), [component evidence](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/20261211-r17-first-window.json).
- **Selective GDN QKV W4A8:** integrated as `f35834a9`, exactly 30 QKV matrices, CPU PASS, hardware pending. Original gate/output/QSA/router/HC remain selected.
- **HC W8A8:** unfinished, unqualified implementation preserved at `071502fbb3c9c521297ca4ad5138c35ca5d38803`, archive tag `archive/reset-20261211/feat/qwen4-hc-w8a8-20261211`.
- **GDN capture/test WIP:** `e1df105709aa48005fcaad79844198613024f980`, archive tag `archive/reset-20261211/feat/qwen4-gdn-input-native-20261211`.
- **EP4 QSA output rows2 WIP:** `9469558cf0c4943084eb71b45f22efaff2c01625`, archive tag `archive/reset-20261211/rnd/qwen4-ep4-qsa-output-rows2-20261211`. EP4 GDN/QSA architectural work is preserved, but advantage over selected PP4 is unproven.

Restore only the implementation needed for the next hypothesis; unfinished kernels were not merged into the working runtime for cleanup.

## Closed directions

- Phase + QSA output: **117.35 → 115.14 t/s**, equal-length gain only **0.29%**; closed.
- Phase + FP32 router: **4/8 tasks**; rejected.
- Full native dense/HC/router composition: **0/8 tasks**; rejected.
- Original-dense ablation: **7/8 tasks**; rejected.
- Legacy modality rebind: requirement cancelled; no further compatibility recovery.
- Tree + MICRO, linear carry, previous EP/TP and W4A8 GU-only: do not repeat unchanged.

The [ledger](ledger.md) links the negative evidence. History remains in Git and [EVIDENCE](../EVIDENCE.md); there is no obligation to preserve these execution branches in the active product.

## Start here

Use the current `main` checkout and [handover](../HANDOVER.md). Keep e12 cache6 as the qualified selection. Phase and all three cleanup expert screens are closed unchanged for release. Next test original experts with separate HC W8A8, selective GDN QKV W4A8 and exact-target DFlash tap restoration; use the current profiler to prioritize verifier costs. The host-built ELFs need compatible image `sha256:4506bd552794158aa2f5fc161f2250b700b5a79be66b17a1e18c77a2a2c47398` (recorded GLIBC 2.43 runtime; no ELF rebuild). Commit and deploy qualified intermediate improvements; preserve compact evidence without rebuilding campaign infrastructure.
