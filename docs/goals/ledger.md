# Qwen4 decision ledger

Architectural reset, 2026-12-11. [Active goal](2026-12-09-qwen4-decode-frontier-gfx906.md) contains hardware, critical-path and architecture results; [EVIDENCE](../EVIDENCE.md) indexes exact source and historical receipts.

## Current decision

PP4 is the working production baseline, not a requirement. The active architectural task seeks a substantially better multi-GPU architecture for ≥200 generated t/s single-stream with correct AgentOps results, useful TTCR, 350K and warm reuse. Ownership, scheduling, memory layout, verification and arithmetic may change. Keep the existing profiler, harness and stratactl.

R6 cache6 selected. See [operations](../OPERATIONS.md) for active identity and rollback.

## Preserve under a changed architecture

- Full40 head-sharded EP4 source 6499676c and QSA WIP 9469558c: replacement expert banks, 80 exchanges and useful ownership/state proof. Faster than its prior EP4; not fully qualified or faster against production.
- Permanent ownership, helper EP/TP, MICRO, tree speculation and GDN carry: retain code and measured limits. Failure of an implementation is not a permanent ban on EP, TP or a new combination.
- Live-only DFlash/QSA observer/commit drain from 0efd89bc: hardware follow-up in H-live-pp4-r5.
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

Architectural execution continues under the authorized contract. The second hardware cycle closes two incorrect explanations: amortizing remote control polling does not materially accelerate narrow push, and neuron T8 loss recurs inside a K16 graph rather than being only a host-launch tax. Push8 recovers the neuron advantage, but only≈6 µs/step versus best modulo; no model architecture is selected.

### H-full40-push8 — partial

`9d5b0cce`, actual prefix32, original banks. HC init alone T3 25.965→24.011 ms. Push8 at checked HC 24.020→23.424 ms; T8 50.018→46.690 ms, T1 +0.19%. Keep as research baseline, not a release. See active goal for phase medians; raw `head-full40-r2-{hc-independent-summary.json,push8-{cost.jsonl,state.jsonl,phase.stderr}}` under the goal evidence root.

### H-hc-planes — rejected

Norm-once F32 +27.29%; `87cc59f4` FDOT2 single/dual +29.90/+56.74% vs selected at actual T3 half1 despite alias/width checks. Require different work decomposition. Evidence `hc-dot2-r1-t3-half1.jsonl`.

### H-qsa-bulk — partial

`qsa-score-r0.jsonl`: GPU0 synthetic keys, 14 samples/arm. Batch8 grid64 wins at 512, 2048 and 16384, loses 21.5% at 350000 despite exact score/guard checks. Captured steps remove empty CTAs, not long-context dot products. Do not select universally from short scores.

**Full40 follow-up:** `d3884872` QSA2 batch8 grid256 T512 reset body 1738.06→1533.40 ms. `1c2af53b` captured tile64×512 uses the exact four-lane scorer and causal tail. Synthetic 350K 36.963→11.012 ms (tile64×32: 12.584 ms). On QSA2, six T512 steps through 3072 cells, RESET replay 10.623→9.388 s body; all 12 last-logits and state fingerprints match. Keep0/2 vs T1 passes at sparse positions. Only bulk, not PP4 decode. [R3](2026-12-11-architectural-frontier-r3.json).

### H-neuron-fused — reject monolithic, retain Split32

`e7e70100` actual layer10 T3 Push8 clean K1/K16 slope: neuron128 106.82 vs fused32/64 139.53/167.10 µs. Only 384/192 waves, VGPR allocation 92, at most 16/8% of device wave slots, 64 serial Down iterations. Tile64 reads less yet loses. `46995064` restores output parallelism with 3456 B hidden/rank at T3; exact native local Down/weighted gates, 105.93→90.20 µs vs neuron128. All paired Push8 cycles favor Split32 at T2/3/8. [Counters and design](https://github.com/0FL01/GCNStrata/blob/46995064/bench/qwen4_decode/FUSED_NEURON_PROBE.md), [R3](2026-12-11-architectural-frontier-r3.json). Full40 `9a90af65`, mask 00ffffff00: T1 regressed 16.512→16.949 ms, T2/3/8 19.658/23.401/46.620→18.491/21.751/42.913 (7 samples, not ABBA). Rank1 T3 routed 5.054→3.320 ms. Independent `00279c5e` L8/10/31 synthetic all experts exact hidden and T8/9/512 crossover, weighted relative L2 ≤1.81e−7. 18 own prefix cases and cancel/abort pass. Gains overlap compact; [not AgentOps](2026-12-12-after-r6.json).

### H-qsa4 — invalidate r0 beyond one chunk

`d3884872` G4 producer wrote four heads per chunk, but v2 merge indexed eight. RESET determinism missed this. Prefix32 T3 mixer plus exchange (rank1, instrumented) 3.166→3.573 ms, complete host 23.521→23.893 ms. Do not select r0. Independent G8 scalar oracle fails r0 at cell65, row0 head0 dim0. `d011b938` passes five cases through 2051, mixed T512, finite and guards. Corrected Full40 single blocks (7 samples each): T3 complete 23.349→23.877 ms. Instrumented ten QSA layers through exchange 3.136→3.521 ms on rank1. With tiled scoring, cycled-ID 3072-cell RESET body 9.372 vs 9.348 s; keep0/2 pass. Do not select for narrow decode. [Post-R6](2026-12-12-after-r6.json). [R3](2026-12-11-architectural-frontier-r3.json).

### H-compact-routes — faster on EP4, no PP4 claim

`a33c4026` rejected layer0 IQ4_XS→Q5_K before timing. `6289e062` leaves layers0–7 unchanged, uses compact stride for Q4_K→Q5_K 8–31 and Q5_K→Q6_K 32–39. Push8 ABBA cross-compact state/head/picks PASS; prefix32 complete T2/3/8 19.672/23.438/46.671→18.402/21.803/42.469 ms. T1 16.472→16.479. [Post-R6](2026-12-12-after-r6.json).

### H-shared128 — partial, no release case

`6d585dcc` sharded shared GU/Down and folded into routed exchange; all 44 own prefix cases, cancellation, fault and RESET pass. Single blocks of 9, Push8 prefix32: T2 19.677→19.656, T3 23.463→23.274, T8 46.604→46.695 ms. No substantial gain justifying this arithmetic change by itself. [R4](2026-12-11-architectural-frontier-r4.json).

### H-perfect-proposals — current suffix insufficient

e12 matched stream-usage, 1556 warm generated, 11 processes. B4/6/7/8 perfect tape (ask bypassed) 166.96/203.77/205.71/226.81 t/s vs live 110.78/107.61/101.87/100.52. Live B8 yield 3.72 vs 7.82; adaptive clean 116.76/116.01. In the adaptive census 143/447 eligible boundaries predict the next anchor (332 child emission proxy); 40.2 ms saving per hit needed, 30.1 even assuming every ask free. Not a basis to implement suffix-only inter-window overlap. Revisit with materially cheaper verifier or stronger causal prediction. [R4](2026-12-11-architectural-frontier-r4.json).

### H-exact-short-rows — positive native, qualified with R5

`980e7b6d`, `STRATA_GFX906_QWEN4_HC=ON` mandatory: earlier no-HC ELF `316455b8` rejected HPA, never run it as a control. New `a8950a39` short selector on synthetic 3500-cell T3 66.28→8.87 µs, unchanged at 350K within noise. Exact warm outputs, cumulative baseline→short→router→parallel 116.61→118.70→121.05→123.95 t/s; reverse parallel/base 123.22/116.11. Live carry 123.90/123.75, not enough evidence to choose it from this one scenario. [R4](2026-12-11-architectural-frontier-r4.json).

### H-live-pp4-r5 — qualified text runtime

`980e7b6d` HC-on `a8950a39`, fast router, short topk, parallel commit and exact live tap ownership. Two direct rounds: 8/8, 125.956 t/s vs e12 115.587, 260.258 vs 275.712 s TTCR; all task trajectories/workspaces match. Carry-off 4/4 122.848 t/s, 132.569 s. Own replay 28/28 committed application, finish, usage, generated and prefix counts; unmodified harness `MISMATCH` on adaptive draft work (11/28 exact all counters). Actual 349000+16, append reuse 349015/read1, fresh process replay, STOP and GDN pass. [R5](2026-12-12-architectural-frontier-r5.json).

### H-hc-down-grid — rejected

`0087429e`: down-column order alone loses at both T2/T3. Adding per-token norm readiness is neutral at T2 but loses T3 (half1 47.240→48.185 µs; half0 44.885→46.095). No occupancy regression; reordering existing HC5 work is insufficient. [R5](2026-12-12-architectural-frontier-r5.json).

### H-direct512 — positive component

`75826ad3`: direct route slots with fused GU/quant and separate Down, original IQ4_XS, Q4_K and Q5_K GU formats. Exact hidden, parts and captured combines on 20 actual fixtures covering layers 0/3/10/32/39 T1–4. T3 L10 159.20→126.32 µs; L0 157.92→110.32 µs. Check whole model, not sums of component gains. [R5](2026-12-12-architectural-frontier-r5.json).

### H-draft-head4 — positive component

`045ddf0f` Q8 vocabulary split over four owners, exact B2–8 proposals/probabilities/top16 on retained taps. B8 head 0.908→0.495 ms, ask 3.010→2.583 ms. Check integrated helper VRAM, acceptance and TTCR separately. [R5](2026-12-12-architectural-frontier-r5.json).

### H-pp4-direct-index-head4 — three complementary savings on R5

- Accepted on four gfx906, original Qwen4 banks, MICRO4 PW0. [R6](2026-12-12-architectural-frontier-r6.json), source `ff97c7db`. Matched warm 1556 tokens: controls 124.69/124.97, index512 127.94, +direct512 133.81, +draft TP4 137.76/137.94. Direct alone 131.51. Pricing uses actual adaptive asks, not additive component deltas.
- Independent generic index oracle and 20 captured expert cases including invalid slot recovery passed. B2–8 standalone drafter bitwise checks are in R5. Successful on real tasks and deployed. TAP carry only on a live match. TP4 asks require the original packed Q8 head on GPU3 and reserved helper space. Forced rejection replaces the ask, not the target.

### H-anchor-partition — serial loss, partial overlap opportunity

`230ce44a` R6 same-ELF 1556-token warm: 137.14/136.21 controls vs anchor-first 134.73 (T2/3), 134.41 (4/5), 135.05 (6–8). T3 1+2 costs 19.03 ms vs 19.04; T2 +0.86, T4 +2.4, T8 +2.6. No concurrency tested. Revisit with actual concurrent ask and safe early publication for T3, not a global regroup. [Evidence](2026-12-12-after-r6.json).

### H-gdn-pair-short — front-only opportunity

`d6ad19f6` generic comparison misleading: with Q4_Q8_POLICY=1 T1 out 16.66→58.42 µs, T3 QKV+Z 58.63→67.81. Reject full substitution. `42d62a61` only T1/2 front on R6: matched ABBA T2 15.735→15.52 ms, warm 136.06/136.50 vs 137.13/137.31 t/s. Unqualified alone. [Evidence](2026-12-12-after-r6.json).

### PP7 HC planes — research only, R6 `7bc401a9`

Branch `research/pp7-hc` integrates `27edb3f1` signed planes, not the rejected W8A8 target (2/4 warm). Rebuild on amude: `cd ~/strata-rd/pp7-hc && bash ../pp6/build.sh` with source under `source/` and the pp6 llama dependency. CPU build/link only: `build/strata` SHA256 `3a7c9f3a51f1cf0a84ca99bcd42bfbbf0efb69997d0a71372e4ecab9f07f4b0d`, `build/strata-poly` `d7c0eaddd8ee93ea6246c871493d9e66ad8ed60361086852ca9b08c707cf88ea`. Host conversation test 206 checks; separate UBSan host smoke for byte-preserving G32 split, malformed scales and signed-plane decomposition.

For an authorized lab only, use the same R6 native PP4 serve arguments and environment (MICRO4, PW0, fixed owned prompt buffers, cache6); set **engine** `STRATA_Q4_HC_PLANES=0` (control), `a16` (both wide) or `a8down` (Down + Inject narrow, Up wide), one fresh process per arm. R6 BF16 HC/HPA flags are superseded in the two experimental arms. Expect `HC_PLANES_PROFILE`, four `HC_PLANES_OWNER` lines (60 original trunk40 GGUF Q8_0 banks and 89825280 additional bytes per owner, BF16 retained), then `HC_PLANES_LAUNCH` per first site/width; verify markers can be graph recording, not replay evidence. No head change or expert/MMQ substitution. No fused consumer claim. Prompt uses groups of four plus tail, same arithmetic as each verifier group; Up recomputes normalized values from updated R and saved rs rather than storing a second FP32 image. `launch_down` in `src/kernels/cuda/hc_planes.cu` is the kernel substitution point; change session identity too if arithmetic changes.

Not yet exercised in-engine on GPUs. Check fit, warm replay including rollback/STOP and continuation, independent session rejection, unchanged AgentOps quality and matched timing before any promotion. No measured model gains. Immediate launch failures propagate, not a device-side nonfinite monitor. No deployment.

### PP7 HC plain stripe — research branch `research/pp7-stripe`

Parent `352f3fa9` and its `pp7-hc` build retained. Reported standalone r1 `2909a6f9` gfx906 T2/T3 full HC+Q8 screen: plain stripe 34.173/38.788 µs vs R6 42.956/49.317 and A16 r0 36.275/48.492. These are **not** integrated timings. A16 only, separate hidden kernel (no last-arrival counter). Down and Inject have separate striped code banks, unchanged G32 scale order. Up remains linear. `STRATA_Q4_HC_PLANES=a16` on the R6 native PP4 arm, unset/0 control; `a8down` is invalid. Look for `HC_PLANES_PROFILE down=stripe hidden=separate`, four `HC_PLANES_OWNER down=stripe`, then `HC_PLANES_LAUNCH down=stripe hidden=separate` per first site/width; recording does not establish replay. Use separate sessions (`hc_g32_wave64_a16_a16_stripe_v2`).

CPU only: `cd ~/strata-rd/pp7-stripe && bash ../pp6/build.sh` built strata `2f1d88ad648d517da3f0ee22ca90d50bfe34d3babb8c7ede599b550209d1ac33` and strata-poly `d7c0eaddd8ee93ea6246c871493d9e66ad8ed60361086852ca9b08c707cf88ea`. `tests/hc_stripe_test.cpp` UBSan PASS (all bank bytes and scales, nonfinite scale rejection, group/tail coverage, activation mapping); conversation_file_test 208 checks PASS. Invalid activation reductions poison scales with NaN, finite half overflow saturates, downstream #879 logits handling unchanged. No new graph-time allocations, host sync or completion counters. As before, extra 89825280 B per owner before allocation rounding.

Open hardware risks: check actual fit and replay; T1, T4 and multi-group+tail prompts were not established by the standalone T2/T3 screen. Prompt stripes share weights across only four rows and still use separate residual writes and FP16/BF16 consumers vs folded writes and Q8_1 during verify. Measure prompt time and warm continuation separately, including task outcomes, own replay, rollback, STOP and nonfinite recovery. No GPU run or deployment for this integration.

### PP7 decode-only stripe — `research/pp7-decodehc` from `07b0a305`

Reported R0 all-A16 changed the prompt trajectory and failed retry-debug. That does not isolate prefill from decode. Keep R6 prompt arithmetic and test the faster striped Down/Inject independently. This branch supersedes the all-plane flags above: **no A8 or all-A16 mode**.

* On matched R6 native PP4 serve, retain `STRATA_Q4_MICROPIPE=4 STRATA_Q4_HC=1 STRATA_Q4_HC_HPA_WEIGHTS=1` and set `STRATA_Q4_HC_PLANES=decode-a16` in the engine (control unset or `0`, fresh process). For receipts set `STRATA_Q4_HC_REPORT=1` on both. Retain the R6 DFlash2, expert, cache and prompt settings: `--layer-split 10,20,30 --trim-stage-weights --pipeline-windows 0 --spec 8 --gr-native-mmvf --no-prefill-borrow --prefill 4096 --prompt-cache 6 --prompt-cache-every 16384 --conversation-cache-mib 0`. Keep `--short-read` identical between arms. Fixed 2560 is also supported.
* The boundary is **execution site**, not token provenance or acceptance. `Prefill::run_impl` uses R6 BF16, including fused residual/norm and existing HPA Down at eligible 2560/4096 rows; other shapes/slabs retain normal R6 routes. Check four `QWEN4_HC_HPA_PREPARE active=1` receipts and nonzero `QWEN4_HC_HPA launches` on eligible full chunks. Inactive preparation or a declined metadata-backed HPA launch fails the arm.
* Both trunk halves at every verifier read (including first/last-prompt T1, short prompt segments sent through windows, speculative rows later rejected, replay and tails) and scalar decode use signed A16 planes, striped Down/Inject and linear Up. Width only batches independent rows. No acceptance-dependent recomputation, BF16 verifier fallback, fused Q8 consumer claim or head change. To force all conditioning rows before the final prompt token through BF16 use `--short-read 0` on **both** arms. Warm reuse preserves the computation that produced the prefix; a cold batched reread of prior generated tokens need not equal decode. Session key `hc_prompt_r6_hpa_decode_g32_wave64_a16_stripe_v3` includes chunk and effective short-read threshold; never reuse R6 or all-plane snapshots.
* Expect four `HC_PLANES_OWNER` receipts, 60 extra banks each, 89,825,280 B/owner before rounding (20 × (2 × 8192 × 256 + 8192 × 4) × 34/32). BF16 stays resident; HPA adds no device allocation. Missing banks, malformed layouts and unfused scalar execution are errors. `HC_PLANES_LAUNCH` only at verify/scalar; recording does not prove replay.

CPU only: `~/strata-rd/pp7-decodehc` from `pp7-stripe/source` plus source delta, `bash ../pp6/build.sh` built `build/strata` SHA256 `75aa574ba7bd687dc1cf5a0771f6f9879a17e675a0e14508d3ea4afb7e8e6a48`, `build/strata-poly` `d7c0eaddd8ee93ea6246c871493d9e66ad8ed60361086852ca9b08c707cf88ea`. UBSan hc_stripe_test PASS, qwen4_hpa_state_test 11 groups PASS, conversation_file_test 213 checks PASS. No GPU execution or deployment. Fit, actual HPA/graph launches, own replay across widths, STOP/rollback, warm continuation, retry-debug and matched TTCR remain unmeasured.
