# Qwen4 decision ledger

Architectural reset, 2026-12-11. [Active goal](2026-12-09-qwen4-decode-frontier-gfx906.md) contains hardware, critical-path and architecture results; [EVIDENCE](../EVIDENCE.md) indexes exact source and historical receipts.

## Current decision

PP4 is the working production baseline, not a requirement. The active architectural task seeks a substantially better multi-GPU architecture for ≥200 generated t/s single-stream with correct AgentOps results, useful TTCR, 350K and warm reuse. Ownership, scheduling, memory layout, verification and arithmetic may change. Keep the existing profiler, harness and stratactl.

Cache6 is required. See [operations](../OPERATIONS.md) for active identity and rollback.

## Preserve under a changed architecture

- Full40 head-sharded EP4 source 6499676c and QSA WIP 9469558c: replacement expert banks, 80 exchanges and useful ownership/state proof. Faster than its prior EP4; not fully qualified or faster against production.
- Permanent ownership, helper EP/TP, MICRO, tree speculation and GDN carry: retain code and measured limits. Failure of an implementation is not a permanent ban on EP, TP or a new combination.
- Live-only DFlash/QSA observer/commit drain from 0efd89bc: hardware follow-up in H-live-pp4-r5.
- G16 bulk source c4c6a142: actual T512 component −25.0%, with scope restrictions; runtime/full-model pending.
- Arithmetic-preserving router/parallel commit: promoted in R5. Preserve error-drain fix and failing-before/passing-after proof.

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

### H-native-hc-planes — partial, protect Up and rework Down

`27edb3f1` [actual component results](2026-12-12-native-planes.json), 16 T2/T3 pairs across both halves of L0/3/20/39, average of graph medians. Residual update through Q8 image, repeated weights. A8/A8 G2048/256 fastest (31.26/34.90 µs) but 1.837% median mixed error vs FP32 original GGUF, not the pack's finer G32 A8 result. A8/A16 reduces this to 0.365% but Inject max 1.844%. A16/A16 mixed and Inject maxima 0.01987/0.0074%. Isolated traced T3 A16 increases Up 9.60→12.48 µs, Down 12.0→22.4 µs, Down VGPR 20→38. Static ceilings, not measured occupancy. CPU pre-RMS scale factoring changes 82/655360 G2048 codes with essentially identical median error; suitable for independent own semantics, not an exact reordering.

### H-native-signed-gu — partial, real chain improves over Direct512

`a19bd7c9` [actual captured routed chain](2026-12-12-native-planes.json): 48 frames/width, 32 ABBA cycles. T2/T3/T8 speed improves on 48/47/40 frames. Mean of medians −8.1/−8.3/−2.2% latency. Original capture and own single-row parity pass. 0.961/0.990/1.053% pooled combined delta **vs captured output**, not FP32 error. T8 monolithic is not MICRO4. CPU sensitivity including hidden Q8, 176 token-layer inputs: FP32 BLAS proxy 0.96561% for R6-like vs 0.95271% signed oriented half2 (better 108/176 inputs, 18/24 layers), 0.94474% refitting activation scale to fixed codes; even unquantized GU inputs with half coefficients give 0.79142% with hidden Q8. No guarantee of acceptance or quality. Price real verifier, yield and memory before deployment.

### H-r7-live-planes — component wins, reject tested integrations

[Actual four-task screens, component timings and hashes](2026-12-12-native-r7-screen.json) on R6. `2909a6f9` contiguous stripe A16 Down cuts VGPR 38→22, complete HC+Q8 T2/3 42.96/49.32→34.17/38.79 µs, exact against `27edb3f1` A16. Tile, two-row and last-arrival variants lose to stripe. But `352f3fa9` A16 full and `3341f0c0` A16 verifier with BF16 prompt both fail retry-debug protected-file boundary. A8 Down + A16 Up passes 4/4 but 137.15 t/s and 124.78 s vs R6 round 137.78 / 121.85. `bf08a089` signed GU also fails retry-debug. Local numerical error and issue rate do not establish trajectory quality. Revisit with changed arithmetic/coverage or a new predictor, not identical A16 stripe semantics.

### H-down5-repack — preserve the cheaper unpack, not the failed profile

[Same screen](2026-12-12-native-r7-screen.json). L0–31 complete T3 average of 64 capture medians: `1e3707a7` signed affine 129.96→108.47 µs; `cee698bc` fails cache-audit turn budget, 3/4. `93600bdf` 16-lane original-code Down preserves d/dmin, slice sums and XOR16 order; 129.92→117.26 µs, exact and faster 256/256 T1/2/3/8. Extra HBM is real: 552 vs 352 B/row, sidecar 2760/2760/2760/552 MiB in `3dfd742a`. Require integrated parity, memory and TTCR.

### H-r7-micro-service — calibrated shape, not blind width exploration

[Same screen](2026-12-12-native-r7-screen.json). R6 warm 1556-token controls 136.66/135.86 vs 114.44/114.90 t/s with per-width medians extrapolating from narrow samples. T4–8 starved. `e72f84ff` seeds *unseen* widths with the observed nonlinear MICRO shape (including T8 cheaper than T7), scaled online until three usable samples. 136.27/135.19→143.33/143.37 but only 137.78→139.51 live, TTCR 121.85→123.07. `5e463773` four logits per lane + ballot keeps rounded ties exact on 65536 rows, T3 16.67→8.50 µs, warm 136.52/136.65→138.28/138.08. Compose in `fb515b60` with paired GDN front on local rows, preserve history at group offset. No assumption of additive gains.

### H-shared-fold-and-anchor — hiding a launch does not remove its cost

[Same screen](2026-12-12-native-r7-screen.json), warm 1556. `a76d7844` shared into routed grids passes bitwise comparator but falls 136.63/136.40→130.42 t/s; Q4 GU VGPR 40→56. `fea321a2` concurrent PP0 first three layers with real TP4 ask recovers most serial split overhead (133.44/131.28→137.43/137.22) but barely beats ordinary 136.85/136.59. No promotion. A deeper cut needs QSA snapshot safety and evidence of net hidden service, not subtracted ask time.

### H-pp4-r7 — accepted on real tasks, V7 adaptive feedback is a confounder

[Qualification](2026-12-12-architectural-frontier-r7.json), four gfx906 `fb515b60`. Same ELF 1556-token 136.56/136.41→145.51/145.26 with prior + wave + local GDN; prior alone 143.39, prior+wave 145.10. Direct 8/8, 137.647→142.545 t/s, 244.546→238.326 s TTCR with unchanged tasks and workspaces, replay stable 28/28 (17 exact draft counters). Both actual 349000+16 and append runs pass. Long diagnostic append decode 294/291 ms vs R6 264/264, not clean timing; investigate long-context width pricing. `8d7a167a` observer changes adaptive T4→T5; use `85b21630` ordered matching rather than treating marker overhead as a fixed tax.

### H-R7-ordered-MICRO — match the schedule, not marker overhead

[Screen and hashes](2026-12-12-native-r8-screen.json). `85b21630` records clean width decisions, then requires identical anchor, position, available width, actual ask/selector, emitted IDs, counts and schedule in phase and clean controls. All three 0/49/4/264/3/41/0/77 noninitial windows T1–8. Clean 145.75/145.71 vs traced 132.99 t/s. 441 windows/1556 tokens; T4 first group PP0..3 layer totals 4.06/4.10/3.98/4.37 ms. PP3 spends ~0.63 ms GU and 0.47 Down vs PP0 0.47/0.37. These are overlapping intervals, not a clean model decomposition.

### H-conditioned-shadow — reject unilateral depth-1/2 alternate rescue

`b62087c9` [held-out 1407-token request](2026-12-12-native-r8-screen.json). Real second DFlash pass conditioned on the alternate at the lower-margin offered depth 1/2, never fed to the target. 44 hits in 383 windows; 113 extra B8 advances vs 293 with perfect continuation, needing 657 at this ask cost even with free extra verification. Margin ≤1 gate: 90 vs perfect 229, need 542; break-even row cost only 0.176 ms. Not an engine speedup. Revisit only with substantially better causal coverage, shared work or different topology.

### H-pp8-components — exact throughput vs traffic

[Four Vega20 diagnostic](2026-12-12-native-r8-screen.json). Paired HC Up neutral; paired both loses T2 half1 43.00→54.51 µs even with half the issued weight reads. `3ab62782` exact FP16 weight × FP32 mixed FMA, 240 tensors, no loss converting 338M BF16 values including FP16 subnormals. T2 40.65/43.14→39.51/41.88 µs, `28d4d54c` adds 161 MiB per owner for ~1 t/s. `45ee4995` GU T2 chain 103.73→100.38 µs yet warm 145.76/145.37 vs 145.74/145.97. Do not select. `d56f02af` critical L32–39 T2 chain 123.90→105.58 µs and warm 146.07/145.63→147.13/147.56. `2942ec93` GDN mode 2 uses 256 wave tiles without recurrent scratch, paired conv+gates and fused Q8; warm 145.26/145.60→147.62/147.85. `1fed63dd` target vocabulary split returns only score/id/nonfinite; same-process penalties, seeded sampling and bias use the full head. Combined comparator covers T2/4/6/8. Evaluate actual task TTCR and memory before promotion.

### H-short-balanced-prefill — limited short segment benefit

`ad59d492` [isolated disjoint prompt slices](2026-12-12-native-r8-screen.json), one generated token, no checkpoint reuse, cache6 configured. Logical 2-way split 661/705 reads ~902/911 ms vs ~962/988, no useful 587 improvement and slower 385 cold. Three pieces lose. Earlier pipe128 changed generated count on warm inputs; no paired decode claim. No reason to impose the changed trajectory and chunk boundary globally for that saving.

### H-pp8-qualified — compact greedy target, paired GDN and exact routed banks

[Qualification](2026-12-12-architectural-frontier-r8.json) on four gfx906 `f2f0efd7`: R7→R8 142.545→152.402 t/s, 238.326→228.566 s TTCR, both 8/8, same 21,026 generated and trajectories. [Device gates](2026-12-12-native-r8-screen.json): 451 shadow windows T2/4/6/8, mode switches with full-logit fallback, 18 paired GDN cases, 320 actual routed fixtures and bad-slot rejection. Sidecars spend ~2760 MiB on owners 0–2 and ~3000 MiB on owner 3, in addition to the helpers. Verify guard space before adding a bank. Full GDN compared against bare native T1; forced rejection keeps the target but replaces the adaptive drafter. State, STOP and both filled continuations pass. 28/28 committed replay, 17/28 all counters; only adaptive offer/accept counts vary. Deployed with unchanged model and warm policy. Not the 200 t/s objective.

### H-R8-all-anchors — width optimization alone misses 200

[Actual B8 census](2026-12-12-native-r9-screen.json) `e1881d16`, R8 clean 1556-token stream-usage, 156.28 t/s. Every committed position through the penultimate generated token has a proposal, including interior positions. Global hindsight minimum cost over widths 1–8: 179.89 t/s using width-specific mean verify+commit, ~2.596 ms/ask and constant residual. T7 supplied from fixed, T1 just one sample. Even giving an oracle a free ask at T1 yields ~185.2. Allowing a free choice of the original proposal or either top-two unary ID **at every depth** yields ~201.5 with hindsight widths, no branch verification charge. These are optimistic schedules, not causal throughput. Current unused T4 tail after a matching bonus cannot beat a single wider plan on these prices. No deployable width-only solution demonstrated.

### H-R9-MICRO — singleton endpoints and extra handoff lose

[Hardware](2026-12-12-native-r9-screen.json), `cbf1aef6` T4 1111/121/112/211 alternate groups give 152.75/150.50/150.50/150.62 vs 155.68 clean, with migration away from T4. T6 1221 neutral with migration away from T6. T8 12221 hit handoff wrapper's four-epoch ceiling. Corrected `1f83950c` shares group and publish limits; 150.56/151.39 vs 155.90/155.19. Do not retain five-group runtime. `1ca6b910` shared-only grid fusion passes matched comparator but 134.84/134.75 vs 155.42/155.16. Explicit inline shared ~147.8, Q8 input dedup ~149, fork ~155.3. The actual host verify.cpp build sets STRATA_HIP_GFX906 but not STRATA_USE_HIP: V8 confirms fork active. DFlash `45c4467d` register pairing neutral, history 512/256 regresses to ~148/143 with more windows.

### H-G8-row — more resident row tiles beat cross-query reuse

[Four Vega20](2026-12-12-native-r9-screen.json): `9d7ae05f` shares KV in 512-thread CTAs but 39936 B LDS allows one CTA/CU; at 1920→1921 cells ~58→94 µs. `33e0d892` independent 256-thread rows and two four-head sweeps use 20224 B, 65 VGPR, up to three CTAs/CU. At 2051: baseline/pair/row 105/96/58 µs. Dense/masked scratch and output checks extended to fixed cap in `b4208291`. Adaptive stream-usage 155.70/155.10→160.17/159.74, separate release candidate still needs state and TTCR. ROCProfiler selected-region owner0 alone with PLE published `1e19e654` also stalled, no usable trace. Timeout left an inherited-lock sudo parent and a living diagnostic; verified exact child identity, ended only that process and restored R8. Use native markers and isolated components instead.

### H-R9-restore — unresolved DMA fault

[R9](2026-12-12-architectural-frontier-r9.json) `b4208291`, real AgentOps 8/8 156.164 t/s (+2.47% vs R8), unchanged trajectories but TTCR 231.420 vs 228.566 s. Decode −3.32 s, prefill +0.65 s; remaining non-decode overhead +5.52 s, cause not established. Own raw replay MISMATCH: 28/28 committed output/usage/prefix/finish exact, 14/28 adaptive counter exact. Observer `82b93ca8`: matched 435 noninitial widths, T4 attention subset 1.052 ms, owner first groups 3.96/3.96/3.81/4.02 ms.

First state qualification failed 05:33:44 UTC+3. XDMA READ missing pages on 0b:00.0 between completed recover/decode frontier 43555 and next RESUME (expected periodic 32768). No next prefill progress; STOP had not been sent. The verifier-only kernel cannot dispatch on ordinary prompt attention. No demonstrated vector UAF or attributed faulting transfer. Repeating unchanged state, cancellation and full GDN passed, as did 2×349000+16 with append. This does not clear an intermittent failure. `66839c98` isolates sequential prefix rewind via locked coherent mapped compute-copy instead of pageable H2D, not a general DMA fix. Do not waive TTCR, kernel log or repeated state gates.

### H-R10-transfer — compute rewind preserves reference state, adds latency

`66839c98` isolates sequential prefix rewind through a locked coherent 4 MiB mapped host window, not parking, batch or checkpoint saves. On amude `pp9-safe/qual/mapped/state-output` all four arms passed. Compared with unchanged R9 `state-recheck`, 35/35 noncancelled cases have exact output, reuse, committed and full recurrent state. Three fresh processes exercised periodic 16384, boundary 43506 and periodic 32768. Recovery after decode STOP in the two draft arms cost 41.5/40.5 vs 31.9/32.1 ms of prompt time. This does not prove which transfer faulted in the first R9 run. Prefer bounded owner-local checkpoints if they can avoid both directions and retain capacity and ownership.

### H-R10-tiles — fewer launches or instructions need not shorten PP4

`06d3fe8c` lane-major Q4 GU, T2 L10–29, 40 actual frames, all 120 CTA cases exact with invalid-slot guards. At 512 threads GU 63.19→58.75 µs, chain 96.77→92.81. 256 threads lost and 1024 nearly neutral. `pp-screen-r1/gu10-r0` 1556-token native 159.89/159.45→159.88/160.72 t/s; +2960 MiB on each middle card not justified. `de181b36` combining the scalar with router while retaining Q8 shared fork passed parity but 159.86/160.04→158.28/158.43. Extra LFUSE pair failed bitwise combine (code 6); do not price it.

`4de58509` Tile32 HC5+Q8 T2 half0/1 40.63/43.01→38.21/40.74 µs, neighbor last-arrival neutral. `242def76` unsplit T2 alone 159.11/160.09→158.09/158.76. `2e2afbad` all paired groups + shared Q8 reuse 160.10/159.66→147.99/149.81. `a7599685` isolates the graph interaction: none 159.24/159.80, attention only 157.90, FFN own/pad/reuse 159.21/160.12/157.45, both halves with shared quant 160.64 vs both with reuse 150.61. Removing the shared quant launch at fixed FFN input address loses here; this is not evidence that quantization itself is beneficial.

`a7599685` repeat hcsplit-r1 none-own 159.71/158.99 → both-own 161.66/161.88 t/s. Retain the shared quantization. `fcafb998` striped QKVZ T2 43.82→41.00 µs; output variants lost. `f3a3a4bd` verified 30 real banks, but gdn10-r0 160.77/160.49→160.87/160.98 t/s; skip the extra 178–204 MiB per owner. `92600841` QSA front failed a gated Q8 sum on PP3 T6 (fused multiply-add contraction). `47371199` retains an explicit rounded FP32 product; `pp10-qsafront-r1/parity01` passed 63,960 Q/K/V/index-Q/index-K/gated-Q8 comparisons, 467 windows (457 decode + 10 short reads) per owner. Matched abba01 160.19/159.53→161.91/161.41. Qualify a combined release, not additive component savings.

### H-R10-boundary — early exits and lattice reranking do not close the gap

`f09aa1f4` actual endpoint capture, independent original GGUF head: final L40 top1 1985/1985, joint depth + bonus/correction 418/418. L10/20/30 joint 1/1/21 out of 418, residual ridge trained on 139 earlier rows 11/9/25, full-accept baseline 62. Even optimistic L10 overlap with 2.6 ms predictor needs ~41% effective coverage. No provisional target execution on these predictions. Evidence `pp10-earlyhead/source/bench/qwen4_decode/early01.score.json`.

`3776de71` all-anchor selector edge capture, train 43 outputs, holdout 1407. Native modeled 162.14 t/s, nominated strong-edge 154.89, Viterbi 160.27 despite higher mean prefix (3.999 vs 3.968), best post hoc 162.91. Separate causal confidence screen at most +1.29% modeled. No new release policy. Revisit with materially different proposer or verifier costs; not hardware throughput. Evidence `pp10-edges/edges01/analysis.private.json`, `pp10-confidence/` on amude.

### H-R11-shift — gold-tap re-anchoring has a dependency cost

On the R8 all-position census, refreshing the drafter at every true anchor improves seven-correct survival 32.2→48.5% (1532 complete horizons), but fixed-T8 progress only 3.835→4.636. Enumerating all shifted partitions and T1–8: hindsight 209.91 t/s with free extra asks, 200.91 with serialized asks and zero other delay, 199.95 at just +0.30 ms/cut; modeling split verification and 2 ms overlap credit gives 182.12. Chronological training on 43 earlier outputs → 1407-token holdout 169.95 with free extra asks vs 160.16 recorded-schedule model. No second-pass GPU implementation; revisit with single-pass conditional proposal or substantially lower verifier cost. These are models, not measured concurrent execution. amude `pp11-shift/shift.py` SHA256 `51c311ec1f8167be428cb75190620312403cdd22c9a0ec742503003196788cfa`, `aggregate2.txt` `09c45a02d3e3f5eb80a10a5f1284b86c29ff523c813cee929035c9cfaee44b30`.

### H-R11-skip — early verdict cannot double-spend the cancelled tail

R8 census at clean group prices: only 147/435 windows can end at an earlier paired group (157 groups); T4 accounts for 122, T8 first-pair exits **0/78**. Ideal immediate prefix cancellation saves 498.94 ms, 156.22→164.45 t/s modeled. Early ask alone 162.40; both compete for the same tail. Extra 429 intermediate verdicts at a sensitivity price of 0.461 ms reduce cancellation to 161.09 even without drain. No new per-group target head or state machinery for this alone. Revisit only if a new schedule already has cheap verdicts and prefix-local publication.

### H-R10-bank — bounded resident PP4 checkpointing passed against host state

`ae47ce0b`, `pp10-ckpt-r1/qual/ten`: six retained plus two leased slots per owner, 136.28/119.55/136.28/119.55 MiB. Compute copies in both directions. Failed stream completion poisons the lease and terminates before STOP can mask it; host injection passed. All four arms (13/13/13/2 cases) and both actual 349000+16 fills with append compared against unchanged `b4208291` host checkpoints. Compare common prefixes on asynchronous STOP and full canonical state on recovery. GPU checkpointing exercised in DFlash and fresh replay, not T1 or forced rejection. No new kernel fault recorded; this is isolation, not proof of cause.

### H-R10-joint — reject combined HC5 and QSA front; preserve independent wins

[Full R10](2026-12-12-architectural-frontier-r10.json) `af8dde77`, SHA `581580aa…`, four Vega20. All gates including own 28-turn committed replay (only 9/28 including variable draft counts), full GDN/STOP and two filled capacity runs passed, but direct 8/8 **150.068 t/s and 228.241 s** vs fresh R8 ABBA **152.346 and 228.150**. Native T4 18.49 vs 18.31 ms R8, although both individual fusions had reached ~17.37 ms against R9. The V8 diagnostic `c6faf0bb` retains all fusions; marked stage totals improve, not predictive of clean timing. No promotion.

`pp-screen-r1/isolate10` (same ELF, 1556 tokens) R9 159.36/159.64, +resident only 159.75, +resident and HC 160.66/161.91, +resident and QSA front 160.02/160.54. HC+front **without** resident 153.85, combined 153.44, minimal flags 154.47, fork disabled 155.14. Resident state is not necessary for the loss. `53f46509` in `pp11-cliff/cliff-r1` matched 18.489 ms T4; restoring Q8 producer 18.533, disposable Q8 before/after 18.575/18.506, index first 18.470. No single missing quantization or overwritten input explains it. `cliff-r2` disabling QKV, index or gate individually still 18.28–18.59; attention-only/FFN-only HC with front 17.61/17.38. At that point unresolved; see H-R12-segments below for the scheduler intervention. Remove the entire QSA front from R11 (retain G8 row tiles). No permanent graph padding or unqualified combination.

### H-R11-composed — retain the shared quantizer and omit QSA front

[Qualification](2026-12-12-architectural-frontier-r11.json), `6fe4c113` ELF `50a6beee…`, four Vega20. G8 row tiles + resident PP4 checkpoints + both HC5 Tile32 halves; standalone shared quantizer. Native matched 1556-token clean ABBA 155.74/155.37 → 162.55/162.54 t/s. Direct loopback paired R8/R11/R11/R8 21026 generated each, 8/8 each, **152.605→159.229 t/s**, TTCR **228.044→219.903 s**. All task trajectories and workspaces unchanged. Replay: 28/28 committed result/finish/usage/generated/prefix exact; raw harness MISMATCH (13/28 all counters exact, offered differs on 15 and accepted on 8). Full GDN and rollback/STOP, forced rejection, 2×349000+16 with 349015 reuse/read1 passed, compared to R9 host state. T1 and forced draft-tape arms use host checkpoints; live and fresh DFlash exercise GPU banks. No claim to identify the R9 XDMA fault.

V8 `95a6a8f3` 440 windows, clean/phase/clean 161.62/146.27/161.63 with identical schedules and actual asks. T4 marked entry to picks ~20.44 ms, **slower** than R10 marked despite much faster clean timing: do not infer a scheduling mechanism from these markers alone. Critical budget from real tasks: 132.049 s→105.130 s, another 20.39% latency cut.

### H-R12-student — quantify what a stronger one-pass proposer must change

CPU model only, `amude:~/strata-rd/pp12-student/{student,stress}.py`, R8 all-position census, R11 `compose-r11/01-rowhc` target prices T2/4/6/8 14.559/17.399/21.018/24.859 ms, 2.606 ms ask. Propagate exact first-mismatch advancement from each reachable anchor. Independent correction of existing wrong tokens with zero losses on correct tokens: pooled 1556 requires ~60.7% rescue with a causal unary-confidence cost policy (not deployed), ~67.3% at fixed B8. Losing 2% of previously correct symbols raises those thresholds to 68.8/72.1%. At 10% lower target latency, preserving every correct token, modeled adaptive threshold ~39.5%. Correcting depths 1–3 alone cannot meet fixed-B8 budget. Revisit with a trained single-pass candidate across all depths, real confidence, ask cost and held-out trajectories; this is neither a training result nor a guarantee on AgentOps.

### H-R12-segments — HIP fallback explains the joint regression

[Controlled intervention](2026-12-12-hip-segments.json), `af8dde77`, same ELF, PP4 on four Vega20. Loaded HIP `7.14.60850-0000000` SHA `fd42fcb5…` matches the inspected library. The [corresponding CLR logic](https://github.com/ROCm/rocm-systems/blob/5de80e1c1c/projects/clr/hipamd/src/hip_graph_internal.cpp#L253-L373) switches to classic scheduling when there are ≥16 segments averaging <8 nodes. This is a version-specific heuristic, not a dependency check. With 20 shared forks T4 has 61 segments, so **removing nodes can cross below 488**. Two-request diagnostics with decimal `AMD_LOG_MASK=16384`, `AMD_LOG_LEVEL=5` and `STRATA_VERIFY_NODES=1` confirmed one T4 fallback (465/492/493/501 nodes sorted) at R11 settings and four (449/468/477/477) with QSA front. Total fallback messages 4→16.

Without instrumentation, R10 settings T4 18.471/18.478 ms, classic forced 18.471, batch32 18.415. `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=2` alone **16.895 ms, 165.44 t/s** on 1556 warm generated; R11 settings forced 17.123, 163.45 t/s. No padding. The flag is process-wide; qualify the whole executable/config/image together including startup, owner handoff, replay, STOP and capacity. Recheck after any HIP or graph-shape change; do not assume the same threshold elsewhere.

### H-R12-tree — priced siblings and prompt retrieval do not close the gap

[CPU projections](2026-12-12-tree-retrieval.json), actual all-position selector edges and R12 matched prices. Allocate up to 7 nodes best-first by conditional prefix probability, giving branches linear verification cost and no surcharge for state. Train temperature only on 43 earlier outputs. On 1407 held out: tree 156.76 vs linear 166.20 t/s modeled; unit temperature 170.06 vs 172.41. Fixed T8 alone improves 143.33→156.85, not enough. Hindsight switching tree/linear and width reaches 202.03 at unit temperature, **not causal**. No tree runtime on that premise.

For all 1556, suffix lookup over the already known prompt and emitted IDs, no index cost, no ask on copy: oracle choice of any ≥2-token match or neural proposal and width brings hindsight 187.77→194.31. Longest recent ≥2 yields only 136.99 vs 164.93 causal linear; agreement of two prior matches (≥4, same next three) 165.90 with only eight copy windows. Revisit with materially higher repeat coverage or a stronger proposal, not retrieval alone.

### H-R12-service — the live gain comes from service, not acceptance

[Whole-task accounting](2026-12-12-agentops-service-r12.json), same direct 56 turns per selection, two passes of four tasks. Align every native summary with HTTP generated, offered and accepted counts in order. **Count actual windows**: R12 emitted 21,026 in 6,064 (3.467/window), not 21,026−15,034 windows: acceptance precedes final EOS truncation. Fresh R11 emitted the same in 6,057. Noninitial T2/4/6/8 verify through emit fell **13.96/17.40/21.09/24.94 → 13.55/16.91/20.51/24.24 ms**. Total 6,008 R12 asks cost ~15.61 s by rounded log means; even removing them entirely at unchanged yield models only ~185 t/s. Need to save 24.099 s, ~3.97 ms/window, or reach 4.26 generated/window at unchanged average cost.

Cache-audit alone accounts for 10.447 s of that gap (43.35% vs 23.88% of tokens), retry-debug 7.200 s. T4 service differs by only 0.05 ms between these two tasks, but generated/window is 2.882 vs 3.721. On the former just 1234/1720, 812/1114 and 560/812 tested depths 1–3 succeed; deeper measurements are conditional on reaching and offering that depth. Use disjoint whole trajectories and price every ask and rejected row. Do not select by task ID or train against qualification labels. A redesign must reduce compulsory work and/or improve early proposals; the 1556-token diagnostic alone underrepresents this gap.

### H-R12-qualified — pair QSA front with segmented HIP dispatch

[Qualification](2026-12-12-architectural-frontier-r12.json), `af8dde77`, same ELF as rejected R10. The JSON, HIP library and executable form one selection. Four Vega20, direct loopback R11/R12/R12/R11, **159.039 → 162.704 generated t/s, 220.423 → 216.977 s TTCR**, same trajectories and final workspaces, 8/8 each. Replay 28/28 exact application, finish, usage, generated and prefix counts; raw MISMATCH (15/28 all counters; offered varies on 13, accepted on 3). Matched native 1556-token ABBA 160.83/162.58 → 165.51/165.89. No claim for sampling or long-context throughput.

Full GDN, STOP/recovery and rejection tape passed (45 cold and one warm rejection); R9 host-state comparator passed for T1, DFlash, fresh replay, forced tape and both capacity arms. Twice filled 349000+16 in fresh processes, appended with 349015 reused/read1. T1 and forced tape use host checkpoints; the forced tape replaces the drafter, not a TP4 ask test. Negative control `pp-screen-r1/r12-drop02/native.private.log` SHA256 `06201a177ef2cbdecb22246080523a3d8ec43a20ffe01e41380f25fc32a1c503`: injected lost handoff #3 at adaptive T=0, layer 30 refused after 300 ms, no DONE and no completed request. First diagnostic mistakenly forced T=4 with adaptive pricing and was rejected at startup; not a handoff result.

V8 `c6faf0bb` clean/phase/clean **165.64/147.73/165.57** with real asks, identical ordered widths, IDs and counters (440 windows). In the MICRO observer WaitDone follows the three inbound copies: the wait bucket includes payload, the following seam is not PCIe time. Do not attribute this instrumentation penalty to the selected ELF.

### H-R12-handoff — reduced local service, not shorter downstream waits

[In-kernel markers](2026-12-12-handoff-r12.json), `b3c3d7c1`, same binary, 1556-token matched outputs/prefix, adaptive (not paired by window). Segmented off/on **timestamps** 166.14/165.67 t/s (T4 16.85/16.89 ms); timestamped auto scheduler 153.60 (18.58 ms). Markers inside existing handoff kernels; nominal 40 ns clock, owner-local intervals. P is before the flag store and B after acquisition fence. Median T4 PP0 P-to-P and PP1/2/3 first B-to-next-wait **3.38/3.42/3.32/3.49 → 3.17/3.17/3.08/3.25 ms**. PP3 second wait 1.76 µs in both arms. PP2 waits *more* (70→118 µs) under the faster scheduler. The big first waits overlap upstream work: PP3 first wait 9.16 ms segmented, not recoverable transport cost. PP0 first and PP3 last service are unobserved, no absolute cross-card timestamp subtraction. Local service includes copies and launch gaps. A budget based on eliminating polling or only rebalancing one adjacent stage does not explain the gap. Prioritize a shorter per-layer path across **all** owners or better proposals, not isolated downstream wait optimization.

### H-R13-shared — no joint win with segmented scheduling

[Screen](2026-12-12-shared-r13.json) `b9016a85` under the changed HIP scheduling premise, preserving fork and scalar GEMV. Q8 reuse + short shared chain passed 174,880 bit comparisons; clean ABBA on 1556 matched warm tokens **165.29/166.20 → 165.08/164.91 t/s**, T4 16.836/16.821 → 17.027/17.035 ms. Reject the combination, not a separate measurement of either switch. No live task or deployment claim.

### H-R12-installed — warm deployment verified

2026-12-12 09:26 UTC+3, [R12 selected](../OPERATIONS.md). Compose validation, health, live ELF, loaded HIP hash and native argv matched. Unauthenticated rejection, authenticated stop/stop and 1111/1130 cached. [Installed original-wire replay](2026-12-12-installed-prefix-r12.json) via existing prefix gate: 43510 cold read then two long appended tool results, 43506 and 44116 reused, 614 and 610 read. Not tool execution or a second TTCR measurement. R11 retained for rollback. Goal active, not reached; night window handed back with no GPU lab.

### H-R12-first-shard — Swift changes the trajectory, not just decode speed

[Original four tasks, live ABBA](2026-12-12-swift-abba-r12.json), amude 4× Vega20, one fresh R12 process per run. A = production UD-Q4_K_M abliterated, B = Swift first shard. Retain the second PLE shard, tokenizer, drafter, sampling, cache, alias and ELF. Separate 40-layer trunk (no predictor) and matching pack; 291/1021 tensors changed. Both **8/8**; A→B **218.458→141.421 s** summed TTCR, **162.721→179.031 generated t/s**. Generated work fell 21,026→10,714. The within-shard repeats reproduced all four trajectories, but none matched across shards. This is a task result, not a 35% kernel improvement or eight independent problems.

[Swift qualification](2026-12-12-swift-gates-r12.json): own GDN/STOP, forced rejection, two actual 349000+16 runs and 349015 reuse + read1 passed. Raw HTTP replay `MISMATCH`: application, finish, usage, generated and prefix counts matched 25/25, all counters 19/25; only adaptive offer/accept counts differed. Task quality on the expanded suite is a separate comparison; never pool its TTCR with the original suite.

### H-AgentOps-depth — separate truncation from incorrect solutions

[Expanded live ABBA](2026-12-12-swift-hard-r12.json), `27831a14`, amude R12. [CPU qualification](../../tools/agentops/CPU_QUALIFICATION_V4.json): all eight starters rejected, references passed 401 checks (269 advanced). On greedy low, seed 1234, 4096 tokens/response, 16384/task, 12 turns, 24 tools, both A and B solved **4/8 in each run**. All advanced attempts ended in `length`, including when the remaining task budget cut the last turn. No suite TTCR. The common four successes took **217.790 vs 141.293 s** across both runs. Repeats reproduced all trajectories within each arm.

Rechecking the final workspaces by digest in isolated CPU guests found 48/51, 98/102 and 47/47 cases failing on prefix-arena, spec-journal and batch-plan for both arms. Trace-rollup failed 21/69 on A and 42/69 on B. No credit for truncated edits or passing only public examples. The frontend can spend 3072/4096 tokens on reasoning; vary answer room separately before inferring an algorithmic limit from this result.

### H-R12-Swift-selection — promoted for TTCR at matched solved count

[Additional live diagnostics and installed probe](2026-12-12-swift-extended-r12.json), same 16384 tokens/task. One run per shard per setting, no pooling. At 8192/low B solved prefix-arena (119.39 s) and trace-rollup (102.15 s); A solved neither and failed all four. A's trace artifact passed public cases but failed four held-out checks. B's batch-plan touched protected files, not a valid submission; spec-journal truncated. At 4096/none both solved 0/4, with turn exhaustion, truncation or a bounded tool timeout. No blanket quality or time claim for failed tasks.

Swift wins every paired successful task in both main rounds. Selected `f6832c5e…` on R12 at 11:24 UTC+3, [rollback](../OPERATIONS.md). Live argv, ELF, health, auth/rejection and installed frozen tool continuations passed. Do not infer the selected shard from the unchanged public alias. No new generation defaults.

### H-R12-Engram — retain original IQ4_NL with Swift trunk

[Engram-only comparison](2026-12-12-engram-r12.json), amude 4× Vega20. Only `--ple-gguf` changed. The unnumbered split lacked architecture metadata and exited before any B requests. Rewrapped the original Q8_0 table as a standalone `strata-ple` GGUF (192→160 byte header); verified identical SHA256 over all 21,760,487,424 table bytes. Fresh process per arm, PLE locked in RAM. The first A result preceded this interruption. No weight conversion, new ELF or harness changes.

- ABBA, 4096/low: A 8/16 vs B 6/16. B exhausted 12 turns on cache-audit twice. For the six matched successes A→B: 102.778→128.106 s, 8,340→11,294 generated at 178.779→179.816 t/s. B won admission, but needed more work overall. Both failed every advanced task here.
- Advanced only: BA 8192/low **B 0/4, A 2/4** (prefix-arena 119.157 s, trace-rollup 102.002 s); AB 4096/none 0/4 each. One round per extra setting. Neither supplementary setting has paired successes; no suite TTCR. The 48 attempts are not 48 independent problems. Four boundary failures lacked a reconstructable workspace; both plain batch-plan oracles timed out. No failed attempt counted as success.
- Keep A (`f6832c5e…`). Installed argv and ELF, Compose validation, health, auth/rejection and both long tool continuations passed after restoration. B is not a qualified release; retain both artifacts.

### H-Swift13-overlap — private PP4 replay discriminator (research, GPU pending)

[PaPaSpec §3](https://arxiv.org/abs/2611.37439) trains prefix/depth-causal conditioning and looping. Stock Q4-lite DFlash2 instead fuses taps 20/24/28/32/36 before its five layers. PP2 completion bounds the first three taps; **not** the complete feature, commit length, or next anchor. A PP3 graph fence is too late to hide much work. Probe `6c61ec57` times an additional B8 replay of the current committed prefix + pending anchor, not a future-token oracle or a trained partial proposal. Its inputs are available causally but its output cannot replace the next ask. All real context updates and asks still run after verification/commit. TP4 admission requires GPU3 drafter, and TP4 head already uses GPU0; no competing second model, expert eviction or PP0 remap. The worker exclusively leases idle private draft scratch, never writes KV or the tap ring, joins before commit, and discards results. PP wait kernels, split activation host barriers and all four head projections can contend even where GPUs appear idle.

CPU gfx906 build only at `~/strata-rd/swift13-overlap` (pp10-compose source + patch, pp6/build.sh, all 528 source/build input hashes match; strata `b6ff1a6b…`, poly `d03919ff…`). Parent only, in existing idle leased lab with FD9 held: `python3 -B native.py ov01 swift12 sham early pp0 pp1 pp2 cut body loop` then `python3 -B price.py ov01`. Reuses Swift13 phase `bound.py` and Swift-own expectations on frozen e12 inputs, native warm cache. First arm clean records widths; subsequent real asks must match that trajectory, tokens, counters and depth. No proposal tape. Sham includes markers and no-op thread. `STRATA_OV13=gate:mode`: −1 gate after PP0 graph submission, 0/1/2 after respective completion event. Mode −1 sham, 0 full, 2/5 first two/all five layers before final norm and without head (`cut/body` at PP2, `cut0/body0` at PP0), 6 extra L2 before L3 and full head (`loop` early, `loop0` PP0). Repetition is compute pricing only.

`OV13` columns: position, T, gate, mode, host verify/joined/start/finish, four **owner-local cumulative** pre-window→graph-end durations (include upstream waits, exclude post-graph target TP4), body/head/selector and six layer slots in ms. No absolute cross-GPU timestamp subtraction. Compare paired verify and joined deltas vs sham by width, paid tail max(0,finish−verify), L2 repeat slot 4 vs ordinary slot 3, and partial vs full at identical gates. `price.py` skips seed; first encounters of a width can still include capture. Joined includes observer overhead; launch and finish bound host replay, not proof of simultaneous wave execution. No inference speed, acceptance, TTCR or deployment claim.

### H-Swift13-offload — idle-owner body-only replay (research; GPU pending)

Parent's `ov01`: early concurrent TP4 drafting contended with PP verification; the PP2-gated PP3 body still paid a join penalty. `0b434c6e` changes placement, not the serving drafter. Keep normal PP3 committed KV, scratch, context and TP4 head. Private PP0 (optional PP1) replica loads only packed body, FC and host embeddings, **no head, selector or split helper**. It owns a separate nonblocking stream and 5×2×2048×256 FP16 KV (10 MiB). F16C packs real committed taps `[rows,5,2048]` to pinned FP16 (20 KiB/row), asynchronously copied and encoded alongside canonical context, fenced before staging reuse. The verifier's selected owner graph-end event releases a host worker; it replays the known prefix and in-window anchors through the five layers, stopping before final norm. Optional wire bounces `[8,2048]` FP16 (32 KiB) through pinned host to **discard-only** PP3 storage, not a head launch. Worker joins before commit, no speculative state publication. This measures contention and scheduling, not proposal quality, causal readiness of future taps, or a deployable speedup.

CPU-only `~/strata-rd/swift13-offload`, strata `401606dd…`, poly `d03919ff…`, 529 build inputs matched. Parent only, existing idle leased lab FD9: `python3 -B native.py off01 swift12 sham body wire loop four latesham latebody` then `python3 -B price.py off01`. Automatic clean arm sets matched widths on actual Swift asks. `STRATA_OFF13=owner:gate:layers:B:serial:wire`, e.g. `0:2:5:8:1:0`. Pair each placement/gate with its own mirror+marker+worker `sham`: bare PP0 after PP0, `late` PP0 after PP2, `one` PP1 after PP1, `onelate` PP1 after PP2. `four` is four serial B8 replays (cycle available guesses when T<4), not four concurrent branches; `short` is a single B4. `loop` repeats L2 once. `wire` and `fourwire` include the optional host bounce.

`prices.json`: warm-only paired host verify/joined deltas, positive replay tail, worker spawn and gate wait, cumulative owner-local stamps, per-layer and optional residual transport times. Mirror section excludes initial prompt batches, breaks incremental cost out by row count: host pack, submission including pack, H2D, unpack+encode, residual wait after canonical context, bracket wall. Don't sum overlapping components or count the common mirror as free vs clean. Prior clean/sham schedule checks (345 windows including seed, 1235 generated warm), two host width tests and synthetic reducer passed. No new hardware run or deployment by this agent.

### Swift14 pricing — research only, pending hardware

On `67804155` scale01 R12 Swift, rejoining private schedules by request, position and pending token confirms 14 T4→T2 among 57 matched sham→use incoming hits. Equal widths: 33 hits, leading accepted proposals 84→71 (kept 117→104); 203 fresh, 517→517 (kept 718→718). All arms matched outputs and warm reused/fresh 4126/2761. Selected subsets, not causal estimates. No new GPU result or deployment.

`f4792a4f` compares last vs earlier-request-local mean on identical margins and policy. A saved snapshot evaluates the realized following ask retrospectively (no final-window label). `~/strata-rd/swift14-price` on amude, only in an authorized idle window with shared lock inherited as FD 9: `python3 price14.py p5 swift12 5 prior`; repeat as `l5 swift12 5 last`, `t5 swift12 5 t4`, then replace 5 with 2. Each runs clean/sham/use; clean keeps last except in constant T4 control. T4 fixes width after real full asks, not positions. `python3 price14_report.py l5 p5 t5` (separately for cut2) checks schedule and reports matched positions, proposal fingerprints, leading acceptance and kept counts; output/cache identity is not committed-state comparison. CPU-only build and pins passed; no production recommendation.

### H-Swift14-exacttap — real L36, private PP0 prefix (CPU built; GPU untested)

Four gfx906, R12 MICRO4, Swift seed + three warm requests. `swift13-taps/sample01/summary.json`: last-group L36→PP3 head publication medians T2/4/6/8 = 1.274/1.303/1.352/1.396 ms, separately host seen→merge 0.351/0.436/0.561/0.773 ms (TP4 contention, not free PP0). T4 first group 4.573 ms. `swift14-price/l2` (97bc0b1f) warm sham 76/328 keyed hits; only 21 in earlier even groups. Guessed cut2 use 78/330; median worker 1.227 ms vs cut5 2.409, but l2 sham 3.825 ms incl landing stalls. Estimate 0.84/1.23/1.62 ms for cuts 1/2/3 **before** changed transport and interference. Last group cut2 marginal before TP4, cut3 depends on overlap; decision deadline is stricter than commit. No assumed speedup.

Complete history: l2 clean 4671 context rows, 142.08 ms; sham 4671, 178.04 ms. 35.96 ms mirror/context delta, total sham minus clean 101 ms (4 extra windows; not isolated cost). Historical hit ask difference 2.534−1.776 ≈0.758 ms: 48 hits just for context, 76 hits gross ≈58 ms, leaving ≈22 ms for all other overhead, ~66 µs/window. Approximate cut1/3 break-even 95/32 hits at 0.38 ms/layer, holding mirror constant. Early-only 21 hits insufficient. FP32 direct pinned ring avoids host pack but doubles mirror bytes; real cost and TP4 competition unknown. Even zero overhead 58 ms/7153 ms is <1%, not a 200 t/s route alone.

`cfee4197`: independent coherent per-group PP2/PP3 releases reset before each probe after prior owners drain; only predicted rows copied, no early ring publication. Full committed FP32 mirror, private spare KV, FP32 return. On-time requires landed before STOP-bounded host decision. `check` recomputes same-anchor canonical prefix, rejects any differing word and excludes comparison from last-ask price (not a speed arm). No new framework. `~/strata-rd/swift14-exacttap` amude CPU-only gfx906 Q4 Lite strata `41de34aa…`, poly `d03919ff…`, 531 source hashes and launch pins checked. Historical l2 + synthetic exact markers passed 78 warm uses; extra comparison rejected. No hardware parity or timing claim.

Coordinator only, in existing isolated idle lab with GPU lease inherited FD9: `python3 -B price14.py check2 swift12 2 check`, then `python3 -B price14.py run2 swift12 2 run` and `python3 -B price14_report.py run2`. Repeat with unique names and cuts 1/3 as needed. Each runs clean/sham/use, real last pricing. Require warm comparisons, identity/cache parity and positive end-to-end including mirror and late joins before pursuing.
