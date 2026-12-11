# Qwen4 multi-GPU architecture frontier

Architectural execution resumed, **2026-12-11 (UTC+3)**, from clean `16cd0abe` after the reset. The ≥200 t/s goal remains open.

## Objective and freedom

Deliver **≥200 generated tokens/s single-stream on correctly completed real AgentOps tasks**, with useful TTCR, prefill, actual 350K continuation and warm prefix reuse. Target budget: **5 ms per generated token**.

**PP4 is only the current production baseline.** Full replacement of execution architecture, ownership, scheduling, memory layout, speculative verification and arithmetic is authorized. Expert placement/residency may change. The next stage seeks a materially better architecture, not a sequence of small PP4 tunings.

Old MMQ bit identity, reduction order, vision, modality rebind, Resident Dual/host-one and legacy MTP1207 compatibility are not obligations. A replacement needs deterministic own semantics, coherent accepted-prefix commit/rollback, checkpoint restoration, STOP/recovery and unchanged real-task oracles. Keep the existing profiler, permanent AgentOps harness and stratactl; adapt ownership accounting rather than add a framework.

## Production and hardware budget

- **Production:** e12 source `e12e899feb9d40353267c149f2876946aa184e56`, ELF `ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2`. Config: `~/strata/configs/qwen4-35b-a3b-q4km-pp4-dflash-micro-min2-e12e899-cache6-20261211-v1.json`.
- **Current layout:** PP4, all 10,240 experts resident, INT8 KV, 350000 context, cache **6/16384/parking0**. These layout/placement choices are baseline facts. Production and rollback remain cache-enabled.
- **Direct warm reference:** **8/8 PASS, 115.587 t/s, TTCR 275.712 s**, 21,026 generated tokens. Natural warm continuations 116.266 t/s; pooled prefill 479.971 fresh tokens/s. Historical relay TTCR 420.781 s has a different transport scope. Own replay 28/28 committed results and actual OpenCode 98.3% reuse remain separate evidence.
- **Recovery:** unchanged e12 healthy/loaded; cleanup smoke reused 1573/1596 tokens (**98.56%**). Maintenance fence removed; authenticated host access restored. No new release. [Operations](../OPERATIONS.md), [reviewed results](2026-12-11-native-frontier-evidence.json).
- **Cards:** four AMD Radeon Pro VII / Vega20 gfx906, wave64, 60 CU and 16 GiB HBM each. 64 GiB is aggregate capacity, not a shared allocation. Host usable RAM≈121 GiB; up to 80 GiB may be used when useful.

Measured per-card roofs: **76.94–76.98 TOP/s INT4, 37.46–37.87 TOP/s INT8, 18.81–19.04 TFLOP/s FDOT2**, and 9.39–9.52 TFLOP/s FP16-input/FP32-accumulator. Logical-copy throughput 752.0–762.4 GB/s counts read+write; it is not model bandwidth or physical DRAM transactions. [Native roof](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/20261210-vega-native-arithmetic-roof.json).

Read-only cleanup sysfs reports **16.0 GT/s ×16** on all cards, NUMA node0 (BDF 05:00.0, 08:00.0, 0b:00.0, 0e:00.0). This is negotiated link state, not measured P2P bandwidth or a fabric guarantee. Peer-access and complete transport measurements exist; do not infer a bandwidth-only bottleneck.

## Measured warm critical path

- e12 clean/timing/clean retained own outputs/prefix accounting; clean rates 116.648/116.625 t/s. Across 502 windows, **3.100 tokens/window**: **verifier 22.523 ms, draft 3.112 ms, commit/emit 0.881 ms, staging 0.088 ms**. Commit overlap alone has about 3.3% headroom in that observation.
- Original-expert 7a8 trace covers 48 actual warm T2 and 48 T3 windows, all 40 layers/four owners. Instrumented T2/T3: **mixer 6.984/8.043 ms, routed experts 4.595/6.381 ms, HC 3.487/4.052 ms**, router/resident plan 1.960/2.067 ms. Total bodies 18.837/22.595 ms; head 0.769/0.921 ms. Clean brackets 114.209/114.444 t/s. Marker cost and adaptive-work differences prevent treating these as additive OFF costs.
- Ten QSA mixers cost 3.543/3.807 ms, similar to all thirty GDN mixers at 3.442/4.236 ms. GDN recurrence alone is 0.474/0.595 ms. Experts or recurrence alone cannot remove the present total cost.
- Current T2/T3 use one microgroup and serial PP4. GPU3 service imbalance largely comes from the head; balancing layer counts alone does not shorten the sum. Do not sum cumulative downstream-wait spans or multiply full-window aggregates by card count.

Exact identities, controls and raw hashes: [current evidence](2026-12-11-native-frontier-evidence.json). Raw captures are in the private packet indexed by [EVIDENCE](../EVIDENCE.md).

## Previous architectural experiments

1. **PP4 MICRO scheduling succeeded.** Same-ELF initial T8 improved 53.23→68.14/69.05 t/s for 2/4 groups. But T8 recomputes recurrent prefixes 2+4+6+8=20 updates instead of 8 and transfers a full pending tuple. Retain the scheduling/state lessons, not a PP4 requirement. [MICRO](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/QWEN4_MICRO_PIPELINE.md).
2. **Stage-local EP helpers and selective dense TP lost.** EP4 `525e28b4`: T4/T8 pooled TG −1.42%/−4.38%; EP2 `df37199a`: −6.45%/−13.97%. Dense TP `a6fe5e1a`: −37.84%/−18.76% including cold setup; warm second-prompt TG latency increased by 7.59%/1.49%. Added exchange/return to the retained owner erased compute savings. These did not test replacement whole-body ownership. [EP4](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/20261210-ep-stage-screens.json), [EP2](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/20261210-r4-reconciled.json), [dense TP](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/20261210-selective-tp-native-negative.json).
3. **Permanent TP4 replaced owner-return but retained 352 serial phases.** `0ea16f31`: 340 allgathers+12 broadcasts/window; warm T4 **27.042→37.680 ms**. GDN boundary import/export added≈28 ms/request for 131,727,360 logical bytes. Fused copy/fence `5b98259f` removed 680 graph nodes/rank/window but worsened 37.685→44.252 ms. Launch reduction did not remove phase dependencies or preserve enough copy parallelism. [TP4](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/20261210-full40-persistent-ownership-screen.json), [fused collective](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/20261210-full40-fused-collective-screen.json).
4. **TP2×PP2 reduced payload more than latency.** T3 remote bytes 16,233,984→5,657,184 (−65.15%), but zero-compute launch-to-drain 6.861→5.508 ms; 353 phases remained and pairs ran sequentially for one window. Cooperative transport `36bd433f` passed payload/fault/reset but lost: TP2 T3 **5.435→6.872 ms**, TP4 **6.904→8.449 ms**. These are contract-specific timings, not a physical minimum or a quantity to subtract from engine time. [Ownership budget](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/QWEN4_PAIR_OWNERSHIP_BUDGET.md), [transport decision](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/QWEN4_TRANSPORT_WINDOW_DECISION.md).
5. **Replicated-body global EP4 was a design, not qualified runtime.** Whole-expert replacement, 2560 experts/rank and 52 exchanges reduced communication ambitions, but unchanged body dominated: historical T3 routed 6.390 ms versus remaining 16.315 ms. Even ideal expert-only 4× was insufficient for that body. [Global EP4](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/QWEN4_GLOBAL_EP4_BODY.md).
6. **Full40 head-sharded EP4 remains useful WIP.** `a35dcd4f`→**`6499676cafb67f623af6055ba5d880273fd66278`** uses replacement banks, distributed GDN heads/state, two QSA producers and **80 logical exchanges/window**. Own T1/T2/T3/T8, keep0..T, A/B/A, cancel, late-rank-failure without commit and T512 reset passed. Rows2Commit64 improved its complete verifier+commit **T2 24.727→21.745 ms; T3 28.797→25.646 ms** versus prior EP4. Selected baseline still won the layer comparator; native adapter, live AgentOps, filled 350K and full selected-model comparison remain unqualified. Preserve the code/state protocol. [Full40](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/QWEN4_HEAD_EP4_FULL40.md), [GDN successor](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/QWEN4_HEAD_EP4_GDN_RUNTIME.md).
7. **EP4 bulk-DMA and count buckets were limited results.** `2e79d3c8` passed own state but T512 complete host latency regressed≈9.9%; `e84fbf6b` improved its EP4≈1.9% while the whole path remained≈60.4% slower than selected comparator. Retain useful layouts/routing/ownership independently of the losing composition. [Bulk DMA](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/QWEN4_HEAD_EP4_BULK_DMA.md), [count buckets](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/QWEN4_HEAD_EP4_COUNT_BUCKETS.md).
8. **Tree speculation and GDN carry did not deliver a useful general model gain.** Tree+MICRO B4 −5.62%; B8 +3.08% from fewer windows despite worse verifier+commit 34.016→35.667 ms. Linear carry `d74ff300` reduced T8 recurrence 20→8 updates and component latency≈29.5%, but adaptive 72.495→72.335 t/s and fixed B8 only +0.07%. Preserve mechanisms/state lessons; a retry needs changed composition. [Tree](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/QWEN4_TREE_MICRO_PIPELINE.md), [linear carry](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/QWEN4_LINEAR_MICRO_GDN_CARRY.md).

Inter-card correctness costs remain real: pending tuple 40,976 bytes/token/receiver, correct modulo GDN head mapping, request-generation identity for restore/reset, and explicit stream/event ownership. A cooperative global barrier requires demonstrated residency of every participating CTA. The observed 353-phase path already spends over 5 ms before compute; an architectural proposal must address dependency count as well as payload volume.

## Preserved recent implementation and numerical evidence

Exact Git refs are in [EVIDENCE](../EVIDENCE.md); no unqualified numerical target was promoted.

- **Live-only DFlash carry + QSA V6 + commit drain:** source `0efd89bc`, handoff `8a5d017c`, host-proof `8b078533`. Host/compile PASS, final hardware pending. Earlier snapshot caching passed 4/4 but TTCR 136.933→138.162 s; snapshot saves cost 2.386 s. QSA strided-input norm/copy elimination was only a source hypothesis, not implemented.
- **G16 bulk:** source `c4c6a142`, evidence `fa1ce13f`. Actual layer10/T512 component 4.686→3.515 ms (−25.0%), strict checks PASS; limited layouts and synthetic 0.125 routing weights. Dispatch unchanged/full-model pending. Historical pure G16 cold 8/8 at 132.205 t/s was blocked by 64K/350K prefill +8.10%/+6.90%.
- **HC/GDN:** cleaned HC `7a8eb55b`, unbuilt Rows4 `b80933bf`, independent GDN `9363fedb`; each numerical profile failed 2/4 warm tasks. **QSA architecture WIP:** `9469558c`; **observer:** `27a8706e`.
- **Router/commit dataflow:** arithmetic-preserving router 4/4 at 117.507 t/s, 135.395 s; parallel commit matched native 118.714 t/s against 115.658/114.968 controls. Own-state/STOP and combined release qualification remain pending.
- **Rejected unchanged profiles:** Phase 3/4; Front32+Coeff16 and Coeff16 each 3/4; Front32 alone 4/4 at 118.512 t/s but TTCR 203.163 s versus 137.668. Other numerical compositions and W4A8 GU-only are indexed by [ledger](ledger.md).

## Active execution contract and experimental plan

The owner authorizes end-to-end hardware R&D, implementation, matched validation, integration/push to `main`, and production promotion of demonstrated improvements. Work autonomously through profiling → hypothesis → prototype → hardware measurement → analysis → implementation. Use independent architecture/measurement review (`general`) and separate worktrees for independent implementation. Root alone owns GPU lifecycle. Preserve credentials, model weights, unrelated processes and a working cache-enabled rollback.

Success remains correct real AgentOps tasks at ≥200 generated tokens/s, improved TTCR/prefill, actual 350K continuation, effective warm prefix reuse and deterministic own commit/rollback/STOP/recovery. Old token trajectories are not a gate. Component wins and synthetic transport are not model wins. Every accepted release becomes the next baseline; otherwise restore qualified e12. Keep this goal and the ledger compact, preserving essential evidence and useful code in Git while removing owned temporary artifacts.

Current investigation, before selecting P1:

1. Re-establish live source/ELF/config, GPU ownership and a matched native warm reference. At 20:54 UTC+3 e12 was healthy, loaded, idle and retained the documented ELF/cache policy; only its engine held KFD.
2. Measure the complete window and launch/dependency cost on hardware. Reuse the native profiler and actual rendered inputs; distinguish instrumented intervals, complete host wall time and clean throughput. Investigate available gfx906 counters and ISA/resource metadata without assuming profiler support.
3. Compare 80-phase current EP4 exchange with bounded-residency, chunk-owned push/pull dataflows. Check payload, epochs, failure/reset and complete-window latency. In parallel inspect original-format FFN-intermediate sharding, which could remove whole-expert imbalance without GU allgather, and speculative acceptance/overlap. These are candidates, not selected winners.
4. Select P1 only after measured cost/quality feasibility. Implement the strongest discriminator in the existing runtime/components; repeat measurements when the bottleneck moves. Reject a hypothesis by its measured complete-path result and explain the discrepancy before changing direction.
5. Promote only after matching real task/oracle/TTCR and affected state/cache/context evidence. Commit and publish verified work; do not promote an unqualified arithmetic composition.

## Reset boundary retained for reference

Start from the single clean canonical checkout and qualified e12. Recover only implementation needed for an architectural hypothesis from published refs. Do not infer model gain from component sums, synthetic transport or partial quality. Use own deterministic outputs/state and real task TTCR, preserving 350K and effective warm reuse.

The separate architectural task is now active; historical cleanup instructions do not stop the authorized work above.
