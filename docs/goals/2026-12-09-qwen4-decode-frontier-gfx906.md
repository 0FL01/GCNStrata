# Qwen4 multi-GPU architecture frontier

Architectural execution resumed, **2026-12-11 (UTC+3)**, from clean `16cd0abe` after the reset. The ≥200 t/s goal remains open.

## Active contract — Swift frontier, 2026-12-12

Dedicated lab; owner authorizes four GPUs and production downtime for autonomous research. Verify real holders and both locks, retain rollback and restore authenticated warm serving before closing. Up to three independent CPU/build workers, one GPU coordinator. No overnight timer. Keep evidence and useful Git refs, retire temporary probes after decisions. Use the existing profiler, AgentOps and stratactl, not another controller.

1. **P1: concurrent proposals.** [PaPaSpec](https://arxiv.org/pdf/2611.37439) uses full-prefix + depth-causal branch taps, learned layer weighting, randomized previous lengths, looped intermediate layers and probability-budgeted alternatives. Not a flag on [DFlash](https://arxiv.org/abs/2602.06036): Swift uses all five block inputs 20/24/28/32/36 together. Price availability, private work on released owners, TP4 head contention, true bonus injection and fallback. Test delayed correction against fresh proposals, not stale suffix reuse. Compare [DCOCO](https://arxiv.org/abs/2610.12570), [HeadStart](https://arxiv.org/abs/2612.06227), [SpecForge](https://github.com/sgl-project/SpecForge) and [speculators](https://github.com/vllm-project/speculators). Distill only on independent Swift trajectories split by source, never qualification examples or labels.
2. **P2: compulsory service.** Target 10–20% lower verifier service, initially paired Q8 GDN and HC residual/normalized-input forwarding. Measure all owners, actual occupancy, HBM/LDS, critical gaps and clean controls under segmented HIP. Reprice yield jointly. **P3:** replace topology, state layout or arithmetic if these fail the budget.
3. Profile → prototype → measure → integrate → reprofile. Require successful basic and advanced workloads separately, committed yield, early rejection, decode, TTCR, prefill, warm reuse, STOP/recovery, own-state and actual filled 350K continuation. Never count failures, replay models or isolated wins toward 200. Commit and push accepted improvements, qualify exact ELF, install and verify before rebasing results.

**Baseline evidence:** `amude:~/strata-rd/swift-r12-frontier-1249/` (README, service.json, anchors.patch, price.py, {base,wide,prefix}-price.json, gdn.hip and gdn-results.json). Basic 8/8 **179.03 t/s**, advanced 8192/low 2/4 **153.52 t/s on successes**; 4.034 vs 3.210 generated/window. Need 10.48% / 23.24% less latency. [Swift diagnostics](2026-12-12-swift13.json) separate private all-anchor counterfactuals and measured controls.

**[Swift13 hardware](2026-12-12-swift13-overlap.json) and [teacher pilot](2026-12-12-swift13-training.json):** a private replay body fits on PP0 after release, not necessarily after its inputs arrive. Publishing L28 inside the PP2 graph expands T4 median lead to 3.91 ms, but only 110/320 complete round trips beat target head publication. Test a separate host core and a **causal** (length, token) choice with fresh fallback. Dense late-tap regression on synthetic-only training retains 3.428 vs 3.487 tokens/window with known boundary and token, one layer affected. Late anchor reconstruction is a separate problem; latent MSE is a poor criterion. P2: check the small HC-forward/router effect on live workloads and price the cost of fanout against lost yield. Research refs: `archive/swift13-*`.

## Objective and freedom

Deliver **≥200 generated tokens/s single-stream on correctly completed real AgentOps tasks**, with useful TTCR, prefill, actual 350K continuation and warm prefix reuse. Target budget: **5 ms per generated token**.

**PP4 is only the current production baseline.** Full replacement of execution architecture, ownership, scheduling, memory layout, speculative verification and arithmetic is authorized. Expert placement/residency may change. The next stage seeks a materially better architecture, not a sequence of small PP4 tunings.

Old MMQ bit identity, reduction order, vision, modality rebind, Resident Dual/host-one and legacy MTP1207 compatibility are not obligations. A replacement needs deterministic own semantics, coherent accepted-prefix commit/rollback, checkpoint restoration, STOP/recovery and unchanged real-task oracles. Keep the existing profiler, permanent AgentOps harness and stratactl; adapt ownership accounting rather than add a framework.

## Production and hardware budget

- **Swift first shard, 2026-12-12:** JSON `f6832c5e…`, PP4 `af8dde77`, ELF `581580aa…`, all 10,240 experts resident, 350000 context, INT8 KV, cache **6/16384/parking0**. [Operations and rollback](../OPERATIONS.md).
- [Engram-only A/B](2026-12-12-engram-r12.json): keep the original IQ4_NL second shard. With Swift trunk fixed, IQ4_NL vs Swift Q8_0 solved **8/16 vs 6/16** in the full ABBA, **102.778 vs 128.106 s** across six paired successes. Advanced-only at 8192/low **2/4 vs 0/4**; at 4096/none both 0/4. Production unchanged.
- [Live ABBA, expanded suite](2026-12-12-swift-hard-r12.json): 4/8 solved each round by each shard at 4096/low. Swift on the four common successes **180.185 t/s, 141.293 s** vs original 162.817/217.790 summed over two rounds. No suite TTCR; all advanced attempts truncated. [Advanced-only](2026-12-12-swift-extended-r12.json): 8192/low Swift 2/4 vs original 0/4, 4096/none both 0/4. [Swift state and capacity](2026-12-12-swift-gates-r12.json): own replay 25/25 application and usage, adaptive counters varied. Both 349000+16 fills followed by 349015 reuse + read1 passed.
- Historical [R12](2026-12-12-architectural-frontier-r12.json) on the original first shard: 162.704 t/s, 216.977 s on two rounds of four tasks. The Swift switch changes trajectories; it is not a kernel speedup. Do not substitute its prices for Swift.
- **Cards:** four AMD Radeon Pro VII / Vega20 gfx906, wave64, 60 CU and 16 GiB HBM each. 64 GiB is aggregate capacity, not a shared allocation. Host usable RAM≈121 GiB; up to 80 GiB may be used when useful.

Measured per-card roofs: **76.94–76.98 TOP/s INT4, 37.46–37.87 TOP/s INT8, 18.81–19.04 TFLOP/s FDOT2**, and 9.39–9.52 TFLOP/s FP16-input/FP32-accumulator. Logical-copy throughput 752.0–762.4 GB/s counts read+write; it is not model bandwidth or physical DRAM transactions. [Native roof](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/20261210-vega-native-arithmetic-roof.json).

Fresh full PCIe-chain inspection found **16 GT/s ×16 endpoints/local bridges, but 8 GT/s ×8 upstream bridges/root ports per card** (separate root ports 00:02.0/02.2/03.0/03.2, NUMA0). Endpoint reporting alone concealed this limit. These are negotiated links, not measured physical bandwidth; the 80-phase experiments below measure complete transport. [Topology and raw hashes](2026-12-11-architectural-frontier-recon.json).

## Measured warm critical path — original R12 first shard

[Actual live service](2026-12-12-agentops-service-r12.json): **6.146 ms/token**, 21,026 generated in 129.229 s; need ≤105.130 s, another **18.65% latency reduction**. 6,064 windows at 3.467 generated/window. Noninitial T2/4/6/8 verify through emit 13.55/16.91/20.51/24.24 ms. Even eliminating all 6,008 asks (~15.61 s) at unchanged yield models only 185 t/s. Cache-audit accounts for 43% of the 24.099 s gap, just 2.882 generated/window vs retry-debug 3.721. No sampling or 350K speed claim.

V8 `c6faf0bb` clean/phase/clean **165.64/147.73/165.57** t/s on 1556 warm generated; real asks, identical ordered widths, IDs and counters (440 windows). T4 marked mixer/HC/routed GU/Down sum to 10.53/7.10/4.61/2.60 ms **over both groups**, not serial costs. V8 MICRO wait includes copies. [Handoff markers](2026-12-12-handoff-r12.json) without extra nodes: T4 PP0 publication spacing 3.17 ms; PP1/2/3 first nonwait service 3.17/3.08/3.25 ms. Downstream first waits overlap upstream work; PP3 second wait 1.76 µs median. Do not add owner waits or treat them as transfer cost.

## Native arithmetic priorities (2026-12-12)

Choose the cheapest gfx906 arithmetic **then** fix deterministic own semantics, not old MMQ order. Neither local L2 nor ISA counts predict end-to-end speed. Source: nc-lab `~/.local/share/gcnstrata/evidence/gfx906-native-hints-20261212/` (`CONTEXT.md`, `results.txt`, `hc.py`, `experts.py`, `hc_up.cpp`, `gu.cpp`).

- **HC W8A16 (component win only).** All 240 Down/Up/Inject matrices already Q8_0. Reuse INT8 codes and FP16 G32 scales (46.875% fewer bytes than BF16). Quantize activations with maxabs/32639, nearest-even; `h=floor((q+128)/256), l=q−256h`. Reconstruct `256 DOT4(w,h)+DOT4(w,l)` in INT32 **per G32**, fixed FP32 tree. Down/Inject G2048, Up G256. CPU median relative mixed L2 vs GGUF FP32 on 80 actual rows: A8/A8 0.65329%, A16/A8 0.64036%, A8/A16 G32 0.15203%, both A16 G2048/256 **0.00571%**. Protect Up first. Static T3 Up: 24 VGPR, no scratch. Price residual, RMS, packing, Inject, mixing and Q8 consumption against HC5; not the isolated projection. Donors `c708b950`, `208f92d7`, `ff97c7db`.
- **Signed W4A8 GU, layers 8–31 only.** Orient signed G32 scale so the larger extreme gets the −136 end; `q=16h+l ∈ [−136,119]`, signed nibble planes. Use `d·(a·(16 DOT8(c,h)+DOT8(c,l))+b·sum(q))`, `c=code−8`, sum activation once, INT32, half2(a,b). 20 B/G32 vs 26 archived and 18 original: +768 MiB replacement, +7.5 GiB if duplicated. CPU 1,408 assignments pooled L2 0.51377% vs symmetric A8 0.54093%, A4 G16 8.3021%. FP32 Down isolates GU, **not** R6. Static GU: 21 VGPR, no scratch. Compare complete Direct512 incl preparation, hidden Q8, Q5_K Down and combine. Donors `937b96d`, `9a90af65`, `6289e062`.
- T3 V6 charged **4.067 ms HC** and **1.735 ms GU on layers 8–31** out of 2.842 ms GU overall. Even doubling both rates saves only ~2.90 ms on that width, not the ~8.29 ms required per average observed window. Reprice mixer, ownership and speculative yield together. Require independent arithmetic controls, own T1/Tn, committed state and real task oracles.

[First hardware screen](2026-12-12-native-planes.json): HC5+Q8 T2/3 **42.77/49.37 µs** → A16/A16 **36.42/48.49**, A8/A16 **33.37/37.97**. A16/A16 GPU mixed median error 0.005775%, A8/A16 0.36473% (coarser Down G2048). T3 Down alone is the new limit. Signed GU complete chain T2/T3 **103.64/134.04 → 95.27/122.91 µs**, own T1 exact. Neither is a qualified model.

[Integrated screens](2026-12-12-native-r7-screen.json): contiguous A16 stripe cuts T3 to 38.79 µs, but all-A16 and decode-only both fail retry-debug, as does signed GU. A8/A16 passes one round but loses TTCR. Approximate W5 Down fails cache-audit. Keep investigating other native arithmetic; do not promote or rerun those profiles unchanged.

## Architectural constraints and preserved evidence

[Ledger](ledger.md) and [pre-R7 goal history](https://github.com/0FL01/GCNStrata/blob/6c9eb0fd/docs/goals/2026-12-09-qwen4-decode-frontier-gfx906.md) retain detailed comparisons. Permanent TP4's 352 phases lost T4 27.04→37.68 ms; TP2×PP2 retained 353 phases. MICRO reduces width cost but repeats 20 recurrent updates for T8. Prior linear carry saved recurrence, not wall time. One more tree candidate is not enough: measure net committed yield. Pending tuples require 40,976 bytes/token/receiver, correct modulo GDN mapping, explicit event ownership and generation-safe restore.

### Current measurements and decisions

[First recon receipt](2026-12-11-architectural-frontier-recon.json) and [second hardware cycle](2026-12-11-architectural-frontier-r2.json) bind raw hashes, fixtures and limits. Private evidence remains under `strata-rd/architectural-frontier-20261211/evidence` on amude.

- Full40 original `9d5b0cce` HC5+Push8 T1/2/3/8 **16.439/19.690/23.424/46.690 ms**; own T1, cancel, fault and T512 replay pass, prefix32 only. Even perfect T8 without drafting ≤171.3 t/s there. Do not retry HC init, raw transport, norm-once, FDOT2 or paired BF16 loads unchanged. See [ledger](ledger.md) and [prior detail](https://github.com/0FL01/GCNStrata/blob/d09ad95a/docs/goals/2026-12-09-qwen4-decode-frontier-gfx906.md).
- **Observation:** coupled PP4 ROCProfiler breaks handoff. Use native markers and isolated kernel counters. Preserve locks, memory settings, weights and reversible deployment. Root alone owns GPU lifecycle; publish improvements only after matched native, real tasks, own replay, STOP/state and filled capacity.

### Next discriminators

[Post-R6](2026-12-12-after-r6.json): Split32 and compact independently reach ~21.8 ms Full40 T3, not additive. Corrected QSA4 loses through exchange despite sparse replay passing. QSA2 tiled scorer remains bulk-only. Pre-QSA PP0 overlap barely recovers lost batching; folding shared into routed grids loses. No unchanged repeats.

[R8 all-anchor census](2026-12-12-native-r9-screen.json): even hindsight width selection at measured mean prices models **179.89 t/s**, not 200. Additional matching-tail reuse cannot beat widening the first window. The depth-1/2 conditioned alternate gained 113 gross advances vs 657 required; unchanged suffix predicts both next rows on only 39/383 boundaries. Singleton bookends, history cuts and separate fused shared grids lose. [Early correction/bonus prediction](ledger.md#h-r10-boundary--early-exits-and-lattice-reranking-do-not-close-the-gap) and gold-tap re-anchoring do not clear hardware prices. Early group cancellation alone models only 164.45 t/s. Prioritize compulsory first-pair service and stronger one-pass proposals.

[R9 row tiles](2026-12-12-architectural-frontier-r9.json) `b4208291`: 155.99/155.86→159.30/159.77 matched warm, 8/8 direct 156.164 t/s but **231.420 s TTCR vs 228.566**. Not promoted. First state run failed before prefill RESUME with an XDMA READ fault, not a received STOP. Repeat and both filled-capacity arms passed unchanged. Bounded owner-local checkpoints isolate both transfer directions and match host state; the initiating fault is still unattributed. See [ledger](ledger.md#h-r9-restore--unresolved-dma-fault).

[R10](2026-12-12-architectural-frontier-r10.json) 150.068 t/s despite 8/8. [R11](2026-12-12-architectural-frontier-r11.json) removed QSA front, kept G8 row tiles, HC5 Tile32 and 6+2 GPU checkpoints. **R12 restored QSA front** with `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=2` on pinned HIP. [HIP fallback](2026-12-12-hip-segments.json) explains R10: fusing below 8 nodes/segment on all owners triggered classic scheduling. Same ELF, T4 18.47→16.89 ms. [R13 combined shared reuse + short fork](2026-12-12-shared-r13.json) still loses under segmented scheduling. No repeat unchanged.
