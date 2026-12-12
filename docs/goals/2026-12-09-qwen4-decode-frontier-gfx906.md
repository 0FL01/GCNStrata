# Qwen4 multi-GPU architecture frontier

Architectural execution resumed, **2026-12-11 (UTC+3)**, from clean `16cd0abe` after the reset. The ≥200 t/s goal remains open.

## Owner window — 2026-12-12 01:49–09:45 UTC+3 only

The owner designates amude a personal lab with no production clients during this eight-hour overnight window. Work autonomously without questions; GPU experiments, service downtime and hardware changes for the goal are authorized. Do not treat this as permanent permission or evidence of current device ownership. Keep exclusive leases, safety checks, model files, reversible changes and rollback. Before the window ends restore the fastest qualified release, verify authenticated warm inference and record actual results. The 200 t/s criterion is unchanged.

## Objective and freedom

Deliver **≥200 generated tokens/s single-stream on correctly completed real AgentOps tasks**, with useful TTCR, prefill, actual 350K continuation and warm prefix reuse. Target budget: **5 ms per generated token**.

**PP4 is only the current production baseline.** Full replacement of execution architecture, ownership, scheduling, memory layout, speculative verification and arithmetic is authorized. Expert placement/residency may change. The next stage seeks a materially better architecture, not a sequence of small PP4 tunings.

Old MMQ bit identity, reduction order, vision, modality rebind, Resident Dual/host-one and legacy MTP1207 compatibility are not obligations. A replacement needs deterministic own semantics, coherent accepted-prefix commit/rollback, checkpoint restoration, STOP/recovery and unchanged real-task oracles. Keep the existing profiler, permanent AgentOps harness and stratactl; adapt ownership accounting rather than add a framework.

## Production and hardware budget

- **Promoted 2026-12-12:** PP4 `fb515b60`, ELF `559b04cc…`, all 10,240 experts resident, 350000 context, INT8 KV, cache **6/16384/parking0**. [Operations and rollback](../OPERATIONS.md).
- **Direct AgentOps** [R7](2026-12-12-architectural-frontier-r7.json) **8/8, 142.545 t/s, TTCR 238.326 s**, vs [R6](2026-12-12-architectural-frontier-r6.json) 137.647/244.546, R5 125.956/260.258 and e12 115.587/275.712. 21,026 generated; unchanged trajectories and workspaces. Own replay 28/28 exact app, finish, usage, generated and prefix counts; adaptive proposal work varies (17/28 all counters exact, raw `MISMATCH`). Full GDN/STOP, forced rejection and two 349000+16 fills with 349015 reuse/read1 passed.
- **Cards:** four AMD Radeon Pro VII / Vega20 gfx906, wave64, 60 CU and 16 GiB HBM each. 64 GiB is aggregate capacity, not a shared allocation. Host usable RAM≈121 GiB; up to 80 GiB may be used when useful.

Measured per-card roofs: **76.94–76.98 TOP/s INT4, 37.46–37.87 TOP/s INT8, 18.81–19.04 TFLOP/s FDOT2**, and 9.39–9.52 TFLOP/s FP16-input/FP32-accumulator. Logical-copy throughput 752.0–762.4 GB/s counts read+write; it is not model bandwidth or physical DRAM transactions. [Native roof](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/20261210-vega-native-arithmetic-roof.json).

Fresh full PCIe-chain inspection found **16 GT/s ×16 endpoints/local bridges, but 8 GT/s ×8 upstream bridges/root ports per card** (separate root ports 00:02.0/02.2/03.0/03.2, NUMA0). Endpoint reporting alone concealed this limit. These are negotiated links, not measured physical bandwidth; the 80-phase experiments below measure complete transport. [Topology and raw hashes](2026-12-11-architectural-frontier-recon.json).

## Measured warm critical path

R7 costs **7.015 ms/token**. 21,026 generated in 147.504 s; need ≤105.130 s, another 28.7% latency reduction. Charging real live work includes 21,710 proposals and 14,951 acceptances. The old affine fit overprices MICRO4. Seeding unmeasured widths and keeping robust measured medians shifts service to T4/6/8 (local two-row groups); wave64 ballot routing and paired GDN QKV+Z further reduce per-group cost.

[V7](2026-12-12-architectural-frontier-r7.json), matched stream-usage: clean/phase/clean **145.64/133.74/145.83** t/s. Do **not** substitute the instrumented mix: T4 noninitial 263→5→261, T5 3→266→3. Only clean arms represent adaptive behavior. T4 marked PP3 layer sums ~4.35 ms/group vs PP0 ~4.06; do not sum overlapping owners. Earlier [V6](2026-12-12-architectural-frontier-r6.json) T2 mixer 6.404, routed GU+HQ+Down 3.882, HC 3.496 ms across 40 layers. Reprofile with matching ordered choices and live asks.

## Native arithmetic priorities (2026-12-12)

Choose the cheapest gfx906 arithmetic **then** fix deterministic own semantics, not old MMQ order. Neither local L2 nor ISA counts predict end-to-end speed. Source: nc-lab `~/.local/share/gcnstrata/evidence/gfx906-native-hints-20261212/` (`CONTEXT.md`, `results.txt`, `hc.py`, `experts.py`, `hc_up.cpp`, `gu.cpp`).

- **HC W8A16 first.** All 240 Down/Up/Inject matrices already Q8_0. Reuse INT8 codes and FP16 G32 scales (46.875% fewer bytes than BF16). Quantize activations with maxabs/32639, nearest-even; `h=floor((q+128)/256), l=q−256h`. Reconstruct `256 DOT4(w,h)+DOT4(w,l)` in INT32 **per G32**, fixed FP32 tree. Down/Inject G2048, Up G256. CPU median relative mixed L2 vs GGUF FP32 on 80 actual rows: A8/A8 0.65329%, A16/A8 0.64036%, A8/A16 G32 0.15203%, both A16 G2048/256 **0.00571%**. Protect Up first. Static T3 Up: 24 VGPR, no scratch. Price residual, RMS, packing, Inject, mixing and Q8 consumption against HC5; not the isolated projection. Donors `c708b950`, `208f92d7`, `ff97c7db`.
- **Signed W4A8 GU, layers 8–31 only.** Orient signed G32 scale so the larger extreme gets the −136 end; `q=16h+l ∈ [−136,119]`, signed nibble planes. Use `d·(a·(16 DOT8(c,h)+DOT8(c,l))+b·sum(q))`, `c=code−8`, sum activation once, INT32, half2(a,b). 20 B/G32 vs 26 archived and 18 original: +768 MiB replacement, +7.5 GiB if duplicated. CPU 1,408 assignments pooled L2 0.51377% vs symmetric A8 0.54093%, A4 G16 8.3021%. FP32 Down isolates GU, **not** R6. Static GU: 21 VGPR, no scratch. Compare complete Direct512 incl preparation, hidden Q8, Q5_K Down and combine. Donors `937b96d`, `9a90af65`, `6289e062`.
- T3 V6 charged **4.067 ms HC** and **1.735 ms GU on layers 8–31** out of 2.842 ms GU overall. Even doubling both rates saves only ~2.90 ms on that width, not the ~8.29 ms required per average observed window. Reprice mixer, ownership and speculative yield together. Require independent arithmetic controls, own T1/Tn, committed state and real task oracles.

[First hardware screen](2026-12-12-native-planes.json): HC5+Q8 T2/3 **42.77/49.37 µs** → A16/A16 **36.42/48.49**, A8/A16 **33.37/37.97**. A16/A16 GPU mixed median error 0.005775%, A8/A16 0.36473% (coarser Down G2048). T3 Down alone is the new limit. Signed GU complete chain T2/T3 **103.64/134.04 → 95.27/122.91 µs**, own T1 exact. Neither is a qualified model.

[Integrated screens](2026-12-12-native-r7-screen.json): contiguous A16 stripe cuts T3 to 38.79 µs, but all-A16 and decode-only both fail retry-debug, as does signed GU. A8/A16 passes one round but loses TTCR. Approximate W5 Down fails cache-audit. Keep investigating other native arithmetic; do not promote or rerun those profiles unchanged.

## Architectural constraints and preserved evidence

[Ledger](ledger.md) and [pre-R7 goal history](https://github.com/0FL01/GCNStrata/blob/6c9eb0fd/docs/goals/2026-12-09-qwen4-decode-frontier-gfx906.md) retain detailed comparisons. Permanent TP4's 352 phases lost T4 27.04→37.68 ms; TP2×PP2 retained 353 phases. MICRO reduces width cost but repeats 20 recurrent updates for T8. Prior linear carry saved recurrence, not wall time. One more tree candidate is not enough: measure net committed yield. Pending tuples require 40,976 bytes/token/receiver, correct modulo GDN mapping, explicit event ownership and generation-safe restore.

### Current measurements and decisions

[First recon receipt](2026-12-11-architectural-frontier-recon.json) and [second hardware cycle](2026-12-11-architectural-frontier-r2.json) bind raw hashes, fixtures and limits. Private evidence remains under `strata-rd/architectural-frontier-20261211/evidence` on amude.

- **Earlier e12 native baseline:** complete stream-usage clean/timing/clean own output and warm-prefix PASS. Warm clean115.442/113.786 t/s; timing518 windows/1556 tokens, **3.004 tokens/window, verifier22.635 ms, draft3.105 ms, commit/emit0.842 ms**. CPU compilation overlapped this diagnostic; it is not a new task/release qualification. At this acceptance, unchanged draft/commit/staging leave **≈10.956 ms verifier budget** for200 t/s.
- **P0 transport:** bounded chunk-owned push passes all80-phase/all4-rank/all-word A/B/A, fault/cancel/drain/recreate gates. T3/2048/chunks8 zero-compute body4.993→3.648 ms; one chunk loses badly. Half-payload reduce-scatter/broadcast loses to push at T3 (3.790 versus3.636 ms), wins T8 (6.294 ms). R3 remote error/cancel poll amortization barely changes narrow push (≈3.56–3.64 ms); modest scatter gain is not a model win. The extra handshake and recurring arrival dependencies matter more than byte count alone. R4 cyclic destination orders pass all gates but lose0.8–1.3% versus linear push atT3/T8; no transplant.
- **P1 neuron128:** lossless original Q4_K/Q5_K slicing and deterministic own down/rank tree pass real layer10 T2/T3/T8. Cooperative plan64 removes serial O(entries²) cost; improved modulo grid8 is now the comparator. **K1/K16 captured-chain clean slopes**, modulo→neuron: current T3 **117.87→115.74 µs/step** (not robust across pairs), T8 **240.82→267.13** (loss); push8 T3 **111.56→105.32**, T8 **215.22→209.51**, all5 paired cycles favor neuron. Thus wide loss recurs inside the graph, not only host launch. The remaining≈6 µs gain is too small to declare ownership the architectural winner. Each repeated step reuses the same real inputs/routes; this is not a model trajectory. Stage-event clones heavily perturb timing and cannot be subtracted from clean costs.
- **HC arithmetic:** original BF16/F32 v2 loses actualT3 **44.650→95.225 µs**. Isolated PMC shows repeated normalization/LDS/VALU work, zero observed LDS bank conflicts. Norm-once v5 fixes in-place R==R_out semantics and passes all5 arrays, pending injection and same-graph A/B/A, but still loses **47.230→60.120 µs (+27.29%)** at actualT3/half1; this F32 variant is closed for promotion. Packed FDOT2 `87cc59f4` also lost at actual T3/half1: **47.110 → 61.195 / 73.840 µs** (single/dual plane). Even though all audited BF16 weights fit FP16 exactly, do not repeat this dataflow.
- **Original-bank Full40 `9d5b0cce`:** per-GPU `fused_gr_check` selects variant 5 instead of 1. Independent fresh-process HC A/B/B/A T3 complete host **25.965 → 24.011 ms**, fingerprints exact. At fixed checked HC, transport A/B/B/A baseline → Push8 complete T1/2/3/8 **16.407/20.020/24.020/50.018 → 16.439/19.690/23.424/46.690 ms**. Cross-transport picks/state, 18 prefix cases, cancel, late fault and T512 reset pass. Prefix32, arena350000 allocated, not filled. Even perfect T8 acceptance without drafting would give only 171.3 t/s at this measured cost. Not an AgentOps comparison.
- **Push8 critical path:** T3 rank1 instrumented window medians (ms): HC0+1 1.944+2.023, GDN 2.468, QSA 2.763, mixer exchange 1.836, router 1.201, shared 1.560, routed GU/HQ/down 2.704/0.327/2.023, routed exchange 2.146, join→layer end 1.466. Rank0 inactive QSA waits inside mixer exchange (4.720); do not add peer waits or subtract markers from clean latency. Compare QSA4 on mixer **including** exchange. Real local groups average 4.58–4.73 vs plan64.
- **Observation:** coupled PP4 ROCProfiler breaks handoff. Use native markers and isolated kernel counters. Preserve locks, memory settings, weights and reversible deployment. Root alone owns GPU lifecycle; publish improvements only after matched native, real tasks, own replay, STOP/state and filled capacity.

### Next discriminators

[Post-R6](2026-12-12-after-r6.json): Split32 and compact independently reach ~21.8 ms Full40 T3, not additive. Corrected QSA4 loses through exchange despite sparse replay passing. QSA2 tiled scorer remains bulk-only. Pre-QSA PP0 overlap barely recovers lost batching; folding shared into routed grids loses. No unchanged repeats.

Measure the true two-row MICRO service path at matched adaptive widths. Price exact repacked Down, paired HC, fused GDN and a conditioned multi-token speculative rescue against end-to-end committed yield. Reduce short warm prefill, not only long saturated reads. Ownership and arithmetic remain open.
