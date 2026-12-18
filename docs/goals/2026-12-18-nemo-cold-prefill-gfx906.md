# NemoChonk cold prefill on four gfx906: map and routes

Status: **implementation in progress** (opened 2026-12-18 UTC). It works like GPS, not rails: each probe updates the position and re-ranks the routes. Production remains D3 `c94fcfef` (restored and verified after the lab window). Parent goal: [Nemo gfx906](2026-12-17-nemo-gfx906.md). Long-term target cold PP 8–16K **1500 → 2000+ t/s**. Current: **1159**.

## Fixed constraints (do not route through)

- Prefill arithmetic stays **bitwise identical** to single-row decode: committed state must not depend on how a prompt is chunked. Any arithmetic change must ship to decode too and must not slow it down (the two-digit Q8 variant gave +17% cold but −13.5% greedy decode; [ledger](ledger.md)).
- Clock table **1350 MHz / 1000 mV** on all four cards is fixed host policy (1400 MHz caused an ECC fault; strata-mi50-lain `docs/RUNBOOK.md`). Peaks at that clock: FP32 FMA **10.4 TF/card**; `sdot4` with two digits **10.4 TMAC/card**; HBM ~1 TB/s nominal.
- Expert banks stay in HBM; 350K and warm continuation keep working; promotion follows the D3 gates.

## Current position (measured 2026-12-18, D3 ELF, prod stopped, cold, `NEMO_MTP=1`, production flags)

Lab: `amude:~/strata-rd/ppcold-20261218/` (`ppbench.py` driver, `tl.py` timeline, `base/`, `micro/`, `q8/`, `mx/`, `epmc/`, `isa/`). GPU jobs go through `gpujob` (both locks, refuses while prod is up).

| Cold prompt | 8192 | 16384 | 32768 | 348464 (D3 report) |
|---|---:|---:|---:|---:|
| t/s | 1159.4 / 1158.0 | 1156.2 / 1156.0 | 1145.9 / 1147.2 | 1045.6 |

Context costs only 1% up to 32K. 8–16K is a pure tile-throughput problem.

**Pipeline (8192, 64 tiles × 128):** wall 7.034 s; host busy per stage 6.443 / 6.713 / **6.735** / 6.321 s. Kernel union busy GPU0–3 91.1 / 94.1 / 94.4 / 88.7%. Bottleneck: middle stages, ~105 ms per 128-token tile. Fill/drain ≈ 3 tiles ≈ 0.31 s (4.4% at 8K, 2.2% at 16K). Inter-kernel gaps on GPU1/2 < 0.1 s. Pinned bounce copies ≈ 45 ms per edge per 8K. **Scheduling is not the main lever. Kernel throughput is.**

**Middle stage (GPU2, blocks 22–31) per 8K prompt:**

| Work | ms | share | Bound (counters + ISA) |
|---|---:|---:|---|
| `batch_detail::project` (Q8) | 3212 | 48% | VALU issue + latency: 4.1–4.8 TF = **40–46% of FP32 peak**, VALUBusy 69–71%, MemUnitStalled ~2%, 0 LDS bank conflicts |
| `mx_project_batch` up + down | 1192 + 1252 | 36% | VALU: VALUBusy 80 / 76%, MemUnitStalled 1–2%; **~2.5 VALU lane-ops per MAC** vs ~0.5 `sdot4` ideal |
| `gdp_detail::recur` | 216 | 3% | latency (VALUBusy 31%, MemUnitBusy 79%) |
| DSA `attend_mqa` + `attend` | 260 | 4% | memory (MemUnitBusy 84–90%) |
| `gate_logits_tile` | 177 | 3% | memory (MemUnitBusy 92%) |
| `pack`, GDP `prepare`, `update`, `merge`, `compact`, `wide_norm` | ~260 | 4% | small |

Q8 shapes per tile on GPU2: 26 × out 3072 (mixed in), 8 × 3072→9216, 10 × →4096, 8 × →4608, 8 × →1536, 8 × 768→3072 (`Expand768`, only 2.27 TF), 8 × →768, plus small guarded ones.

## Probes so far (all variants bitwise checked against the D3 kernel)

**Q8 (`q8/`, n = 128, single GPU, microbench equals trace within 0.5%):**
- Inner loop per lane per 64-column step: 225 instructions for 128 MACs (128 FMA, 16 `fma_mix` scales, 16 `cvt`, 16 `ds_read_b128`, 1 barrier). Including the epilogue, **1.68 VALU per lane-MAC**; the minimum for this arithmetic is ~1.13.
- 4 or 8 rows per wave (half the LDS bytes per MAC): **×0.68 / ×0.41**. VGPRs rise to 126/128 with spill, so occupancy drops from 4 to 2 waves/SIMD. LDS bandwidth is not the binding resource.
- Removing the 64-lane reductions (wrong output, upper bound only): **+10–13%**, +22% at K = 1536. A reduce-scatter that keeps the same pairwise tree could recover most of that.

**MX (`mx/`, real D3 kernel, random MXFP4 banks, 10 distinct picks/token, uniform or Zipf 0.8):**
- Baseline up/down 2.58–2.62 / 2.61–2.65 ms at n = 128 (trace: 2.33–2.45). In the pair loop, `decode4` takes **53%** of the instructions (120 of 225). 228–246 of 376–466 active experts have an odd hit count, so they get single-token tiles (181 instructions per 64 MAC).
- Floor at micro 128: 63–78% of each 855 MB bank is touched, **≈0.8–0.95 ms HBM** per call, and ideal compute (`sdot4` + one decode per weight) is ≈0.87 ms. **Realistic ceiling ×2** per call.
- Prototypes: expert-grouped G tokens with register decode **×0.77** (VGPR pressure); weight-stationary token-at-a-time **up ×1.17–1.23 at 128, ×1.33–1.36 at 256**, down ×0.72–0.77 (23M LDS barrier waits from per-token staging); 4 rows per group ×0.93 (181 VGPR); thread-per-row with folded lane partials ×0.53–0.98 (uncoalesced 384 B row stride). Weight-stationary up cuts VALU instructions by 32%, but VALUBusy falls 81 → 66% and L2 hit falls 60 → 25%.

**Micro tile (D3 binary, existing option):** `NEMO_MICRO=64` 1126 t/s; `256` **1143** (stage busy −3%, ramp doubles to ~0.6 s); 128 remains best **for the current kernels**.

## Progress log (main, measured on four gfx906 at 1350 MHz, cold, production flags, `NEMO_MTP=1`, alternating A/B, target and draft state digests)

| Commit | Change | 8192 t/s | 16384 t/s | Digests vs D3 |
|---|---|---:|---:|---|
| D3 lab rebuild | GPU text identical to `c94fcfef` | 1158.9 | 1155.5 | reference |
| `bd52772d` | MX up weight-stationary over expert-major tiles of ≤ 64 picks | 1219.1 | 1215.4 | identical |
| `a3f68cb7` | Q8 batch reduce-scatter epilogue (same butterfly) | 1264.7 | 1261.6 | identical |
| `8772ee68` | MX down weight-stationary, global/L1 reads; pair tiles dropped | 1294.9 | 1291.2 | identical |

+11.7% cold with bitwise-identical state. Native decode probe in the same lab harness is unchanged against a D3 rebuild (short / 8K / 16K MTP 127.8 / 104.5 / 108.3 vs 128.4 / 104.9 / 109.7 t/s; D3's published numbers come from a different harness).

Real routing favours the weight-stationary MX kernels more than the uniform/Zipf microbench: in-engine `mx_ws_up` 1.65 ms vs 2.33 ms (×1.41).

Closed after measurement:
- Register prefetch of the next K step in Q8 needs 67 VGPRs (occupancy cliff, ×0.77); forcing 64 VGPRs spills (×0.65).
- MX down with LDS staging of 1–6 picks per round ×0.61–0.76: one 512-thread WG per CU, so each barrier idles the CU.
- Tile ramps (small head/tail tiles) at micro 128 and 256: no gain (1290–1297 vs 1295). Stages 0–2 run at nearly equal rates, so a pipeline over one forward costs about the first stage's work plus the last tile's latency; a small head tile only shifts starvation, and small tiles carry a fixed per-tile cost. `NEMO_MICRO=256` with the current kernels saves 4.3% busy but doubles the fill: net 1296.

## Arithmetic reset (2026-12-18, owner direction)

Bitwise agreement with D3 is no longer a constraint. A new arithmetic must be internally consistent (identical per-projection arithmetic in prefill, decode, MTP, prefix reuse and rollback) and keep decode, TTCR and task quality. Native integer paths are now in scope for dense Q8 (W8A8 / W8A16 two-digit) and MoE (single-digit activations, cheaper E2M1 decode). Prior evidence: `archive/nemo-digit-20261217` (`f75b0259`) used a separate `encode` launch per projection; +17% cold, −13.5% greedy decode. Parallel vectors: quality (fake-quant KL/top-1), prefill kernels, decode GEMV with in-register encoding, MoE.

## Routes (ranked by expected gain per effort; update after each probe)

| # | Route | Mechanism and evidence | Expected | Next probe → kill criterion |
|---|---|---|---:|---|
| R1 | **MX up: weight-stationary over an expert's tokens** | decode once per (row, block), tokens streamed; prototype ×1.2–1.36 on up | −3 to −5% stage | Real routing histogram; fix L2 locality (tile order by expert, row-block swizzle) → stop below ×1.15 with real routing |
| R2 | **Ramp shaping + larger steady tile** | small first/last tiles (microtile invariance keeps bits), steady 256; micro 256 already −3% busy | −3 to −6% at 8K | Schedule in `Session::forward` with `NEMO_PIPE_KV` last-row rule → stop if 8K/16K not ≥ +3% |
| R3 | **MX down: multi-token LDS panel, fewer barriers** | down is 51% of MX; per-token staging stalls; stage G tokens at once (8.7 KB/token) | −4 to −8% stage | Bench G = 2/4 panels with one barrier per group → stop if < ×1.15 |
| R4 | **Q8 epilogue reduce-scatter (same tree)** | upper bound +10–13% Q8 | −4% stage | Bitwise bench on all ten shapes → stop if < +5% Q8 |
| R5 | **Q8 latency hiding** | VALUBusy 70% with 97.5% lane use; weights consumed in the step they load; f16-packed weights via `fma_mix` (exact for int8) free 8 VGPR for prefetch at ≤ 64 VGPR | −5 to −10% stage | Prefetch-next-step variant at ≤ 64 VGPR → stop if VALUBusy < 78% |
| R6 | MX ideal kernel (both projections) | at the ×2 ceiling (~1.3 ms per call) | −15 to −18% stage | Only after R1/R3 explain the L2/LDS behaviour |
| R7 | Stage balance | 6.32 vs 6.74 s busy; perfect balance −3% | ≤ −3% | Model per-block cost per stage → low priority |
| R8 | Long context (DSA, memory-bound) | 350K at 1045 vs 1159 t/s | 350K fills only | After 8–16K routes |

Closed or deprioritized on evidence: more rows per Q8 wave; plain expert grouping with register decode; thread-per-row MX; micro 64; micro 256 without kernel or ramp changes; clock changes. Reopen only with a new premise.

**Arithmetic.** R1–R5 together give a realistic stage of ~105 → 80–85 ms per tile, i.e. **~1400–1500 t/s**. Reaching 2000+ needs either the MX ceiling (R6) plus Q8 near ~85% VALU, or an arithmetic route that also speeds up decode (for example `sdot4` Q8 in both paths). The latter needs a separate decode-first measurement and the reasoning-length and solved-task controls from D2/D3.

## Next turn

1. Instrument a lab copy to dump expert IDs per tile for English prose and code at micro 128/256. Recompute the active and odd counts and the MX ceilings.
2. R4 bitwise bench (smallest code change, all Q8 shapes), then R5.
3. R1 + R3 kernels in a lab engine copy; A/B cold 8K/16K alternating ≥ 2 reps; target/draft digests equal.
4. R2 schedule prototype once MX gains with larger tiles are known.
5. Each surviving step: matched native gates, then AgentOps TTCR per the D3 contract. Cold and warm reported separately.
