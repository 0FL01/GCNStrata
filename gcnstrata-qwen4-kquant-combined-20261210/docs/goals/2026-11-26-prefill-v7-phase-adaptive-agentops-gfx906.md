# Goal: Phase-Adaptive Prefill Architecture & AgentOps Pipeline Acceleration V7 (Inkling-2-Mini, gfx906 ×4)

**Status:** **Completed & Deployed — `V7-R4` (`023f973c`) LIVE IN PRODUCTION on `benchmark host`** (`agent5` PP **`26.71 s → 16.56 s` (−38.0%, −10.15 s)**, `cold` 19K **−43.3%**, `tool0/1/9` **−40.4% to −43.7%**, `append2k` **−30.3%**, `detour` **−26.9%**, `restore` **−30.3%**, 64K `long` **−36.0%**, `serve6` PP **−36.7%** & TG **−3.8%**, `agent5` decode **87.01 tok/s** [+0.20 tok/s], total AgentOps wall **`44.96 s → 34.75 s` (−22.7%)**, **8/8 `serve6` + 9/9 `agent5` 100% exact SHAs**)
**Date:** 2026-11-26
**Production Baseline:** `0FL01/Strata:main` commit `b93c7f4a` (Spec V6-R2: TP2 target on GPU0/1, native Q4_0-mixed DFlash2 backbone + context on GPU2, split private INT8 draft head on GPU2/3, mid-context KV helpers ≥12K on GPU2/3, 8-thread exact AVX2 sampler, `PROB_TEMP=1.40`).
**Artifacts:** [`artifacts/prefill-v7-20261126/`](https://github.com/0FL01/strata-mi50-lain/tree/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/prefill-v7-20261126)

---

## 1. Objective & Baseline Budget

After Speculative Execution V6-R2 (`b93c7f4a`), sampled AgentOps (`agent5`, 9 turns, T=1.0, 1,553 output tokens) reached **86.81 tok/s** decode (**17.89 s TG**), leaving **prefill at 26.71 s (59.40% of 44.96 s total wall time)**.

### 1.1 Production Baseline (`b93c7f4a`, W7 Same-Window Mean)

| Turn | Fresh / Reused / Out | Engine PP (ms) | Share of PP | Client TTFT (ms) | Client Wall (ms) | Current Dispatch Bottleneck |
|---|---:|---:|---:|---:|---:|---|
| `warm` | 166 / 0 / 16 | 1,001.9 | 3.75% | 1,059.7 | 1,143.9 | First-call init + host route + uncompact MMQ + slow `gemm_tile` |
| `cold` | 19,130 / 0 / 256 | **16,891.3** | **63.25%** | 17,007.5 | 20,073.9 | GPU0/1 only for 80%+ of compute; GPU2/3 busy <7% overall; 695-tok tail hits host route |
| `tool0` | 168 / 19,129 / 160 | **786.0** | 2.94% | 870.2 | 2,503.0 | Host route + uncompact MMQ (avg 10.5 rows/exp) + `gemm_tile` + local `flash_lean` (44 CTAs/60 CUs) |
| `tool1` | 141 / 19,296 / 160 | **751.4** | 2.81% | 819.8 | 2,685.7 | Same as `tool0` (36 CTAs/60 CUs) |
| `tool2` | 1,285 / 19,436 / 161 | **1,760.9** | 6.59% | 1,832.3 | 3,517.5 | Host route + uncompact MMQ (no GPU prefill route for `n!=2047/2048`) + no Flash helpers |
| `append2k` | 2,564 / 20,720 / 256 | **3,140.0** | 11.76% | 3,220.3 | 6,325.6 | 1×2048 + 1×516 tail (516 tail hits host route + uncompact MMQ + local Flash) |
| `detour` | 1,290 / 0 / 128 | **1,458.0** | 5.46% | 1,495.2 | 2,701.8 | Host route + uncompact MMQ |
| `restore` | 1 / 23,283 / 256 | **175.2** | 0.66% | 248.2 | 3,367.5 | Host→GPU KV restore (~80 ms) + KV helper reseed (~30 ms) + T1 eval |
| `tool9` | 136 / 23,283 / 160 | **741.9** | 2.78% | 851.2 | 2,644.5 | Same as `tool0` (36 CTAs/60 CUs) |
| **Total** | **25,081 fresh / 1,553 out** | **26,706.5** | **100.0%** | — | **44,963.3** | **PP = 59.40% of total AgentOps wall** |

### 1.2 Hardware & VRAM Headroom (`benchmark host`, 4× Radeon Pro VII / MI50 `gfx906`)

- **Compute:** 4× `gfx906` (60 CUs, wave64, 64 KiB LDS/CU, 1350 MHz / 1000 mV DPM `high`, ~10.4 TFLOP/s FP32, ~20.7 TFLOP/s FP16 `v_dot2_f32_f16`, ~41.5 TOP/s INT8 `v_dot4_i32_i8`, ~1 TB/s HBM2 per card).
- **CPU / RAM:** Single-socket Intel Xeon E5-2698B v3 (16C/32T, AVX2), 121 GiB DDR4 RAM (~115 GiB available).
- **Topology:** All 4 GPUs on NUMA 0 via two bifurcated root-complex IIO ports (`00:02.0`/`00:02.2` → GPU0/1; `00:03.0`/`00:03.2` → GPU2/3). Full 4×4 P2P enabled (`hipDeviceCanAccessPeer=1`, native atomics=1). Measured 1 MiB P2P: ~4.89 GB/s uni, ~8.25–9.28 GB/s bidi.
- **Live VRAM (`b93c7f4a`):**
  - GPU0 (`05:00.0`): **11.53 / 17.16 GB** (5.63 GB free) — canonical TP2 rank 0 + 256K Q8 KV (2.18 GB) + SWA/ShortConv + target vocab shard 0.
  - GPU1 (`08:00.0`): **11.43 / 17.16 GB** (5.73 GB free) — canonical TP2 rank 1 + 256K Q8 KV + SWA/ShortConv + target vocab shard 1.
  - GPU2 (`0b:00.0`): **2.79 / 17.16 GB** (**14.37 GB free**) — DFlash2 Q4-mixed backbone + ctx + private INT8 head shard 0 + decode KV helper mirror (1.09 GB @ 256K).
  - GPU3 (`0e:00.0`): **2.00 / 17.16 GB** (**15.16 GB free**) — private INT8 draft head shard 1 + decode KV helper mirror (1.09 GB @ 256K).

---

## 2. RECON Iteration 1 — Kernel-Level Dissection (`w5prof` `rocprofv3` Trace of `ff5892f6`)

Analysis of the existing `rocprofv3` trace on `benchmark host` (`w5prof/v6r1_traced`, same prefill code as `b93c7f4a`) across `warm` (128 tok), `short` (2048 tok), `code` (19,127 tok), and `code_s1` revealed:

### 2.1 GPU Utilization Imbalance
- Aggregate kernel time across the trace: **GPU0 18,151 ms**, **GPU1 17,909 ms**, **GPU2 1,258 ms (6.9%)**, **GPU3 995 ms (5.5%)**.
- During 19,127-token `code` prefill (`16,355 ms` span): GPU2 is **0.0 ms** for the first 4 chunks (0..8192 tok) and only **875 ms (5.4%)** across the entire 19K read!

### 2.2 Cold Prefill (`code` 19,127 tok = 9×2048 + 695 tail, `16,355 ms` span)
| Bucket | GPU0 Time (ms) | Share | Key Kernels / Root Cause |
|---|---:|---:|---|
| **Expert & Dense MMQ** | **6,898** | **42.2%** | `compact_mmq` 4,702 ms (28.7%), `mul_mat_q` 2,110 ms (12.9%), `q4_down_tail` 86 ms |
| **Flash Attention (`flash_lean`)** | **3,755** | **23.0%** | 480 calls (`flash_lean_kernel<true,4>`, 221 VGPR = 1 wave/SIMD); 40 SWA + 8 full visits |
| **Exposed TP2 AllReduce** | **2,236** | **13.7%** | `f32_to_f16 -> sum_f16_pair` idle gap **2,105 ms** (`960×`, avg 2.19 ms/AR!) + 131 ms pack/sum |
| **Unfused Elementwise / Norm / Quant / Conv** | **1,759** | **10.8%** | `mix_kernel` 483 ms, `quantize_mmq_q8_1` 265 ms, `rms_norm` 263 ms, `moe_sum` 123 ms, `add_rms_q8` 113 ms, `situ_rows` 106 ms, `conv_span` 102 ms, `head_norm` 96 ms, `axpy` 83 ms, `control*` 125 ms |
| **F32 / BF16 Dense GEMM** | **1,187** | **7.3%** | `small_gemm_2x2` 578 ms, rocBLAS `Cijk` 440 ms, `gemm_small` 169 ms |
| **Other Gaps / Sync / Copies** | **~520** | **3.2%** | `copyBuffer` gaps 96 ms, `conv_halo->conv_span` gap 54 ms, host-routing gaps on 695-tok tail 65 ms |

### 2.3 Hot Prefill / Narrow Widths (`warm` 128 tok, `code` tail 695 tok, `tool0/1/9` 136–168 tok)
1. **Hardcoded `n == 2047 || n == 2048` gate in `Engine::moe_rows_inkling_gpu` (`engine.cpp:4737`)**:
   - Every batch with `32 <= n <= 2046` (including ALL tool returns `136, 141, 168, 1285`, `detour 1290`, `append2k` tail `516`, and `cold` tail `695`) bypasses GPU-resident routing and `compact_mmq`!
   - Falls back to **48× per-visit host routing** (D2H + `cudaEventSynchronize` + CPU top-8 sort + H2D: **~40–65 ms** pure stall) AND **uncompact `mul_mat_q`** launching `J=32/64` tiles for experts with only **~8–11 routed rows** on average at T=128..168 (**3×–6× wasted work**)!
2. **Slow `gemm_tile_kernel` fallback on narrow `T=128..168`**:
   - On `warm` T=128, `gemm_tile_kernel` spent **43.54 ms (`48×`, `907 µs/call`)** + `gemm_small_kernel` **26.27 ms** = **70 ms** — MORE than `small_gemm_2x2` at T=2048 (`446 µs/call` for 16× more tokens)!
3. **Under-occupied narrow `flash_lean_kernel`**:
   - At T=136..168, `flash_lean_kernel` launches only **36–44 CTAs on 60 CUs** (with 221 VGPRs = 1 wave/SIMD), while GPU2/3 already hold a **persistent 2-head KV mirror** for all 8 full visits (`pos >= 12K`) that is completely unused during incremental append!

---

## 3. Architectural Hypotheses to Test via Low-Level Microbenchmarks

### Pillar 1 — Phase-Adaptive Resident DualTP (Cold Prefill + Zero-Penalty Transition to V6-R2 Decode)
- **Key Insight:** Inkling-2-Mini's 48 logical visits map to 24 physical blocks (`0..5`, `(6..17)×3`, `18..23`). Stage B of cut-24 DualTP (visits `24..47`) requires only **18 physical blocks (`6..23`, ~5.48 GB/GPU)** — NOT 24, and NO target embeddings or target vocab head!
- **Co-Residency Proof:** GPU2 (`2.79 GB` used) and GPU3 (`2.00 GB` used) have **14.37 / 15.16 GB free**. Placing Stage B (`5.48 GB` weights + `~1.09 GB` 4-visit full KV + `~0.6 GB` scratch = `~7.2 GB`) on GPU2/3 leaves **~7+ GB VRAM free on both cards** alongside DFlash2 AND decode KV helpers!
- **Overlapped Zero-Stall Phase Transition:**
  - During chunk `k` on Stage B (GPU2/3, ~800 ms), as soon as visit 47 completes, stream the 2048 newly computed KV rows of visits `29, 35, 41, 47` (`8.5 MiB/rank` ≈ `~1.8 ms`) async via P2P (`GPU2→GPU0`, `GPU3→GPU1`) overlapped with Stage A/B compute of chunk `k+1`.
  - Early-pipeline cut-24 packet: stream `prelude` after visit 5 and `bank0` after visit 17 on an async P2P copy stream while Stage A finishes visits 18..23 (cutting exposed cut-24 DMA by ~33%).
  - At end of final chunk, only the final chunk's 4-visit KV delta + 20 compact SWA rings + 24 ShortConv states (`≤31.3 MiB/rank` ≈ **~7.8 ms paired**, constant O(1) across 19K/64K/256K!) sync to GPU0/1 — then **canonical Spec V6-R2 decode starts immediately on GPU0/1 at full 86.81 tok/s** with zero decode penalty, zero helper preseed stall (helpers updated during prefill!), and unchanged checkpoint/restore!
  - **Ramped / Adaptive Microbatching:** Test ramped first/last chunks (e.g. `1024` or `512` ramp-in / ramp-out) and multi-chunk splitting for medium appends (`append2k` 2564, `tool2` 1285, `detour` 1290) once narrow `compact_mmq` is fast!

### Pillar 2 — Prefill Kernel Critical Path (Compounds on BOTH Cold DualTP Stages AND Hot Append)
- **P2.1 Exposed TP2 AllReduce (`2,105 ms` / 12.9%):** Benchmark concurrent dual-pair P2P (`0↔1` + `2↔3`), pipelined/chunked `f32_to_f16 + P2P + sum_f16`, and GPU-kernel P2P push vs SDMA.
- **P2.2 Expert & Dense MMQ (`6,898 ms` / 42.2%):** Audit `compact_mmq` ISA/occupancy, eliminate or hide the 48×/chunk host `summary` sync, fuse `situ_rows + quantize_mmq_q8_1` (−1.8 GB/chunk HBM traffic), and optimize dense Q4_0/Q8_0/F32 projections (`gemm_tile` fix!).
- **P2.3 Flash Attention (`3,755 ms` / 23.0%):** Audit `flash_lean_kernel` 221-VGPR bottleneck (can we hit ≤128 VGPR = 2 waves/SIMD bitwise-exact?), compare `h1q16` vs `h3q16` on SWA and full visits, and test `flash_h2` numerical parity/speed.
- **P2.4 Unfused Prefill Elementwise (`1,759 ms` / 10.8%):** Bitwise-exact fusion of `mix + rms_norm + quantize_mmq_q8_1` and `conv_halo + conv_span`.

### Pillar 3 — Hot Prefill & Incremental Append Engine (`T = 9 .. 1,500`, `9.82 s` of `agent5` PP)
- **P3.1 Generalized GPU-Resident Routing + Narrow-Tile `compact_mmq` (`J=8/16/32/64` or multi-row wave64 MoE)** for ALL `T ∈ [9 .. 2048]` — eliminating host routing stalls AND 3×–6× padded MMQ waste on tool returns (`136..168` tok)!
- **P3.2 Fix `gemm_tile_kernel` (`907 µs/call` at T=128!)** → extend `small_gemm_2x2` / vectorized narrow GEMM to all `T >= 32`.
- **P3.3 4-GPU Persistent-Mirror Head-Split `h1q16` Incremental Attention:** Use the ALREADY-RESIDENT 2-head persistent KV mirror on GPU2/3 during narrow appends (`T = 16..512`, `pos >= 12K`) — transferring ONLY the `T` new rows (~1.2 MB = 0.25 ms), achieving 0-ULP bitwise exactness, 2× HBM2 BW, 2× CUs, 2× occupancy (`h1q16`), AND keeping the decode KV mirror continuously up-to-date for free! Also benchmark Split-KV for ultra-narrow `T = 16..128` at 64K–256K.

### Pillar 4 — AgentOps Pipeline & State Residency (`restore 175 ms`, Multi-Turn Continuity)
- **P4.1 Generation-Tagged Persistent KV Helper Mirrors & Hot GPU-Parked Session Slot on GPU2/3:** Avoid the ~30 ms helper reseed on restore and test pinning the active long session's KV/SWA in free GPU2/3 VRAM across short detours (`detour` → `restore` 175 ms → ~25 ms!).
- **P4.2 Async Decode/DFlash2 Pre-Warming During Prefill Drain:** Overlap DFlash2 context projection on GPU2 directly from Stage B's local tap 41 & final norm!

---

## 4. Iteration Log

### Iteration 1 (Complete) — Standalone HIP Microbenchmarks + Full 9-Turn `w1_hot_prof` `rocprofv3` Trace (Window #1)

All 4 standalone HIP benchmarks compiled CPU-only on `benchmark host` (ROCm 7.14 `gfx906`) and executed in Window #1 (`sh /home/bench/strata-rd/polyport25/window pv7/w1-recon-window`), plus a full 9-turn `rocprofv3` trace on `b93c7f4a` (`w1_hot_prof`). Production `b93c7f4a` was restored and verified healthy (`200` auth / `401` unauth / exact ELF SHA `6791ac89...`). Logs archived in [`artifacts/prefill-v7-20261126/logs/`](https://github.com/0FL01/strata-mi50-lain/tree/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/prefill-v7-20261126/logs).

#### 4.1 Lane A — Phase-Adaptive Co-Resident DualTP & P2P Overlap (`w1_dualtp_overlap.csv`)
- **Co-Residency Ledger (private engineering notes):**
  - Stage B (`visits 24..47`) needs only 18 physical blocks (`6..23`, ~5.02 GiB/rank) + 4 full Q8 KV visits (1,140.9 MB) + 20 compact SWA rings (22.4 MB) + 24 ShortConv (1.6 MB) + prefill workspace (~0.88–0.94 GB), NO embeddings, NO vocab head.
  - Projected co-residency alongside live DFlash2 + Decode KV Helpers: **GPU2 ~10.38–10.68 GB** (6.06+ GiB headroom), **GPU3 ~9.53–9.83 GB** (6.84+ GiB headroom); GPU0/1 remain canonical at **11.53 / 11.43 GB**.
- **Dual-Pair Simultaneous TP2 AllReduce (`0↔1` + `2↔3`) Scales 2.01× (ZERO root-complex contention!):**
  - `direct_uint4` at T=2048: single pair **2,333.7 µs** vs dual simultaneous pairs **2,321.7 µs** (**2.01× scaling**, 16.26 GB/s aggregate, 0-ULP exact).
  - `direct_uint4` vs `stock_dma_pull`: 1.55×–1.78× faster (Window #2 will compare vs production `STRATA_TP2_PREFILL_PUSH=1` `--stock-push`).
- **Staggered Cut-24 Packet:** `burst` (108 MiB at visit 23) = **25.86 ms** exposed → `stagger_18_18_72_MiB` (`prelude` at visit 6, `bank0` at visit 18) = **20.09 ms** exposed (**−5.77 ms/chunk**, +1.38% compute slowdown). Note `bank1` is also fixed at visit 18, leaving only 54 MiB at visit 23 (~13 ms exposed).
- **Overlapped Stage B → Stage A KV Delta Streaming:** 4 full visits × 2048 rows = 8.5 MiB/rank (`dma_only` 2.01 ms). Overlapped with active compute: **0.000 ms exposed** (+1.68 ms compute slowdown ≈ 0.2% of chunk). Final handoff at end of prefill is constant **O(1) ~7.8 ms** (final KV delta + 20 SWA rings + 24 ShortConv states) → **0.00 ms decode regression** (`86.81 tok/s` intact!).

#### 4.2 Lane B — Generalized GPU-Resident Routing & Narrow `compact_mmq` (`w1_moe_prefill.csv`)
- **All narrow `compact` arms are 0-ULP exact:**
  - `T=128` GU: `stock J32` 1,495.9 µs (`J64` 2,848 µs) → **`compact J16` 903.6 µs (1.655×)**.
  - `T=128` Down: `stock J32` 979.8 µs → **`compact-tail J8` 489.4 µs (2.002×)**, **`compact-tail J16` 530.8 µs (1.846×)**.
  - `T=168` GU: `stock J32` 1,496.7 µs → **`compact J16` 910.6 µs (1.644×)**.
  - `T=168` Down: `stock J32` 982.2 µs → **`compact-tail J16` 540.9 µs (1.816×)**.
  - `compact-cap` (static grid cap, no host `most` wait) has **<1 µs overhead**.
  - Removing 48×/chunk route sync (`sync48` → `defer48copies`/`status1`): **8.245 ms → 5.808 ms** at T=2048 (−2.44 ms/chunk).
- **NO-GOs Proven:** `situ_rows_quantize_mmq_q8_1` fusion is **5–9% slower**; `narrow_q40` hoist R16 GU regresses **2.2×–6.2×**.

#### 4.3 Lane C — Narrow & 4-GPU Persistent-Mirror Prefill Attention (`w1_attn_*.txt`)
- **All `h1q16` and `mirror_h1q16` variants verified 0-ULP exact (`bitdiff=0, max_abs=0`):**
  - **SWA `T=168`:** local `h1q16` **−24.1%** (ring **−22.4%**, ~9 ms/tool turn). Bulk SWA `T=2048`: keep stock `h3q16` (`h1q16` +30%).
  - **Full 19K:** `T=32/64` local `h1q16` **−39.1%** (14.68 → 8.94 ms); `T=136/141` local `h1q16` **−29.4%**, **4-GPU `mirror_h1q16` −35.7%** (14.76 → 9.50 ms, 0-ULP!); `T=168` local `h1q16` **−27.2%** (10.77 ms), `mirror_h1q16` **−25.6%**; `T=256..2048` `mirror_h1q16` wins **−20.6% to −32.6%** (Window #2 tests `mirror_h3q16` for expected **−45% to −49%**).
  - **Full 64K:** `mirror_h1q16` wins **−25.4% to −38.5%** across `T=32..2048` (`T=136` 50.04→31.27 ms, `T=512` 101.27→64.87 ms, `T=2048` 255.90→174.78 ms, 0-ULP!).
  - **Split-KV (approximate, `max_abs ≤ 9e-8`):** `split8` cuts Full 19K `T=16` **−90.6%** (14.73→1.39 ms), `T=136` **−53.9%** (6.80 ms), `T=168` **−44.6%** (8.19 ms); Full 64K `T=136` **−54.2%** (22.91 ms).
- **NO-GOs Proven:** `__launch_bounds__(128, 2)` spills 288 B scratch (**+43% to +113% slower**); `flash_h2` alters 100% of bits (`max_abs=4.5e-6`) and is beaten by 0-ULP `mirror`.

#### 4.4 Lane D — Dense F32 GEMM Dispatch & Exact Elementwise Fusions (`w1_dense_fuse.txt`)
- **Router `gemm_tile_kernel` Fix (0-ULP exact):**
  - `T=128`: `gemm_tile` **1,023.9 µs** → **`gemm_small` 119.0 µs (8.61× faster!)**.
  - `T=168`: `gemm_tile` **854.6 µs** → **`gemm_small` 120.2 µs (7.11× faster!)**.
  - `T=512/1285`: `2x2 vector T16` **−14.8%**; Control-down `(64, 4608)` at `T=1285`: **529.5 → 351.7 µs (−33.6%!)**; Sink/Taps `(12/16, 2304)` at `T=2048`: **238–240 → 167–181 µs (−29%!)**.
- **Exact Elementwise Fusions (0-ULP exact):**
  - `fused_mix_rms_q8_prefill`: **−32% to −45.2%** across ALL `N=128..2048` (`N=2048, states=5, D4`: **659.9 → 361.5 µs, 1.83×!**).
  - `conv_fused_prefill` (out-of-place): **−11% kernel + eliminates `conv_halo` and 55 ms inter-launch gaps**.
  - `head_norm_store_q8`: **−16%** on SWA ring.
  - **Q8_1 Quantize Reuse** in `layer_head_impl`: quantize `xq` once per layout (`DS4`/`D4`), eliminating ~60% of `quantize_mmq_q8_1` calls (0-ULP exact).

#### 4.5 MAJOR DISCOVERY — Hidden ~211–296 ms Per-Turn Checkpoint & Park I/O Tax (`w1_hot_prof`)
Dissecting the live 9-turn `rocprofv3` trace of `b93c7f4a` (`w1_hot_prof/traced/`) uncovered a massive previously unseen bottleneck:
- **`load_state()` on EVERY tool turn (`93–178 ms`!):** `ring_state()` executes **~480 sequential unpinned synchronous `cudaMemcpy(H2D)` calls** (GPU0 then GPU1), triggering a **39–111 ms ROCclr staging/HMM stall** on every single turn (`tool168` **161.6 ms**, `tool141` **177.6 ms**, `tool1285` **137.3 ms**, `append2564` **93.0 ms**, `tool136` **127.5 ms**)!
- **`save_state()` on EVERY turn (`~118.4 ms`!):** `try_pack_state()` (`STRATA_INKLING_STATE_PACK=1`) explicitly rejects `draft_` and `peer_`, so production falls back to **~674 sequential unpinned synchronous `cudaMemcpy(D2H)` calls** (`0.81 GB/s` for 95.5 MB!).
- **`park()` (`235.2 ms`) & `restore()` (`84.0 ms`) on `detour` → `restore`:** `save_card_rows()`/`load_card_rows()` execute 32 serial unpinned copies on GPU0, THEN 32 on GPU1 (`4.0 GB/s`, 157 ms CPU/page-fault stall!).
- **Combined Tax Across `w1_hot_prof`:** **~1.90 SECONDS** of pure serial unpinned `cudaMemcpy` I/O — **32–39% of every narrow tool turn (`246–296 ms` out of `757–789 ms`)** and **83% of `restore1`**!
  - Fix (V7-R4): GPU-packed parallel pinned DMA + 95.5 MB GPU-resident hot-checkpoint mirror on GPU0/1 (0.05 ms D2D!) + parallel pinned/GPU23 fast-park → cuts `280 ms → <5 ms/turn` and `park+restore 319 ms → ~20–45 ms` (0-ULP exact!).

### Iteration 2 (Complete — Window #2) — RECON Iter 2 Microbenchmarks (`dualtp_ar_push.csv`, `attn_mirror_h3.txt`, `moe_classes.csv`)
- **`direct_uint4` vs Production `STRATA_TP2_PREFILL_PUSH=1` (`stock_dma_push`, 0-ULP exact):** `direct_uint4` beats `stock_dma_push` at EVERY width and both single/dual pair: `T=168` **319.7 → 255.0 µs (−20.3%)**, `T=512` **753.5 → 682.0 µs (−9.5%)**, `T=1024` **1,346.5 → 1,194.2 µs (−11.3%)**, `T=2048` single **2,509.8 → 2,345.8 µs (−6.5%)**, `T=2048` dual **2,572.3 → 2,365.3 µs (−8.1%, 15.96 GB/s aggregate, 1.984× dual scaling)**. **GO for V7-R2.**
- **4-GPU Persistent-Mirror `mirror_h3q16` (10/10 shapes `bitdiff=0, max_abs=0`):**
  - Full 19K: `T=512` **−44.40%** (`30.00 → 16.68 ms`), `T=695` **−42.85%** (`30.38 → 17.36 ms`), `T=1285` **−26.54%** (`46.54 → 34.19 ms`), `T=2048` **−33.05%** (`77.33 → 51.77 ms`).
  - Full 64K: `T=512` **−48.15%** (`101.09 → 52.42 ms`), `T=695` **−47.57%** (`101.65 → 53.30 ms`), `T=1285` **−31.26%** (`153.86 → 105.76 ms`), `T=2048` **−37.70%** (`255.64 → 159.25 ms`). (At `T=256`, use `mirror_h1q16` which won **−32.6% / −38.5%**.) **GO for V7-R3.**
- **Heterogeneous `compact-classes-cap` MoE (`moe_classes.csv`, 0-ULP):** `T=32/64` GU **1.74×–1.77× faster**, Down **1.72×** (`compact-tail J8` **2.67×–2.70×**). **GO for V7-R2.**

### Iteration 3 (Complete — Window #3) — Release `V7-R1` (`100808ca`, `STRATA_INKLING_PHASE_DUALTP=24`) Qualified & Deployed
- **Commit:** `0FL01/Strata:main` `100808ca`
- **Production Release:** `gfx906-inkling2-tp2-prefillv7r1-100808ca-20261126` (ELF SHA `9fe17f6fbcb88fa782be9a80dc9f7c73a9667ac9609ec84f7d6959a372db9b2b`), config `inkling-2-mini-q4-0-dflash2-q4mixed-vision-tp2-prefillv7r1-20261126.json`.
- **Architecture:** Canonical TP2 on GPU0/1 (full 24 blocks, canonical KV/SWA/ShortConv, vocab head, DFlash2 on GPU2/3, KV helpers on GPU2/3) + co-resident `prefill_only_` 18-block Stage B (`blocks 6..23`, `visits [24,48)`) on GPU2/3 (`GPU2 free=6,126 MiB`, `GPU3 free=6,942 MiB`). Staggered async P2P cut-24 packet (`depth[0]` at visit 0, `prelude` at visit 6, `bank0/bank1` at visit 18; `depth[1] = prelude` reconstructed locally on GPU2/3 for 0 PCIe bytes; only 18 MiB `r_` exposed at visit 23), overlapped Stage B→A full-KV delta streaming, zero-bubble split checkpoints, O(1) final handoff, and local GPU2 DFlash2 context ingestion.
- **Bitwise Parity:** **8/8 `serve6`** phases (including 19K `code`, 8K `rep_s` after `on_reset()`, 64K `long`/`long_s`) and **9/9 `agent5`** turns across all 4 ABBA runs (`T=1.0`) match `b93c7f4a` **100% identically**.
- **Measured `serve6` (same-window `b93c7f4a` → `100808ca`):**
  - Total PP: **`79,271 → 51,344 ms` (−35.2%)** | Total TG: **`7,277 → 7,199 ms` (−1.1%)**
  - 19K `code` PP: **`16,272 → 9,888 ms` (−39.2%, 1.65×)** | TG: `644 → 644 ms`
  - 8K `rep_s` PP: **`6,652 → 4,343 ms` (−34.7%)** | TG: `1,146 → 1,145 ms`
  - 64K `long` (49K fresh) PP: **`54,571 → 35,333 ms` (−35.3%, 1.54×)** | TG: `875 → 868 ms`
- **Measured `agent5` 9-Turn ABBA Mean (`T=1.0`, 1,553 output tok, `b93c7f4a` → `100808ca`):**

| Turn | Fresh / Reused | Base PP (ms) | `V7-R1` PP (ms) | Δ PP | Base TG (ms) | `V7-R1` TG (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `warm` | 166 / 0 | 917.2 | 978.2 | +6.7% | 133.1 | 131.8 |
| `cold` | 19,130 / 0 | **16,891.2** | **9,972.3** | **−41.0%** | 3,087.0 | 3,079.5 |
| `tool0` | 168 / 19,129 | 787.2 | 746.6 | −5.2% | 1,649.3 | 1,644.8 |
| `tool1` | 141 / 19,296 | 752.8 | 719.8 | −4.4% | 1,899.5 | 1,890.7 |
| `tool2` | 1,285 / 19,436 | 1,766.0 | 1,744.5 | −1.2% | 1,701.0 | 1,695.0 |
| `append2k` | 2,564 / 20,720 | **3,146.2** | **2,956.1** | **−6.0%** | 3,158.9 | 3,151.5 |
| `detour` | 1,290 / 0 | 1,450.7 | 1,417.2 | −2.3% | 1,254.4 | 1,239.3 |
| `restore` | 1 / 23,283 | 176.9 | 177.0 | +0.1% | 3,121.1 | 3,139.1 |
| `tool9` | 136 / 23,283 | 814.1 | 831.5 | +2.1% | 1,840.8 | 1,836.6 |
| **Total** | **25,081 / 1,553 out** | **26,702.3** | **19,543.2** | **−26.8% (−7.16 s)** | **17,845.1** | **17,808.2 (87.21 tok/s)** |

- **New Baseline After `V7-R1`:** Total `agent5` wall **`44.91 s → 37.70 s` (−16.1%)**, prefill share **`59.5% → 51.8%`**, decode **`87.03 → 87.21 tok/s`**.

### Iteration 4 (Complete — Windows #4, #4b, #4c) — Release `V7-R2` (`08bc7ef2`, Cold + Hot Prefill Kernels) Qualified & Deployed
- **Commit:** `0FL01/Strata:main` `08bc7ef2`
- **Production Release:** `gfx906-inkling2-tp2-prefillv7r2-08bc7ef2-20261126` (ELF SHA `96023d6ee6d0edf70bdfce54b04b00cf39ae3236ca37ee2ec3fe278b86d1e2d4`), config `inkling-2-mini-q4-0-dflash2-q4mixed-vision-tp2-prefillv7r2-20261126.json` (`8e70dab3…`).
- **Four 0-ULP Exact Prefill Kernel Optimizations:**
  1. `STRATA_INKLING_GPU_PREFILL_ANY=1`: lifts GPU-resident routing + compact MMQ to all `T ∈ [32..2048]` (`plan_single` with `J_gu = 8/16/32`, `J_dn = 8/32` and deferred once-per-chunk error check for `T < 2047`; stock `compact-classes` `J=32/64` for `T ≥ 2047` after Window #4b ablation proved real skewed routing at `T=2048` favors `J=64` on hot experts).
  2. `STRATA_TP2_PREFILL_F32_FAST=1`: replaces slow `gemm_tile` with `gemm_small` (router `T < 384`) and vectorized `small_gemm_2x2<true>` (router `T ≥ 384`, `ctrl_down T ≥ 640`, sink/taps `T ≥ 1536`).
  3. `STRATA_INKLING_PREFILL_FUSE=1`: `fused_mix_rms_mmq_prefill` (DS4/D4), non-loop FFN `mix+rms` fusion, Q8_1 `mqx_` projection reuse across shared inputs, out-of-place `conv_fused_prefill_kernel` + `conv_add_prefill_kernel` writing `state_next_` with one end-of-chunk D2D commit, and `prefill_depth_share_` lifted to `T ≥ 32`.
  4. `STRATA_TP2_PREFILL_DIRECT=1`: double-buffered uncached peer direct push (`f32_to_f16_push_uint4_kernel` + vectorized `uint4`/`float4` `sum_f16_direct_kernel`) with `hipEventReleaseToSystem` + `cudaStreamWaitEvent` and 1 host barrier (0 `cudaStreamSynchronize`).
- **Window #4b Ablation (`warm` 128 / `short` 2048 / `code` 19K DualTP):** Base `765 / 1,597 / 10,019 ms` → `+F32_FAST+FUSE`: `732 / 1,570 / 9,878 ms` → `+DIRECT(uint4)`: `746 / 1,548 / 9,764 ms` → `+ANY(T<2047) + bulk-class(T≥2047)`: **`592 / 1,548 / 9,747 ms`** (−22.6% on `warm`, −3.1% on `short`, −2.7% on `code`).
- **Window #4c Qualification (`V7-R1` → `V7-R2`):**
  - **Bitwise Parity:** **8/8 `serve6`** + **9/9 `agent5`** exact SHAs.
  - **`serve6`:** PP `51,395 → 50,916 ms` (`warm` **−24.7%**, `short` −1.5%, `code` −1.4%, `long` −0.7%), TG `7,281 → 7,198 ms`.
  - **`agent5` ABBA:** `warm` −9.7%, `cold` −2.9% (`9,692.9 ms`), `tool0` −13.5% (`647.6 ms`), `tool1` −13.3% (`624.7 ms`), `tool2` −5.6% (`1,645.9 ms`), `append2k` −2.3% (`2,889.6 ms`), `detour` −7.1% (`1,328.2 ms`), `tool9` −8.2% (`742.6 ms`); Total PP **`19,561.9 → 18,644.0 ms` (−4.7%)**, Total Wall **`37.69 → 36.93 s`**.

### Iteration 5 (Complete — Windows #5, #5b) — Release `V7-R3` (`e3432e5a`, Narrow `h1q16` + 4-GPU Persistent-Mirror Flash Attention) Qualified & Deployed
- **Commit:** `0FL01/Strata:main` `e3432e5a`
- **Production Release:** `gfx906-inkling2-tp2-prefillv7r3-e3432e5a-20261126` (ELF SHA `a2c20b0219dda9cd229b7a1ea5d0183cb6c69f6417f3693e2491a5459eff009d`), config `inkling-2-mini-q4-0-dflash2-q4mixed-vision-tp2-prefillv7r3-20261126.json` (`30af24b0…`).
- **Changes (0-ULP Exact):**
  1. `STRATA_INKLING_FLASH_H1=1` (`src/poly/inkling_attend_v7.cu` — isolated translation unit preserving `flash_lean_kernel` codegen): 1-head-per-CTA `flash_lean_h1_kernel` for narrow SWA (`T ≤ 256`) and narrow Full (`T ≤ 192`).
  2. `STRATA_INKLING_FLASH_MIRROR=1` (`src/poly/inkling_kv_helpers.{hpp,cu}`, `src/poly/inkling2.cu`): splits full attention across owner GPUs 0/1 (KV heads 0..1) and persistent helper mirrors on GPUs 2/3 (KV heads 2..3) for `T ∈ [64..2048], pos ≥ 8K` (`h1q16` for `T ≤ 256`, `h3q16` for `T > 256`), reusing `m.bulk` on GPU2/3 (0 extra VRAM on GPU2/3; +21 MB on GPU0/1).
  3. Post-DualTP mirror seeding (local HBM2 gather from Stage B on GPU2/3 for slots 4..7, P2P for slots 0..3) + preserving canonical mirror & Stage B validity on same-conversation rollbacks (`pos <= pos_`) in `Inkling2::load_extra()` (discovered between Window #5 and #5b: unconditional `invalidate(0)` had forced `tool0`/`tool1` to skip mirror offload and `tool2` to re-copy 20K rows!).
- **Window #5b Qualification (`V7-R2` → `V7-R3`):**
  - **Bitwise Parity:** **8/8 `serve6`** + **9/9 `agent5`** exact SHAs.
  - **`serve6`:** PP `50,895 → 50,890 ms` (`code_s` 71→49 ms, `code_s1` 70→47 ms), TG **`7,242 → 6,981 ms` (−3.6%; 64K `long_s` TG −6.1%)**.
  - **`agent5` ABBA:** `tool0` **`653.0 → 565.4 ms` (−13.4%)**, `tool1` **`627.8 → 540.3 ms` (−13.9%)**, `tool2` `1,646.1 → 1,603.8 ms` (−2.6%), `append2k` `2,891.3 → 2,846.3 ms` (−1.6%), `tool9` **`703.6 → 593.2 ms` (−15.7%)**; Total PP **`18,666.3 → 18,281.1 ms` (−2.1%)**, Total Wall **`37.06 → 36.73 s`**.

### Iteration 6 (Complete — Windows #6, #6b) — Release `V7-R4` (`023f973c`, Zero-Stall Checkpoint/Park + Balanced DualTP) Qualified & Deployed to Production
- **Commit:** `0FL01/Strata:main` `023f973c`
- **Production Release:** `gfx906-inkling2-tp2-prefillv7r4-023f973c-20261126` (ELF SHA `8a4e726614f7d98b8c325989ddec85d5686f3e075b85b8d4b282196e89b2af7b`), config `inkling-2-mini-q4-0-dflash2-q4mixed-vision-tp2-prefillv7r4-20261126.json` (`bd5d5fb0…`), Compose `882aa855…`.
- **Changes (0-ULP Exact):**
  1. `STRATA_INKLING_FAST_CHECKPOINT=1`: `pack_swa_state_kernel<bool Pack>` + dual-GPU parallel pinned bounce DMA + multi-threaded `Workers` memcpy for `save_card_state()`, `load_card_state_fast()`, and `phase_dualtp_save_range()`, pre-allocated at startup in `open_tp2()` (eliminates ~480–674 serial unpinned `cudaMemcpy` calls and ROCclr HMM stalls per turn).
  2. `STRATA_INKLING_FAST_PARK=1`: dual-GPU parallel double-buffered (`2×16 MiB`) pinned bounce DMA with parallel page pre-faulting for `save_card_rows()` and `load_card_rows()` (19K park **`235 → 62.9 ms`**, 2K park **`42.3 → 9.0 ms`**).
  3. `STRATA_INKLING_PHASE_DUALTP_BALANCED=1`: rebalances mark-free `768..4096`-token spans inside `Inkling2::read_custom()` into `2..4` equal 16-aligned DualTP microbatches (`2564 → 864+864+836`, `1285 → 656+629`, `1290 → 656+634`), engaging all 4 MI50s on medium turns and eliminating unbalanced pipeline tails.
- **Window #6b Qualification (`V7-R3` → `V7-R4`, Final Production Release):**
  - **Bitwise Parity:** **8/8 `serve6`** + **9/9 `agent5`** exact SHAs (100% identical to `b93c7f4a`!).
  - **`serve6`:** Total PP **`79,271 → 50,167 ms` (−36.7%, −29.10 s)** (`code` 19K `9,489 ms`, `rep_s` 8K `4,155 ms`, 64K `long` `34,938 ms` [−36.0%], checkpoint resumes `code_s/code_s1/long_s` `30/29/32 ms`), Total TG **`7,277 → 6,997 ms` (−3.8%)**.
  - **Live VRAM (`023f973c`):** GPU0 **11.60 / 17.16 GB** (5.56 GB free), GPU1 **11.52 GB** (5.64 GB free), GPU2 **10.91 GB** (6.26 GB free), GPU3 **10.05 GB** (7.11 GB free).

---

## 5. End-to-End Progression Summary (`b93c7f4a` Spec V6-R2 → `023f973c` Prefill V7-R4)

| Turn / Metric | Fresh / Reused | `b93c7f4a` (V6-R2) | `100808ca` (V7-R1) | `08bc7ef2` (V7-R2) | `e3432e5a` (V7-R3) | **`023f973c` (V7-R4)** | **Total Δ vs V6-R2** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `warm` PP (ms) | 166 / 0 | 1,001.9 | 978.2 | 890.8 | 898.8 | **869.0** | **−13.3%** |
| `cold` 19K PP (ms) | 19,130 / 0 | 16,891.3 | 9,972.3 | 9,692.9 | 9,683.0 | **9,574.8** | **−43.3% (1.76×)** |
| `tool0` PP (ms) | 168 / 19,129 | 786.0 | 746.6 | 647.6 | 564.1 | **442.6** | **−43.7% (1.78×)** |
| `tool1` PP (ms) | 141 / 19,296 | 751.4 | 719.8 | 624.7 | 542.1 | **426.6** | **−43.2% (1.76×)** |
| `tool2` PP (ms) | 1,285 / 19,436 | 1,760.9 | 1,744.5 | 1,645.9 | 1,603.5 | **1,426.8** | **−19.0% (1.23×)** |
| `append2k` PP (ms) | 2,564 / 20,720 | 3,140.0 | 2,956.1 | 2,889.6 | 2,844.8 | **2,187.4** | **−30.3% (1.44×)** |
| `detour` PP (ms) | 1,290 / 0 | 1,458.0 | 1,417.2 | 1,328.2 | 1,325.4 | **1,066.3** | **−26.9% (1.37×)** |
| `restore` PP (ms) | 1 / 23,283 | 175.2 | 177.0 | 181.9 | 189.2 | **122.1** | **−30.3% (1.43×)** |
| `tool9` PP (ms) | 136 / 23,283 | 741.9 | 831.5 | 742.6 | 604.1 | **441.9** | **−40.4% (1.68×)** |
| **`agent5` Total PP** | **25,081 fresh** | **26,706.5 ms** | **19,543.2 ms** | **18,644.0 ms** | **18,255.0 ms** | **16,557.3 ms** | **−38.0% (−10.15 s, 1.61×)** |
| **`agent5` Decode** | **1,553 out (T=1.0)** | **86.81 tok/s** | **87.21 tok/s** | **86.51 tok/s** | **86.68 tok/s** | **87.01 tok/s** | **+0.20 tok/s** |
| **`agent5` Total Wall** | **9 full turns** | **44.96 s** | **37.70 s** | **36.93 s** | **36.51 s** | **34.75 s** | **−22.7% (−10.21 s)** |
| **`serve6` Total PP** | **8 phases (incl. 64K)** | **79,271 ms** | **51,344 ms** | **50,916 ms** | **50,804 ms** | **50,167 ms** | **−36.7% (−29.10 s, 1.58×)** |
| **`serve6` 64K `long`** | **49K fresh @ 64K** | **54,571 ms** | **35,333 ms** | **35,106 ms** | **35,119 ms** | **34,938 ms** | **−36.0% (−19.63 s)** |
| **`serve6` Total TG** | **8 phases** | **7,277 ms** | **7,199 ms** | **7,198 ms** | **7,031 ms** | **6,997 ms** | **−3.8%** |
| **Bitwise Parity** | `serve6` / `agent5` | baseline | 8/8 & 9/9 | 8/8 & 9/9 | 8/8 & 9/9 | **8/8 & 9/9** | **0-ULP exact** |

### Manual Rollback Paths on `benchmark host`
- Roll back `V7-R4` → `V7-R3` (`e3432e5a`): `cd /home/bench/strata && ./stratactl rollback compose.yaml.bak.20261126-prefillv7r4` (`001efeb4…`)
- Roll back to `V7-R2` (`08bc7ef2`): `compose.yaml.bak.20261126-prefillv7r3` (`82784bc6…`)
- Roll back to `V7-R1` (`100808ca`): `compose.yaml.bak.20261126-prefillv7r2` (`8875120f…`)
- Roll back full Prefill V7 series → `b93c7f4a` (Spec V6-R2): `compose.yaml.bak.20261126-prefillv7r1` (`dd84b329…`)
