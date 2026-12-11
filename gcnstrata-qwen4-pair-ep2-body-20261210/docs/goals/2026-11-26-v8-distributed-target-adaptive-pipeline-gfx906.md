# Distributed Target Verification & Cost-Aware Pipeline Scheduling V8 (Inkling-2-Mini, gfx906 16 GB ×4)

**Status:** V8-R1 Deployed (`c623a9a5`, 90.15 tok/s); V8-R2 built & ISA-verified (W5 ablated, W6 interrupted by `benchmark host` uplink drop)\
**Date:** 2026-11-26\
**Baseline:** `023f973c` (`Prefill V7-R4`), `agent5` PP 16,557.3 ms / TG 17,848.0 ms / Wall 34,749.8 ms (87.01 tok/s), `serve6` PP 50,167 ms / TG 6,997 ms.\
**Artifacts:** [`artifacts/distributed-v8-20261126/`](https://github.com/0FL01/strata-mi50-lain/tree/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/distributed-v8-20261126)

Raw profiler captures under `w1/.forensic-input/` are local-only; the committed `w1/` directory contains the analysis and summarized results.

---

## 1. Baseline Architecture & Starting State (`023f973c`)

### 1.1 Hardware Topology (`benchmark host`)
- **CPU:** 1× Intel Xeon E5-2698B v3 @ 2.00 GHz (16C/32T, 1 NUMA node).
- **GPUs:** 4× AMD Radeon Instinct MI50 16 GB (`gfx906`, 60 CU, wave64, ~1 TB/s HBM2, 17.16 GB total VRAM each), tuned 1350 MHz / 1000 mV.
- **PCIe Topology:** Symmetric 2-hop PCIe Gen3 across all 12 directed pairs; root ports `02.0`/`02.2` (GPU0/GPU1) and `03.0`/`03.2` (GPU2/GPU3) sit on separate Haswell-EP IIO stacks.
- **W2 Empirical PCIe P2P Characterization:**
  - Single-pair (`0↔2`) peak bandwidth: **4.52 GB/s** (`774 KB` direct store); concurrent dual-pair (`0↔2` + `1↔3`) aggregate: **7.04–7.79 GB/s** (**3.52–3.89 GB/s per pair**).
  - Direct uncached system-release store echo RTT: **6.72 μs** (512 B), **6.88 μs** (2.5 KB), **9.60 μs** (10 KB), **13.28 μs** (20 KB) — **4–5.7× faster** than `dma-event` (38.1–43.2 μs).
  - **Hardware erratum verified in W1/W2:** Remote PCIe atomic RMW (`atomicExch`) across Haswell-EP root ports hangs despite HIP reporting native atomic support; ALL cross-GPU doorbells MUST use uncached VRAM `__hip_atomic_store(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM)` + `__hip_atomic_load(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)`.

### 1.2 Live VRAM (`023f973c` V7-R4)
- GPU0: **11.60 GB used / 5.56 GB free** (24 blocks rank 0, 40 SWA + 8 full Q8_0 KV, 48 ShortConv, lower TP2 LM head).
- GPU1: **11.52 GB used / 5.64 GB free** (24 blocks rank 1, 40 SWA + 8 full Q8_0 KV, 48 ShortConv, upper TP2 LM head).
- GPU2: **10.91 GB used / 6.26 GB free** (Stage B physical blocks `6..23` rank 0 = 42/48 visits, Stage B 20 SWA + 4 full KV, persistent half-head KV mirror, DFlash2 Q4-mixed backbone + context rings + lower private head).
- GPU3: **10.05 GB used / 7.11 GB free** (Stage B physical blocks `6..23` rank 1 = 42/48 visits, Stage B 20 SWA + 4 full KV, persistent half-head KV mirror, DFlash2 upper private head).

---

## 2. Empirical RECON Results (W1, W2, W3)

### 2.1 W1 `rocprofv3` Baseline & Forensic Findings (`023f973c`)
Artifacts: [`w1/analysis_decode.txt`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/distributed-v8-20261126/w1/analysis_decode.txt), [`w1/analysis_prefill.txt`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/distributed-v8-20261126/w1/analysis_prefill.txt), [`w1/w1_forensic_kernels.txt`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/distributed-v8-20261126/w1/w1_forensic_kernels.txt), [`w1/w1_calibration_summary.txt`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/distributed-v8-20261126/w1/w1_calibration_summary.txt).

1. **Stage B +65 ms/chunk Imbalance (`+767.2 ms` on `cold19k`, `+1,874.2 ms` on `long64k`):**
   - Stage A (visits `0..23`) has **6** loop-control visits (`18..23`); Stage B (visits `24..47`) has **18** loop-control visits (`24..41`, **3.0× more**).
   - `PREFILL_FUSE` explicitly excludes loop visits (`!loop`), forcing Stage B onto unfused `mix_kernel` (+163.5 ms, 1,142 calls) + `rms_norm_kernel` (+110.5 ms, 1,692 calls) + `control_kernel` (+23.2 ms) + `control_from_shared` (+39.7 ms) + `Tensile Cijk MT128x64x16` (`gain` & `forget` `[2304, T, 64]`, 1,296 vs 432 calls, +221.6 ms) + `gemm_small_2x2` (`control_in` `[64, T, 4608]`, 1,248 vs 768 calls, +211.6 ms).
   - Every chunk of `cold19k` and `long64k` exposes `wait B = 50–58 ms` while GPU0/1 sit idle waiting for Stage B!
2. **60-CU `flash_lean` Wave Quantization & Chunk-Width Cliffs:**
   - `T=384→512` jumps `+121 ms/stage` (`259.6→380.8 ms` A, `277.7→402.8 ms` B); `T=768→1024` jumps `+163 ms` owner attention (`218.1→381.3 ms`).
   - Root cause: `flash_lean` launches `4 × ceil(T/16)` CTAs at 1 CTA/CU on 60 CUs (`221 VGPR`, ~18 KB LDS) → **exact 60-CU wave multiples occur at `T = 240k` (`240, 480, 720, 960, 1920`)**, whereas powers of two (`512, 1024, 2048`) spill 4–32 leftover CTAs into an extra wave!
   - Calibrated `pipeline_sim.py` predicts (`cold19k` / `tool1285` / `append2564` / `long64k`): overlapped `sync_to_b` + double-buffered cut inbox + cost-aware chunking saves **−116.2 ms / −48.8 ms / −14.3 ms / −128.9 ms** even *before* Stage B fusion or `T=1920` wave alignment.
3. **Decode 4-GPU Underutilization & Inter-Round Idle (`code19k` 737 ms, `long64k` 1,003 ms):**
   - GPU2 is idle **85.6%**, GPU3 is idle **94.3%** during `code19k` decode.
   - On `T=6` rounds (`code19k`: 6/26 rounds, `34.3 ms` verify; `long64k`: 7/36 rounds, `44.0 ms` verify), GPU2/3 drop to **0.7%/0.0%** because `KV_HELPERS_W8` is off — burning `4.40 ms` on 2-GPU full attention at 19K alone!
   - **Pre-verifier inter-round all-GPU idle:** `8.8%` of `code19k` decode (`64.2 ms / 730 ms`), including a **393 μs** synchronous `peer_wait()` on `kKeepSnap` (just to enqueue a 13 μs D2D snapshot copy on GPU1!), a redundant GPU0 `cudaStreamSynchronize` in `Engine::draft`, and a **234 μs** GPU0↔GPU1 cold-wakeup skew on visit 0 AR!
4. **Post-Restore Mirror Invalidation (`detour → restore1 → tool136`):**
   - `detour1290` (`pos < 8192`) **never touches `kv_helper_`'s persistent mirror buffers on GPU2/3**, yet `on_reset()` / `load_card_state_fast()` blindly zeroes `mirror_valid_`.
   - As a result, `restore` decode (256 tok @ 23K) runs without `KV_HELPERS` (`80.1 tok/s`, slowest turn in `agent5`) and `tool136` (`tool9`) runs without `FLASH_MIRROR` (`101.2 ms` 2-GPU Full Attention, GPU2/3 at `0%`)!
5. **Narrow Turns (`tool168` 388 ms, `tool141` 349 ms, `tool136` 373 ms):**
   - `gemm_small_kernel` takes **32.0 ms** (208 calls @ `153.7 μs/call`) on `tool168/141/136`; narrow DualTP is `150–221 ms` slower than Owner + `FLASH_MIRROR` → keep Owner for narrow turns.

### 2.2 W2 4-GPU P2P / Replicated-Shard DES MoE / Split LM Head Hardware Bench
Artifact: [`w2/p2p_moe_4gpu.log`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/distributed-v8-20261126/w2/p2p_moe_4gpu.log) (all 3 suites PASS, 0-ULP / 0 bit mismatches on strict modes).

| `T` | MoE TP2 (μs) | DES Canonical 0-ULP (μs) | DES Partial-Sum (μs) | LM Head TP2 (μs) | LM Head 4-GPU Split 0-ULP (μs, incl. P2P gather) |
|---:|---:|---:|---:|---:|---:|
| 1 | **93.4** | 143.7 (+54%) | 141.7 (+52%) | 529.0 | **447.5 (−15.4%)** |
| 2 | **125.1** | 167.5 (+34%) | 157.8 (+26%) | 739.1 | **665.9 (−9.9%)** |
| 3 | **152.7** | 191.5 (+25%) | 174.4 (+14%) | 1,003.8 | **939.2 (−6.4%)** |
| 4 | **188.1** | 220.8 (+17%) | 198.0 (+5%) | 1,259.8 | **1,163.2 (−7.7%)** |
| 6 | **260.5** | 284.1 (+9%) | **244.4 (−6.2%)** | 1,870.3 | **1,739.5 (−7.0%)** |
| 8 | **377.0** | 384.0 (+1.9%) | **320.1 (−15.1%)** | 2,648.8 | **2,383.1 (−10.0%)** |
| 32 | 1,012.7 | **952.8 (−5.9%)** | **755.0 (−25.4%)** | — | — |
| 168 | 3,877.8 | 3,909.5 (+0.8%) | **2,890.9 (−25.5%)** | — | — |

- **NO-GO (Refuted by Hardware):** Single-visit 0-ULP Canonical DES MoE at `T=1..8` (3.5 GB/s Haswell-EP per-pair P2P cannot hide `4×` slot return bytes) and single-op `Q4_0`/`Q8_0` QKV split (`39–83 → 88–139 μs`).
- **GO (Validated by Hardware):** 4-GPU Split `Q6_K` LM Head wins at **every** `T=1..8` even WITH full P2P gather (`-6.4%..-15.4%`, 0-ULP); replacing the P2P gather with **4-way parallel contiguous D2H** into shard-major pinned buffers removes an extra `~0.4–1.0 ms` per round!

### 2.3 W3 Stage B Control Bench & Live `KV_HELPERS_W8` Screen
Artifact: [`w3/w3-window.log`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/distributed-v8-20261126/w3/w3-window.log).
1. **Live `023f973c` + `STRATA_INKLING_KV_HELPERS_W8=1` (`serve6`, 6/6 exact SHAs):**
   - `TG = 5,255 → 5,124 ms` (**−131 ms, −2.5%**; `code_s1 −10 ms`, `long −24 ms`, **`long_s 1,692 → 1,604 ms = −88 ms, −5.2%`**!).
2. **`stageb_control_bench` on MI50:**
   - **Fused `mix + rms` (counts 1..5):** `T=2048` `depth_n=1/2/3`: `545.6 → 267.2 μs` (**2.04×**), `673.7 → 302.7 μs` (**2.23×**), `711.0 → 360.2 μs` (**1.97×**)! Needs 1024-thread exact RMS reduction tree in LDS to achieve `0 bit_mismatches / 0 max_ulp` (currently `4.8e-7` due to 576-thread reduction).
   - **`control_out` (`gain + forget` `[2304, T, 64]`):** Custom wave64 kernel achieved **`0 bit_mismatches / 0 max_ulp` against rocBLAS Tensile** across ALL `T=128..2048`! Needs `TT4x4/TT8x4` register tile upgrade to beat rocBLAS `656 μs` at `T=2048` (2×2 prototype was `823 μs`).
   - **`control_in` (`K=4608`) / `router` (`K=2304`):** Stock `gemm_small_2x2_kernel` (`480/418 μs`) crushed `gemm_vec` (`1,168/999 μs`) by 2.4× → keep `gemm_small_2x2`.

---

## 3. V8 Release Roadmap

### Release V8-R1: Distributed Target Verification & Zero-Invalidation Mirror Persistence
- `STRATA_INKLING_KV_HELPERS_W8=1` + 64K owner score-slab unbatching (`fit >= 8` at 64K+).
- `STRATA_INKLING_MIRROR_TAG=1`: Conversation/prefix-tagged persistent KV mirror on GPU2/3 (survives unrelated short detours `< 8192`, keeping `KV_HELPERS` warm on `restore` decode and `FLASH_MIRROR` warm on `tool9`).
- `STRATA_INKLING_HEAD_4GPU=1`: 4-GPU Split `Q6_K` Target LM Head (`90.15 MiB/GPU` on GPU2/3) + per-GPU `softcap` + 4-way contiguous parallel D2H directly to shard-major pinned buffers consumed by `MT_SAMPLE` and scalar sampler (0-ULP exact, zero P2P logits gather).
- `STRATA_INKLING_DECODE_ASYNC_KEEP=1`: Async `kKeepSnap` (no blocking `peer_wait` before DFlash2), skip redundant GPU0 sync in `Engine::draft` for `DFLASH2_GPU23`, and bounded spin-before-park on TP2 rank-1 peer worker thread.

### Release V8-R2: Stage B Loop-Control Fusion & 60-CU Cost-Aware Pipeline Scheduler
- `STRATA_INKLING_STAGEB_FUSE=1`: 0-ULP exact fused `mix + rms` for loop visits `18..41` (2.0× faster, `−200 ms` `cold19k`, `−500 ms` `long64k`) + `TT4x4/TT8x4` 0-ULP fused `control_out` (`gain+forget+epilogue`).
- `STRATA_INKLING_DUALTP_SCHED_V8=1`: Overlapped `sync_to_b` behind `A_0`, double-buffered cut-24 inbox + persistent Stage B worker thread, cost-aware 60-CU wave-aligned (`240k`) ramp-in/ramp-out microbatching, and async `DF tail` overlap.

### Release V8-R3: Post-V8-R2 Re-Profile & Policy Recalibration
- Re-profile new baseline, recalibrate `guesses_atonce_v2` `V(T)` curve, extend `MT_SAMPLE` to `top_k`/`top_p`, and eliminate `restore1` host bounce idle.

---

## 4. Implementation & Qualification Log

### 4.1 V8-R1 (`c623a9a5`) — Qualified in W4 & Deployed to Production
- **Commit:** `c623a9a5` on `0FL01/Strata:main`, ELF SHA `2ba35ed38da9a084f9a69b523068dd65cfe287265562e796045181627fc88b6d`.
- **Release path:** `/home/bench/strata/releases/gfx906-inkling2-tp2-v8r1-c623a9a5-20261126/strata-poly`, config `configs/inkling-2-mini-q4-0-dflash2-q4mixed-vision-tp2-v8r1-20261126.json` (`fef3e4e4…`), compose backup `compose.yaml.bak.20261126-v8r1` (`882aa855…`).
- **Bitwise exactness:** 8/8 `serve6` SHAs + 9/9 `agent5` SHAs 100% identical to `023f973c`; 11.7M host lineage checks + 960/960 exact sharded sampler checks passed.
- **W4 `serve6` 8/8 ablation:**
  - `s6_base` (`023f973c`): PP `50,140 ms`, TG **`7,072 ms`**
  - `+KV_HELPERS_W8`: PP `50,180 ms`, TG **`7,022 ms` (−50 ms)**
  - `+DECODE_ASYNC_KEEP`: PP `50,171 ms`, TG **`6,783 ms` (−289 ms, −4.1%)**
  - `+HEAD_4GPU + MIRROR_TAG` (full V8-R1): PP **`50,076 ms`**, TG **`6,668 ms` (−404 ms, −5.71%; `code_s −8.0%`, `code_s1 −7.2%`, `long_s −7.2%`)**
- **W4 `agent5` ABBA (9 turns, T=1.0):**
  - Baseline (`023f973c`, A/B mean): PP `16,524.2 ms`, TG **`17,980.2 ms` (86.37 tok/s)**, Wall **`34,851.5 ms`**
  - V8-R1 (`c623a9a5`, A/B mean): PP `16,527.7 ms`, TG **`17,228.0 ms` (90.15 tok/s, +4.37%)**, Wall **`34,092.2 ms` (−759.3 ms, −2.18%)**
  - Largest phase wins: `restore` TG `3,251.2 → 3,011.4 ms (−7.4%)` & PP `121.5 → 95.2 ms`, `tool9` TG `1,883.9 → 1,739.5 ms (−7.7%)`, `cold` TG `−98.9 ms (−3.2%)`, `append2k` TG `−82.1 ms (−2.6%)`.
- **Live VRAM:** GPU0 `11.63 GB`, GPU1 `11.55 GB`, GPU2 `11.03 GB` (6.13 GB free), GPU3 `10.18 GB` (6.99 GB free).
- **W4 Stage B v2 bench (`stageb_control_v2.log`):**
  - `fused_bm64_bn64_bk16` (`control_out` gain+forget+epilogue): **`bit_mismatches = 0, max_ulp = 0`** against rocBLAS across `T=384..2048`!
    - `T=384`: `134.9 → 63.3 μs` (**2.13×**)
    - `T=864`: `312.9 → 126.7 μs` (**2.47×**)
    - `T=2048`: `664.6 → 266.6 μs` (**2.49×**, −398 μs/control = **−28.7 ms/chunk on Stage B!**)

### 4.2 V8-R2 (`STAGEB_FUSE` + `STAGEB_MIX_FUSE` + `DUALTP_SCHED_V8` + `DUALTP_ASYNC_DF`) — W5 Ablation & 0-ULP Mix Fix
- **Worktree:** `/home/bench/.cache/opencode-tmp/opencode/v8-work` (on top of `c623a9a5`, uncommitted pending W6 17/17 exact-SHA qualification).
- **W5 `serve6` 8/8 ablation** (Artifact: [`w5/w5-window.log`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/distributed-v8-20261126/w5/w5-window.log)):
  - `s6_v8r1` (`c623a9a5`): PP `50,033 ms`, TG `6,682 ms`
  - `+STRATA_INKLING_STAGEB_FUSE=1` (`BM64/BN64/BK16` fused `control_out`): **8/8 EXACT SHAs**, PP **`48,867 ms` (−1,166 ms, −2.33%; `short −45 ms`, `code −282 ms`, `rep_s −123 ms`, `long −716 ms`)**, TG `6,744 ms`.
  - `+STRATA_INKLING_STAGEB_MIX_FUSE=1` (pre-fix): PP **`48,455 ms` (−412 ms extra)**, but SHA diverged (`short`, `code_s`, `long`).
  - `+STRATA_INKLING_DUALTP_SCHED_V8=1` (overlapped `sync_to_b`, double-buffered cut-24 inbox + persistent Stage B worker, position-aware `432+416+437` chunking): PP **`48,380 ms` (−75 ms extra on `serve6`)**, and on `agent5` drove `cold −390.2 ms` (`9,576 → 9,186 ms`), `tool2 −177.5 ms` (`1,426.8 → 1,249.3 ms`), `append2k −114.1 ms`, `detour −43.5 ms`, `tool9 −92.8 ms` (**PP `16,550 → 15,794 ms` = −756 ms**, Client Wall **`34.18 → 33.10 s`**!).
  - `+STRATA_INKLING_DUALTP_WAVE240=1` (`1920`-token bulk chunks): **NO-GO (+522 ms PP regression)** because `T=1920` misses the `T=2047..2048` 2-class `J32/J64` bulk MoE planner (`engine.cpp:4742–4802`). Dropped from V8-R2 rollout.
  - `+STRATA_INKLING_DUALTP_ASYNC_DF=1`: **−41 ms** additional PP win (`48,902 → 48,861 ms`).
- **0-ULP `STAGEB_MIX_FUSE` root cause & ISA fix (pre-W6):**
  - Compiled gfx906 assembly diff proved unrolled `expf(w[j] - top)` allowed LLVM under `-O3` to contract `rsqrtf(2304)*(dot*scale) - mx` into `v_fma_f32`, whereas stock `mix_kernel` computes `v_mul_f32` followed by standalone `v_sub_f32` (feeding exact `0.0f` to `expf` on `count=1` instead of the FMA rounding residual).
  - Fixed with scoped `#pragma clang fp contract(off)` in both `v8-work/src/poly/inkling2.cu` and `artifacts/distributed-v8-20261126/bench/stageb_control_bench.hip`; verified rebuilt gfx906 device assembly emits separate `v_mul_f32` + `v_sub_f32`, zero VGPR/SGPR spills across all kernels.
  - Built binaries on `benchmark host`: `stageb_control_bench` SHA `fc10b8e8…`, `/home/bench/strata-rd/polyport25/v8/v8r2/build/strata-poly` SHA `3a4a95e63a173aab0af403a25d2de71bb6b774ae60c896d81f8b85a58c476e10`.
- **W6b qualification & Production Deployment (`8baa23fb`):**
  - Cleaned up `v8-work` by removing the NO-GO `STRATA_INKLING_DUALTP_WAVE240` code and gating `dualtp_chunk_v8_` to stand-alone medium reads (`768 <= n <= 4096`) so long bulk prefills (`n > 4096`) retain full 2048-row bulk chunks and exact DFlash2 context parity.
  - Committed and pushed **`8baa23fb`** to `0FL01/Strata:main`; built ELF SHA `104d0114d5fe9edeb6a6fa458f4e2cc71d91cec335968654623f6f9e37b3de68` (0 errors, 0 VGPR/SGPR spills).
  - **`stageb_control_bench --strict-blas` (`fc10b8e8…`, artifact [`w6b/w6b/stageb_control_v4.log`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/distributed-v8-20261126/w6b/w6b/stageb_control_v4.log)):** **`result=PASS`** — `bit_mismatches=0, max_ulp=0` across ALL `control_out` (`BM64/BN64/BK16` vs rocBLAS) and ALL `control_in` (`mix_rms` `depth_n=0..4`; T=2048 `depth_n=1/2/3`: `544.5→366.7 μs [1.48×]`, `673.1→403.2 μs [1.67×]`, `711.4→532.8 μs [1.34×]`).
  - **W6b `serve6` (8/8 exact SHAs matching `c623a9a5`):**
    - `s6_v8r1`: PP `50,020 ms`, TG `6,731 ms`
    - `s6_noasync` (`ASYNC_DF=0`): PP `48,355 ms` (−1,665 ms), TG `6,732 ms`
    - **`s6_v8r2` (`ASYNC_DF=1`)**: PP **`48,291 ms` (−1,729 ms, −3.46%; `short 1,390→1,324`, `code 9,475→9,074 [2,108 tok/s]`, `rep_s 4,151→3,973`, `long 34,914→33,829`)**, TG `6,747 ms`.
  - **W6b `agent5` ABBA (9/9 exact SHAs across all 5 runs, 8 measured turns excl `warm`):**
    - Baseline V8-R1 (`c623a9a5`, A/B mean): PP `15,659.8 ms`, TG `17,129.8 ms` (`89.73 tok/s`), Wall `33,142.2 ms`
    - V8-R2 (`8baa23fb`, A/B mean): PP **`14,885.1 ms` (−774.7 ms, −4.95%)**, TG **`17,098.5 ms` (−31.2 ms, `89.89 tok/s`)**, Wall **`32,306.5 ms` (−835.7 ms, −2.52%)**
    - Per-turn PP wins: `cold −416.3 ms` (`9,575.8→9,159.4 ms`), `tool2 −176.7 ms` (`1,426.0→1,249.3 ms`), `append2k −87.3 ms`, `detour −47.0 ms`, `tool9 −23.2 ms`, `tool0 −12.2 ms`, `tool1 −12.0 ms`. (`w6b_noasync` PP `14,939.1 ms` / Wall `32,345.0 ms` confirmed `DUALTP_ASYNC_DF=1` wins by −54 ms PP / −38.5 ms Wall.)
  - **Deployed to production on `benchmark host`:** `/home/bench/strata/releases/gfx906-inkling2-tp2-v8r2-8baa23fb-20261127/strata-poly`, config `configs/inkling-2-mini-q4-0-dflash2-q4mixed-vision-tp2-v8r2-20261127.json` (`697946a8…`), backup `compose.yaml.bak.20261127-v8r2` (`2d6e4c5c…`). Verified live `/proc/10/exe` SHA `104d0114…`, `/health`, authenticated HTTP 200 chat smoke, unauthenticated HTTP 401, VRAM (GPU0 11.60 / GPU1 11.49 / GPU2 11.15 / GPU3 10.22 GB).

### 4.3 Post-V8-R2 Re-Profile (W7), Tiled F32 GEMM Bench (W8/W8b) & V8-R3 (`bd13ef75`) — Qualified in W9 & Deployed to Production
- **W7 Post-V8-R2 `rocprofv3` Re-Profile** (Artifacts: [`w7/analysis_decode.txt`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/distributed-v8-20261126/w7/analysis_decode.txt), [`w7/analysis_prefill.txt`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/distributed-v8-20261126/w7/analysis_prefill.txt)):
  - Confirmed `HEAD_4GPU` cut `T=6` LM head + D2H from `2.44 ms` to `0.90 ms` (`531 μs` `q6k_hoist_lds` + `7 μs` `softcap` + `194 μs` parallel 4-way D2H) and `MIRROR_TAG=1` restored 4-GPU `FLASH_MIRROR` on `tool136` (`89.6 ms` vs `101.2 ms` owner-only in W1).
  - Exposed post-V8-R2 Stage B excess on `cold19k` (`8,270.8` vs `7,712.5 ms`, `+558 ms`): `gemm_small_2x2` (`461.0 ms` on Stage B: `295.8 ms` `control_in`, `89.9 ms` `router`, `49.1 ms` `sink/taps`), `FLASH_MIRROR preseed` (`14.8 ms` `cold19k`, `36.2 ms` `long64k`), `restore1` (`65.9 ms` `load_rows` reloading 386.6 MiB when 94.5% of canonical suffix is untouched in HBM2), and filtered sampling (`~2.1–2.7 ms` CPU idle per `T=6` `top_k=20` round; `~26–27 ms/tok` production cliff on `top_k=0, top_p=0.95` / `min_p=0.05`).
- **W8 & W8b `f32_small_tiled_bench` (`v1` + `v2`)** (Artifacts: [`bench/f32_small_tiled_bench.hip`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/distributed-v8-20261126/bench/f32_small_tiled_bench.hip), [`w8/f32_small_tiled.log`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/distributed-v8-20261126/w8/f32_small_tiled.log), [`w8b/f32_small_tiled_v2.log`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/distributed-v8-20261126/w8b/f32_small_tiled_v2.log)):
  - All 17 kernels (including 7 single/dual-wave64 `ds_read_b128` zero-barrier variants) passed `result=PASS` (`0` bit mismatches / `0` max ULP, `0` VGPR/SGPR spills).
  - Confirmed stock high-occupancy `gemm_small_2x2_kernel<true>` (`BM16_BN32_BK64`) is already `2.33×` faster than `rocblas_sgemm` on `control_in (2048,64,4608)` (`476.1` vs `1,109.9 μs`), while **`tiled_bm64_bn32_bk32`** beat stock `2x2` on `router (2047..2048,128,2304)` (`415.0 → 370.0 μs`, **1.12×**, **1.92× faster than rocBLAS**).
- **V8-R3 (`bd13ef75`) Implementation & Host Parity:**
  - `STRATA_POLY_MT_FILTER_SAMPLE=1` (`src/poly/main.cpp`, `tools/poly_mt_sample_test.cpp`): 0-ULP AVX2 threshold-pruned `top_k` (+ 4-way `SamplePool` for `k<=64`), exact `min_p` survivor filter, stable 4-pass LSD radix sort for `k=0, top_p<1` (16,022/16,022 exact token/RNG/bit checks passed).
  - `STRATA_INKLING_FAST_RESTORE_SUFFIX=1` (`src/poly/conversations.hpp`, `engine.{hpp,cpp}`, `inkling2.{hpp,cu}`, `tools/conversations_suffix_test.cpp`): preserves untouched canonical full-KV suffix in GPU0/1 HBM2 across short detours under `--kv-whole` TP2 Q8_0 (10/10 suffix tests skipping 94.46% of reload bytes + 54,954/54,954 `Conversations` checks passed).
  - `STRATA_INKLING_ASYNC_MIRROR_SEED=1` (`src/poly/engine.{hpp,cpp}`, `inkling_kv_helpers.{hpp,cu}`, `inkling2.{hpp,cu}`): overlaps post-DualTP `FLASH_MIRROR` preseed behind `sync_from_b`, checkpoint save, and final-token eval via dedicated GPU events.
  - `STRATA_TP2_PREFILL_F32_ROUTER_TILED=1` (`src/poly/kernels.cu`) + Stage B `prelude_` unpack D2D elision (`src/poly/inkling2.cu`, −36 MiB/chunk D2D).
- **W9 Qualification (Artifact: [`w9/w9-window.log`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/distributed-v8-20261126/w9/w9-window.log)):**
  - **Commit:** `bd13ef75` on `0FL01/Strata:main`, ELF SHA `63c079c4b92afa476aadd09cc066abfefcd36e31e2028d57cf2804a26135c8da`.
  - **`serve6` (8/8 exact SHAs):** PP `48,289 → 48,220 ms` (**−69 ms**; `long` 64K `33,824 → 33,772 ms`), TG **`6,716 → 6,567 ms` (−149 ms, −2.22%; `code_s 602→586`, `code_s1 1402→1336`, `rep_s 1203→1102 ms`)**.
  - **OpenAI API filtered cliff (128 tok, `short` 2K, 4/4 exact SHAs):** `k=0, top_p=0.95` `5,647.0 → 2,765.6 ms` (**22.7 → 46.3 tok/s, 2.04×**); `k=0, min_p=0.05` `4,347.0 → 959.5 ms` (**29.4 → 133.4 tok/s, 4.53×**); `k=20, top_p=0.95` `1,136.2 → 1,062.1 ms` (**112.7 → 120.5 tok/s, 1.07×**).
  - **`agent5` ABBA (9/9 exact SHAs across all 4 runs, 8 measured turns excl `warm`):**
    - Baseline V8-R2 (`8baa23fb`, A/B mean): PP `14,893.8 ms`, TG `17,106.2 ms` (`89.85 tok/s`), Wall `32,344.2 ms`
    - V8-R3 (`bd13ef75`, A/B mean): PP **`14,822.5 ms` (−71.3 ms; `restore 93.5 → 42.3 ms` [−51.2 ms, 2.21×], `cold 9,162.5 → 9,141.1 ms` [−21.4 ms, 2,093 tok/s])**, TG **`17,104.6 ms` (`89.86 tok/s`)**, Wall **`32,279.0 ms` (−65.2 ms)**.
  - **Deployed to production on `benchmark host`:** `/home/bench/strata/releases/gfx906-inkling2-tp2-v8r3-bd13ef75-20261127/strata-poly`, config `configs/inkling-2-mini-q4-0-dflash2-q4mixed-vision-tp2-v8r3-20261127.json` (`b5cca66a…`), Compose `8d0d708c…`, backup `compose.yaml.bak.20261127-v8r3` (`5addcb0b…`). Verified live `/proc/10/exe` SHA `63c079c4…`, `/health`, auth HTTP 200 (`greedy` & `top_p=0.95`), unauth HTTP 401, VRAM (GPU0 `11.63` / GPU1 `11.55` / GPU2 `11.22` / GPU3 `10.29 GB`).
