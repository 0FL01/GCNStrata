# Speculative Execution V6 — Mixed-Precision DFlash2, Distributed Speculative Execution & Adaptive Draft Architecture (Inkling 2 Mini, 4×16 GiB gfx906)

Status: **RECON & Profiling** (2026-11-26).
Production baseline: **`563779dd`** (V5-R3, ELF `5a6c813c80e98cc98506a2f4fb0a457fb2bdb10683b244ea774ff8c09cffc85e`, JSON `configs/inkling-2-mini-q4-0-dflash2-vision-tp2-verifier-v5r3-20261126.json`): native DFlash2 Q8_0 + lookup, width-invariant row-shared verifier, distributed attention on 4×MI50 (`agent5` T=1.0 **80.75 tok/s**, acc **57.1%**, wall **46.15 s**; `serve5` TG **8856 ms**).
Previous goal: [Spec V5](2026-11-26-specv5-dflash2-context-verifier-gfx906.md).
Artifacts: [`artifacts/specv6-20261126/`](https://github.com/0FL01/strata-mi50-lain/tree/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv6-20261126) — `recon/`, `bench/`, `patches/`, `tools/`, `logs/`.

Scope & invariants:
- Single stream; Q4_0 target (`Inkling-2-Mini-Q4_0.gguf`), Q8_0 KV, 256K context; no changes to target GGUF, sampling formula, RNG order, or GPU clocks.
- Strict output parity: every speculative optimization must keep outputs **100% identical to `--no-draft --lookup 0`** (width-invariant verifier; greedy and seeded sampled).
- Maintenance windows via `benchmark host:~/strata-rd/polyport25/window` (`gpu.lock` + automatic production restore & health/auth verification).

---

## 1. Desk RECON Summary (2026-11-26)

Four parallel source, architecture, policy, and external-literature audits were completed before any GPU run:
- [`recon/polystrata-dflash2-quants.md`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv6-20261126/recon/polystrata-dflash2-quants.md) — PolyStrata (`1798843d`) 81-tensor DFlash2 inventory, 5 quant profiles (`BF16`, `Q8_0`, `Q4_0`, `Q4_0-mixed`, `Q4_K-mixed`), selector codebook sensitivity, DSpark vs DFlash2, expert residency epochs.
- [`recon/strata-563779dd-arch.md`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv6-20261126/recon/strata-563779dd-arch.md) — Strata `563779dd` DFlash2 buffer/launch inventory (102 GPU0 + 5 GPU1 launches/ask, 34 launches/`df_kept`), 4-GPU VRAM ownership (GPU2/3 have ~15.45 GiB free each), P2P topology, remaining post-V5-R3 verifier bottlenecks.
- [`recon/controller-policy-recon.md`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv6-20261126/recon/controller-policy-recon.md) — `DraftPolicy` vs `Guesses` split-cost bugs, post-ask lookup re-choice bug, `chain()`/`observe_chain()` gaps, probability calibration, unified V6 controller formulation.
- [`recon/external-parallel-spec.md`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv6-20261126/recon/external-parallel-spec.md) — DFlash v1/v2, Splash, Saguaro (`2603.03251`), DPara/M-DFlash (`2609.27396`), PEARL/AMUSD/SwiftSpec/FR-Spec, exact vs lagged dependency split, MI50 Amdahl bounds.

### Key Architectural Findings

1. **Mixed-Precision DFlash2 (`Q4_0-mixed` + Fused Q4/INT8 Kernels + Fused Head+Top16):**
   - Donor has 81 tensors (494.5M params), no private head/embeddings. Current Strata `563779dd` uses Q8_0 matrices + F16 codebooks (`621.8 MB` file; `1.43 GB` live on GPU0 + `0.26 GB` private INT8 head shard on GPU1) and rejects non-Q8_0 matrices when `GEMV8=1`, plus expects `enc.output_norm.weight` (whereas PolyStrata emits `enc_output_norm.weight`).
   - PolyStrata `Q4_0-mixed` (35 trunk `Q/K/V/O/G/U/D` in `Q4_0`, 12 small sensitive `conv_proj/fc/selector_hidden` in `Q8_0`, 2 selector codebooks in `F16`) cut backbone weight bytes by **43%** (`397.6 → 227.4 MiB`) while **beating BF16 and Q8_0** in matched-history closed-loop replay (**4.139** vs 4.118 Q8_0 vs 4.084 BF16 vs 3.931 plain Q4_0). Plain Q4_0's acceptance drop came mainly from Q4_0 selector codebooks (66/784 changed picks vs 0/784 for F16).
   - **gfx906 kernel insight:** For `M=8` DFlash2 block rows, planar Q4_0 (`16 B nibbles + 4 B FP32 scale = 20 B / 32 weights` vs `36 B` packed INT8, **1.80× less HBM**) can unpack 4-bit nibbles `[0..15]` directly into signed `int8×4` for `v_dot4_i32_i8` (`__builtin_amdgcn_sdot4`) with just 2–3 VALU ops amortized over 8 rows, correcting `-8 * sum(xq)` once per 32-element block via `q8_1` activation sums!
   - **Private head (`M=7, N=100029×2, K=2304`):** Currently materializes and re-reads `2.8 MB` of logits per rank before top-16. Fusing block-local top-16 into the head GEMV removes logits traffic completely; testing both INT8 and Q4_0 fused head+top16 (and FR-Spec shortlist if recall holds) can cut head time and VRAM nearly in half.
   - **`df_kept()` redundancy:** Currently runs 34 launches for `1..8` kept rows and quantizes the same post-norm context `c` **10 separate times** (K and V × 5 layers).

2. **Unified Adaptive Speculative Controller:**
   - `ATONCE_V2` only separated verify cost inside `Guesses`; `DraftPolicy` still trains on pooled full round wall time (`ask + verify + tail`), and `main.cpp` re-invokes `policy.choose()` *after* paying the sunk DFlash2 ask using historical width-average `mtp_tokens` instead of the current block's calibrated survival curve `E_k`.
   - `Guesses` stops greedily at the first local loss instead of global `argmax_{k∈0..7} E_k / (A + V(k+1))`.
   - Pre-ask gating (`Gate`) is a slow aggregate bandit; `wants(0)` unconditionally fires DFlash2 without comparing expected value of information against the best free action (T1, lookup, or rerooted lattice).
   - **Zero-cost proposal sources:** (a) Lookup-first + `DFlash2→lookup` (`chain()` generalization) + `lookup→DFlash2` (parent-conditioned lattice walk); (b) **Cross-round lattice reroot** (if target picks next anchor `b` that is already among the 16 candidates at boundary `a`, re-rooting the remaining paid lattice gives a 0 ms next-round proposal!).
   - **Per-cohort & per-depth calibration:** Replace static scalar `PROB_TEMP=1.25` with separate greedy/sampled online calibration (`logit(q_i) = a·logit(p_i) + b_depth[i]`, Splash-style) trained on reached verified edges only.
   - **DSpark vs DFlash2:** PolyStrata confirmed DSpark can lead specific short tool-call grammar turns while DFlash2 dominates reasoning/code/JSON, and DSpark's `first-ask` scales linearly with context (`4.9→9.0→21.6 ms` at 2K/18K/64K). Evaluate net of state-keeping cost only after unifying DFlash2 + lookup.

3. **Dedicated DFlash2 Subsystem on GPU2/3 & Async / Saguaro-DPara Overlap:**
   - Live `benchmark host` VRAM: GPU0 `12.93/17.16 GB`, GPU1 `11.69/17.16 GB`, **GPU2 `1.71/17.16 GB` (~15.45 GB free)**, **GPU3 `1.70/17.16 GB` (~15.46 GB free)**.
   - GPU2/3 are **100% idle during decode** at 2K and 19K (and even at 64K only serve half of 8 full-attention visits for `T≤4`). Moving DFlash2 (with private head on GPU2 or sharded GPU2+GPU3) frees ~1.43 GB on GPU0 and ~0.26 GB on GPU1.
   - **Exact vs Lagged Overlap:**
     - Exact provisional context projection (`36.8 KB/row` taps GPU0→GPU2, `fc + norm + 5×KV`) can run during target LM head + CPU picks (~0.2–0.5 ms overlap).
     - Stock DFlash2 cannot defer only its selector (anchor & taps enter layer-1 attention + dynamic conv), so true DPara requires a multi-boundary/feature-less backbone.
     - **Saguaro-style Lagged Multi-Outcome Pre-Drafting on GPU2+GPU3:** During the 15–35 ms target verification window `[x, d1..dk]`, GPU2/3 are idle and can pre-draft top `(a, b)` next-round outcomes (e.g. `(a=k, b=d_{k+1})` and top-2nd-candidate corrections `(a, cand[a][1])`) using committed context (lagged by only `a+1` rows out of 2048) and exact position `pos+a+1`. **Go/No-Go gate:** measure exact `(a, b)` top-1/2/4/8 hit rate AND exact acceptance impact of 1-round context lag (`SV6_LAG_ROUNDS=1`) before building the async worker!

4. **Remaining Post-V5-R3 Verifier Bottlenecks & Context Lifecycle:**
   - All prior kernel breakdowns (`6.7 ms` T1→T2, `3.65 ms/row`) are pre-V5 (`56d2bdb6`). Must collect a fresh `rocprofv3` profile of `563779dd` at 2K/19K/64K across T1..T8.
   - Prime remaining verifier candidates: Target Q6_K LM Head (`[T, 100029, 2304]` per rank, currently generic `native_mmvq` + interleave + softcap + 6.4 MB D2H), Target Q6_K Q projections, T1→T2 MoE overhead (`group` + `down_combine` + `8T` early-out blocks), 96× TP2 FP32 all-reduce, flat small launches (`mix/control/rms/sink/router/select`), and extending GPU2/3 KV helpers from `T≤4` to `T≤8` at 64K.
   - Checkpoint context persistence (V5 `STRATA_DFLASH2_STATE` regressed E2E due to 40 MiB copy + mid-read injection): revisit only if compact post-norm/lazy async restore shows net E2E win.

---

## 2. Window #1 Baseline Profiling, P2P, Microbench & Lag Probe Results (2026-11-26)

All Window #1 runs completed cleanly in `benchmark host:~/strata-rd/polyport25/sv6/w1` (production `563779dd` restored & verified: ELF `5a6c813c…`, health/auth/401 OK). Receipts copied to [`artifacts/specv6-20261126/logs/`](https://github.com/0FL01/strata-mi50-lain/tree/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv6-20261126/logs).

### 2.1 4×MI50 P2P Topology & Zero-Contention Verification (`p2p_topology_bench.hip`)
- **Full 4×4 P2P Mesh Confirmed:** `hipDeviceCanAccessPeer == 1` and `hipDevP2PAttrNativeAtomicSupported == 1` for **all 12 directed GPU pairs**, including `2↔3`, `0↔2`, `1↔3`, `0↔3`.
- **DFlash2 Packet Latency (`hipMemcpyPeerAsync` + sync, median):**
  - `896 B` (top-16 pack): **13.9 µs** (`2↔3`: 13.9 µs)
  - `9,216 B` (1 hidden row): **14.4 µs**
  - `36,864 B` (1 kept tap row): **19.5 µs** (`0→2`: 19.5 µs)
  - `64,512 B` (7 hidden rows): **24.8 µs** (`2→3`: 24.8 µs)
  - `147,456 B` (4 kept tap rows): **41.4 µs** (`0→2`: 41.5 µs)
  - `1,048,576 B`: **214.5 µs** (~4.9 GB/s serial, ~8.3–9.3 GB/s pipelined bidir)
- **Zero Verifier Contention (`ΔV`):** 96 FP32 `0↔1` pingpong all-reduces + 24× 128 MiB HBM GEMVs on GPU0/1:
  - Case A (GPU2/3 idle): **7.196 ms** (p95 `7.305 ms`)
  - Case B (GPU2 continuous HBM GEMV): **7.218 ms** (`ΔV = +0.022 ms`)
  - Case C (GPU2 + GPU3 continuous HBM GEMV + 3,299/s `2↔3` 64.5 KB P2P): **7.193 ms** (**`ΔV = −0.003 ms`**, p95 `+0.018 ms`)
  - **Conclusion:** GPU2 and GPU3 are completely interference-free compute/memory engines during GPU0/1 decode!

### 2.2 Lagged-Context Gate (`SV6_LAG_ROUNDS=1`) — **DEFINITIVE NO-GO for Naive Lagged Saguaro**
Controlled `lag=0` vs `lag=1` (100% identical output SHAs on all 8 `serve5` phases and all 9 `agent5` turns):
- **`agent5` (9-turn AgentOps, T=1.0):** `lag=0` **80.79 tok/s** (`762/1320 = 57.7%`, mean `L = 1.202`, `P(L>0) = 0.608`) → `lag=1` **68.90 tok/s (−14.7%)** (`336/888 = 37.8%`, mean `L = 0.691 (−42.5%)`, `P(L>0) = 0.359`).
- **`serve5` (8 phases, greedy & sampled):** `lag=0` **95.22 tok/s** (`255/402 = 63.4%`, mean `L = 1.656`) → `lag=1` **87.19 tok/s (−8.4%)** (`88/208 = 42.3%`, mean `L = 0.936 (−43.5%)`).
- **Root Cause:** Stock DFlash2 depends critically on the immediately preceding anchor token's fresh target hidden states (`ds_taps_[a]` + `hn_[a]`). Missing even 1 round of taps destroys ~43% of accepted draft length, far outweighing the max ~5% (`1.53 ms` at `B=8`, 54.3% hit rate) ask-hiding ceiling.
- **Architectural Pivot:** Abandon naive lagged Saguaro on stock DFlash2 weights; instead pursue **zero-lag exact provisional context overlap on GPU2/3** (overlapping `36.8 KB * T` tap push + `fc + hidden_norm + 5×KV` with the `1.5–5.0 ms` post-Visit-48 Target LM Head + D2H + CPU `pick()` tail!) + **Mixed-Precision Q4_0-mixed DFlash2 + Fused Head** + **Unified Controller** + **Post-V5-R3 Verifier Kernels**.

### 2.3 Fresh `rocprofv3` Profile of Production `563779dd` (V5-R3)
**Target Decode Verifier at 19K (`code` + `code_s1`, GPU0 kernel-family sums in µs/window):**

| Family | T1 (n=13) | T2 (n=11) | T3 (n=32) | T4 (n=23) | T6 (n=2) | T8 (n=7) | T1→T2 Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1_MoE_experts` | 2,866 | 4,373 | 5,540 | 7,163 | 10,987 | 15,506 | +1,507 |
| `8_Flat_small_ops` | 3,622 | 3,797 | 3,943 | 4,271 | 4,650 | 5,111 | +175 |
| `2_Decode_attn` | 2,842 | 3,872 | 4,622 | 5,441 | 6,980 | 7,186 | +1,030 |
| `5_TP2_AllReduce` | 1,325 | 1,353 | 1,578 | 1,966 | 2,548 | 3,111 | +28 |
| `3a_Dense_Q4_0` | 1,113 | 1,257 | 1,476 | 1,622 | 2,164 | 3,409 | +144 |
| `6_FP32_GEMVs` | 945 | 1,089 | 1,390 | 1,452 | 2,127 | 2,548 | +144 |
| `3b_Dense_Q6K (20×Q + Head)` | 727 | 907 | 1,031 | 1,271 | 1,856 | 2,842 | +180 |
| `4_Dense_Q8_0` | 677 | 701 | 784 | 886 | 1,105 | 1,303 | +24 |
| `7_Heads_KV_store` | 373 | 507 | 589 | 730 | 938 | 1,130 | +134 |
| **SUM_KERNELS (µs)** | **14,561** | **17,927** | **21,026** | **24,877** | **33,429** | **42,222** | **+3,365** |
| **GPU_SPAN_P50 (µs)** | **15,087** | **18,824** | **22,086** | **26,203** | **34,708** | **47,055** | **+3,737** |

Top exposed post-V5-R3 verifier hotspots (19K T3 / T4):
- **`inkling_moe_group_heavy_kernel` (48×, 1 CTA):** **697 µs** (T3) / **803 µs** (T4) — 14.5–16.7 µs/call!
- **`native_mmvq_wave_lds_kernel` [Q6_K] (20× `attn_q` + 1× LM head):** **1,031 µs** (T3) / **1,271 µs** (T4) / **2,842 µs** (T8)!
- **Unfused flat elementwise + router chain:** `mix_kernel` (489 µs) + `rms_norm_q8_1` (441 µs) + `add_rms_norm_q8_1` (572 µs) + `mix_control_in(_3)` (799 µs) + `control_out(_3)` (537 µs) + `select_kernel` (382 µs) = **~3.22 ms/round** at T3!
- **Host CPU `pick()` tail (`agent5` T=1.0):** `0.37 ms` (T1) → `0.56 ms` (T2) → `0.77 ms` (T3) → `0.92 ms` (T4) → `2.79 ms` (T8).

**DFlash2 Ask Breakdown (`563779dd`, 92 asks, GPU0):**
- `O + Down` (`gemv8[b=144]`, 10×): **546.0 µs**
- `GU` (`gemv8_l8_r2[b=216]`, 5×): **402.5 µs**
- `head7` GEMV (`gemv8_l8_r2[b=1563]`, GPU0∥GPU1): **387.2 µs** + `topk_part/merge`: **137.2 µs** = **524.4 µs**
- `attend3_part` + `attend_add` (5×): **359.3 + 53.8 = 413.1 µs**
- `QKV` (`gemv8_l8_r2[b=96]`, 5×): **184.7 µs**
- `conv_proj` (`gemv8[b=36]`, 10×): **172.6 µs**
- `rms_norm_quantize` (10×): **137.6 µs**
- `conv + conv_quantize` (20×): **86.1 µs**
- `edges + walk + selh + merge2 + unpack` (5×): **81.2 µs**
- `swiglu_quantize + quantize + head_norm_rope`: **~112 µs**
- **Total GPU ask kernels: ~2.66 ms** (host-visible ask: **~3.09 ms** including async `df_kept` tail + H2D + peer sync).

### 2.4 DFlash2 Q4_0 & Fused Head HIP Microbenchmark (`dflash2_q4_gemv_bench.hip`, gfx906)
Verified on `benchmark host` gfx906 (worst FP32 error `6.26e-7`, **112/112 bitwise Top-16** including all-tie checks; `v_dot4_i32_i8` confirmed in ISA, 0 VGPR spills, 3 CTA/CU occupancy):
- **Q4_0 vs INT8 backbone (`M=8`):** `GU 83.23 → 59.01 µs (−29.1%)`, `O 60.64 → 46.32 µs (−23.6%)`, `QKV 38.39 → 33.75 µs (−12.1%)`. Mixed 5-layer backbone: **`1339.05 → 1140.43 µs (−14.8%)`** (even before adding `Q4 L16/R1` for `Down N=2304, K=6912`!).
- **Private Head + Top-16 (`M=7`, shard `100029×2304`):**
  - Baseline INT8 3-stage: **533.31 µs**
  - **Fused INT8 + merge (100% bitwise exact!):** **450.03 µs (−15.6%, −83.3 µs)**
  - **Q4_0 FP16-scale 3-stage:** **413.43 µs (−22.5%, −119.9 µs)** (full 200,058-row single-GPU Q4 head: **672.87 µs** vs INT8 **898.98 µs**!)

### 2.5 Unified Controller & Calibration Analysis (`sv6_analyze.py`)
- **Massive wasted asks on `563779dd`:**
  - `serve5` (272 rounds): **38 `asked→lookup` (125.4 ms)** + **14 `asked→T1` (42.7 ms)** = **52/206 asks (25.2%) = 168.1 ms wasted!**
  - `agent5` (725 rounds): **41 `asked→T1` (124.0 ms)** + **33 `asked→lookup` (104.3 ms)** = **74/708 asks = 228.3 ms wasted!**
- **Calibration:** Out-of-fold optimal `β ≈ 1.70` (vs deployed `1.25`) on both `serve5` (`1.67–1.77`) and `agent5` (`1.67–1.72`). Per-depth Platt `(a, b_depth[0..6])` lowers `agent5` OOF logloss `0.5681 → 0.5232` and tracks empirical `P(L>i)` to ~0.001 across all 7 depths.
- **Offline Replay:** Global width search + Platt calibration alone yields **+7.9%** (`95.22 → 102.73 tok/s`) on `serve5` and **+0.9%** on `agent5` (before adding pre-ask lookup suppression and `DFlash2→lookup` chaining!).
- **Generated DFlash2 GGUF variants on `benchmark host:~/strata-rd/polyport25/sv6/weights/`:** `dflash2-q4_0-mixed.gguf` (434.2 MiB), `dflash2-q4_0-f16books.gguf` (417.5 MiB), `dflash2-q4_0-pure.gguf` (277.0 MiB), `dflash2-q8_0-q8books.gguf` (512.8 MiB).

---

## 3. Window #2 / #2b Results — 5-Way DFlash2 Quant Study, Verifier Fusion Bench & V6-R2 Diagnosis (2026-11-26)

### 3.1 Verifier Flat-Op & Router Fusion Microbench (`verifier_fuse_bench.hip`, `benchmark host` GPU0, T=1..8)
All 5 fused kernels passed **0 ULP bitwise parity** (`memcmp == 0` across all FP32, `Q8_1`, router IDs/weights):
- **`mix + FFN RMS` (24×/win):** **18.2→13.3 µs (2 inp)** up to **24.0→17.0 µs (5 inp, 1.41× faster, +6.95 µs/call)** → **GO**
- **`mix + attn RMS` (19×/win) & `mix3 + attn RMS` (4×/win):** **1.09–1.23× faster (+1.2–4.1 µs/call)** → **GO** (combined `mix+RMS` saves ~225 µs/round, −47 launches)
- **`control3 + attn RMS` / `control + FFN RMS` / `router + select`:** **0.25–0.63× (SLOWER by −22 to −51 µs/call)** because collapsing 72/128-CTA stock grids onto `T` CTAs starves MI50's 60 CUs → **DEFINITIVE NO-GO**.

### 3.2 V6-R1: 5-Way DFlash2 Quantization & Private Head Study (`serve6` 8 phases + `agent5` 9 turns, 100% SHA parity)

**`serve6` (all 8 phases, 100% SHA match to `563779dd`):**

| Arm | DFlash2 GGUF (MiB) | Flags | Total TG (ms) | Delta vs Base | `code` | `code_s` | `code_s1` | `rep_s` | `long` | `long_s` | Acc / Off |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` (`563779dd`) | Q8_0+F16 (593) | prod V5-R3 | **7,632** | 0.0% | 754 | 718 | 1474 | 1175 | 891 | 2017 | 378/634 (59.6%) |
| **`r1_q4mix_i8h`** | **Q4_0-mixed (434)** | `MIXED,HEAD_FUSE,KEPT_OPT` | **7,418** | **−2.80%** | **709** | **662** | 1521 | 1204 | **886** | **1826** | **375/619 (60.6%)** |
| `r1_q4pure_q4h` | Q4_0-pure (277) | `MIXED,HEAD_Q4,KEPT_OPT` | **7,439** | **−2.53%** | **674** | **665** | 1577 | **1082** | 937 | 1889 | 377/639 (59.0%) |
| `r1_q8_fuse` | Q8_0+F16 (593) | `HEAD_FUSE,KEPT_OPT` | **7,474** | **−2.07%** | 708 | **621** | **1466** | 1121 | 957 | 1998 | 369/574 (64.3%) |
| `r1_q8_q4h` | Q8_0+F16 (593) | `HEAD_Q4,KEPT_OPT` | 7,499 | −1.74% | 692 | 714 | 1465 | 1139 | 944 | 1940 | 371/596 (62.2%) |
| `r1_q4f16_q4h` | Q4_0+F16 (417) | `MIXED,HEAD_Q4,KEPT_OPT` | 7,518 | −1.49% | 705 | 669 | 1559 | 1152 | 938 | 1886 | 371/601 (61.7%) |
| `r1_q4mix_q4h` | Q4_0-mixed (434) | `MIXED,HEAD_Q4,KEPT_OPT` | 7,547 | −1.11% | 733 | 678 | 1599 | 1096 | 903 | 1919 | 373/603 (61.9%) |
| `r1_q8q8_fuse` | Q8_0+Q8 (513) | `MIXED,HEAD_FUSE,KEPT_OPT` | 7,602 | −0.39% | 745 | 699 | 1502 | 1378 | 875 | 1801 | 373/631 (59.1%) |

**`agent5` HTTP (9-turn AgentOps, T=1.0, 1553 tokens, 100% SHA match):**
- `w2b-base`: **19,436 ms (79.90 tok/s)**, PP 26,529 ms, Wall 46.29 s, acc `810/1438` (56.3%)
- **`w2b-r1-q4m-i8h`** (`dflash2-q4_0-mixed.gguf` + `MIXED, HEAD_FUSE, KEPT_OPT`): **19,294 ms (80.49 tok/s, +0.73%)**, PP **26,460 ms (−69 ms)**, Wall **46.13 s**, acc **`816/1452` (56.2%)**, **−188 MiB GGUF**!
- `w2b-r1-q4m-q4h`: **19,337 ms (80.31 tok/s, +0.51%)**, Wall 46.18 s, acc `813/1452` (56.0%)
- `w2b-r1-q8-fuse`: **19,360 ms (80.22 tok/s, +0.39%)**, Wall 46.23 s, acc `820/1481` (55.4%)

**Takeaway:** **`Q4_0-mixed` backbone + Fused INT8 Private Head + Single-Quant `df_kept` (`r1_q4mix_i8h`)** is the #1 overall winner on BOTH `serve6` (**−2.80%**) and `agent5` (**+0.73%**, higher accepted tokens, −188 MiB VRAM)!

### 3.3 V6-R2 Initial Controller Diagnosis
- On `code` (19K greedy) `r2_ctrl` achieved **−17.1%** (`754→625 ms`, acc `39/49` vs `30/46`) and `r2_ctrl_cal` beat base on `short` (`−3.0%`), `code` (`−15.0%`), `code_s` (`−7.2%`), `long_s` (`−6.1%`), total `serve6` **7,558 ms (−1.0%)**.
- However, on `agent5` (T=1.0) `r2_ctrl` regressed to `75.72 tok/s` because offered guesses collapsed **41%** (`1438→850`).
- **Root causes identified in `spec_v6.hpp`:** (1) `decay=0.8` (5-round EMA) in `should_ask()` triggered a 15-round `t1_rate` veto death-spiral on noisy T=1.0 misses; (2) `DraftPolicy::cost_ms(T)` does not expire across 2K→19K→64K context jumps, comparing stale 19K `V(1)` against fresh 64K `df.ms`; (3) Platt prior `b[0]=+0.33` was fitted after `β=1.70` rather than directly on `β=1.25` emitted probabilities. Fixing all three in V6-R2 rev2.

---

## 4. Window #3 & Window #4 Qualification — Spec V6-R1 (`ff5892f6`)

### 4.1 Window #3 — Verifier Kernels Per-Flag Ablation & V6-R2 rev2 Controller

All runs verified **100% SHA-identical** to `563779dd` and `--no-draft --lookup 0` across all 8 `serve6` phases and all 9 `agent5` turns.

**`serve6` per-flag ablation (base = `7,671 ms`):**
| Config | Flags added vs `563779dd` | `serve6` TG (ms) | Δ vs base | Key phase highlights |
|---|---|---:|---:|---|
| `base` | `563779dd` prod | 7,671 | — | `code_s=733`, `rep_s=1218`, `long_s=1819` |
| `r3_mix` | `STRATA_INKLING_MIX_RMS_FUSE=1` | 7,569 | **−1.33%** | `long=903 (−14.1%)`, `rep_s=1177` |
| `r3_ballot` | `STRATA_INKLING_MOE_GROUP_BALLOT=1` | 7,594 | **−1.00%** | `long=836 (−20.5%)`, `rep_s=1116 (−8.4%)` |
| **`r3_q6_r1`** | **`STRATA_INKLING_Q6_K_COLS=1`** | **7,351** | **−4.17%** | `code_s=669`, `code_s1=1438`, `rep_s=1085` |
| `r3_q6_r2` | `STRATA_INKLING_Q6_K_COLS=2` | 7,374 | −3.87% | `code_s=639`, `code_s1=1432` |
| `r3_w8` | `STRATA_INKLING_KV_HELPERS_W8=1` | 7,783 | **+1.46% (NO-GO)** | `long_s=2029` (+210 ms) — stays OFF |
| **`r13_q4m`** | `R1(Q4_0-mixed)` + `MIX_RMS` + `BALLOT` + `Q6_K_COLS=1` | **7,297** | **−4.88%** | `code_s=646`, `rep_s=1065` |
| `r2_ctrl` (rev2) | V6-R2 rev2 controller | 7,764 | +1.21% | `agent5` 79.56 tok/s (−0.34%): offered still starved `1476→1135` |

**`agent5` HTTP (9 turns, T=1.0, 1553 tok, 100% SHA match):**
- `w3-base`: **79.83 tok/s** (TG 19,453.5 ms, Wall 46.29 s, acc `820/1476` 55.6%)
- `w3-r2-ctrl`: 79.56 tok/s (acc `679/1135` 59.8% — higher precision, still under-offered → **NO-GO** for full `Guesses` replacement; pivot to surgical zero-starvation lookup bypass in Iteration 2)
- `w3-r3-all`: **83.08 tok/s (+4.07%)** (TG 18,692.6 ms, Wall 45.67 s)
- **`w3-r13-q4m`**: **83.14 tok/s (+4.14%)** (TG 18,680.0 ms, Wall 45.54 s, acc `827/1454` 56.9%)

### 4.2 Window #4 — Full 4-GPU Stack (`R1 + R3 + MIDKV + GPU23 + ASYNC_CTX`)

Added mid-context full-attention KV helpers (`STRATA_INKLING_KV_HELPERS_MIN_POS=12288`, `STRATA_INKLING_KV_HELPERS_MIN_NEW=64`) and Dedicated GPU2/3 DFlash2 + Zero-Lag Provisional Context Overlap (`STRATA_DFLASH2_GPU23=1`, `STRATA_DFLASH2_ASYNC_CTX=1`).

| Config | `serve6` TG (ms) | Δ `serve6` | `agent5` TG (ms) | `agent5` tok/s | Δ `agent5` | `agent5` Wall (s) | `agent5` acc |
|---|---:|---:|---:|---:|---:|---:|---|
| `base` (`563779dd`) | 7,648 | — | 19,480.1 | 79.72 | — | 46.37 | 820/1454 (56.4%) |
| `r13_q6r1` | 7,230 | −5.47% | 18,656.6 | 83.24 | +4.41% | 45.47 | 826/1451 (56.9%) |
| `r13_midkv` | 7,126 | −6.83% | 18,344.6 | 84.66 | +6.19% | 45.35 | 811/1430 (56.7%) |
| `r134_gpu23` (sync ctx) | 7,508 | −1.83% | 18,737.5 | 82.88 | +3.96% | 45.69 | 824/1460 (56.4%) |
| `r134_async` (+ async ctx) | 7,528 | −1.57% | 18,598.2 | 83.50 | +4.74% | 45.55 | 816/1428 (57.1%) |
| **`r134_full` (Prod V6-R1)** | **7,114** | **−6.98%** | **18,257.5** | **85.06** | **+6.70%** | **45.37** | **826/1454 (56.8%)** |

Key architectural result: **`r134_async` (GPU2/3 + async ctx) beats GPU0-resident `r13_q6r1` (`83.50` vs `83.24 tok/s`) while freeing 1.41 GB on GPU0 and 0.26 GB on GPU1**, and combines cleanly with mid-context KV helpers (`r134_full`) for **85.06 tok/s (+6.70%)** on `agent5` and **−6.98%** on `serve6` (`code_s −12.8%`, `rep_s −20.8%`, `long_s −4.3%`).

### 4.3 Production Deployment — Spec V6-R1 (`ff5892f6`)

Three commits pushed to `0FL01/Strata:main`:
- `8e7731fa` `feat(gfx906): add mixed-precision Q4_0 DFlash2 kernels, fused private head, and single-quant kept KV`
- `4d630cb7` `perf(gfx906): add bitwise MIX_RMS fusion, wave64 ballot MoE grouping, multi-row Q6_K, and mid-ctx KV helpers`
- `ff5892f6` `feat(gfx906): add dedicated GPU2/3 DFlash2 subsystem with zero-lag provisional context overlap`

Deployed to `benchmark host` production:
- Binary: `/home/bench/strata/releases/gfx906-inkling2-tp2-specv6r1-ff5892f6-20261126/strata-poly` (`31b345b0a58accc2280cc61d6d88e360b2d1ef5a6cd143ae755f4ff2777fb46e`)
- Config: `/home/bench/strata/configs/inkling-2-mini-q4-0-dflash2-q4mixed-vision-tp2-specv6r1-20261126.json` (`7c3c5a43…`)
- Draft weights: `/home/bench/models-nvme/dflash2-inkling-2-mini/dflash2-Inkling-2-Mini-Q4_0-mixed.gguf` (`f0542b89…`)
- Rollback backup: `/home/bench/strata/compose.yaml.before-inkling2-specv6r1-20261126` (`9b1d73bf…`, `563779dd`)
- Live VRAM (`rocm-smi`): GPU0 **11.52 GB** (−1.41 GB), GPU1 **11.43 GB** (−0.26 GB), GPU2 **2.79 GB**, GPU3 **2.00 GB**. Verified `/health`, authenticated generation, and `401` without key.

---

## 5. Window #5 Post-V6-R1 Re-Profile (`rocprofv3`) & Iteration-2 Targets

Re-profiling `ff5892f6` (`w5prof`) confirmed the V6-R1 kernel wins at 19K T3:
- `moe_group_ballot`: **697 → 236 µs (2.95× faster)**
- `2_Decode_attn`: **4,622 → 3,398 µs (−26.5%)** via mid-ctx GPU2/3 helpers
- `3b_Q6K`: **1,031 → 856 µs** at T3 (**2,842 → 2,240 µs** at T8)
- `commit_prov_kv_kernel`: **3.2 µs** on critical path; Fused INT8 head: **524 → 446 µs**

Four high-leverage Iteration-2 bottlenecks surfaced:
1. **CPU `pick()` tail (`Sampler::draw_all<true>`):** ~600 ms across 9 `agent5` turns (0.37–2.79 ms/round). Logits already partition into 49 independent `kSumRun = 4096` chunks → multi-threaded AVX2 (`STRATA_POLY_MT_SAMPLE=<N>`) is 0 ULP bitwise exact.
2. **DFlash2 Q4 `planar_kernel` occupancy gap:** staging 40 B/32 weights (`int8` + `float` scale + `int32` correction = 23,040 B LDS → 2 CTAs/CU vs 3 CTAs/CU for stock INT8) leaves ~250 µs/ask on the table (`Down` 70.6 µs vs INT8 54.6 µs).
3. **Surgical zero-starvation lookup bypass (`STRATA_SPEC_V6_LK_BYPASS=1`) + `PROB_TEMP` re-sweep:** skip DFlash2 ask only when lookup already has an eligible hit, leaving `Guesses (ATONCE_V2)` untouched so offered count never starves.
4. **`1_MoE_experts` (#1 GPU verifier bucket: 5,042 µs at T3 / 6,806 µs at T4):** `inkling_gu_q4_0_window_hoist_kernel` (2,317 µs) + `inkling_down_q4_0_window_hoist_kernel` (1,915 µs) + `inkling_down_combine_kernel` (200 µs) — benchmarking R4, singleton, persistent grid, and vectorized combine in `bench/moe_v6_bench.hip`.

---

## 6. Window #6 — Iteration-2 Microbenchmarks & E2E Ablation

### 6.1 Isolated Microbenchmarks (0 ULP Bitwise Parity Verified)

**A. `dflash2_q4_tune_ab` on GPU2 (5 rotating sets, 200 calls/batch, matched ABBA):**
| Shape (FP16 scale = live prod) | Baseline (`ff5892f6`) | `Q4_TUNE` (3 CTA/CU ceiling) | Delta | Bitwise |
|---|---:|---:|---:|---|
| `GU` (`6912×2304`, M=8) | 68.27 µs | 70.97 µs | −4.0% (slower) | 552960/552960 (`0`) |
| `O` (`2304×4096`, M=8) | 49.98 µs | 51.74 µs | −3.5% (slower) | 92160/92160 (`0`) |
| `Down` (`2304×6912`, M=8) | **72.67 µs** | 88.57 µs | **−21.9% (slower)** | 92160/92160 (`0`) |
| `QKV` (`6144×2304`, M=8) | 38.06 µs | 37.10 µs | +2.6% | 245760/245760 (`0`) |

**Verdict (`Q4_TUNE`):** **NO-GO.** Despite raising the compiled occupancy ceiling `2→3 CTAs/CU` and dropping VGPR `116→47` on `Down`, compact `i16` sum staging + uncached 8th-position reads added ALU/global-load pressure inside the inner K-loop, regressing `Down` by 21.9% and yielding `0.00%` E2E delta (`7,034 → 7,034 ms` on `serve6`).

**B. `moe_v6_bench` on GPU0 (all 48 visits, `ids-p2048.bin` & `ids-p18000.bin`, 0 ULP `memcmp` vs T1):**
| Width (`p2048` / `p18000`) | `stock-r2` (`MOE_Q4_HOIST`) GU / Down | `stock-r2-trim-oracle` GU / Down | `r4` GU / Down | `r4-singleton-pers240` GU / Down | `combine` stock → v4 |
|---|---|---|---|---|---|
| `T2` | **33.6 / 28.3 µs** | 33.6 / 28.3 µs | 36.0 / 32.3 µs | 39.6 / 34.8 µs | **2.68** → 3.16 µs |
| `T3` | **47.6 / 42.5 µs** | 47.5 / 42.1 µs | 50.9 / 45.3 µs | 69.2 / 70.3 µs | **2.74** → 3.19 µs |
| `T4` | **62.8 / 57.1 µs** | 62.9 / 53.9 µs | 75.1 / 64.6 µs | 87.1 / 83.6 µs | **2.78** → 3.23 µs |
| `T6` (`p18000`) | **95.0 / 107.6 µs** | 94.9 / 100.1 µs | 122.3 / 126.2 µs | 124.5 / 126.9 µs | **2.96** → 3.30 µs |
| `T8` (`p18000`) | 181.0 / **140.5 µs** | 177.5 / 127.1 µs | 152.6 / 163.1 µs | **147.3** / 160.9 µs | **3.11** → 3.36 µs |

**Verdict (`MoE R4/singleton/persistent/combine-v4`):** **NO-GO for T2–T6.** On `T2..T6` (>90% of AgentOps rounds), existing `MOE_Q4_HOIST` R2 (`6 waves/SIMD`) beats R4/singleton/persistent (`3–4 waves/SIMD`) across the board, and empty CTAs cost `<0.1–3 µs`/visit (unreachable without a D2H sync). Only rare `T8` GU benefits from R4/persistent (`1.18–1.23×`) while `T8` Down regresses.

### 6.2 Window #6 E2E `serve6` + `agent5` Ablation (`v6r2-ab-bin`, 100% SHA_OK)

| Config (on `ff5892f6` prod env) | `serve6` TG (ms) | `agent5` TG (ms) | `agent5` tok/s | Δ vs `v6r1_base` | `agent5` acc | Verdict |
|---|---:|---:|---:|---:|---|---|
| `v6r1_base` (`ff5892f6`) | 7,034 | 18,509.4 | 83.90 | — | 815/1461 (55.8%) | Baseline |
| **`mt4`** (`STRATA_POLY_MT_SAMPLE=4`) | **7,026** | **18,129.9** | **85.66** | **+2.10%** | 833/1472 (56.6%) | **GO** (9/9 turns faster) |
| **`mt8`** (`STRATA_POLY_MT_SAMPLE=8`) | 7,221 | **17,986.0** | **86.34** | **+2.91%** | 831/1473 (56.4%) | **GO** (9/9 turns faster) |
| **`pt140`** (`PROB_TEMP=1.40`) | 7,117 | **18,172.6** | **85.46** | **+1.86%** | **816/1388 (58.8%)** | **GO** (+3.0 pp acc, zero starvation) |
| `lk_bypass` (`STRATA_SPEC_V6_LK_BYPASS=1`) | 7,808 (+11.0%) | 18,830.3 | 82.47 | −1.70% | 712/1256 (56.7%) | **NO-GO** (forfeits DFlash2 continuations) |
| `q4_tune` (`STRATA_DFLASH2_Q4_TUNE=1`) | 7,034 | 18,343.6 | 84.66 | +0.90% | 830/1471 (56.4%) | **NO-GO** (ABBA Down −21.9%) |

---

## 7. Window #7 Same-Window ABBA Qualification & Production Deployment — Spec V6-R2 (`b93c7f4a`)

Extracted the clean `STRATA_POLY_MT_SAMPLE`-only patch (`v6r2-mt-sample-only.patch`, 0 ULP bit-exact on `500/500` random 200,058-logit rows + `18/18` edge cases, 207.7→65.1 µs/row on 4 threads) and ran a paired same-window ABBA head-to-head comparing original **Spec V5-R3 (`563779dd`)**, **Spec V6-R1 (`ff5892f6`)**, and **Spec V6-R2 (`b93c7f4a`)**:

### 7.1 `agent5` HTTP Same-Window ABBA (9 turns, T=1.0, 1553 tok, **100% SHA_OK** on all 11 runs)

| Run | TG (ms) | tok/s | PP (ms) | Wall (s) | acc / offered (%) | Δ tok/s vs V5-R3 |
|---|---:|---:|---:|---:|---|---:|
| `w7-v5r3` (`563779dd`, starting prod) | 19,416.8 | 79.98 | 26,510.8 | 46.30 | 820/1434 (57.2%) | — |
| `w7-v6r1-a` (`ff5892f6`, Pass A) | 18,315.4 | 84.79 | 26,776.6 | 45.45 | 830/1449 (57.3%) | +6.01% |
| `w7-v6r1-b` (`ff5892f6`, Pass B) | 18,340.9 | 84.67 | 26,741.7 | 45.45 | 825/1442 (57.2%) | +5.86% |
| *Mean V6-R1 (`ff5892f6`)* | *18,328.2* | *84.73* | *26,759.2* | *45.45* | *57.3%* | *+5.94%* |
| `w7-mt4-pt125` (`MT=4`, `PT=1.25`) | 18,045.0 | 86.06 | 26,771.1 | 45.17 | 835/1457 (57.3%) | +7.60% |
| `w7-mt6-pt125` (`MT=6`, `PT=1.25`) | 17,999.1 | 86.28 | 26,849.4 | 45.18 | 831/1463 (56.8%) | +7.88% |
| `w7-mt8-pt125-a` (`MT=8`, `PT=1.25`, Pass A) | 17,959.6 | 86.47 | 26,707.0 | 45.03 | 833/1458 (57.1%) | +8.11% |
| `w7-mt8-pt125-b` (`MT=8`, `PT=1.25`, Pass B) | 17,940.5 | 86.56 | 26,726.2 | 45.04 | 833/1476 (56.4%) | +8.23% |
| `w7-mt8-pt135` (`MT=8`, `PT=1.35`) | 18,286.1 | 84.93 | 26,729.7 | 45.38 | 819/1395 (58.7%) | +6.19% |
| `w7-mt4-pt140` (`MT=4`, `PT=1.40`) | 18,002.2 | 86.27 | 26,684.8 | 45.05 | 821/1383 (59.4%) | +7.86% |
| **`w7-mt8-pt140-a` (`MT=8`, `PT=1.40`, Pass A)** | **17,936.6** | **86.58** | **26,689.4** | **44.99** | **810/1376 (58.9%)** | **+8.25%** |
| **`w7-mt8-pt140-b` (`MT=8`, `PT=1.40`, Pass B)** | **17,841.1** | **87.05** | **26,723.5** | **44.93** | **818/1391 (58.8%)** | **+8.84%** |
| ***Mean V6-R2 (`b93c7f4a`, Prod)*** | ***17,888.9*** | ***86.81*** | ***26,706.5*** | ***44.96*** | ***58.9% (+1.7 pp)*** | ***+8.54%*** |

**`serve6` (same-window, 8 phases, 100% SHA match):**
- `v5r3_base` (`563779dd`): **7,488 ms**
- `v6r1_base` (`ff5892f6`): **7,114 ms (−4.99%)**
- **`v6r2_mt8_pt140` (`b93c7f4a`)**: **7,159 ms (−4.39%)** (`code` `753→645 ms −14.3%`, `long` `993→850 ms −14.4%`, `long_s` `1936→1801 ms −7.0%`).

### 7.2 Production Deployment — Spec V6-R2 (`b93c7f4a`)

Pushed to `0FL01/Strata:main` (`b93c7f4a` `perf(poly): add bitwise-exact multi-threaded AVX2 sampling pool (STRATA_POLY_MT_SAMPLE)`) and deployed manually to `benchmark host`:
- Binary: `/home/bench/strata/releases/gfx906-inkling2-tp2-specv6r2-b93c7f4a-20261126/strata-poly` (`6791ac89768bda7d6a27890873998d56490e72e3a3bbb18f1d6bdb12af374740`)
- Config: `/home/bench/strata/configs/inkling-2-mini-q4-0-dflash2-q4mixed-vision-tp2-specv6r2-20261126.json` (`c4defb34…`)
- Compose: `dd84b329…`; Rollback backup to V6-R1 (`ff5892f6`): `compose.yaml.before-inkling2-specv6r2-20261126` (`d160dcc5…`); to V5-R3 (`563779dd`): `compose.yaml.before-inkling2-specv6r1-20261126` (`9b1d73bf…`).
- Post-deploy verified: live ELF SHA exact match, `/health` OK, authenticated `T=1.0` generation `200`, unauthenticated `401`, live VRAM GPU0 `11.53 GB` (−1.40 GB), GPU1 `11.43 GB` (−0.26 GB), GPU2 `2.79 GB`, GPU3 `2.00 GB`.

---

## 8. Five-Pillar Verdict & Next Architectural Horizons

| Pillar | Outcome | Shipped in Prod (`b93c7f4a`) | Key Finding |
|---|---|---|---|
| **1. Mixed-Precision DFlash2** | **SHIPPED** (`8e7731fa`) | `dflash2-Inkling-2-Mini-Q4_0-mixed.gguf` + `MIXED`, `HEAD_FUSE`, `KEPT_OPT` | Q4_0-mixed (35 Q4_0 + 12 Q8_0 + 2 F16) + bitwise fused INT8 head beats Q8_0 in speed AND acceptance while saving 188 MiB. Further `Q4_TUNE` regressed `Down` −21.9% (NO-GO). |
| **2. Unified Adaptive Controller** | **CALIBRATED** (`PROB_TEMP=1.40`) | `STRATA_DFLASH2_PROB_TEMP=1.40` (on `ATONCE_V2`) | Replacing `Guesses` (`V6-R2`) or adding `LK_BYPASS` starved offered guesses and regressed E2E (−0.3%..−11%). Retuning `PROB_TEMP 1.25→1.40` on the faster V6 verifier lifted acc `57.2→58.9%` with zero starvation. |
| **3. Dedicated GPU2/3 DFlash2 Subsystem** | **SHIPPED** (`ff5892f6`) | `STRATA_DFLASH2_GPU23=1`, `STRATA_DFLASH2_ASYNC_CTX=1` | Zero verifier contention (`ΔV = −0.003 ms`) across full 4×4 P2P mesh. Time-disjoint sharing of GPU2/3 with mid-ctx KV helpers frees 1.40 GB on GPU0 and overlaps exact provisional context in the LM-head/D2H/sampling tail (`3.2 µs` commit). |
| **4. Async Parallel / Lagged Speculation (Saguaro/DPara)** | **QUALIFIED NO-GO** (lagged) / **SHIPPED** (zero-lag async ctx) | Zero-lag `ASYNC_CTX=1` shipped; lagged Saguaro rejected | 1-round lagged context (`SV6_LAG_ROUNDS=1`) collapsed acceptance −42.5% (`80.79→68.90 tok/s`). Stock DFlash2 strictly requires zero-lag anchor taps; lagged speculation requires an explicitly lag-trained drafter (M-DFlash/Saguaro checkpoint). |
| **5. Verifier, Attention & CPU Sampler** | **SHIPPED** (`4d630cb7`, `b93c7f4a`) | `MIX_RMS_FUSE`, `MOE_GROUP_BALLOT` (2.95×), `Q6_K_COLS=1`, `MIDKV` (≥12K), `MT_SAMPLE=8` | Together delivered the bulk of the **+8.54%** (`79.98 → 86.81 tok/s`, peak `87.05 tok/s`) gain. `KV_HELPERS_W8`, 1-CTA `control+RMS`/`router+select`, and MoE R4/persistent/combine-v4 were cleanly proven NO-GO on gfx906. |

**Next frontier beyond V6-R2 (`86.8 tok/s`):**
1. **Lagged-context trained drafter (M-DFlash / Saguaro-trained Inkling DFlash2):** Once a lag-1 trained DFlash2 checkpoint exists, GPU2/3 already hold the entire drafter subsystem and zero-contention P2P mesh — overlapping full DFlash2 drafting with the target verifier on GPU0/1 becomes a pure software flip with ~1.5–2.0 ms/round upside.
2. **Draft-aware `p2p_ar_pingpong_f32` & KV helper balance:** Smoothing GPU0↔GPU2 vs GPU1↔GPU3 finish jitter (~400 µs/round at 19K T3) and overlapping the helper packet gather with the final QKV projection.
3. **Checkpoint-resident KV helper mirror:** Avoiding the 30 ms re-seed on `restore` (preserving a small mirror tag per checkpoint slot).
