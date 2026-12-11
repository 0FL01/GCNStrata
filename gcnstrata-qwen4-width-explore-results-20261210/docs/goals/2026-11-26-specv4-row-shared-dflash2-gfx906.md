# Speculative Execution V4 — row-shared verification, native DFlash2, controller (Inkling 2 Mini, 4×16 GiB gfx906)

Status: **R1 row-shared verifier `9ad07d5e` and R2 native DFlash2 `56d2bdb6` deployed**, 2026-11-26. Source: user request of 2026-11-26 ("Native DFlash2, Row-Shared Verification & Speculative Execution V4"). Baseline: production `159abe3` (width-invariant verifier, ELF `73d0d783…`). New production: `9ad07d5e`, ELF `fe5137ab…`, JSON `…-tp2-row-shared-20261126.json`; [runbook row](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/docs/RUNBOOK.md).

Artifacts: [`artifacts/specv4-20261126/`](https://github.com/0FL01/strata-mi50-lain/tree/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv4-20261126) — [external recon refresh](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv4-20261126/recon-external-v4.md), [expert-overlap tool](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv4-20261126/tools/b3_overlap.py) and [result](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv4-20261126/logs/b3-overlap.txt), [MoE kernel bench](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv4-20261126/bench/moe_bench.hip), [patches](https://github.com/0FL01/strata-mi50-lain/tree/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv4-20261126/patches). DFlash2 weights and converter: [`artifacts/specv4-dflash2-gguf/`](https://github.com/0FL01/strata-mi50-lain/tree/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv4-dflash2-gguf).

Scope rules unchanged: one stream; Q4_0 target, Q8 KV, 256K; no change to target GGUF, sampling formula or clocks; `gpu.lock` + serial maintenance windows; production restored after each window; no customer prompts in artifacts.

## 1. R1 — row-shared verifier (released)

### 1.1 What a window's routed experts share (B3, measured)

Probe ELF `159abe3` + a rank-0 dump of the GPU route ids (`SV4_IDS`), serial T1 decoding of 384 tokens of the 19,127-token code fixture at 2,048 and 18,000. T8 windows produce the same ids as serial decoding (width invariance). Distinct experts per window, averaged over all 48 visits and all start positions ([log](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv4-20261126/logs/b3-overlap.txt)):

| T | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| distinct / picks, 2K | 0.80 | 0.70 | 0.62 | 0.57 | 0.53 | 0.50 | **0.47** |
| same, 18K | 0.82 | 0.72 | 0.65 | 0.60 | 0.56 | 0.53 | 0.50 |
| independent random top-8 of 128 | 0.97 | 0.94 | 0.91 | 0.88 | 0.86 | 0.83 | 0.81 |

Adjacent tokens share 2.9–3.2 of 8 experts (random: 0.5). The loop core's visits 7–17 overlap most (0.28–0.45 at T8), the prelude and coda least (0.52–0.64).

### 1.2 Kernel iterations (one MI50, real window ids, production kernels copied as the bitwise reference)

Bench [`moe_bench.hip`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv4-20261126/bench/moe_bench.hip): 4 physical layers × 128 experts of the real TP2 shapes (gate/up 2304→1152 Q4_0, down 576→2304 Q4_0), 48 visits a round, ids of the 2K code tape. Every variant is checked word-for-word against the copies of `inkling_gu_q4_0_r4`, `mmvq_slots_kernel<2>` and `inkling_down_sum_kernel`; all variants below matched bitwise.

| Iteration | Hypothesis | Result (µs per visit, T8 unless noted) | Reflection |
|---|---|---|---|
| 0 reference | — | GU 233 (410 GB/s of the picks' bytes), down 176; T1 GU 27.4, down 27.7 | matches the engine trace (233 / 175 µs) |
| 1 grouped, weights once per distinct expert | bytes bound | GU 212, down 178 (with partial plane + combine) | **no gain** with half the weight bytes: not byte bound |
| 1 engine, same kernels | — | T8 51.9 → 55.1 ms (slower) | the in-CTA grouping prologue and fewer, fatter CTAs |
| ISA check | 18-byte Q4_0 blocks force 2-byte loads | the compiler already merges them into unaligned `global_load_dwordx2` | rejected |
| PMC (`rocprofv3`) | | reference: `MemUnitBusy` 90–95%, `VALUBusy` 34–55%; T1 GU only 65% / 34% | the vector memory pipe is saturated by **activation re-reads**: 20 B of Q8_1 per apply vs 10 B of weight, every weight row re-reads every column's activation through L1/L2 |
| 2 activations in LDS once per CTA | activation traffic bound | per pick + LDS: GU 159; grouped + LDS (static 20.7 KB LDS) 220–298 | per pick wins; grouped CTAs ran at 1.5 waves/SIMD |
| 3 grouped, dynamic LDS = T columns, 16 warps × 2 rows | occupancy | **GU 116** (T4 67, T2 47) ; down grouped + LDS **115** | grouped now pays from T3 |
| 4 roofline + x hoisted into registers | | int4 stream of the same bytes 61 µs (GU) / 33 µs (down), 750–795 GB/s; x in registers no better | remaining gap is latency/ILP, not LDS |

T1 is latency bound, not traffic bound: GU 27.4 µs against a 17 µs roofline for its 11.9 MB, and every restructure tried (unrolled k loop, 8 rows a warp, LDS) was equal or slower. Down at T1 gains with LDS activations (27.7 → 22.7 µs).

### 1.3 What shipped (`9ad07d5e`, three opt-in flags)

- `STRATA_INKLING_MOE_GROUPED=1`: a distinct-expert table per visit from the GPU route ids; T2 gate/up per pick with LDS activations, T3–T8 one CTA column per distinct expert; down per distinct expert into `[8n][2304]` partials plus a combine in `inkling_down_sum`'s order; T1 down with LDS activations.
- `STRATA_GEMV_ROWS_SHARED=1`: the FP32 router GEMV (136 calls a round, 0.69 → 2.78 ms from T1 to T8) reads each weight float4 once for all window rows.
- `STRATA_MMVQ_WAVE_LDS=1`: dense multi-column MMVQ with LDS activations (small effect: −0.1 to −0.6 ms).

Every row's arithmetic is the one-token kernels' (same lane-to-k map, `Split::apply(Split::load())` = `Fmt::dot`, same `warp_sum`, same pick order into `fo`).

### 1.4 Qualification

Probe (untraced, serial T1 against fixed windows, same restored prefix; flags off → on):

| Context | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2K, `159abe3` flags (ms) | 14.34 | 20.52 | 25.75 | 32.33 | 35.36 | 40.20 | 45.34 | 51.42 |
| 2K, + MoE grouped | 14.18 | 20.37 | 24.17 | 29.52 | 31.52 | 35.31 | 39.11 | 44.05 |
| 2K, + all three | 14.11 | 20.57 | 24.16 | **26.56** | 30.73 | 34.19 | 37.88 | **42.31** |
| 18K, off → MoE grouped | 15.28 → 15.01 | 22.22 → 21.93 | | 35.01 → 32.33 | | | | 56.24 → 48.73 |
| 64K (KV helpers), MoE grouped → all three | 17.80 → 17.82 | 26.84 → 27.06 | | 40.20 → 37.18 | | | | 65.33 → 63.47 |
| 64K, `159abe3` (V3 B0) | 17.96 | 26.48 | | 42.32 | | | | 74.62 |

Marginal verify row at 2K: 0.37 → 0.29 of T1 ((T8 − T1)/7 = 4.03 ms).

Parity: every row of T1–T8 bitwise equal to serial T1, and committed K/V rows equal, at 2K, 18K and 65,528 (KV helpers), with all rows kept and with mixed partial `keep()`.

E2E (release ELF `fe5137ab`, built from the commit; production ELF `73d0d783`): production with speculation, candidate with speculation, candidate `--no-draft --lookup 0` and production `--no-draft --lookup 0` emitted **identical token streams** in every phase: greedy 2K/64, 19K code/64, 64K/256, sampled 19K code (T=0.8), repeated text (T=0.6) and 64K (T=0.7). Wall (single observations, the clock policy picks different widths): 19K code 934 → 903 ms, repeated text sampled 1419 → 1308 ms, 64K/256 greedy 2801 → 2604 ms, 64K sampled 1480 → 1392 ms; serial `--no-draft` 960 → 945 ms (code).

Deployment: pushed `159abe3..9ad07d5e` to `0FL01/Strata:main`; release dir `releases/gfx906-inkling2-tp2-row-shared-9ad07d5e-20261126/`, JSON `…-tp2-row-shared-20261126.json` (`90e992d4…`; only the three flags and `exe` changed), compose `1efa2e2b…`, backup `compose.yaml.before-inkling2-row-shared-20261126` (`edaad310…`). Live ELF `fe5137ab…`, health, authenticated completion, 401, the seven invariance/row-sharing flags in the process environment.

## 2. Native DFlash2 (in progress)

Weights: HF `incoai/Inkling-2-Mini-DFlash2` @`4f9088ea` (`model.safetensors` sha256 `217980ab…`), converted on benchmark host's CPU to `dflash2-Inkling-2-Mini-Q8_0.gguf` (621,784,192 B, `716c67a7…`; matmuls Q8_0, codebooks F16 trimmed to 200,058 rows, norms and conv bases F32) and an F16 twin (`ea47feed…`). The mask row 200056 of our Q4_0 target embedding has L2 47.94 against a median of 48.06: the quantized-mask risk from the V3 recon does not apply. A CPU numpy reference of one round exists (`ref_dflash2.py`).

### 2.1 Native implementation (`src/poly/inkling_dflash2.{hpp,cu}` + `Inkling2::df_*`)

- Loader: a `dflash` GGUF with `selector_hidden.weight` selects DFlash2 (`df_shape()`: 5 layers, 32/8 heads, FFN 6912,
  block 8, SWA 2048, top-16, rank 256, mask 200056, `target_visits [5,23,41,48]`, softcap after the correction).
  DSpark keeps its path (`ds_on()`), so `--draft-model` picks the drafter by file.
- Context: the same taps as DSpark (`ds_taps_` for visits 5/23/41, `hn_ + n_embd_` for the final norm) are
  concatenated (`gather_taps`), `fc` 9216→2304, `hidden_norm`, then per layer `k_norm(k_proj)` + NeoX RoPE (θ 1e4,
  absolute positions) and `v_proj` into half rings of 2048 positions (5 × 2048 × 1024 × 2 B × 2 = 40 MiB). Only kept
  rows are injected (`drafter_kept`), so rejected guesses never reach the rings. A prompt's rows more than 2048
  positions before its end are skipped (`request_budget`). A restored or reset state starts the drafter without
  context (`df_lo_ = df_hi_ = pos`); the rings are not part of saved states yet.
- Block: `[anchor, MASK×7]` through the target embedding and its token norm, five layers (RMSNorm → dynamic conv
  prepare → q/k/v → q_norm/k_norm + RoPE → non-causal attention over ring + block, each row within 2047 positions →
  o → conv finish into the residual; the same around SwiGLU), output norm, the target's TP2 head on rows 1..7, top-16
  per row, selector edges (`30·tanh((U + Σ P·H·Q)/30)`), greedy walk. One stream sync for all seven guesses.
- Engine: `Engine::drafter_block_` + virtual `drafter_guesses()`; `Engine::draft(i>0)` returns the host copies, and
  `guesses_at_once()` is true, so the round uses the whole window.
- Controller fix (`guesses.hpp`): for an all-at-once drafter the run is paid once (the gate decides whether to ask);
  later guesses carry no ask cost. Before the fix the per-guess ask EMA (≈7.5 ms) stopped every chain after one
  guess, T2 windows lost to T1 and the gate stopped asking (`D0`: 6/6, 1/1, 0/2, 3/3 guesses used).

### 2.2 B5 — acceptance on one greedy trajectory (probe `SV4_ACCEPT`)

Serial greedy decoding of 256 tokens from a restored prefix of the code fixture; at every position the drafter's
whole 7-token chain from the anchor is scored against the target's own next tokens. The trajectory does not depend
on the drafter (width invariance), so the arms compare drafters on identical text.

| Context | DSpark mean accepted of 7 | DFlash2 Q8_0 | DFlash2 F16 | DSpark first ask | DFlash2 ask (v1 kernels) |
|---|---:|---:|---:|---:|---:|
| 2,048 | 0.26 | **4.43** | 4.43 | 4.9 ms | 8.27 ms |
| 18,000 | 2.36 | **3.41** | | 9.0 ms | 8.27 ms |
| 65,528 | 2.81 | **4.70** | | 21.6 ms | 8.31 ms |

Per-position conditional acceptance of DFlash2 stays 0.72–0.93 to the 7th guess; DSpark's falls to 0.53 at 64K.
The selector's probability is calibrated at the top: guesses with q ≥ 0.9 were right 94–95% of the time. Q8_0 and
F16 drafters reach the same mean acceptance (4.434 vs 4.426; the accept-length histograms differ by one round):
Q8_0 costs no measurable acceptance.

### 2.3 E2E with the controller fix (outputs identical in every arm)

Candidate ELF, 4×MI50, production JSON flags; `N` no draft, `S` DSpark + lookup (production), `D` DFlash2 + lookup,
`D0` DFlash2 alone. TG wall ms (guesses used/offered):

| Phase | N | S | D | D0 |
|---|---:|---:|---:|---:|
| 2K greedy/64 | 879 | 780 (26/26) | 780 (32/33) | **710** (39/45) |
| 19K code greedy/64 | 950 | 899 (12/16) | 923 (15/28) | **841** (41/64) |
| 19K code T=0.8/96 | 1441 | 1332 | **1282** | 1341 |
| repeated text T=0.6/96 | 1372 | **1306** | 1486 | 1426 |
| 64K greedy/256 | 4464 | 2609 | **2546** | |
| 64K T=0.7/128 | 2271 | **1393** | 1437 | |

Lookup-dominated phases (repeated text, the repeated 64K source) still favour DSpark+lookup; the drafter's 7–8 ms
first ask is the cost to cut next.

### 2.4 Drafter cost iterations (probe `SV4_ASKWIN` + rocprofv3, 2K)

| Step | ask (ms) | Main components |
|---|---:|---|
| v1 kernels (engine `lin`, attention v1) | 8.27 | dense `mmvq_wave` 3.5, head Q6_K 1.66 a rank, attention 1.6, top-16 0.26 |
| repacked int8 `gemv8` (16 lanes a row, K tiles, 3 loads ahead), fused q\|k\|v and gate\|up | 6.92 | dense 1.48 |
| wave-level top-16 | 6.03 | top-16 0.14 |
| attention v3 (32 keys a CTA, half LDS, dot2, two CTAs a CU) | **5.44** (64K: 5.46) | attention 1.03 (part 0.68 + combine 0.36) |

Acceptance unchanged by every step (4.44 at 2K, 4.71 at 64K). PMC: the Q6_K head is VALU bound (VALUBusy 63%); gemv8 and
attention were latency bound (VALUBusy 20–24%, 1 CTA a CU). A register-resident attention (v2) was slower (165 VGPRs, one
wave a SIMD). Not yet measured: the parallel chunk combine (last WIP commit).

| parallel chunk combine | 5.19 | combine 0.36 → 0.09 |
| drafter-private int8 head, half on each owner, top-16 on each, 7×16 candidates over P2P (`STRATA_DFLASH2_HEAD8`) | **3.46** (18K 3.47, 64K 3.47) | head 1.66 → 0.54 a rank |

The int8 head is requantized from the target's Q6_K rows at load (amax/127 per 32 values, 8 host threads); it changes
guesses only. Acceptance with it: 4.43 / 3.42 / 4.70 (unchanged). Remaining ask: dense 2.0 ms (31 launches; latency bound),
attention 0.77, top-16 0.14, small kernels ~0.5.

### 2.5 E2E and agent sessions with the 3.5 ms ask (diagnostic build; outputs identical in every arm)

| Phase | no draft | DSpark + lookup (prod) | DFlash2 + lookup | DFlash2 alone |
|---|---:|---:|---:|---:|
| 2K greedy/64 | 881 | 783 | **585** | 573 |
| 19K code greedy/64 | 950 | 903 | **714** | 700 |
| 19K code T=0.8/96 | 1442 | 1343 | **1182** | 1203 |
| repeated text T=0.6/96 | 1372 | 1309 | **1289** | 1291 |
| 64K greedy/256 | 4464 | 2598 | **2544** | 2873 |
| 64K T=0.7/128 | 2271 | 1392 | **1333** | 2161 |

HTTP agent session (`sv4/agent2.py`: 19K cold, append 2.6K on a 19K cached prefix, detour, restore; sampled; 384/128
tokens), two runs each, identical texts in every phase: decode cold 5917/5993 → 5258/5229 ms, append 5604/5768 →
5522/5390, detour 1785/1783 → 1507/1558, restore 5608/5669 → 5400/5406. TTFT cold 17.0 → 17.3 s (+2%: the last 2048
prompt rows through `fc` and the five K/V projections).

Decision: DFlash2 **with** lookup replaces DSpark+lookup. Alone, DFlash2 loses badly on the repeated 64K source,
where long lookup matches carry the windows.

### 2.6 Release `15f2d3d6` → `56d2bdb6` and qualification

Release ELF `a4cf9f88` (from `15f2d3d6`) against production `fe5137ab` (DSpark + lookup), outputs identical in every
arm (DFlash2 + lookup, the release's own DSpark path, `--no-draft --lookup 0`): 2K greedy 780 → 585 ms, 19K code greedy
900 → 716, 19K code T=0.8 1335 → 1150, repeated text T=0.6 1304 → 1323 (+1.5%), 64K greedy/256 2609 → 2548, 64K T=0.7
1393 → 1313; the release's DSpark path equals production speed (782 / 903 / 1341 / 1306). Agent session, identical
texts: decode cold 5925 → 5227 ms, append 5618 → 5290, detour 1789 → 1497, restore 5607 → 5556.
After deployment the engine log showed the int8 packs twice: `Engine::load()` runs `load_drafter()` in both passes of
its two-pass loader. `56d2bdb6` allocates the drafter's own buffers in the second pass only (~0.6 GiB freed on GPU0);
its ELF `7e0122e5` matched `a4cf9f88` token for token in every phase. Deployed with JSON
`…-dflash2-vision-tp2-row-shared-20261126b.json` (only `exe` changed), compose `942196f8…`, backups
`compose.yaml.before-inkling2-dflash2-20261126` (→ `9ad07d5e`) and `compose.yaml.before-inkling2-dflash2-fix-20261126`.

## 3. State and next steps (2026-11-26)

- Production: `56d2bdb6` = row-shared verifier + native DFlash2 + lookup.
- Open: the drafter's context is not part of saved states (a restored state starts it without context; plan: keep
  the 2048 post-`hidden_norm` rows as F16 in the state, 9.4 MB, and rebuild K/V on restore); cold-prompt TTFT +2% from
  injecting 2048 rows (batch the five K/V projections into one MMQ); dense drafter products are latency bound (2.0 ms of
  the 3.5 ms ask: fuse more launches, more rows a CTA); trees from the selector's second-best edges now that a verify
  row costs 0.29·T1; Saguaro-style next-round drafting on GPU2/3 (the round is serial: drafting 3.5 ms + verify).
- Verifier: T8 is ~3× T1. Re-profiled on the new base (rocprofv3, rank 0, 2K, ms a round, T1 → T8; marginal a row):

  | Kernel family | T1 | T8 | a row |
  |---|---:|---:|---:|
  | routed experts (gate/up + down) | 2.60 | 10.94 | 1.19 |
  | dense MMVQ (`inkling_q40_segments` at T1, `mmvq_wave_lds` above) | 1.89 | 6.88 | 0.71 |
  | TP2 all-reduce (`p2p_ar_pingpong`) | 1.80 | 3.49 | 0.24 |
  | Q8_0 segment projections | 0.67 | 2.69 | 0.29 |
  | FP32 GEMVs (router etc., 136 calls) | 0.72 | 2.38 | 0.24 |
  | decode attention (score + value + combine) | 1.89 | 4.69 | 0.40 |
  | K/V store, conv_add, control | ~0.8 | ~3.2 | 0.34 |

  The FP32 GEMVs launch only 128 blocks a call (one an output); splitting K would change the one-token sum order,
  i.e. a new numerical contract for T1. The expert and dense families remain the largest marginal costs; their T1
  kernels are latency bound (GU 27 µs a visit vs a 17 µs read roofline).
