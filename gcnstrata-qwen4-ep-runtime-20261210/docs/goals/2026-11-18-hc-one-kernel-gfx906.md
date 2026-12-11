# Goal: the HC read as one bitwise kernel on gfx906 (norm + down + up, in-kernel dependencies)

Status: complete
Source: user, 2026-11-18: "Приступай к данной реализации: слить нормализацию HC с down-проекцией ... RECON, саб агенты;
действия логировать в цель, коммит/пуш при изменениях в main/master; документировать dead ends; Long Horizon; остановка
прода разрешена".
Last updated: 2026-11-18

## Objective
Raise decode TG of the production B1 deployment (release 2445f174, adapt4) by removing HC-read kernel boundaries on
gfx906, with outputs bitwise equal to the current staged read; deploy as a new qualified release.

## Recon facts (2026-11-18, fork main 2445f174)
- Decode HC read on gfx906 = 3 launches: `gr_norm_split_fast_kernel` (T x 4 blocks), `gr_down_staged_kernel<T,true>`
  (41 blocks x 8 rows, 6.7 MB BF16), `gr_up_fast_kernel` (160 blocks, 6.5 MB BF16), 96 reads per window
  (`fused_gr.cu:1236-1360`). Cold bench T1 51 us (norm 8.5, down 24, up 24.5, stamps included), T2 ~61 us.
- Down runs 41 blocks on 60 CUs: 19 CUs idle while 6.7 MB stream at ~280 GB/s; up starts only after the boundary.
- `xn_scratch` is per Verifier / Drafter instance; drafter and verifier HC reads can overlap on one card on different
  streams -> sync words must be per instance, not per device (`verify.cpp:815`, `mtp.cpp:403`).
- `q8_mixed` (QFUSE) is off by default on gfx906; `fused_gr_check` picks the variant per card bitwise vs plain.

## Dead ends (do not repeat)
| Tried | Result | Source |
|---|---|---|
| `STRATA_GR_V3` (norm folded into a stream-split down, 164 blocks, rs in up prologue) | not bitwise; T1 50.3 -> 46.7 us but T2 60.8 -> 69.5: rejected | goal 2026-11-14:193 |
| `STRATA_GR_SPLIT` (K-split down + finish) | ~+3%/window but not bitwise: opt-in, rejected | goal 2026-11-14:60 |
| `STRATA_HC_PERSIST` | wave32-only implementation (stub on gfx906), never ran on MI50; not bitwise | fused_gr.cu:2595, 2890 |
| `STRATA_HC_Q8` | noise, lossy | goal 2026-11-17:35 |
| HC down register-tile prefetch 2-8 ahead | T1 24.0 -> 23.7 us, slower T3-5 | goal 2026-11-17:80 |
| HC down 128/64-thread blocks | bitwise, slower (23.8 -> 26.4 / 32.8 us) | goal 2026-11-18 (Q4_0 TG) |
| `STRATA_GR_UP_EXACT` | component wins, no model gain | fork 25d77567 |
| `STRATA_GR_NORM_FAST` | already default on gfx906 (12.3 -> 8.6 us) | fused_gr.cu:1171 |

## Plan
1. `gr_one_kernel<T>` (gfx906, T 1-4): blocks [0, 41) = down rows (blocks < 4T first run the norm item (token, stream)
   with the exact `gr_norm_split_fast` body), blocks [41, 201) = up columns (`gr_up_fast` body). Dependencies through
   per-instance sync words (atomic counters, release/acquire fences, last up block resets them); every dependency
   points to a lower block index (in-order dispatch -> no deadlock even when not all blocks are resident). Up blocks
   load their weights and epilogue inputs before waiting, so the up weight stream overlaps the down projection.
   Opt-in variant `STRATA_HC_SPLIT=3`; checked bitwise in `fused_gr_check` (T 1-8, pending write on/off).
   A norm-only fusion (down+norm, separate up) as the intermediate measurement point.
2. Measure `fused_gr_bench` cold/warm T1-T4 vs staged; then the HTTP harness (static greedy texts identical, adapt4 TG).
3. If faster: default on gfx906 (env back-off), release, deploy; fork main + parent docs pushed.

## Frozen Contract
- R1: Bitwise one-kernel HC read (fused_gr_check passes, gr_parity, bench check). Status: verified
- R2: Measured HC read gain (bench T1/T2) or documented negative result. Status: verified (T1 -23%, T2 -15%)
- R3: HTTP window A/B: static greedy texts identical 4/4; adapt4 TG not worse. Status: verified (default-on build too)
- R4: tok_check 26/26 token-identical, grader same tasks as the release (B3: 9/24). Status: verified
- R5: Release + deploy (compose backup, healthy, authorized request), fork pushed without force. Status: verified

### Constraints
- gfx906 only; default-on only if measured faster and bitwise; `STRATA_HC_SPLIT=2` returns to staged.
- Production may be stopped for tests; restore release 2445f174 if the goal fails.
- Secrets never printed; compose backup before edit; no weights touched; `/mnt/data-hdd` unused.

## Lab
- `/home/bench/strata-rd/tg-q40-20261118/` (src, build, tg/ harness), new work under `hc1/`.
- Fork branch `gfx906-hc-one-kernel` from main 2445f174.

## Current Checkpoint
- **DONE 2026-11-18.** Production runs release `gfx906-hc-one-8357c8b8-20261118` (fork `main` 8357c8b8, SHA a014bf5a...,
  clean-checkout build = tested bin-e2) with the unchanged B3 config; compose 13013e1a..., backup
  `deploy/hc-one-20261118/compose.before.yaml` (488e52c3...). Rollback: `./stratactl rollback <that backup>` or
  `STRATA_HC_SPLIT=2` in a new JSON.

## Result
| Check | release 2445f174 | release 8357c8b8 |
|---|---|---|
| HC read, fused_gr_bench cold T1 / T2 / T3 / T4 | 51.2 / 62.5 / 72.4 / 83.6 us | 39.6 / 53.0 / 66.8 / 83.9 us |
| B3 HTTP static greedy: ms/window avg / server TG avg | 22.79 / 66.6 | 22.27 (-2.3%) / 68.1, texts identical 4/4 |
| B3 HTTP adapt4 sampled: ms/window avg | 23.98 | 22.62 (-5.7%) |
| tok_check 26 fixtures to 64K (greedy) | ref | token-identical 26/26; grader 9/24 = 9/24, same tasks |
| fixture TG 64K / 16K (identical tokens) | 82.0 / 71.6 tok/s | 85.2 / 74.2 tok/s |
| PP 64K | 1544-1568 tok/s | 1546-1568 tok/s |
| production smoke | - | healthy, authorized 1200 tokens 67.1 tok/s |

Discovery: on gfx906 the HC read was bound by kernel boundaries plus occupancy, not by the norm (fusing the norm alone
saves 1 us). One grid with in-kernel counters lets the up blocks stream w_up while the down projection runs, but only
when the kernel fits 3 waves/SIMD; per-token T=1-shaped blocks keep that register budget at every T with bitwise sums.

## Work report

Note: since 2026-11-18 production runs the B3 model (`orcarouter-qwen38-b3-abliterated-q4_0-nvme-prod.json`, same
release 2445f174; another session's change); the B1 shards are gone, so the HTTP A/B uses the B3 config. HC geometry
and BF16 HC are the same.

### 1. One-kernel read (R1, R2) - `fused_gr_bench 300|500 1 4 16` cold (16 weight sets), `STRATA_BENCH_HC_CHECK=1`
Bodies of the three staged kernels refactored into `norm_split_fast_body` / `down_staged_body` / `up_fast_body`
(the staged kernels call them); `gr_one_kernel` runs them in one grid, kernel boundaries replaced by counters in
per-instance sync words (Verifier / Drafter arena, `fused_gr_read_multi(..., hc_sync)`). ISA checked: acquire =
`glc` poll + `buffer_wbinvl1_vol`, release = fence + barrier + atomic.

| Step (read us, events, cold) | T1 | T2 | T3 | T4 | Bitwise |
|---|---|---|---|---|---|
| staged (production) | 51.2 | 62.3 | 72.4 | 84.1 | ref |
| norm folded into down (`=3`), up separate | 50.3 | 61.1 | 71.8 | 83.2 | yes |
| one kernel, T-token blocks, 119 VGPRs (2 waves/SIMD, 120 resident blocks of 201) | 45.7 | 59.8 | 70.3 | 89.7 | yes |
| same, `__launch_bounds__(256, 3)` (3 waves, 81 VGPRs at T1; T>=2 spills) | **38.8** | 63.2 | 86.1 | 124.4 | yes |
| one kernel, per-token T=1-shaped blocks (41 T down + 160 T up), 3 waves | **39.7** | **55.1** | 71.1 | 84.1 | yes |
| same, up blocks carry all T tokens (`STRATA_HC_ONE_UPT=0`, spills) | 39.8 | 59.4 | 71.9 | 95.9 | yes |

Finding: the norm itself is nearly free (fusing it alone: -1 us); the read is bound by **occupancy**: the up weight
stream only overlaps the down projection when the up blocks are resident beside the down blocks, i.e. the kernel must
fit 3 waves/SIMD (84 VGPRs). Per-token blocks keep the single-token register shape at every T (a token's outputs do
not depend on the window's other tokens, so the sums are the same).

Rejected in this step (measured): register pinning of the BF16 unpack / `sched_barrier` per chunk (bitwise, but more
spills: T1 49.0, T2 79.9 us); 4 waves/SIMD (64 VGPRs: spills, T1 70.1 us); T-token up blocks (above).
Review (general-purpose, static): no defects; caveat: the no-deadlock argument relies on in-order workgroup dispatch.

Column-major up blocks (fork 8357c8b8, default; `STRATA_HC_ONE_UCOL=0` token-major): the token groups of one up
column block are neighbours, so later tokens read w_up from L2: T1 39.6, **T2 53.0**, T3 66.8, T4 83.9 us (bitwise).

### 2. Engine A/B on B3 (R3) - lab `hc1-20261118/tg`, harness as before (4 prompts x 3000 tokens, seed 12345)
Binaries: release 2445f174 (`04088337`) vs bin-e1 (fork 90edfcc0, `STRATA_HC_SPLIT=4`, token-major up).

| Run | ms/window (code-py / explain-en / review-ctx / edit-file) | server TG tok/s | texts |
|---|---|---|---|
| S0 release, static greedy | 23.09 / 22.60 / 22.91 / 22.54 | 65.0 / 65.2 / 68.3 / 67.7 | ref |
| S1 one-kernel, static greedy | 22.59 / 22.28 / 22.48 / 22.20 (-1.4..-2.2%) | 66.4 / 66.2 / 69.6 / 68.7 | **identical 4/4** |
| A0 release, adapt4 sampled | 23.26 / 23.74 / 24.71 / 24.20 (avg 23.98) | 62.8 / 56.4 / 55.2 / 59.1 | - |
| A1 one-kernel, adapt4 sampled | 22.69 / 23.02 / 23.59 / 22.43 (avg 22.93, -4.4%) | 61.2 / 59.1 / 60.4 / 66.5 | (sampled) |

Default-on release build bin-e2 (8357c8b8, column-major up, no env): S2 static greedy texts identical 4/4 to S0,
22.64 / 22.04 / 22.41 / 22.00 ms (avg -2.3%), server TG 66.3 / 66.9 / 69.8 / 69.3; A2 adapt4 22.37 / 22.50 / 23.22 /
22.38 ms (avg 22.62, -5.7% vs A0), hit rate 99.2-99.5%.

### 3. Quality / divergence (R4) - lab `hc1-20261118/tok` (tok_check, 26 fixtures incl. 64K / 16K, greedy, adapt 0)
T0 release 2445f174 vs T1 bin-e2: **26/26 token sequences identical**; frozen grader 9/24 vs 9/24 (C5 M0 I4, same
passing tasks C01-03, C07-08, I01, I03, I04, I07). Same draft acceptance, so the TG difference is the kernel:
C05 85.2 -> 88.4, 64K 82.0 -> 85.2, 16K 71.6 -> 74.2 tok/s; PP unchanged.

### 4. Release and deploy (R5)
RC built from a clean checkout of 8357c8b8 in the lab: SHA a014bf5a... = bin-e2. Compose binary line changed, config
unchanged; `stratactl start` healthy, authenticated smoke passed, unauthenticated rejected; all 4 cards log the
one-kernel read; authorized 1200-token request 67.1 tok/s (sampled). Fork `main` fast-forwarded 2445f174 -> 8357c8b8.

Next candidates (not started): the T>=3 reads gain nothing (rare with `--mtp-max-t 2`); the down projection is still
41 blocks per token (latency-bound tile loop); the same boundary-to-counter pattern for other per-layer kernel
chains (attention / GDN small launches) if a profile shows launch gaps.

Same window counts and tokens/window in S0/S1 (identical texts), so the static gain is the kernel alone: ~0.4 ms of
a ~22.7 ms window, ~96 reads x 4-5 us. Expert cache hit rate unchanged (static 92-95%, adapt 99.0-99.6%).
