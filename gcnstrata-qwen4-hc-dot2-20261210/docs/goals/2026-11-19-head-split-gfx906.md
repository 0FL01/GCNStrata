# Goal: the last stage on gfx906 - faster head (Q6_K matvec, greedy, sampler) and the layer split question

Status: complete
Source: user, 2026-11-19: "Приступай к данному шагу, действовать аналогично по протоколу: Speed up the Q6_K head
matvec (~470 GB/s now); Rebalance layers across stages with --layer-split (changes texts, needs the grader). Long
Horizon, прод можно остановить."
Last updated: 2026-11-19

## Objective
Raise production decode TG (B3 config, release 1812c74d) by making the head faster on gfx906 with bitwise-equal
outputs, and settle whether a different `--layer-split` helps (texts change: grader required); deploy the result.

## Recon facts (2026-11-19)
- Pipelining (Explore, generate.cpp 14804-15159): two verifier windows in flight per stage stream; the steady interval
  is bounded below by BOTH the slowest stage and half the stage sum (profile stage totals 5.5 / 6.9 / 6.9 / 8.4 ms,
  sum ~27.7 -> half ~13.9 > slowest 8.4). So every stage's time counts through the sum; moving layers does not shrink
  the sum. `--layer-split auto` minimizes the SUM of modelled layer times + an expert-miss penalty (the 36.3 ms it
  prints is a serial score); the head has no time term. Nov 18 explicit `12,25,38`: static -2.1% with different text,
  adapt4 25.52 -> 25.66 ms (no gain).
- Head (Explore, verify.cpp 2171-2279): final HC read, q8_1, Q6_K 248320 x 2560 matvec (`wave_launch<Q6KTraits,4>`,
  15,520 x 256), greedy `sampler_greedy_kernel` (T x 1024, recorded even for sampled requests), nonfinite guard
  (16,T) x 256; a sampled request is picked after the replay by `sample_tokens` split top-k (61 x T part + merge).
  Q6_K weights 521,472,000 B, rows contiguous (2100 B), alternate blocks 2-byte aligned. MTP draft head (58,963 rows)
  on the same card, own stream.
- Measured (MI50): head matvec 1.079 / 1.451 ms at 1 / 2 cols (b6_mmvq_bench); a plain 16-byte read of the 521 MB
  takes 0.615 ms (843 GB/s, mb/q6head.hip); each extra column costs ~0.37 ms -> the kernel is half compute.
  `head_tail_bench` (new): greedy 74 / 82 us (T1/T2), nonfinite 18 us, sampled split 167-178 us per call (direct
  launches; a captured call falls to the one-block sampler: 2.1 ms).

## Dead ends (inherited; do not repeat)
`STRATA_Q6_PACKED` (2x slower, not bitwise on gfx906), Q6_K head R4 at 3 / 5-8 cols, layer split 12,25,38 (above),
graph branches (`SIDE_MIXER`, `DF_BRANCH`: -12%), and the lists in 2026-11-19-layer-chain / 2026-11-18 goals.

## Plan
1. Q6_K head: same integers, fewer instructions / loads (bitwise); bench + engine A/B.
2. Greedy pick: multi-block argmax on gfx906 (the same token).
3. Sampled pick (split top-k): shorter serial chains, the same candidate list and draw.
4. Layer split: one adapt4 A/B of a rebalanced split; grader only if it is faster.
5. Qualification (static texts identical, tok_check, grader), release, deploy.

## Frozen Contract
- R1: Bitwise head changes (bench parity, engine greedy texts identical). Status: verified
- R2: Measured gains per change; negatives documented. Status: verified
- R3: Layer split measured (adapt4) and decided. Status: verified (keep auto)
- R4: tok_check 26/26, grader same tasks. Status: verified
- R5: Release + deploy, fork pushed without force. Status: verified

### Constraints
- gfx906 only; new paths default-on only if faster and bitwise (env back-off); non-bitwise only with the grader.
- Production may be stopped; restore release 1812c74d if the goal fails. Secrets never printed; compose backup.

## Lab
- `/home/bench/strata-rd/hc1-20261118/` (tg/, tok/, kb/, mb/), build in `strata-rd/tg-q40-20261118`.
- Fork branch `gfx906-head` from main 1812c74d.

## Current Checkpoint
- **DONE 2026-11-19.** Production runs release `gfx906-head-aa866a8b-20261119` (fork `main` aa866a8b, SHA b5d2e675...,
  clean-checkout build = tested bin-h2), B3 config unchanged (`--layer-split auto`); compose 5a6a64cc..., backup
  `deploy/head-20261119/compose.before.yaml` (7c342e6d...).

## Result
| Check | release 1812c74d | release aa866a8b |
|---|---|---|
| Q6_K head 248320 x 2560, 1 / 2 cols (b6_mmvq_bench) | 1.079 / 1.451 ms | 0.911 / 1.279 ms (bitwise) |
| MTP draft head, 1 col | 0.263 ms | 0.227 ms |
| greedy pick + nonfinite guard, T1 / T2 (head_tail_bench) | 91.7 / 95.0 us | 12.6 / 13.3 us (same token, same row mask) |
| B3 HTTP static greedy, adjacent S22 / S23 / S24: ms/window avg | 21.23 | 20.91 (-1.5%), texts identical 4/4 twice |
| B3 HTTP adapt4 sampled (A14 vs A15): ms/window avg / server TG avg | 21.81 / 64.5 | 21.35 (-2.1%) / 66.0 |
| tok_check 26 fixtures to 64K | ref | token-identical 26/26; grader 9/24 = 9/24 same tasks |
| fixture TG C05 / 64K / 64K / 16K (vs 1812c74d run T2) | 91.0 / 77.7 / 87.5 / 78.1 | 92.0 / 78.6 / 88.7 / 79.5 tok/s |
| production smoke | 1200 tokens 72.0 tok/s | healthy, 1200 tokens 78.9 tok/s (sampled; acceptance varies) |

Findings: (1) the Q6_K head on gfx906 was half compute - a byte-wise saturating subtract that never saturates and
paired u16 loads; the same integers in fewer instructions give -16% (T1) / -12% (T2), bitwise. (2) the window is a mix
of fresh windows that pay the whole stage SUM (51-63%, 26-27 ms) and speculative ones (~13 ms): rebalancing layers
does not change the sum and measured within noise (11,24,37: -0.4%; 9,22,35: +1.0%), so `--layer-split auto` stays.
(3) the drafter on the first card (`STRATA_MTP_STAGE0=1`) is 10-15% slower (re-test; production config pins it to 0).

Next candidates (not started): a round-free sampled pick (radix select of the k-th key; the split sampler is ~6 us a
top_k round, 167 us at k 20, on every fresh sampled window); the speculative success rate (rolled back 783-997 of
~2000 windows, "chain late" 26-29%); the remaining head at 2 cols (compute-bound, 1.28 ms).

## Work report

### 1. Q6_K head: the same integers in fewer instructions - fork a603c96b, `STRATA_GFX906_Q6_HEAD_X` (default on)
- `q6_q8_dot_impl`'s `vsubss4(vil | vih, 0x20202020)` (a byte-wise saturating subtract: ~a dozen instructions on
  gfx906) never saturates - every byte is 0..63 - so `dp4a(b - 32, u) == dp4a(b, u) - 32 * dp4a(0x01010101, u)`
  exactly; the Sum-u term is shared by the wave's rows. Then the same float operations.
- `ql` / `qh` as one (2-byte-aligned) dword load each: the same int as `load_int_b2`'s two u16 loads.
mb/q6head.hip (MI50, verbatim copy of the wave kernel): exact dot alone 1.070 -> 0.956 ms (1 col R4), +dword 0.940;
best R per width: 1 col R2 0.907, 2 cols R4 1.252, 3 cols R2 1.703, 4 cols R2 2.049; 0 outputs differ everywhere.
Engine kernels (`b6_mmvq_bench --q6-head-x`, bitwise at 1-8 cols): head 1.079 -> 0.911 ms (1 col), 1.451 -> 1.279 (2),
1.99 -> 1.75 (3), 2.24 -> 2.09 (4); 5-8 cols keep the old path (not faster); MTP draft head 0.263 -> 0.227 (1 col).

### 2. Greedy pick on many blocks - fork 6bbf8205, `STRATA_GFX906_ARGMAX_ROWS` (default on)
The CUDA `argmax_rows` (61 blocks a row, last-block merge) built for gfx906 too: its down-shuffles reduce each 32-lane
half of a wave64 as the one-block kernel's do, and the pick is order-free. `head_tail_bench`: 0 of 64 adversarial
rows differ (tied maxima, NaN, -inf, +-0, all equal); T1 73.9 -> 11.3 us, T2 81.8 -> 11.8. Verifier head and
drafter greedy both take it (their arenas already carve the scratch).

### 3. The nonfinite guard on the greedy pick's reads - fork f3a569ca, `STRATA_GFX906_ARGMAX_NF` (default on)
`argmax_rows_nf`: every block also tests the exponent bits of its slice; the last block writes the row's answer to
flag word 0 and zeroes words 1-15 (the host tests "any word of the row"). head_tail_bench: row masks and picks equal
on adversarial rows; greedy + guard 91.7 us (one-block + guard) -> 29.1 (argmax_rows + guard) -> 12.6 us (T1), 13.3
(T2).

### Engine A/B of bin-h1 (c897ae44 = a603c96b + 6bbf8205: Q6_K head X + argmax_rows), B3, same series
| Run | ms/window | server TG | texts |
|---|---|---|---|
| S15 / S17 h1 static greedy | 21.22 / 20.56 / 20.88 / 20.25 and 21.11 / 20.66 / 20.79 / 20.33 (avg 20.73) | 70.7 / 71.7 / 74.9 / 75.3 | identical 4/4 both |
| S16 release 1812c74d static | 21.41 / 20.94 / 21.10 / 20.64 (avg 21.02) | - | ref |
| A7 h1 adapt4 | 21.28 / 20.97 / 22.03 / 21.38 (avg 21.42, -1.7%) | 66.1 / 66.3 / 63.2 / 65.4 | - |
| A8 release adapt4 | 21.54 / 21.45 / 22.46 / 21.73 (avg 21.80) | 64.3 / 63.9 / 60.3 / 65.5 | - |

### 4. Layer split (R3) - bin-h1, adapt4, the same series
| Split | ms/window | avg | server TG |
|---|---|---|---|
| auto = 10,23,36 (A10) | 21.03 / 21.14 / 21.70 / 21.15 | 21.26 | 68.2 / 63.8 / 64.9 / 68.5 |
| 11,24,37 - one layer off stage 3 (A9) | 21.04 / 21.07 / 21.33 / 21.25 | 21.17 (-0.4%) | 67.7 / 63.4 / 68.0 / 67.9 |
| 9,22,35 - one layer onto stage 3 (A11) | 21.48 / 21.31 / 21.92 / 21.15 | 21.47 (+1.0%) | 64.0 / 62.6 / 64.6 / 70.2 |
Decision: keep `auto`. Within the noise of sampled runs, and a split changes CPU/GPU expert placement (texts differ),
so it would need the grader for no measurable gain. Why (pipeline counters): a fresh window traverses all four
stages (26.3 ms sampled / 27.0 ms greedy, 51-63% of windows), a speculative one 12.6-13.2 ms; moving a layer does not
change the stage SUM, which is what a fresh window pays. Every microsecond in any stage (the head included) counts.

### Rejected (measured, continued)
| Idea | Result |
|---|---|
| Sampler split part kernel on wave64 (lane-sorted 16 values, 64-bit DPP max per round) | drawn tokens identical (2,560 draws, adversarial rows, with / without penalties) but T1 176 -> 152 us, T2 178 -> 204 us: reverted. The cost is linear in top_k (~6 us a round part, ~2 us merge at k 1..64): serial rounds, not the scan; a fix would need a round-free selection (radix select of the k-th key) |
| Layer split 11,24,37 / 9,22,35 | -0.4% / +1.0% (noise), texts differ: not adopted |
| `STRATA_MTP_STAGE0=1` (drafter on the first card), re-test | static +10%, adapt4 +15% slower, texts differ |

### 5. Re-test of `STRATA_MTP_STAGE0=1` (a listed dead end; re-tested because the old evidence was one Q2 run within
noise and "chain late" is now 26-29% of windows). Note: the production config sets `"STRATA_MTP_STAGE0": "0"` in its
`env`, which overrides a container variable (the first attempt S18 silently kept the drafter on CUDA3). With a config
variant (`tg/b3-*-mtp0.json`), bin-h1: static S20 23.40 / 23.22 / 23.17 / 23.28 ms vs S21 21.31 / 20.79 / 21.00 / 20.47
(+10%), fresh windows 32.5 vs 27 ms, and the texts differ (other drafts -> other verify windows); adapt4 A12 24.6 vs A13
21.4 ms (+15%). Dead end confirmed; not adopted.

Review (general-purpose) of a603c96b / 6bbf8205 / f3a569ca: (1) `aligned(1)` inside a cast is ignored by clang ->
the int reads at odd 210-byte blocks were UB (and a `STRATA_WERROR` build break): now a typedef'd 2-byte-aligned int
(the same single `global_load_dword` on gfx906, outputs unchanged); (2) head_tail_bench scratch for T > 8; (3) b6
bench switches (`--q6-head-r` kept X in arm B; `--q6-head-x` under `STRATA_MMVQ_WAVE=0`). Fixed in aa866a8b; b6 parity
and head_tail_bench parity re-run: bitwise, timings unchanged.

### Rejected (measured)
| Idea | Result |
|---|---|
| Q6_K head with the wave's 4 rows staged in LDS by 16-byte loads (1 wave per block) | bitwise, 2x slower (1.05 -> 2.10 ms) |
| Q6KTraitsX at 4 cols R4 / 5-8 cols | slower (register pressure): those widths keep the old kernel |
