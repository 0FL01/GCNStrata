# Goal: shorter verdict path on gfx906 - round-free sampled pick, faster drafter chain, fewer lost speculations

Status: complete
Source: user, 2026-11-19: "Продолжить: A sampled pick without serial rounds (167 us on every fresh window in sampled
mode); Reducing speculative-window rollbacks (800-1000 of ~2000 windows; the drafter is also late in 26-29%).
Действуй по протоколу."
Last updated: 2026-11-19

## Objective
Raise production decode TG (B3, release aa866a8b, sampled adapt4) by shortening what every window's verdict waits for
on gfx906: the sampled pick, and the drafter chain that makes the next speculative window; bitwise where the
computation is the same, grader-checked otherwise; deploy.

## Recon facts (2026-11-19, Explore x2)
- Sampled pick (pl_finish, verify.cpp 4256-4334): after the replay the host launches `sample_tokens` on the last
  stage's stream and `cudaStreamSynchronize`s; it gates A's verdict, commit, the next draft chain and the next
  window's last-stage launch. The token depends on the ORDERED top-k list (ids and value bits, value desc / id asc,
  -inf and NaN never taken, sentinels) and the tail (top-p in FP64, temperature, Philox (seed, counter + row)). Any
  selector reproducing the list is equivalent. Split sampler: part (61 x rows, 128 threads) + merge (1 warp a row);
  measured ~6 us a top_k round in the part, ~2 us in the merge, 167 us at k 20 (head_tail_bench).
- Pipeline (generate.cpp 14583-15167): B launches on stage 0 before A's verdict on the guess "A fully accepted and
  A's bonus == B's row 0", gated by p_on >= theta 0.20 (MTP draft probabilities; debug-only override). "chain late" =
  at A's last-stage launch the drafter chain has not made B yet (B cannot start early). Fresh windows walk all four
  stages after the verdict (26-27 ms), promoted ones ~13 ms. The drafter runs on CUDA3 (the last stage's card) on its
  own stream: kind 2 (miss) chains of 7 outputs, kind 1 (hit) of 2-3.
- Texts: greedy outputs can change with window composition (CPU expert row grouping, CPU/GPU placement, adapt), so
  speculation-policy changes are not bitwise; kernel changes with the same arithmetic are (static texts identical).

## Dead ends (inherited; do not repeat)
`--mtp-max-t 3/4`, `STRATA_MTP_STAGE0` (re-tested 2026-11-19: +10-15%), theta 0.4, `--spec-min-p 0.3`,
`--suffix-draft 3`, `SPLIT_MTP_BATCH`, `KV_PREFETCH`, graph branches (`SIDE_MIXER`, `DF_BRANCH`), layer split
rebalancing, sampler part on wave64 with lane-sorted values (no gain), and the lists in the 2026-11-18/19 goals.

## Plan
1. Drafter step profile (serial, `STRATA_MTP_PROFILE`); speed up its dominant kernels bitwise (as for the verifier).
2. Round-free sampled pick: a threshold from the blocks' maxima, gather the candidates above it, exact sort; the same
   list -> the same token; parity with sampler_parity + head_tail_bench draws.
3. Speculation policy only if measured with the grader (texts change).
4. HTTP A/B (static texts identical, adapt4), tok_check, grader, release, deploy.

## Frozen Contract
- R1: Bitwise changes (parity tools, static texts identical). Status: done (merge v2: 1172 parity cases; theta: texts
  identical at 0-0.3; bin-v3 static greedy identical 4/4 to aa866a8b)
- R2: Measured gains per change; negatives documented. Status: done (merge v2 -0.6%, theta 0.1 -0.8% static; RF sampler
  and theta 0 / 0.05 / 0.3 rejected with numbers)
- R3: tok_check 26/26 identical, grader same tasks (or a non-bitwise change graded not worse). Status: done (T4 26/26,
  grader 9/24 C01,C02,C03,C07,C08,I01,I03,I04,I07 = T0)
- R4: Release + deploy, fork pushed without force. Status: done (gfx906-verdict-be2ec7eb-20261119, fork main be2ec7eb)

### Constraints
- gfx906 only; default-on only if faster (env back-off). Production may be stopped; restore aa866a8b if the goal fails.
- Secrets never printed; compose backup; no weights touched.

## Lab
- `/home/bench/strata-rd/hc1-20261118/` (tg/, tok/, kb/, mb/); build `strata-rd/tg-q40-20261118`.
- Fork branch `gfx906-verdict` from main aa866a8b.

## Current Checkpoint
- 2026-11-19 (night): release gfx906-verdict-be2ec7eb-20261119 (SHA b140ce70) in production, healthy; fork main
  fast-forwarded to be2ec7eb. Goal complete; next candidates below.

## Work report

### 1. Drafter step profile (P5: serial `--pipeline-windows 0`, `STRATA_MTP_PROFILE=1`, review-ctx ~11.5K, release aa866a8b)
One draft step 1.26 ms: attention 0.40, head gemv 0.25, q+norm-rope 0.07, hnorm+fc_hidden 0.07, experts 0.09, three HC
reads ~0.045 each, argmax+prob 0.04, select 0.024, embed 0.033, gate+o_proj 0.047, router 0.04. A hit chain makes 2-3
outputs, a miss chain 7.

### 2. Decode-sized QSA merges on attn_merge_v2_kernel - fork d6abfc67, `STRATA_GFX906_MERGE_V2_DECODE` (default on)
`STRATA_ATTN_MERGE_V2` (bounded by the width, loads batched, the same fmaf's in the same chunk order) was rejected on
Nov 14 for the PROMPT (slower there); decode-sized calls (n_q <= 8: verify QSA rows, the drafter's dense window) now
take it. qsa_merge_daily_parity: 1172 cases bit-identical (int8 / q4_0 / k8v4); probe output bytes equal at nq 1-32.
MI50: drafter dense attention (`qsa_rows_bench --dense-win 16384`, 20K) 448 -> 301 us at T1; verifier QSA attention
(probe, 11K) nq1 89.3 -> 81.4 us, nq2 92.0 -> 84.6. Engine (bin-v1 dff36ee6), same series: static S25 21.16 / 20.62 /
20.86 / 20.29 vs release S26 21.25 / 20.76 / 20.92 / 20.48 ms (-0.6%), texts identical 4/4; adapt4 A16 21.17 vs A17
21.33 (-0.7%). "chain late" 565 vs 577: the counter also counts gated candidates (recon), not drafter latency alone.

### 3. Round-free sampled pick - fork 2f555a48, `STRATA_GFX906_SAMPLER_RF` (default on)
50-bit distinct key `ord(value + 0.0f) << 18 | (2^18 - 1 - id)` = the selection order; the first k = the k largest keys:
radix select (5 x 10 bits, cooperative digit search) + a 64-lane bitonic sort, in the part (each block's list with the
value's own bits) and the merge (the union's first k, then the same `sampled_tail_warp`). head_tail_bench: 0 of 2,560
drawn tokens differ (adversarial rows: tied tops, NaN, few / fewer-than-k candidates, +-0, dense ties, +inf; top_k
1/5/20/64/off, top_p, min_p, temperatures, with and without penalties); `sampler_parity --selftest` OK with it on
and off. T1 171.7 -> 62.2 us, T2 177.8 -> 67.0 us a call. Review (general-purpose) of d6abfc67 + 2f555a48: no kernel
defects; two bench defects fixed (e2761d84).

Engine (bin-v2 1c49b93f), B3 static SAMPLED (adapt 0, fixed seed: deterministic, so the texts must match): RF vs split
texts **identical 4/4** in both pairs, but ABBA windows RF 22.32 / 22.23 / 22.20 / 22.12 and 22.34 / 22.26 / 22.19 /
22.14 vs split 22.39 / 22.02 / 22.16 / 21.97 and 22.32 / 22.06 / 22.19 / 21.83 ms (RF +0.5%); pipeline counters equal;
adapt4 A18 21.14 vs A19 21.17. **No engine gain -> reverted** (c361e940): the 110 us kernel saving does not show (the
split kernels read the logits the head just wrote; RF's radix passes are barrier-bound beside the drafter on CUDA3).

### 4. Speculation gate theta (`STRATA_PIPELINE_DEBUG=1 STRATA_PIPELINE_THETA`), bin-v2 (merge v2 + RF), B3, one series
ms/window from the `strata pipeline:` lines (4 prompts; texts vs S25, static greedy):
| theta | static greedy | avg | on the path / rolled back / below gate (review-ctx) | texts | adapt4 sampled | avg |
|---|---|---|---|---|---|---|
| 0.3 (S31) | 21.40 / 20.86 / 21.06 / 20.65 | 20.99 | 913 / 501 / 499 | identical 4/4 | - | - |
| 0.2 default (S32, A21) | 20.90 / 20.84 / 20.81 / 20.50 | 20.76 | 963 / 672 / 282 | identical 4/4 | 20.98 / 21.11 / 21.66 / 21.13 | 21.22 |
| 0.1 (S33, A20) | 20.81 / 20.63 / 20.63 / 20.28 | 20.59 (-0.8%) | 998 / 813 / 109 | identical 4/4 | 20.69 / 20.82 / 21.29 / 20.96 | 20.94 (-1.3%) |
| 0.05 (S35) | 20.76 / 20.66 / 20.55 / 20.31 | 20.57 | 1000 / 830 / 90 | identical 4/4 | - | - |
| 0.0 (S34, A22) | 20.95 / 20.55 / 20.65 / 20.23 | 20.60 | 1012 / 909 / 0 | identical 4/4 | 20.66 / 20.62 / 21.15 / 20.70 | 20.78 |
The gate only decides whether B starts early (the drafts are the same), so the texts stay identical; a rolled-back B
costs less than the 13 ms a promoted one saves, down to theta ~0.1 (static flat below it). Rollbacks are therefore
not worth reducing by gating: gating MORE (0.3) is slower. Fork be2ec7eb: gfx906 default theta 0.1,
`STRATA_GFX906_PIPELINE_THETA` (no debug switch needed) overrides; 0 vs 0.1 in adapt4 re-measured on bin-v3 (r17).

### 5. Qualification of bin-v3 = fork be2ec7eb (merge v2 decode + theta 0.1), `tg/r17.sh`, one series
| run | binary | ms/window (code-py / explain-en / review-ctx / edit-file) | avg | texts |
|---|---|---|---|---|
| S36 static greedy | v3 | 20.84 / 20.56 / 20.65 / 20.27 | 20.58 (-1.2%) | identical 4/4 to S25 and S37 |
| S37 static greedy | aa866a8b | 21.00 / 20.86 / 20.90 / 20.53 | 20.82 | - |
| A23 adapt4 | v3 (0.1) | 20.75 / 20.87 / 21.15 / 20.68 | 20.86 | - |
| A24 adapt4 | v3, `STRATA_GFX906_PIPELINE_THETA=0` | 20.75 / 21.17 / 21.84 / 21.26 | 21.26 | - |
| A25 adapt4 | aa866a8b | 20.72 / 21.17 / 21.74 / 21.24 | 21.22 | - |
| A26 adapt4 | v3, theta 0 | 20.91 / 20.79 / 20.93 / 21.15 | 20.95 | - |
| A27 adapt4 | v3 (0.1) | 20.78 / 20.85 / 21.51 / 21.12 | 21.07 | - |
adapt4: v3 20.96 (two runs) vs aa866a8b 21.22 (-1.2%); theta 0 21.10 (its r16 lead, A22 20.78, did not repeat:
adapt4 run-to-run noise is ~0.3 ms) -> 0.1 kept. tok_check T4 26/26 token-identical to T0; grader 9/24, the same tasks.
Release: clean checkout be2ec7eb in the lab build, SHA b140ce70 = bin-v3; deployed (RUNBOOK "Деплой verdict").

## Result
| change | status | gain | texts |
|---|---|---|---|
| QSA decode merges on merge v2 (`STRATA_GFX906_MERGE_V2_DECODE`) | in production | -0.6% window | bitwise |
| speculation gate theta 0.1 (`STRATA_GFX906_PIPELINE_THETA`) | in production | -0.8% static, ~-0.6% adapt4 | identical |
| round-free sampled pick (radix select) | reverted | kernel 172 -> 62 us, engine +0.5% | identical |
| theta 0.3 / 0.05 / 0 | rejected | +1.1% / 0 / 0 vs 0.1 | identical |
Release total vs aa866a8b: -1.2% window static and adapt4.

Dead ends added: round-free sampler (the pick is not on the critical path the kernel time suggests); theta above 0.2
(gating rollbacks costs more than the rollbacks); theta below 0.1 (flat).

## Next candidates (not started)
- Drafter lateness: with theta 0 (no gating) "chain late" is still ~600 of ~2000 windows (~30%), so it is the drafter,
  not the gate. The counter is a point sample at A's last-stage launch, not a duration; measure the stage-0 idle
  before B first (`STRATA_PIPELINE_TRACE`: F0(A, 1) -> L0(B, 10) and CL -> CD per hit chain) before changing anything.
