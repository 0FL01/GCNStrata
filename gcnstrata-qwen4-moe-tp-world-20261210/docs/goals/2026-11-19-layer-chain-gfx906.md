# Goal: shorter per-layer decode chain on gfx906 (router top-10, small kernels, node count), bitwise

Status: complete
Source: user, 2026-11-18: "Продолжить: Down по-прежнему 41 блок на токен ... Тот же приём — счётчики вместо границ ядер —
можно попробовать на других цепочках мелких запусков в слое, если профиль покажет там простои" + "работай по такому же
протоколу" (RECON with subagents, goal log, commits/pushes, dead ends documented, divergence tests, production stop
allowed, new release deployed at the end).
Last updated: 2026-11-19

## Objective
Raise decode TG of production (B3 config, release 8357c8b8) by shortening the serial per-layer chain on gfx906 with
outputs bitwise equal to the current kernels; deploy as a new qualified release.

## Recon facts (2026-11-19, release 8357c8b8)
- Window profile P1 (`STRATA_VERIFY_PROFILE=1`, B3 static greedy, lab `hc1-20261118/tg/runs/P1-hc1-prof.log`; profile
  mode serializes the shared expert onto the main stream), ms/window summed over the 4 stages: HC ~5.3, VRAM hits ~4.8,
  **router+plan+bell ~2.5 (~52 us per layer)**, shared+quant ~2.0 (side stream in production), GDN qkv ~1.7, **GDN ab
  ~0.7 (~18 us per layer, a 48 x 64 grid for 96 x 2560 BF16)**, z ~1.1, out-proj ~1.2, head 1.5 (last stage).
- `router_chain_bench` (graph of 48 layers, cold, production env): empty node 1.8 us; router GEMV (bf16 rows kernel,
  128 x 256) 14.0 us; **top-10 (`native_router.cu` `route`, one 32-lane warp) 13.9 us**; doorbell 4.2 us; chain 31.7 us
  (T1), 30.1 (T2). Without `STRATA_MMVF_ROWS=1` the GEMV is 57 us (bench env only; production sets it).
- Kernel chain (Explore): ~30 kernels per GDN layer, ~44 per QSA layer, ~1400-1900 per window, plus 4 shared-stream
  event ops per layer; an empty graph node costs 1.8 us.
- `route` ISA: 10 serial rounds of 16-value scan + 5 butterfly steps of two `ds_bpermute` each, 223 basic blocks (the
  `values[expert / 32] = -INF` per-lane index); no scratch.
- The selection (top-10 by value desc, index asc on ties) is order-independent; only the softmax denominator and the
  selected-weight sum have a fixed 32-lane XOR tree.

## Dead ends (inherited; do not repeat)
See `2026-11-18-hc-one-kernel-gfx906.md` and `2026-11-18-q4-0-tg-gfx906.md` (HC variants, row counts for small
Q5_0/Q8_0/Q6_K matrices, layer split, mtp-max-t 3, rocprof kernel trace hangs the engine).
- Router-chain values: no prior gfx906 work on the top-10 kernel found (git log, goals).
- Found in this goal (measured, rejected): see the work report's "Rejected" table.

## Plan
1. Top-10: a gfx906 `route` with the same softmax/weight arithmetic and a faster selection (DPP / swizzle argmax on a
   packed key, no per-lane dynamic index); parity on random + adversarial logits (ties, NaN, -inf) bitwise vs the old
   kernel; bench in `router_chain_bench`.
2. Router GEMV + top-10 (+ doorbell publish) in one launch (last-block counter), bitwise.
3. GDN `ab`: measure in isolation; fold it into a neighbouring launch (conv, as the existing `FUSE_CONVAB` body) or
   overlap it, bitwise.
4. Further node merges where the profile shows tiny kernels, each measured.
5. HTTP A/B (static texts identical, adapt4 window), tok_check 26/26, grader; release + deploy.

## Frozen Contract
- R1: Each change bitwise equal (parity tool / fused selftest, engine greedy texts identical). Status: verified
- R2: Measured per-layer gain for each kept change; negatives documented. Status: verified
- R3: HTTP A/B on B3: static greedy texts identical 4/4, adapt4 window not worse. Status: verified
- R4: tok_check 26/26 identical, grader same tasks. Status: verified
- R5: Release + deploy (compose backup, healthy, authorized request), fork pushed without force. Status: verified

### Constraints
- gfx906 only; new paths default-on only if measured faster and bitwise (env back-off).
- Production may be stopped for tests; restart on the last good release if the goal fails.
- Secrets never printed; compose backup before edit; no weights touched; `/mnt/data-hdd` unused.

## Lab
- `/home/bench/strata-rd/hc1-20261118/` (tg/, tok/, kb/), build in `strata-rd/tg-q40-20261118/{src,build}`.
- Fork branch `gfx906-layer-chain` from main 8357c8b8.

## Current Checkpoint
- **DONE 2026-11-19.** Production runs release `gfx906-layer-chain-1812c74d-20261119` (fork `main` 1812c74d, SHA
  b0f07758..., clean-checkout build = tested bin-e5), B3 config unchanged; compose 7c342e6d..., backup
  `deploy/layer-chain-20261119/compose.before.yaml` (13013e1a...).

## Result
| Check | release 8357c8b8 | release 1812c74d |
|---|---|---|
| Router chain per layer (`router_chain_bench`, graph of 48, production variant) | 31.7 / 27.0 us (T1, sep. / always-publish) | 24.0 us (T1), 21.5 (T2) |
| QSA wide top-k, T2 (`qsa_topk_parity`) | 70.7 / 61.1 / 64.6 us at 4K / 11K / 20K | 20.2 / 27.1 / 36.9 us |
| B3 HTTP static greedy (S13 vs S11/S14): ms/window avg | 22.23 | 21.29 (-4.2%), texts identical 4/4 |
| B3 HTTP adapt4 sampled (A6 vs A5): ms/window avg / server TG avg | 22.96 / 60.5 | 22.00 (-4.2%) / 64.2 |
| tok_check 26 fixtures to 64K | ref (= 2445f174 tokens) | token-identical 26/26; grader 9/24 = 9/24 same tasks |
| fixture TG C05 / 64K / 64K / 16K (vs 8357c8b8 run T1) | 88.4 / 75.0 / 85.2 / 74.2 | 91.0 / 77.7 / 87.5 / 78.1 tok/s |
| PP 64K | 1544-1568 tok/s | 1547-1568 tok/s |
| production smoke | 1200 tokens 67.1 tok/s | healthy, 1200 tokens 72.0 tok/s |

Discovery: the small single-block kernels on the serial router -> bell -> plan path (the 512 x 10 top-10 at ~190
instructions per selection round in one warp) cost 3-4x more in the window than in isolation; a wave per token with a
DPP selection gave +4.6-5.0% TG alone. On gfx906 graph branches (`SIDE_MIXER`, `DF_BRANCH`) cost ~12%; with
`--pipeline-windows 2` only the slowest stage (stage 3: 12 layers + the 1.5 ms head) sets the window.

Next candidates (not started): the head (Q6_K 248320 x 2560, ~470 GB/s, sub-dword loads; on the bottleneck stage);
`--layer-split` rebalancing (stage totals 5.5 / 6.9 / 6.9 / 8.4 ms; changes CPU/GPU expert placement, so texts differ:
needs the grader); QSA attention V accumulation (42 us of ~85 per QSA layer, not improved by load batching).

## Work report

### 1. Router top-10 (R1, R2) - fork 36673482, `STRATA_GFX906_ROUTE_V2` (default on; =0 old kernel), bitwise
The old `route` is one 32-lane warp: ~190 instructions per selection round (16-value scan, 5 butterfly steps of two
`ds_bpermute`, a per-lane dynamic index), 10 rounds. Microbench (`hc1-20261118/mb/route_mb.hip`, graph of 48 launches):
empty 1.7 us, load only 1.7, softmax only 3.3, old 13.5; DPP selection on a 64-bit key in the same warp 11.2 (the scan
and marking dominate); **one 64-lane wave per token** (both halves run the same softmax, 8 values per lane, row max of
the value then row min of the expert via DPP + readlane) **7.7 us**. Engine kernels in `router_chain_bench` (prod env):
top-10 13.86 -> 8.19 us, router chain (GEMV + top-10 + doorbell) 31.7 -> 26.1 us per layer; parity vs the reference
kernel 0 of 81920 ids/weights for n_tok 1, 2, 3, 8 on adversarial logits (wide, integer ties, all equal, -inf, NaN,
underflow, a tied top group across lanes).

HTTP B3 static greedy (same harness, bin-e3 = 8357c8b8 + route v2, `568901ae`): **texts identical 4/4** to the release;
server TG 66.0 / 66.4 / 69.7 / 69.3 -> **69.2 / 69.7 / 72.8 / 72.5 (+4.6..5.0%)**, ms/window ~22.4 -> 21.66 / 21.16 /
21.49 / 21.04. (3-4x the isolated saving: the top-10 sits on every stage's serial router -> bell -> plan path.)

### 2. Router chain in one launch (R1, R2) - fork afbf25ef, `STRATA_GFX906_ROUTER_CHAIN` (default on), bitwise
`router_chain_fused`: the T1/T2 router rows GEMV (body shared with `bf16_f32_mmvf_rows_kernel`), then the last block
(fenced counter in word 48 of the per-instance HC sync words) runs the v2 top-10 and the doorbell publish; production
publishes always (`--pipeline-windows 2` -> `set_always_publish`), so every block copies its slice of x before the GEMV
(one block copying x was as slow as the separate chain). Review (general-purpose): 2 findings fixed (include order
broke the gfx906 build; the bench's shape loop overran T-sized buffers). `router_chain_bench` parity: logits, ids,
weights, published x / ids / weights and the ring bitwise for T1/T2, both publish variants, all/none resident.
Per layer (graph of 48): production variant 27.0 -> 24.0 us (T1), 26.0 -> 21.5 (T2).

### 3. gdn_ab with n at compile time - fork 8ae31cda, `STRATA_GFX906_GDN_AB_FIXED` (default on), bitwise
`ab_mb`: T1 9.6 -> 9.4 us, T2 14.7 -> 10.9 us, outputs bitwise.

### Engine A/B (bin-e4 a52d47e0 = 8ae31cda's code) - B3, harness as before
| Run | ms/window | server TG | texts |
|---|---|---|---|
| S7 release 8357c8b8, static | (S2 earlier: 22.64 / 22.04 / 22.41 / 22.00) | 66.0 / 66.4 / 69.7 / 69.3 | ref |
| S3 route v2 only (bin-e3), static | 21.66 / 21.16 / 21.49 / 21.04 | 69.2 / 69.7 / 72.8 / 72.5 | identical |
| S8 e4 all on, static | 21.69 / 21.29 / 21.56 / 21.22 | 69.2 / 69.2 / 72.5 / 71.9 | identical |
| S9 e4, chain + ab fixed off, static (run right after S8) | 21.97 / 21.63 / 21.85 / 21.47 | 68.3 / 68.2 / 71.6 / 71.0 | identical |
| S10 e4 + `STRATA_SH_STREAM=0` | 21.77 / 21.15 / 21.64 / 21.09 | 68.9 / 69.7 / 72.3 / 72.3 | identical |
| A6 release, adapt4 sampled | 22.79 / 22.62 / 23.22 / 23.19 (avg 22.96) | 59.6 / 59.9 / 60.9 / 61.7 | - |
| A5 e4, adapt4 sampled | 21.77 / 21.92 / 22.50 / 21.81 (avg 22.00, -4.2%) | 65.4 / 62.1 / 62.9 / 66.2 | - |

Notes: series-to-series drift ~1.5% (S3 and S9 are the same functions); adjacent S8 vs S9: chain + ab -1.3..-1.6%.
`STRATA_SH_STREAM=0` (shared expert inline) is neutral: the shared expert runs while the GPU waits for the host plan.

### 4. QSA (profile P2 of bin-e4, `qsa_rows_bench`, Explore recon)
Profile P2 (stage 1): router+plan+bell 0.53 -> 0.31 ms (GDN) / 0.16 -> 0.09 (QSA), ab 0.20 -> 0.16 vs P1. Per QSA layer
(`qsa_rows_bench`, T1, no graph): attention (cap 2051) 68-85 us at 1K-40K, top-k 5.6 / 42.7 / 65.3 / 68.3 / 58.0 us at
1K / 4K / 11K / 20K / 40K, scores 6-35 us. Scores and top-k work is bounded by the live length (device steps); the
guarded FIT17 dispatch captures a register arm (24,577-69,631 cells) and a wide arm (the rest).

**Wide top-k: cooperative digit search at every length** - fork 1812c74d, `STRATA_GFX906_TOPK_WIDE_SCAN` (now default
on; =0 the serial search). The wide arm walked the 256 histogram bins in one thread on each of the 4 radix passes; the
existing cooperative search (prefix scan from the top, same integer condition, exact for nonnegative bins) was gated to
69,632-262,144 cells. `qsa_topk_parity` (dispatched vs reference, T2): identical ids for continuous, 64-level and equal
scores; 4K 70.7 -> 20.2 us, 11K 61.1 -> 27.1, 20K 64.6 -> 36.9, 100K 166.7 -> 117.1; `--gfx906-guarded` graph parity
(changing lengths across both boundaries) PASS.

Attention breakdown (lab-only stop points in `attn_chunk_body`, `gfx906_qsa_query_swizzle_probe` nq 1, 11K, no graph):
q / page staging 16.4 us (incl. launch), scores +21.7, softmax +2.1, **V accumulation +42.0** (loads alone +35, FMAs
alone +18.5), merge kernel +18.9.

### 5. Qualification and release (R3-R5)
B3 static greedy, one series, ABBA-like order S11 e5 / S12 e5 scan off / S13 release / S14 e5: windows S11 21.61 / 21.21 /
21.45 / 20.89, S14 21.65 / 21.18 / 21.33 / 20.89, S13 22.47 / 22.11 / 22.34 / 22.01 ms; texts identical in all runs.
S12 (scan off) 21.44 / 20.84 / 21.30 / 20.78: within run spread; the window profile (review-ctx only, P3 / P4) shows
scores+topk 0.19 / 0.27 / 0.35 / 0.27 -> 0.12 / 0.17 / 0.23 / 0.18 ms per stage and the serialized window 23.56 -> 22.87
ms; with two windows in flight only the slowest stage's three QSA layers count (~0.1 ms). tok_check T2 (bin-e5): 26/26
identical to T0, grader 9/24 same tasks. Review (general-purpose) of route v2, gdn_ab, top-k scan: no defects. RC from a
clean checkout of 1812c74d: SHA = bin-e5. Deployed; fork `main` fast-forwarded 8357c8b8 -> 1812c74d.

### Rejected (measured)
| Idea | Result |
|---|---|
| Router GEMV with compile-time n_in (unrolled pair loop) | bitwise (hashes equal) but T1 13.9 -> 13.7 us, T2 12.3 -> 17.0: reverted |
| `STRATA_SIDE_MIXER=1` (GDN gates / QSA indexer on a graph branch; bitwise, texts identical) | window 24.7-25.7 ms, TG 58-63 (-12%): graph branches cost more than they overlap on gfx906 |
| `STRATA_SIDE_MIXER=2` (+ gate projection / QSA queries branch) | window 24.4-25.3 ms, TG 59-62 |
| `STRATA_DF_BRANCH=1` (a/b and z beside qkv on graph branches; texts identical) | window 24.7-25.6 ms, TG 59-62 (-12%) |
| `STRATA_SH_STREAM=0` | neutral (not a change) |
| QSA attention V loop: 8 cells' V loaded before their FMAs (branchy loads) | bitwise (output bytes equal) but slower: nq1 89.3 -> 97.9 us, nq2 91.9 -> 99.0 |
| same, unconditional loads (masked cells read row 0) + float4 probability reads | bitwise; nq1 1K 74.6 -> 61.6 once, then 74.4 -> 73.0 / 89.8 -> 92.2 (11K); nq2-4 slower (69 vs 47 VGPRs): reverted |
| Faster QSA attention by more parallelism (smaller chunks / cells split over threads) | not tried: changes the online-softmax merge / summation order (not bitwise) |
