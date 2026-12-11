# Goal: next prefill / decode vectors on gfx906 - measure first, then the largest measured lever

Status: complete (P1 deployed; P2/P3/D3 left as documented candidates)
Source: user, 2026-11-19: "Твоя задача продолжить поиск векторов, где можно выжать ещё оптимизаций для prefill или
decode, действуй по протоколу, жду план"
Last updated: 2026-11-19

## Objective
Find and ship measured speedups for the B3 production service (release be2ec7eb): prompt read (prefill, TTFT) across
the prompt lengths it serves, and decode windows. Every change measured on fixed fixtures, divergence-checked,
released and deployed.

## Recon facts (2026-11-19, Explore x3 + run logs of r17)
Prefill (B3 be2ec7eb, HTTP, `--prefill 8192`, `prompt read` = request wall time to the first verify window):
| prompt | read | tok/s |
|---|---|---|
| 94 | 1,268-1,327 ms | 71-74 |
| 115 (first request after start) | 2,360-2,390 ms | 48-49 |
| 4,146 | 8,358-8,378 ms | 495-496 |
| 11,509 | 15,990-15,997 ms | 720 |
| 16,384 | 18,272 ms | 897 |
| 65,536 | 42,368 ms | 1,547 |
- A batched segment runs `T = min(cap, rest)` chunks; stage s+1 overlaps stage s only across chunks
  (prefill.cpp 2610-2639, 4743-4880). A prompt up to 8,192 tokens is ONE chunk: the four stages read it in series
  (4,146 tokens: ~2 s a stage). 11.5K = 8,192 + 3,317: little overlap. Only long prompts reach ~1.5K tok/s.
- `--prefill-pipe <r>` / `STRATA_PREFILL_PIPE` (prefill.cpp 2137-2160) already chooses the chunk count for a layer
  split from a per-chunk fixed cost r (tokens), by `k r + n + (S - 1)(r + C)`; `1` = equal chunks only. Never measured
  on B3 (planned 2026-11-13, not run). `tools/calibrate.py` measures r.
- Below 1,024 tokens a chunk uploads only the routed non-resident experts over PCIe; from 1,024 every non-resident
  blob of its layers (prefill.cpp 181-219, 2826-2895). `STRATA_PREFILL_CPU_SHARE` (misses to the idle CPU pool) is
  default-off for HIP / a layer split (prefill.cpp 193-225). Prompts under `--short-read 64` go through verify windows.
- gfx906 prompt attention: `qsa_prompt_attn_batch` declines (qsa_prompt_attn.cu 2263); the FP32 decode kernel runs
  in groups of 32 queries. GDN is the quad recurrence (not a chunked scan). Q4_0 experts: grouped MMQ.
- Instrumentation: `STRATA_PREFILL_TIMING=1` (per-stage wall, GPU phases, copy waits, MTP callback, PLE), `STRATA_TRACE=1`
  (segments, checkpoints, slot refills). No B3 prompt profile exists (the last one is Q4_1, 2026-11-16).
Decode (be2ec7eb, adapt4): 20.96 ms/window; fresh windows 25.4-28.3 ms (51-66% of windows), promoted 11-13.6 ms;
"chain late" 500-600 of ~2,100 (a point sample, not a duration; ~600 also at theta 0). CPU experts now 0.08-0.16
per layer-window (adapt4) - the CPU is not a decode lever. Last full kernel profile is 8357c8b8 (P1, two releases old):
HC ~5.3, GPU expert hits ~4.8, router+plan+bell ~2.5, shared expert ~2.0, GDN qkv ~1.7 ms/window over four stages.

## Dead ends (inherited; do not repeat)
Prefill: `--prefill 2048` at 64K (slower, other output), `KV_PREFETCH`, `HANDOFF_PIPE=2`, `RDNA2_SGEMM`, dense MMQ (noise),
prompt `ATTN_MERGE_V2`, `ATTN_LANECELL`, `HC_PERSIST`, `GFX906_EXP_TABLE`, `MMQ_GROUP_SORT`, `KV_HOST_DMA`, clocks above
1,350 MHz (ECC / hang). Decode: the lists in the 2026-11-17..19 goals (`--mtp-max-t 3/4`, `MTP_STAGE0`, theta != 0.1,
layer-split rebalancing, graph branches, RF sampler, HC variants, QSA V batching, wave64 sampler, ...).

## Plan
### M. Measure (one production-stopped session, ~1.5 h)
- M1 Prefill profile of be2ec7eb: fixture `pp-lengths` (distinct texts so neither the prompt cache nor the conversation
  cache reuses: ~100, 1K, 2K, 4K, 8K, 11.5K, 16K, 32K, 64K tokens; `0 reused` checked), `STRATA_PREFILL_TIMING=1
  STRATA_TRACE=1`, first request and warm. Output: per length the stage walls, overlap, expert upload / copy wait,
  MTP callback, PLE, fixed per-request cost; where the 2.4 s of the first 115-token request goes.
- M2 Decode: `STRATA_PIPELINE_TRACE` on prompts4 static (stage-0 idle before B: F0(A,1) -> L0(B,10); hit chain
  CL -> CD), `STRATA_VERIFY_PROFILE=1` per-stage kernel totals on be2ec7eb.

### P. Prefill (expected the largest lever: 1K-16K prompts read at 1/3-1/2 of the long-prompt rate)
- P1 Pipelined chunks for mid-length prompts: `--prefill-pipe 1`, then r calibrated (`tools/calibrate.py` or an r sweep
  ~500 / 1,000 / 2,000 / 4,000) on the M1 fixture. Gate: faster at 2K-16K, not slower at 64K. Chunking changes the
  output bits (not bitwise) -> tok_check + grader not worse. Ships as a new JSON config (rules), no code if it wins.
- P2 Short prompts / TTFT (94 tokens 1.3 s): by M1; arms `STRATA_PREFILL_CPU_SHARE=auto` on the split (misses to the
  idle CPU pool instead of PCIe staging), `--short-read` 64 -> 128 / 256 (verify windows vs one serial chunk), a
  first-request warm-up if M1 shows a one-time cost. Not bitwise -> grader.
- P3 Long-prompt kernels, ranked by M1 shares: Q4_0 grouped MMQ tiles on gfx906, the FP32 prompt attention (32-query
  groups of the decode kernel) at 32K+, GDN recurrence. Bitwise only (same arithmetic), kernel bench before engine.

### D. Decode
- D1 Drafter lateness, only if M2 shows stage-0 idle before B >= ~0.3 ms a window: where the hit chain is launched and
  polled (after adapt / verifier service in the loop), the draft step's own kernels (attention 301 us, head GEMV
  250 us of 1.26 ms). Bitwise.
- D2 Top kernel of the refreshed M2 profile (bitwise, as in the 2026-11-18/19 goals).
- D3 Fresh windows (half the windows, 2x the time): a trace-based estimate of a depth-3 pipeline only; implemented in
  this goal only if the estimate is >= 5% and the user agrees (large change).

Order: M1 + M2 -> P1 -> P2 -> D1 / D2 -> P3; each kept change qualified, then one release.

## Frozen Contract
- R1: B3 prompt and decode profiles of be2ec7eb recorded (M1, M2). Status: done
- R2: Each candidate measured on the same fixtures, before / after; negatives documented as dead ends. Status: done
  (r 1000 / 2000 / 5000 / 8000 vs 3000; D1 refuted by the trace)
- R3: Bitwise changes: static greedy texts identical, tok_check 26/26. Non-bitwise (chunking, CPU share, short-read):
  tok_check divergence reported, grader not worse than 9/24 on the same tasks. Status: done (T5: 25/26 token-identical
  to T0 - the 6K and 8K prompts were chunked and still identical, the 16K one differs from token 15 of 256; grader 9/24,
  the same tasks)
- R4: Release + deploy (new JSON config if flags change; compose backup), fork pushed without force. Status: done (config
  only: no code, the fork is unchanged; compose backup `deploy/prefill-pipe-20261119/compose.before.yaml`)

### Constraints
- gfx906 only; default-on only if faster; env/flag back-off. Production may be stopped during work; restore be2ec7eb
  if the goal fails. Secrets never printed; no weights touched; new JSON file for config changes.

## Lab
- `/home/bench/strata-rd/hc1-20261118/` (tg/, tok/), build `strata-rd/tg-q40-20261118`; trace server `tg/srv-tr.sh`.
- Fork branch `gfx906-pp` from main be2ec7eb (when code changes).

## Current Checkpoint
- 2026-11-19: `--prefill-pipe 3000` in production (new JSON `orcarouter-qwen38-b3-abliterated-q4_0-nvme-prod-pp3000-20261119.json`,
  binary be2ec7eb unchanged), healthy. Goal complete; candidates below.

## Work report

### M1. Prefill profile of be2ec7eb (B3 static, `tg/drive-pp.py` + `tg/drive-app.py`, r18 / r19)
Fixture `tg/pp-lengths.json` (Strata sources, a unique header per read, the same body per length: arms differ only in
their chunks). `--prefill 8192`, prompt read = request wall time:
| tokens | read (warm) | tok/s |
|---|---|---|
| 167 | 2,145-2,195 ms | 76 |
| 1,014 | 3,310-3,530 ms | 287-306 |
| 1,942 | 4,890-4,950 ms | 393-397 |
| 4,093 | 8,020-8,100 ms | 505-510 |
| 7,492 | 12,110-12,840 ms | 584-618 |
| 11,140 | 14,010-15,830 ms | 700-795 |
| 16,014 | 17,570-17,720 ms | 904-911 |
| 29,011 | 23,980-24,800 ms | 1,170-1,210 |
| 60,582 | 39,850-40,860 ms | 1,483-1,520 |
Production pattern (service log: one agent, 25K-173K histories, appends of 30-43K tokens; 5 parks in 15 requests):
appends to a 60K history (PP3) - 45 tokens 963 ms, 1,075 4.75 s (226 tok/s), 2,138 6.52 s, 3,886 9.09 s, 6,764 14.9 s
(455 tok/s), 15,011 20.1 s.
Where a read goes (STRATA_TRACE, the 1,070-token append): ONE chunk, the four stages in series (0.81 / 1.05 / 1.10 /
1.13 s), then checkpoint 48 ms, slot refill 199 ms (1,776 slots lent to the chunk's workspace; 383 ms at 4K, 668 ms at
16K), a 4-token window 48 ms; parking the PREVIOUS conversation lands on the next request (120 ms at 16K, 400-820 ms at
60K). STRATA_PREFILL_TIMING (PP7), GPU time a stage-chunk: 161 tokens ~0.41-0.46 s (hc read 26-30%, "dequant" 17-19%,
gate/up 16-17%), 1,008 tokens 0.71-0.90 s ("dequant" 17-18%, gate/up 20%, gdn 15-18%), 4,087 tokens 1.55-2.11 s (gate/up
18%, hc 13%, gdn 11-13%, qsa attn 9-14%, "dequant" 10-11%, down 11%); wait copy 1-4% (PCIe streaming is not the bound).
"dequant" on the Q4_0 MMQ path is the expert gather into the group buffers (moe_mmq gather_native_group) plus whatever
GPU idle follows its mark; the bytes alone (~3,200 x 3.3 MB a stage-chunk) are ~25-30 ms at HBM speed, so most of the
160-220 ms is not the copy - to be split before any code. `STRATA_MMQ_DIRECT` (resident experts read in place) is
CUDA-only (moe_mmq.cu tab_built).
Per-request `strata_tune.prefill_pipe` over HTTP did not reach the engine (no plan line): arms run as separate
servers with `--prefill-pipe r` in the JSON.

### M2. Decode trace (TR1, be2ec7eb static greedy prompts4, `tg/trgap.py`)
Hit chain (kind 1) launch -> B decided (CL -> CD): p50 2.6-3.1 ms, p90 3.1-3.7 ms. Stage 0 has been free for ~15 ms
(p50; p90 ~20 ms) by then: A (promoted) left stage 0 as the speculative B a window earlier, and the next B can only be
drafted after the previous verdict. "Chain late" is the depth-2 pipeline (2 windows over 4 stages), not drafter speed:
D1 (faster draft kernels) cannot pay; the lever is a deeper pipeline (D3, a large change: estimate only, user decision).

### P1. `--prefill-pipe r` (r19 PP3-PP6 one series; warm set of PP3 / PP6 = base)
| reads | base | r 1000 | r 3000 |
|---|---|---|---|
| 0-ctx 4,093 | 8.02-8.10 s | 8.10 (1,024-token chunks) | 6.94 (-14%, 2,048) |
| 0-ctx 7,492 | 12.83-12.91 | 12.11 (-6%) | 10.67 (-17%) |
| 0-ctx 11,140 | 15.83 | 14.01 (-11%) | 13.39 (-15%) |
| 0-ctx 16,014 | 17.57 | 17.72 | 15.81 (-10%) |
| 0-ctx 29,011 | 23.98 | 24.80 (+3%) | 23.17 (-3%) |
| 0-ctx 60,582 | 39.85 | 40.86 (+3%) | 39.90 (0) |
| append 3,886 @60K | 8.74-9.09 | 8.85 | 7.79 (-12%) |
| append 6,764 @60K | 14.75-14.87 | 12.03 (-19%) | 10.99 (-26%) |
| append 15,011 @60K | 20.08-20.25 | 18.85 (-6%) | 16.57 (-18%) |
| 1-2K reads, appends | - | +-3% | unchanged (not split) |

r sweep (r20, one server per r, cold set; read seconds):
| r | 4,093 | 7,492 | 11,140 | 16,014 | 29,011 | 60,582 | app 3,886 | app 6,764 | app 15,011 |
|---|---|---|---|---|---|---|---|---|---|
| base (PP3 cold) | 8.12 | 12.92 | 15.92 | 17.67 | 24.24 | 40.08 | 9.09 | 14.87 | 20.08 |
| 2000 (PP11) | 7.04 | 10.79 | 13.54 | 16.58 | 23.45 | 40.09 | - | - | - |
| 3000 (PP5 / PP10) | 7.02 / 7.04 | 10.83 / 10.80 | 13.53 / 13.49 | 15.94 / 15.95 | 23.42 / 23.38 | 40.09 / 40.10 | 7.79 / 7.81 | 10.99 / 11.34 | 16.57 / 17.17 |
| 5000 (PP8) | 7.01 | 10.36 | 12.72 | 16.44 | 24.19 | 40.12 | 8.69 | 10.96 | 17.88 |
| 8000 (PP9) | 8.12 | 10.35 | 14.35 | 17.69 | 24.25 | 40.09 | 8.69 | 14.39 | 19.71 |
Sum of the mid reads (0-ctx 4K-32K + the three appends): base 125.7 s, r 3000 106.6 s (-15%), r 5000 108.3 s.
**r = 3000 chosen.** 1-2K reads, 64K and the 30-token append: unchanged (not split / noise). (PP11's appends were
not taken: an r21 tok run was started over it by mistake and killed within seconds.)

### M2b. Decode kernel profile of be2ec7eb (VP1, STRATA_VERIFY_PROFILE, static greedy, serialised)
Stage totals 5.52 / 7.01 / 7.03 / 8.17 ms a window (head 1.18 on the last). Summed over stages: HC norm ~5.4, GPU expert
hits ~5.0, shared+quant ~2.3, router+plan+bell ~1.6, GDN qkv gemv ~1.6, out-proj ~1.6, QSA q ~1.2, QSA attention
~1.2, head 1.2 ms - each already worked in the 2026-11-18/19 goals; no new cheap bitwise target.

### Candidates found, not taken here
- Lazy slot refill after a read (199-668 ms on TTFT): decode would start with the lent experts on the CPU (texts
  change), a large change.
- Parking the previous conversation on the next request's path (120-820 ms): only on conversation switches (5 of 15
  production requests).
- The "dequant" phase (10-19%) = expert gather + GPU idle while the host queues ring copies; pointer-table MMQ
  (`STRATA_MMQ_DIRECT`) is CUDA-only - a gfx906 port would be bitwise but needs the MMQ pointer-table kernels on HIP.
- Depth-3 decode pipeline (M2): stage 0 idles ~15 ms a window for the verdict.

### P1 qualification and deploy
adapt4 (production mode, r22 PPA1 base / PPA2 r 3000): 4,093 8.13 -> 7.02 s (-14%), 7,492 12.94 -> 10.78 (-17%), 11,140
15.92 -> 13.51 (-15%), 16,014 17.68 -> 15.94 (-10%), 29,011 24.24 -> 23.37 (-4%), 60,582 40.13 -> 40.06; appends at 60K:
3,886 9.70 -> 7.82 (-19%), 6,764 14.45 -> 11.33 (-22%), 15,011 20.08 -> 17.16 (-15%); 1-2K reads and short appends
unchanged. tok_check T5 (static, r 3000) 25/26 token-identical to T0, grader 9/24 the same tasks.
Deploy: new JSON = the production JSON + `--prefill-pipe 3000` (nothing else differs), compose `--config` switched,
backup `deploy/prefill-pipe-20261119/compose.before.yaml`; `stratactl start` healthy, engine SHA b140ce70; an authorized
4K-token request (first after start) read in 7.63 s with the plan line "4092 tokens in 2048-token chunks over 4 stages".
Rollback: `./stratactl rollback deploy/prefill-pipe-20261119/compose.before.yaml`.

## Result
| change | status | gain | texts |
|---|---|---|---|
| `--prefill-pipe 3000` (config) | in production | 4-16K reads -10..-17%, appends at 60K -15..-22%, 32K -4% | tok 25/26, grader same |
| `--prefill-pipe` 1000 / 2000 / 5000 / 8000 | rejected | worse than 3000 on the mid reads (8000: no split at 4K/16K) | - |
| D1 faster drafter kernels | rejected by the trace | chain takes 2.6-3.1 ms; stage 0 waits ~15 ms for the verdict | - |

Dead ends added: per-request `strata_tune.prefill_pipe` over HTTP (does not reach the engine), r != 3000, D1.
