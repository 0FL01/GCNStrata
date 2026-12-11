# Goal: the verify head over two cards on gfx906 (P2P, bitwise)

Status: complete (deployed); DPM boot unit enabled
Source: user, 2026-11-20: "Давай `Если хочешь, возьму голову на двух картах: у неё лучше отношение выигрыша к риску.`
можешь приступай к RnD, жду результат, работать по протоколу, коммиты, пуши, прод остановить если мешает, ревью через
саб агента"
Last updated: 2026-11-21

## Objective
Cut the verify head's time on every verdict (Q6_K 248320 x 2560 on the last card: 0.911 ms at T1, 1.279 ms at T2) by
computing part of its rows on a peer card over P2P, with bitwise-identical logits (so picks, sampling and texts are
unchanged); deploy only if production-mode decode is measurably faster.

## Recon facts (2026-11-20, Explore x2 on main be2ec7eb)
- Head path (verify.cpp ~2184-2285): final HC read -> `native_quantize_q8_1` (2,880 B a column) -> `native_mmvq`
  (Q6KTraitsX wave, R4 at T2, R2 at T1/3/4) into `head_logits_[t*248320+v]` -> `argmax_rows_nf` (61 blocks a row,
  order-free pick + nonfinite flags), all inside the last stage's hipGraph (per parity verifier and T). A sampled request
  then runs `sample_tokens` (61 parts a row + merge, penalties in the parts) outside the graph on the same stream; the
  sampler and the argmax are the only production readers of the logits; no host copy. MTP uses its own (shortlist) head.
- Head weights: `NativeHead::load`, one cudaMalloc of 521,472,000 B on the last stage's card.
- Stage handoff: GPU -> mapped pinned host -> GPU copy kernels, host polls events; no P2P in the pipeline, one host
  thread drives all cards. Window B can be on any of stages 0-2 (or parked) while A runs the head; from the stage
  times (5.5 / 6.9 / 6.9 / 8.4 ms) B is usually parked after stage 2 by the time A reaches its head.
- VRAM: later cards size their expert cache after weights/head/drafter; ~650-930 MB of each card is unused at
  steady state (sysfs, 2026-11-20). Moving head rows to a peer shrinks the peer's cache budget, grows the last card's.

## Approach
Peer card P keeps a copy of rows [X, V). On each head: A publishes the q8_1 input into P's uncached inbox + flag (one
1-block kernel), computes rows [0, X) (`native_q6_k_head_rows`, same kernel/rows as the full head -> bitwise), and waits
for P's flag; P (graph launched beside A's stage-3 replay, first kernel spins on its inbox flag) copies the input into
cached memory, computes its rows locally, copies them into A's `head_logits_` (one 16-byte-store pass over PCIe) and
flags A. The argmax / sampler on A are unchanged. Window counters live in device memory (graph-safe).

## Plan
1. head_split_bench: bitwise + timing of the split vs the one-card head on real kernels, sweep X / peer / T, cached vs
   uncached logits on A (stale-L2 check with poisoned buffers).
2. If the bench saves >= ~0.3 ms a head: engine integration behind `STRATA_GFX906_HEAD_SPLIT` (off by default).
3. Engine A/B: static greedy (texts identical, ms/window), then alternating adapt4 pairs.
4. Review (subagent), release, deploy only if faster.

## Frozen Contract
- R1: Logits bitwise equal to the one-card head (bench + engine greedy texts identical). Status: verified (bench 0
  mismatches; HTTP static greedy texts identical in every arm; tok_check 26/26 to 64K)
- R2: Measured gain per change; negatives documented. Status: verified
- R3: Production default only if faster in production mode; else documented no-go. Status: verified (faster in adapt4
  in every pair; deployed via the config env)

### Constraints
- gfx906 only; new path behind an env switch, default-on only if faster and bitwise.
- Production may be stopped; restore release be2ec7eb if the goal fails. Secrets never printed; compose backup.
- P2P kernel flags in `hipDeviceMallocUncached` VRAM only (memory: gfx906-p2p-uncached); spin kernels time out.

## Lab
- Build tree `/home/bench/strata-rd/tg-q40-20261118` (src on fork branch `gfx906-head2` from main be2ec7eb).

## Current Checkpoint
- **DONE 2026-11-21.** Production runs release `gfx906-head2-5d6ae32a-20261121` (fork `main` 5d6ae32a, SHA
  6c4433c9..., = tested bin-hs5) with the new config `...-nvme-prod-pp3000-hs-20261121.json` (the 2026-11-19 config +
  env `STRATA_GFX906_HEAD_SPLIT=0,1,2`); compose 01fbc302..., backup `deploy/head2-20261121/compose.before.yaml`
  (0c1eda1e...). DPM `power_dpm_force_performance_level=high` was set by hand on all four cards, then made persistent
  via [`amd-gpu-dpm-high.service`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/ops/systemd/amd-gpu-dpm-high.service). The unit succeeded on the live host;
  no reboot test. Fork main later got 6e88429
  (a diagnostics-print fix outside production's path; the release binary stays 5d6ae32a).

## Result
| Check (B3, HTTP prompts4 4 x 3000 tokens, seed 12345) | before | after |
|---|---|---|
| head_split_bench, head + pick T1 / T2 (MI50, busy cards) | 0.90 / 1.27 ms | 0.40 / 0.64 ms (2 slots), bitwise |
| static greedy, DPM auto (r45, 3 alternating pairs) | 20.73 ms/window, 72.9 tok/s | 20.27 (-2.2%), 74.6; texts 12/12 identical |
| adapt4 sampled, DPM auto (r45, 3 pairs) | 21.04 ms/window, 66.5 tok/s | 20.90 (-0.7%), 67.1 |
| static greedy, DPM high (r47/r48) | 19.85 ms/window (auto: 20.73) | 19.34 at share 0.48 (-2.6%; -6.7% vs auto off) |
| adapt4 sampled, DPM high (r47, 2 pairs) | 20.25 ms/window (auto: 21.04) | 19.93 (-1.6%; -5.3% vs auto off) |
| tok_check 26 fixtures to 64K (bin-hs4, DPM high) | ref | 26/26 token-identical (and to T5 of be2ec7eb), no OOM |
| production smoke (sampled, 1200 tokens) | 66.2-78.9 tok/s (earlier deploys) | 92.3 / 71.0 tok/s |
| idle power per card | 20-26 W (auto) | 29-35 W (high) |

Findings: (1) the head split works only with the host launching the peers once the head input is published and only
on cards without a window in flight - this ROCm shares a card's few hardware queues between streams regardless of
priority or CU mask, so any waiting kernel parked in a peer's queue blocks or is blocked by that card's stage work;
(2) the peers and every stage pay for DPM transitions: under `auto`, MI50 drops to 860 MHz / 350 MHz HBM within ~1 ms
of idle and every pipeline stage idles between windows. Switching to `high` without changing the PowerPlay table cuts
window time by 3.8–4.3%, more than the split itself; (3) the split's rows must be loaded after the expert caches are sized,
or the peers' caches shrink and the texts change.

## Dead ends (this goal)
| Idea | Result |
|---|---|
| Peers writing their rows straight into A's cached logits | stale reads every row (A's L2) |
| A's whole logits buffer uncached | bitwise, one-card head 0.85 -> 1.69 ms |
| Peer graphs launched with A's window, spinning for the input (v1) | static +7.6% (r41): queue sharing with stage graphs |
| High-priority / CU-masked peer streams | no private hardware queue on this ROCm (qtest) |
| GPU_MAX_HW_QUEUES=16 | base +5.6% slower, split worse |
| Fixed peers (0,1 or 2) with the host launch | +-0% (r44): a fixed peer is often the other window's card |
| Peer rows loaded before the expert caches | CUDA2 hit rate 92.1 -> 88.3%, texts changed |

## Work report

### 1. head_split_bench (fork 0427cfa..2c284a3 + mode 2), MI50, random Q6_K head 248320 x 2560, graphs, 100 iters
Timed from A's publish to A's pick (argmax_rows_nf), vs the one-card head + pick; logits and picks compared bitwise
every iteration against the one-card result on 4 rotating inputs, logits poisoned before each run.
- Peers writing straight into A's cached logits: every peer row read stale (A's L2 keeps the poisoned lines; the P2P
  writes go to DRAM): 11.17 M mismatches / 100 iters. Uncached logits on A: bitwise but the one-card head itself
  doubles (0.85 -> 1.69 ms: the head's 4-byte stores and the pick's reads uncached). So: peers write into an uncached
  staging on A, A's gather kernel (after the flags) copies it into the cached logits (mode 2): bitwise.

| Peers (A = CUDA3) | A share | T1 one card -> split | T2 one card -> split |
|---|---|---|---|
| CUDA2 | 0.56 | 0.90 -> 0.53 ms (-0.37) | 1.27 -> 0.78 ms (-0.49) |
| CUDA1 / CUDA0 | 0.56 | -0.37 / -0.37 | -0.49 / -0.49 |
| CUDA1,2 | 0.40 / 0.44 | -0.48 / -0.47 | -0.60 / -0.65 |
| CUDA0,1,2 | 0.30 / 0.34 | -0.50 / -0.53 | -0.66 / -0.65 |
Every arm: 0 logit and 0 pick mismatches. The overhead over an ideal row split is ~70 us (publish, P2P copy, gather).

### 2. Engine path (fork 051d064, review fixes 2b..., 2e1c90f)
`NativeHead::load_split` copies the peers' rows; `Verifier::hs_setup` (before the first capture) makes the uncached
inbox/flags/staging and a high-priority stream per peer (ROCm hands out hardware queues per priority level, so a peer
graph waiting for its input never sits in front of the peer's stage work); the window graph records publish ->
`native_q6_k_head_rows` (A's rows, bitwise the full kernel's) -> gather; `hs_launch_peers` launches each peer's graph
(captured once per T) right before every launch of a window graph (pl_launch, run, prelaunch). T > 4 and batch graphs
keep the one-card head. A wait over 30 s sets a mapped error word -> the window fails.
- Smoke (r40, bin-hs1, static greedy, 1 prompt): the split works, but the texts changed: the peer rows were loaded
  before the expert caches were sized, so CUDA2's cache lost 219 MiB (hit rate 92.1 -> 88.3%, other CPU/GPU expert
  placement). Fix 2e1c90f: the rows load after the caches, from the room they leave (~650-930 MiB free per card in
  production).
- Static greedy (r41, prompts4, bin-hs2): texts identical 4/4, but SLOWER: off 20.48 ms/window, peers 1,2 22.04
  (+7.6%), peer 2 21.89 (+6.9%); hit rates equal.
- Review (general-purpose subagent): (1) hipMemset zero fills not ordered before the first replay on nonblocking
  streams -> synced; (2) a failed peer-graph instantiation could leave an earlier peer waiting -> all peer graphs are
  captured before any is launched; (3) a share whose part falls under the head kernel's 32768-row path failed at the
  first capture -> refused at load (`native_q6_k_head_rows_supported`); (5) the bench exited 0 on mismatches -> exits 3.

### 3. Why the early-launched peer graphs lost: a card's hardware queues are shared
- qtest (`strata-rd/head2-20261120/qtest.hip`, MI50, this ROCm): 1-block 12.6 ms busy kernels on N streams, then a tiny
  kernel on another stream. Default (4 queues): a normal stream waits behind N >= 4 busy streams, a highest-priority
  stream already behind N = 1, a CU-masked stream behind N >= 2; with GPU_MAX_HW_QUEUES=16 / 32 every kind still waits
  behind 1-4 busy streams. So priority / CU mask do not buy a private queue here (the engine's note that ROCm gives
  each priority its own queues holds for gfx12, not this stack), and a waiting kernel blocks unrelated streams.
- head_split_bench with 8 busy normal streams on the peer: split 0.78 -> 24.8 ms (normal peer stream), 12.3 ms
  (priority or CU mask).
- Engine, STRATA_VERIFY_PROFILE=1 (r42, 1 prompt): the split works inside the window - head 1.16 -> 0.74 ms (peer 2) /
  0.60 ms (peers 0,1), stage 3 8.04 -> 7.63 / 7.37 ms, window 22.82 -> 21.98 / 21.99 ms (the profile itself costs
  ~1.8 ms). Without the profile (r43): off 21.01, peers 0,1 21.59, peer 2 22.29 ms; by class (peers 0,1) fresh windows
  27.86 -> 27.25 ms (the head saving) but speculative windows 13.27 -> 15.09 ms: the peer graph launched with the
  stage-3 window sits in the queue for ~8 ms; the other window's stage graph on that card queues behind it (or the
  reverse). GPU_MAX_HW_QUEUES=16 alone: off 21.01 -> 22.19 ms (+5.6%), with the split 25.01: not a way out.

### 4. v2 (fork c0f845b, fixes 078bfa4d): host-launched slots on idle candidates
The window graph writes the head input and then its number into mapped host memory; the host's poll (service / done,
run before its blocking sync, the #267 release) launches the slots' pre-captured graphs once the number is there, on
candidates with no window in flight (any live verifier of that card with a window launched and not finished); every
candidate holds rows [b0, vocab) (288.5 MiB each at share 0.42), two slots compute halves of them. No peer queue ever
holds a waiting kernel; a peer graph is ~0.3 ms of work.
- r44 (static greedy, 1 prompt, bin-hs3): off 21.08 ms/window; candidates 0,1,2 20.56 (-2.5%; fresh 27.99 -> 27.24,
  speculative 13.23 -> 12.94); fixed pair 0,1 21.18; single candidate 2 21.10. Texts identical in every arm. Only
  the choice of two idle cards out of three pays: a fixed peer is often the card the other window is on.
- r45 (bin-hs3, prompts4, alternating, same binary; texts identical 12/12 in static):

| Mode | off ms/window (3 runs) | split on | server TG off -> on |
|---|---|---|---|
| static greedy | 20.69 / 20.76 / 20.73 (20.73) | 20.31 / 20.21 / 20.29 (20.27, -2.2%) | 72.9 -> 74.6 tok/s |
| adapt4 sampled | 21.00 / 21.08 / 21.03 (21.04) | 20.89 / 20.83 / 20.97 (20.90, -0.7%) | 66.5 -> 67.1 tok/s |
- Review of v2 (subagent): (1) hs_setup's device-wide syncs could wait for a prelaunched window of an overlapped split
  (`STRATA_SPLIT_OVERLAP=1`, not with --pipeline-windows) that waits for this thread -> zero fills on own streams;
  (2) #267 release did not launch a published head's slots -> it polls them; (3) s_memrealtime is 25 MHz on gfx906, so
  the "30 s" timeout was 120 s -> 15 s (inside the 20 s window watchdog).

### 5. Where the peers' time went: idle cards clock down (DPM "auto")
- Counters (fork af3f1ad, r46): no slot ever went to a busy card, the host polls without gaps (max 9 ms once), but A
  waits for the slots 365-377 us a head on average (static and adapt4).
- head_split_bench with the host launching the peers after A's publish (as the engine) and sleeps between iterations:
  the host launch costs 12-30 us and nothing in time; but after 1 ms of idle the one-card head is 1.27 -> 1.49 ms (T2)
  and after 2-20 ms 1.72-1.97 ms; the split 0.64 -> 0.93-0.96 ms. With `power_dpm_force_performance_level=high` on all
  cards (sysfs; the host's amd-gpu-tuning.service sets 1350 MHz / 1000 mV tables, DPM left on auto, COMPUTE profile):
  20 ms idle -> one-card 1.27 ms, split 0.72 ms. MI50 DPM drops sclk/mclk (350 MHz HBM state) within a millisecond of
  idle, and every pipeline stage idles between its windows.
- Engine, DPM high (r47, bin-hs4, static greedy prompts4, texts identical): off 19.84 / 19.86 ms/window (-4.3% vs
  auto's 20.73), split 19.42 / 19.38 (-2.2%); gather wait 150 us. adapt4: off 20.41 / 20.09, split 19.88 / 19.97.
- Share (r48, DPM high, static): 0.42 / 0.48 / 0.54 -> 19.40 / 19.34 / 19.38 ms, gather wait 150 / 36 / 8 us: the
  default with two slots is 0.48 (fork 5d6ae32a).
- Idle power (no container, 30-40 s): DPM auto 26 / 22 / 24 / 20 W, high 35 / 32 / 29 / 29 W; under decode the cards
  stayed at 44-55 C (high). The idle delta is 33 W summed over the four GPUs (about 0.8 kWh per 24 idle hours);
  this is not a wall-power or under-load delta.
- Live readback on `benchmark host` (kernel 7.0.0-30-generic, `high`, 0% GPU busy): all four cards showed 1000 MHz HBM and
  971 MHz SoC, but the core was still on the ~860 MHz level. `high` requests the highest enabled DPM levels in the
  [Vega20 driver](https://github.com/torvalds/linux/blob/v7.0/drivers/gpu/drm/amd/pm/powerplay/hwmgr/vega20_hwmgr.c#L2391-L2430);
  it does not mean the core actually stays at 1350 MHz while idle. No new load or `auto` measurement was run.
- tok_check (r49, bin-hs4, DPM high): split off vs on 26/26 token-identical up to 64K, both equal to T5 (release
  be2ec7eb era); wall 214.6 vs 213.7 s; no allocation failure with the 288.5 MiB rows per candidate.
- Review of the counters commit (subagent): the decode-timing print indexed `stages` on a same-GPU split
  (`STRATA_DECODE_TIMING=1` + `--split-device` on one card): fixed in 6e88429 (not on production's path).

### 6. Deployment (2026-11-21)
Release `gfx906-head2-5d6ae32a-20261121` (bin-hs5: 5d6ae32a built from a clean reset of the lab tree), new config
`orcarouter-qwen38-b3-abliterated-q4_0-nvme-prod-pp3000-hs-20261121.json` (only the env key added), compose lines 7
(config) and 40 (binary) changed, `docker compose config -q` ok, DPM high set, `stratactl start`: authenticated smoke
passed, unauthenticated rejected, healthy, SHA 6c4433c9..., log `head split ... rows [0, 119168) on CUDA3, 2 slot(s) of
[119168, 248320) on idle candidates CUDA0 CUDA1 CUDA2 (258.7 MiB each)`; VRAM used 16007 / 15745 / 15741 / 15527 MB.
Rollback: `./stratactl rollback deploy/head2-20261121/compose.before.yaml` (binary and config); without a rollback,
remove `STRATA_GFX906_HEAD_SPLIT` from a new JSON. For DPM rollback see the
[Runbook](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/docs/RUNBOOK.md#постоянный-dpm-high).
