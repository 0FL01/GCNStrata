# Goal: decode architecture on 4x MI50 - use the idle GPUs (fewer fresh windows, or one token on all four cards)

Status: complete - H implemented, bitwise, +2.7..4.0% in static modes, no measurable gain in production adapt4 sampled -> not deployed (no-go, measured)
Source: user, 2026-11-19: "Нужно подумать о более глобальных оптимизациях для инференс движка, у нас тут четыре карты стоит
(gfx906 по 16 гиг каждая), надо подумать как с помощью правок в архитектуре можешь выжать из них больше соков, на стороне
decode как минимум. Жду план после RECON"
Last updated: 2026-11-19

## Objective
Raise B3 production decode tok/s (be2ec7eb + `--prefill-pipe 3000`, ~65-71 tok/s adapt4 sampled, 20.6-21 ms/window) by an
architectural change in how the four cards share decode, measured before / after on the same fixtures, texts verified,
released and deployed. Prefill must not get slower.

## Recon facts (2026-11-19, Explore x3, VP1 / TR1 logs of r19, host sysfs)
Hardware: Xeon E5-2698B v3 (Haswell, 1 socket, PCIe 3.0), each MI50 behind its own bridge on a CPU root port at
**8 GT/s x8** (~7 GB/s), 16 GB BAR (large BAR, P2P through the root complex possible, never used by the engine).
VRAM 15.5-15.7 of 16.0 GB used per card in production (expert caches 11.9-13.2 GiB a stage: ~77% of 24,576 experts resident).

Decode today (generate.cpp, verify.cpp):
- Layer split auto 0-9 / 10-22 / 23-35 / 36-47 (48 layers: 36 GDN + 12 QSA, 10 of 512 experts + shared, hidden 2,560, HC 4
  streams). GPU3 also runs the 521 MB Q6_K head and the MTP drafter. A boundary hand-off is 51,216 B/token, FP32, through
  mapped pinned host memory; the host polls the producer's event, then launches the consumer graph.
- `--pipeline-windows 2` (hard limit 2, parity-indexed verifiers / hand-offs / GDN snapshots): B starts on the front stages
  before A's verdict; promoted if A accepts all drafts and the target's bonus equals B's first token, else rolled back.
  T <= 2 (`--mtp-max-t 2`: one draft), linear chains only, no tree verification; `STRATA_MTP_TOP2` counts runner-up hits only for rejected draft rows, not
  for B's first token (the wrong-bonus case).
- No tensor / expert parallelism across cards (no collectives; peer/helper expert tiers exclude the layer split).

Where the window time goes (TR1, static greedy prompts4, 7,932 windows; VP1 serialised profile):
| verdict of A | share | next window after it |
|---|---|---|
| B promoted | 49.0% (accepted 1: 34.0%, accepted 0 / T=1: 15.0%) | p50 9.9 ms, mean 13.1 ms |
| B launched, rejected | 45.1% (draft rejected: 29.4%, draft ok but bonus wrong: 15.7%) | p50 28.1, mean 27.7 ms |
| B not launched (theta) | 5.9% | mean 27.8 ms |
- A fresh window = the four stages in series: stage GPU totals 5.5 / 7.0 / 7.0 / 8.2 ms (head 1.2) = ~27.7 ms; host gaps
  between stages ~0.08-0.14 ms each; verdict -> next stage-0 launch ~1.06 ms (the MTP chain for the next draft, 0.77 ms).
  Host hand-off overhead per fresh window is ~0.3 ms: a GPU-side hand-off is worth ~1%, not a lever.
- Fresh windows: 51% of the windows, ~70% of the decode time. GPU utilisation: ~27.7 ms of kernel work per ~20.6 ms
  window over 4 cards = **~33%**; each card idles ~2/3 of the time.
- Drafts offered in ~64% of windows (avg T 1.64), accepted 77-82% when offered; 1.47-1.56 tokens/window.
- Kernels are latency-bound, not HBM-bound: a stage reads ~0.9-1.1 GB a window in ~7 ms (~150 GB/s of ~1 TB/s); per layer
  ~20 launches of 5-110 us (HC read 50-70 us, expert hits 80-100 us, GDN gemv 35-45 us, shared 35-45 us).

## Levers (estimates from the facts above; the M phase replaces them with measurements)
- **H. Hedged B / a two-branch tree on the idle front stages.** 45% of windows end with B rejected and pay a fresh
  ~28 ms walk. B carries a second hypothesis at A's most likely failure point (the MTP runner-up of the rejected draft or
  of the bonus): two branches of rows in one window (tree mask in QSA, GDN / conv state forked at the branch point,
  K/V of both branches at the same positions, the winner committed), the off-path branch dropped at the verdict, so the
  last stage sees one branch. A runner-up hit turns a fresh window (~28 ms) into a promoted one (~13 ms). Hit rate h of
  the rejections: h = 0.3 -> ~-2.0 ms/window (+10% tok/s), h = 0.5 -> ~-3.4 ms (+19%), minus the extra rows (dense kernels
  are latency-bound; experts grow with the union). Bitwise: the target still decides every token (static greedy texts
  identical). Medium-large change in the verifier / pipeline only; no weight layout or prefill change.
- **D3. Depth-3 pipeline** (a third window C behind B). Pays only on runs of promotions (~0.49^2 = 24% of windows) and
  needs a draft two windows ahead; estimate <= 5%. Lower priority; cheaper after H (same per-window resources).
- **TP. One token on all four cards** (GDN heads 48/4, Q heads, expert parallelism 10 experts over 4 cards, HC rank split,
  head rows split; 2-4 4-way all-reduces of 10-40 KB per layer over PCIe 3.0 x8). Per-layer kernels shrink only where
  they are weight-bound (HC, experts, gemv; floors stay); a fresh window could drop from ~28 ms to ~13-18 ms and every
  window would cost that: +15..+55% decode, entirely dependent on the cross-card all-reduce latency (unmeasured).
  Costs: weeks; QSA has 2 KV heads (KV replicated or attention on 2 cards); HC weights replicated (+~1 GB a card, fewer
  expert slots) or split; the expert cache, adapt and verifier rewritten; prefill over TP needs 100s of MB per
  all-reduce (unusable on x8) -> prefill must keep the layer split, so dense weights live in both layouts. Only with a
  measured projection >= +30% and a user decision.

## Dead ends (inherited; do not repeat)
GPU-side / overlapped stage hand-off (worth ~0.3 ms), layer-split rebalancing (12/25/38, 11/24/37, 9/22/35), MTP on GPU0,
`--mtp-max-t 3/4` (linear T3: yield 1.40 -> 1.54, window 25.3 -> 30.0 ms), theta != 0.1, faster drafter kernels, graph
branches, peer/helper expert tiers with the split. Kernel lists: the 2026-11-17..19 goals.

## Plan
### M. Measure (lab, production stopped ~1-1.5 h; no engine change in production)
- M1 Speculation headroom (H, D3): a diagnostic build (lab only) that records at every pipelined verdict the MTP runner-up
  (token, prob) for A's draft rows AND for B's first token, and whether it equals the target's token; arms static greedy
  prompts4 and adapt4 sampled. Also `STRATA_MTP_FULL_HEAD=1` (does the 58,963-row draft subset cost acceptance?).
  Output: h for the rejected-draft and the wrong-bonus cases; a trace replay (TR1 + h) projecting window time for H and D3.
- M2 TP feasibility (microbench only): (a) 4-card signal and all-reduce latency for 10 / 40 / 80 KB, host-mapped memory vs
  P2P writes into peer VRAM, persistent kernels spinning on flags; (b) quarter-size runs of the top decode kernels (HC
  read, expert group, GDN gemv / z / out-proj, shared, head) with the existing benches. Output: projected fresh window
  and tok/s for TP4 and TP2 x PP2, plus the VRAM bill.
- Gate (user): lever(s) by the projections. Default order H -> D3 (if H leaves >= 5%) -> TP only by decision.

### H. Implementation (if M1 gives h >= ~0.25, i.e. >= ~8% projected)
- H1 Branch rows in the verifier: per-row parent index; GDN recurrence + conv history forked at one branch point; QSA
  tree mask + indexer rows; K/V commit of the winning branch; HC / PLE per row unchanged. Kernel benches bitwise vs the
  chain path for the on-path rows.
- H2 Pipeline: B built as [main chain | hedge chain], the MTP drafter runs both branches (a second draft step), the
  verdict of A picks the branch (or none -> fresh), off-path rows dropped before the remaining stages; env back-off
  (`STRATA_GFX906_HEDGE=0`).
- H3 Qualify: static greedy texts identical (tok_check 26/26 on the static fixtures), adapt4 sampled tok/s and window ms
  on prompts4 x3, prefill fixtures unchanged, then release + deploy.

## Frozen Contract
- R1: M1 + M2 measured and recorded with projections. Status: M1 done (below); M2 (TP microbench) not run - H was
  approved directly and TP stays a user decision
- R2: The chosen lever implemented behind an env back-off; before / after on the same fixtures (prompts4 static + adapt4,
  window ms and tok/s; pp-lengths for prefill). Status: done (H behind STRATA_GFX906_HEDGE, default off; tables below)
- R3: Bitwise: static greedy texts identical, tok_check 26/26; non-bitwise changes (TP numerics): tok_check divergence
  reported, grader not worse than 9/24. Status: done for the hedge itself (static greedy and static sampled texts
  identical to the same-cache hedge-off run; with STRATA_GFX906_HEDGE_MIB=0 identical to production HG0); tok_check /
  grader not run - nothing ships
- R4: Release + deploy (compose backup, new JSON if flags change), fork pushed without force; or a documented no-go with
  the measurements. Status: no-go (production adapt4 sampled +0.6% tok/s, inside the 66.2-68.1 spread of four hedge-off
  runs); fork branch `gfx906-hedge` pushed (not merged to main); production unchanged (be2ec7eb + pp3000, restarted
  healthy after the lab)

### Constraints
- gfx906 only; default-on only if faster; prefill not slower. Production may be stopped for lab runs (by approval);
  restore be2ec7eb + pp3000 if the goal fails. Secrets never printed; no weights touched.

## Lab
- `/home/bench/strata-rd/hc1-20261118/tg/` (srv.sh, srv-tr.sh, trgap.py, prompts4.json, pp-lengths.json); fork branch
  `gfx906-arch` from main be2ec7eb when code changes.

## Result
| change | status | static greedy (same texts) | static sampled (same texts) | adapt4 sampled (production) |
|---|---|---|---|---|
| H: bonus hedge on a third lane (`STRATA_GFX906_HEDGE=1`) | branch `gfx906-hedge` e7d43c0, default off, not deployed | +3.7% (HG7 vs HX2), +2.7% vs production bitwise (HG8 = HG0) | +4.0% (HS1 = HSX) | window -2.9%, tokens/window -2.3%, tok/s +0.6% (noise) |

### Final adapt4 sampled series (prompts4, 3,000 tokens each, tok/s mean of 4 prompts)
| hedge off | 67.72 / 68.08 / 66.15 / 67.65 (window 20.91 / 20.90 / 21.08 / 20.95, tokens/window 1.417 / 1.425 / 1.395 / 1.417) |
|---|---|
| hedge, draft chain behind a fresh A | 67.33 / 67.50 / 68.55 (window 20.31 / 20.45 / 20.32, tokens/window 1.365 / 1.382 / 1.395) |
| other hedge variants | branch draft 66.62, branch + PMAX 0.6 / PMIN 0.1 68.08, no draft + policy 67.92 |
- Long prompts with the hedge on and no extra VRAM (PPH1, adapt4 + pp3000): 166 - 60,581-token reads and the 60K
  appends within +-0.5% of PPA2, no allocation failure (the third lane's 80 MiB + snapshot come out of the reserve).

### Dead ends (this goal)
- The bonus hedge as a trailing third window (H): correct and bitwise, but a hedge on the path trails B by one stage
  (~18 ms instead of ~13 ms for a promoted B) and a wrong one delays fresh windows ~0.6 ms; in adapt4 the tokens per
  window drop 2-3% for a reason not found (expert hit rate and texts' draft acceptance unchanged in static sampled) -
  no production gain.
- H's draft from a full second drafter chain on every window: +1 ms a window (the drafter shares GPU3 with A's last
  stage); behind a fresh A only: free but 25% of the hedges; one drafter step again (branch): 65% of hedges, no gain
  over the fresh-A variant.
- Hedge policies PMAX 0.6 / 0.4, PMIN 0.1: no better than hedging every B.
- `STRATA_MTP_TOP2` (dead code: never recorded); a VRAM allowance for the third lane (costs 85-92 expert slots a card,
  changes the texts, no speed benefit - the reserve's headroom holds it).

### Candidates left
- The hedge as rows of B itself (a two-branch tree: QSA tree mask, GDN / conv state forked at the branch row, K/V of both
  branches at one position, winner committed): removes the stage of lag and the trailing work - the measured ceiling is
  ~12% of windows from ~28 ms to ~13 ms (~-7% window). Kernel work in QSA / GDN / commit; days, not hours.
- The draft-rejection hedge (runner-up of a rejected draft: 5.7% of windows static, 42% runner-up right) needs the GDN
  state of A's first row - same tree machinery.
- TP / one token on all four cards (M2 not run): user decision.

## Current Checkpoint
- 2026-11-20: goal complete as a measured no-go for production; production restarted unchanged (be2ec7eb + pp3000,
  healthy, SHA b140ce70). Fork `gfx906-hedge` e7d43c0 pushed (default off, bitwise when off: HG0 = HD1).
- 2026-11-19: user approved H ("Берём это в работу ... ревью через саб агентов ... в main лить и прод деплоить после",
  production may be stopped). Fork branch `gfx906-hedge` from be2ec7eb. M1 diagnostic 3e40ef1 built (lab bin-hd1),
  production stopped for r24 (HD1 static greedy + trace, HD2 adapt4 sampled).

## Work report

### M1. Runner-up headroom (r24, lab bin-hd1 = 3e40ef1, `STRATA_PIPELINE_HEDGE_DIAG=1`, prompts4 x 3,000 tokens)
The drafter chain now also writes each output's runner-up (`row_top2`, the largest logit other than the pick, its p);
at every pipelined verdict: A accepted whole and B made from the chain -> was B.tok[0] right, else its runner-up?
| arm | windows | bonus wrong | runner-up right | of the windows | drafts rejected | runner-up right |
|---|---|---|---|---|---|---|
| HD1 static greedy | 7,932 | 2,910 (36.7%) | 1,024 (35.2% of them) | **12.9%** | 1,077 | 455 (42%) |
| HD2 adapt4 sampled | 8,370 | 3,718 (44.4%) | 1,000 (26.9%) | **12.0%** | 1,493 | 534 (36%) |
By the pick's p the runner-up is right 20-35% of the misses from p 0.2 up; by its own p: 0.1-0.2 -> 22-30%, 0.3-0.4
-> 45-85% (few). Projection for the bonus hedge: ~12% of windows from ~28 ms fresh to ~15-17 ms -> ~-7% window.
(`STRATA_MTP_TOP2` was dead code: `record_top2` is never called.)

### H. Implementation (fork `gfx906-hedge`)
- 3e40ef1 diag; fc77d55 the hedge: a third lane (verifier per stage, hand-offs, GDN snapshot; lanes replace
  `seq & 1`, the two-lane alternation reproduced exactly when off); H = [runner-up of B.tok[0]] at B's position, launched
  on each front stage B has left after restoring B's indexer tails (and stage 0's PLE history to A's last row); at the
  verdict: B right -> H parked (no undo), B re-appends its kept K/V rows before its commit on the stages H ran on
  (`Verifier::kv_reappend`, the same append kernel on a kept copy of the rows); H right -> H is A, B parked (no undo:
  none of its commits ran), indexer tails restored where B ran ahead of H; neither -> the old undo.
- b2ade06 (review, Explore/general-purpose agent): the third lane did not get the request's sampling / logit bias /
  history / PCIe shares (a hedge on the path in a sampled request would have been verified greedy) - fixed; VRAM
  allowance for the third verifier + snapshot (kPipeWindowMib 160 -> 384 with the hedge); NaN-safe runner-up p;
  the undo no longer waits for a wrong hedge still in flight (it made fresh windows +2 ms in HG1).
- 872226f: H gets its own draft - a second drafter chain (same catch-up, steps forced through A's drafts and H's
  token) launched when the main chain is done, while the drafter's card idles (A on the front stages).

### H results so far (static greedy prompts4, 3,000 tokens each)
| arm | binary | window ms (4 prompts) | tok/s | texts |
|---|---|---|---|---|
| HG0 hedge off | hg1 | 21.02 / 20.50 / 20.65 / 20.24 | 71.2 / 71.8 / 75.6 / 75.4 | = be2ec7eb (HD1) |
| HX lanes, no hedge (PMIN 2) | hg2 | 21.43 / 20.48 / 21.17 / 20.95 | 70.1 / 70.4 / 72.3 / 78.1 | = HG2 |
| HG2 hedge, one row | hg2 | 19.95 / 18.93 / 19.85 / 19.81 | 72.4 / 73.2 / 74.8 / 79.4 | **= HX (bitwise)** |
- HG2 vs HX (same texts): window -6.1%, tok/s +3.0% (a hedge window has no draft: 1.39-1.57 tokens/window vs
  1.44-1.64); hedges on the path 167-271 of ~2,000 windows (~10%).
- Texts with the third lane differ from HG0 only through the expert cache: 384 MiB less per card = 85-92 fewer slots
  (CPU misses round differently) - HX == HG2 proves the hedge itself bitwise.

### H results, round 2 (same prompts4; tok/s averaged over the 4 prompts; window ms averaged)
| arm | binary / knobs | window | tok/s | tokens/window | hedges on the path | texts |
|---|---|---|---|---|---|---|
| HX2 lanes, no hedge | hg4 (allowance 288) | 20.75 | 73.1 | 1.51 | - | = HG4/5/7 |
| HG3 hedge + full second chain everywhere | hg3 | 20.65 | - | 1.52 | 147-222 | (old allowance) |
| HG4 hedge, second chain only behind a fresh A | hg4 | 19.58 | **75.75 (+3.6%)** | 1.48 | 203-253 | = HX2 |
| HG5 as HG4, PMAX 0.6 | hg4 | 19.73 | 75.6 | 1.49 | 168-217 | = HX2 |
| HG6 as HG4, PMAX 0.4 | hg4 | 20.24 | 74.45 | 1.53 | 86-128 | - |
| HG7 hedge, draft = one drafter step (branch) | hg5 | 19.90 | 75.8 (+3.7%) | 1.51 | 170-227 | = HX2 |
| HG0 production (hedge off) | hg1 | 20.60 | 73.5 | 1.52 | - | = be2ec7eb |
adapt4 sampled (production mode; texts are sampled, so per-prompt tok/s is noisy):
| arm | window | tok/s | tokens/window |
|---|---|---|---|
| HA0 hedge off | 20.91 | 67.7 (71.2 / 66.9 / 65.8 / 67.0) | 1.42 |
| HA1 hedge + full chain everywhere | 20.66 | 70.2 (one prompt 77.2) | 1.45 |
| HA2 hedge, chain behind fresh A | 20.31 | 67.3 | 1.37 |
| HA3 hedge, branch draft | 20.61 | 66.6 | 1.37 |
- Bitwise: every hedge arm equals its same-allowance no-hedge arm (HG2 = HX, HG4/HG5/HG7 = HX2).
- Static greedy: +3.6..3.7% tok/s (a hedge on the path saves ~10 ms of a ~28 ms fresh window in ~11% of the windows;
  a hedge window on the path costs ~18 ms, not the ~13 ms of a promoted B, since H trails B by a stage; a trailing
  wrong hedge makes fresh windows +0.6 ms). Sampled adapt4: no gain within noise (window -1..-3%, tokens/window -3%).
- The full second chain on every window costs ~1 ms a window (the drafter shares GPU3 with A's last stage, HG3);
  behind a fresh A only it is free but covers ~25% of the hedges; one drafter step (branch) covers ~65% at ~0.3 ms.

### H design facts (Explore, verify.cpp / generate.cpp at be2ec7eb)
What a front-stage launch writes outside its verifier's scratch, i.e. what a third window H at B's positions would
clobber for B:
- QSA K/V rows p..p+T-1 are written at LAUNCH (by position through the page table, all lanes share them; streamed mode
  also the host backing). Commit never rewrites K/V; an undo relies on positional overwrite.
- QSA indexer: launch saves the tail (pos%4 slots) in the verifier's private `tail_snap_`, appends to the shared tail /
  pooled block summaries; commit restores `tail_snap_` and re-appends the kept rows (so a commit repairs the indexer).
- GDN recurrence / conv history: launch only reads them (pipeline `always_publish`); commit replays from the current
  state with the window's scratch. A window launched behind B on the same committed state sees B's start state.
- PLE (stage 0): launch advances the shared GPU history in place (per-row snapshots kept); commit copies the kept row's.
- Hand-off payloads [R][bo][inj2] are per lane (parity) - H needs its own lane.
- Lanes are hard-wired to `seq & 1` (verifiers, PSD, snapshots/events, hand-offs); planner allowance 160 MiB / verifier.
Consequences for H (B's bonus hedged, same start state as B): H wins -> B needs no undo at all (A's whole commit is right
for H; B's K/V rows are overwritten by H's on every stage H reaches). B wins -> on every stage H ran on, B's K/V rows
must be re-appended from B's scratch before the next window there (B's commit repairs indexer / PLE). Neither -> the
existing undo (pre-A snapshot + A's replayed commit). Before H's launch on a stage the indexer tail is put back to B's
`tail_snap_` (and stage 0's PLE history to A's last row) so H computes what a fresh window would.

### H results, round 3 (sampled)
| arm | mode | window | tok/s (4 prompts) | tokens/window | texts |
|---|---|---|---|---|---|
| HA0b hedge off (repeat) | adapt4 sampled | 20.90 | 68.1 (65.7 / 65.8 / 70.2 / 70.6) | 1.43 | - |
| HA4 branch draft, PMAX 0.6 PMIN 0.1 | adapt4 sampled | 20.57 | 68.1 | 1.40 | - |
| HA5 no draft, PMAX 0.6 PMIN 0.1 | adapt4 sampled | 20.44 | 67.9 | 1.39 | - |
| HSX lanes, no hedge | static sampled (seed 12345) | 22.38 | 62.35 | 1.40 | = HS1 |
| HS1 hedge, branch draft | static sampled (seed 12345) | 21.45 | **64.85 (+4.0%)** | 1.39 | **= HSX (bitwise, sampled)** |
- Sampled with a fixed seed and no adapt the texts are deterministic: the hedge is bitwise there too (the third lane's
  sampling config fix holds) and +4.0% on the same texts.
- adapt4 (production) makes texts run-dependent: every hedge arm shows a -1.5..-2.9% window but 2-4% fewer tokens per
  window, so tok/s stays within noise of the two baselines. Expert-cache hit rates are unchanged (99.2-99.6%): the
  hedge's routed rows do not pollute the adaptive tier. Alternating pairs (r33) are running to settle it.
