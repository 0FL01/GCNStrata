# Speculative Execution V5 — DFlash2 context lifecycle, cost-aware verification, tree speculation (Inkling 2 Mini, 4×16 GiB gfx906)

Status: **Implemented and deployed (V5-R1 `93f8387d` → V5-R2 `eb48e024` → V5-R3 `563779dd`)** (2026-11-26). Current production on `benchmark host`: **`563779dd`** (ELF `5a6c813c80e98cc98506a2f4fb0a457fb2bdb10683b244ea774ff8c09cffc85e`, JSON `…-verifier-v5r3-20261126.json`, Compose `9b1d73bf…`), healthy and verified. Starting baseline: `56d2bdb6` (ELF `7e0122e5…`, JSON `…-dflash2-vision-tp2-row-shared-20261126b.json`): native DFlash2 + lookup, row-shared width-invariant verifier, distributed attention on four MI50. Previous goal: [Spec V4](2026-11-26-specv4-row-shared-dflash2-gfx906.md).

Artifacts: [`artifacts/specv5-20261126/`](https://github.com/0FL01/strata-mi50-lain/tree/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv5-20261126) — `recon/` (source maps, external recon),
`patches/` (probe and candidate patches), `tools/` (offline replay, lab scripts; `tools/lab/` is copied to
`benchmark host:~/strata-rd/polyport25/sv5/`), `bench/` (HIP microbenchmarks), `logs/`.

Scope rules unchanged: one stream; Q4_0 target, Q8 KV, 256K; no change to target GGUF, sampling formula or clocks;
`gpu.lock` + serial maintenance windows (`polyport25/window`); production restored after each window; outputs must
stay equal to `--no-draft --lookup 0` (width-invariant verifier); no customer prompts in artifacts (fixtures are the
synthetic `pp-lengths.json` code texts and `code-cold.ids`).

## 0. Lab

- `benchmark host:~/strata-rd/polyport25/sv5/`: `e1/` … probe builds (`build-stage rel-56d2bdb6 56d2bdb6 sv5/<dir> sv5/<patch>`),
  `agent5.py` + `agent-run5` (HTTP AgentOps session: cold 19K, three tool turns with short results resumed from
  checkpoints, a 2K append, detour, restore, a last tool turn), `*-window` scripts run by `sh window sv5/<script> …`.

## 1. RECON

### 1.1 DFlash2 context lifecycle (source, 56d2bdb6)

- `generate()` (`src/poly/main.cpp:545`) calls `engine.request_budget(n, max_new)` **before** `kept.resume(ids)`.
  `request_budget()` (`inkling2.cu:1245`) sets `df_skip_ = n − 2048 − 8`. A cold prompt (`Conversations::resume()`
  finds nothing, `conversations.hpp:62`) calls `e_.reset()` → `Engine::reset()` → `Inkling2::on_reset()`
  (`inkling2.cu:1255`), which zeroes `df_skip_`. With `--prompt-batch 2048` each prompt call ends in
  `df_kept(n ≤ 2048)`, which then injects every row: the whole cold prompt goes through `fc` 9216→2304,
  `hidden_norm` and ten K/V projections, although only the last 2056 rows can ever be attended.
- `load_extra()` (`inkling2.cu:1899`) sets `df_lo_ = df_hi_ = pos`: a restored state starts the drafter without
  context. Resumed prompts keep `df_skip_` (no reset), so an append injects at most its last 2056 rows.

- `ds_taps_` / `hn_ + n_embd_` hold only the current call's rows, so `df_kept` runs right after each `eval()` call
  (`engine.cpp:6269`, from eval, read()'s per-call branch — Inkling is `looped_`, so read() always evaluates call by
  call and saves a mid-read checkpoint right after the call that ends at the mark — and `keep()` after a window,
  accepted rows only). TP2 rank 1 holds no drafter ring. Full map: [`recon/lifecycle-map.md`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv5-20261126/recon/lifecycle-map.md).
- A saved state is **91.11 MiB** (target SWA window 1024 → 1023 rows a ring; r0 rings, empty DSpark slot, then the
  peer's part at `r0_extra`). Drafter-context options per checkpoint: F16 K/V rings 39.98 MiB (+44%, exact), FP32
  post-`hidden_norm` rows 18 MiB, F16 9 MiB, Q8 5.06 MiB (MMQ for ≥32-row chunks and MMVQ for <32 rows quantize
  differently — a Q8 store is only exact with a per-row path bit).

### 1.2 E1 — `df_skip_` measured (probe `e1` = 56d2bdb6 + `SV5_DFTRACE`/`SV5_DFSKIP_FIX`, [patch](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv5-20261126/patches/e1-dftrace.patch))

AgentOps HTTP session `agent5.py` (production JSON, sampling of the config: T = 1.0), arms in one window:

| | rows through `df_kept` (whole session) | GPU ms in `df_kept` (event-timed) | cold 19,130-token prompt read |
|---|---:|---:|---:|
| A: as deployed | 24,358 (cold prompt: 19,096) | 568 | 17,293 ms |
| B: `on_reset()` keeps `df_skip_` | 7,284 (cold prompt: 2,056) | 174 | **16,916 ms (−2.2%)** |

Texts identical in every phase (A = B). Injection costs **11.4 µs a row** (2048 rows: 23.5 ms; fc + 10 projections
= 183 GFLOP → 7.8 TFLOP/s through `lin()`'s MMQ on 256-row sub-batches). After the fix a cold prompt pays 24 ms, an
append ≤ 24 ms, a tool turn ~2 ms: **batched context injection has no end-to-end headroom left at prefill**; its
per-round decode share is the `keep()` tail below.

Side observations of the same session (identical in A/B):
- Sampled acceptance is low: 47% (cold 140/296), tool turns 45–59%, append 44%. The `restore` phase (restored at
  23,283, the drafter starts with **zero** context rows) accepted 134/294 vs 133/300 with full context in `append2k`:
  in sampled decoding at T = 1 the drafter's context length is not what limits acceptance (controlled measurement
  in §1.4).
- Tool turns (136–168 new rows on a 19–23K restored prefix) take 730–770 ms of prompt time (4.6–5.4 ms a row):
  small appends are TTFT-dominated by the prefill's per-call cost, not by DFlash2.

### 1.3 E2 — the speculative round's critical path (probe `e2` = e1 + `SV5_ROUNDS` round timestamps, [patch](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv5-20261126/patches/e2-rounds.patch), [tool](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv5-20261126/tools/round_timeline.py))

Serve mode, 19K code prompt, greedy/64 and sampled T = 1.0/128, untraced (µs a round, by window width chosen by
the controller):

| T | rounds | ask | window | tail (picks + keep + `df_kept`) | accepted |
|---|---:|---:|---:|---:|---:|
| 1 | 9 | 2096 (asked, all guesses dropped) | 15372 | — | 0 |
| 2 | 14 | 3193 | 22081 | 421 | 0.50 |
| 3 | 20 | 3210 | 25921 | 480 | 0.90 |
| 4 | 10 | 3272 | 28981 | 563 | 1.60 |
| 5 | 19 | 3400 | 33644 | 596 | 2.00 |
| 7 | 7 | 2403 | 41993 | 984 | 3.86 |

The window is ~88% of a round, the ask ~10%, the tail 1.5–2.5% (GPU part of the tail: `df_kept` of the kept rows
0.2 ms; the rest is host picks at ~0.15–0.25 ms each). GPU2/3 are idle at 19K. 14% of rounds (2K greedy: 11 of 24)
pay a full ask and then verify alone (T1).

Window kernels on rank 0 (rocprofv3, 19K; µs a round / launches):

| family | T1 | T2 | T3 | T4 | T6 |
|---|---:|---:|---:|---:|---:|
| routed experts (T1 `gu_r4` + `down_sum_lds`; T≥2 window GU + down + group + combine) | 2600 | 5174 | 5909 | 7201 | 9597 |
| dense MMVQ (T1 `mmvq_wave` + `q40_segments`; T≥2 `mmvq_wave_lds`) | 1959 | 2992 | 3599 | 3457 | 5053 |
| decode attention (score + value + combine) | 2982 | 4002 | 5009 | 5912 | 6931 |
| TP2 all-reduce | 1195 | 1305 | 1584 | 1930 | 2579 |
| FP32 GEMVs (`gemv_rows(_segments)` → `gemv_rows_shared(_segments)`) | 928 | 1459 | 1799 | 2047 | 2634 |
| Q8_0 segments | 668 | 932 | 1274 | 1180 | 2196 |
| K/V store (`heads_kv` → `store2_q8` + `head_norms`) | 348 | 1126 | 1131 | 1166 | 1289 |
| **sum (all kernels)** | **14818** | **21514** | **25062** | **28027** | **36111** |

Two costs, not one: a **fixed T1→T2 step of 6.7 ms** (experts +2.6: T2 runs per pick, plus group/combine 0.62;
dense +1.0; K/V store +0.8; attention +1.0; GEMV +0.5) and a **marginal 3.65 ms a row** from T2 to T6 (19K:
attention 0.72, experts 1.11, dense 0.52, all-reduce 0.32, Q8_0 0.32, GEMV 0.29). At 19K attention is now the
second marginal family (2K V4: 0.40).

### 1.4 Desk RECON (agents; reports in `recon/`)

- [Tree verification feasibility](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv5-20261126/recon/tree-verify-feasibility.md): feasible
  bitwise in ~1–1.5 weeks. Inkling has **no RoPE** (positions only enter via relative-bias distance, SWA lower bound
  and the full-visit log scale `tau(pos+row+1)` in `head_norm`). Use a by-value `TreeRows{depth[8], path[8][8]}` remap
  in `decode_q8_score/value_rows/combine_rows` (also reaches the KV helpers), **not** an ancestor bitmask (changes
  ROW_CHUNKS partitions → breaks T1 bit-equality). Siblings stored at `pos + storage_index` never collide. ShortConv:
  `conv_channel` reads its 3 inputs from the parent chain, snapshot after every node (8 instead of 7). MoE / depth mix
  / messages are row-local. `keep_path`: restore the leaf's conv snapshot, copy accepted K/V rows down (~0.4 MB),
  invalidate helper rows, gather accepted rows of `ds_taps_`/`hn_` before `df_kept`. Sampling needs **no new rule**:
  `pick()` at a node, descend to the child with that token (`main.cpp:722`) — output stays `--no-draft`-identical.
- [External recon v5](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv5-20261126/recon/recon-external-v5.md): no reference engine builds trees
  from the DFlash2 lattice except Splash/radiance/TRT-Edge/SpecPilot, all best-first over parent-conditioned edges
  (softmax over 16, edge temperature ~1.25). radiance (4×gfx1201, DFlash2 block 8): 7-node tree **in the same 8 rows**
  → greedy +9.5% tok/s, prose/reasoning +15–21%, code/JSON +2–5%. Recommendation: fixed-W trees, controller with a
  marginal-value stop, graft lookup chain into the tree; Saguaro-style overlap capped at the ask share (5–8%).
  PolyStrata: only the DFlash2 converter (`b78503b6`), no runtime/tree; it does save drafter K/V in session state.
- [Lifecycle map](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv5-20261126/recon/lifecycle-map.md) (§1.1 above): injection plan for
  checkpoint-aware scheduling = ∪ `[p−2047, p)` over due checkpoints + `[n−2056, n)`; pass it via a new engine call
  before the read loop (`marks` cannot carry `before()` checkpoints); store the ring in the DSpark slot of the state.

## 2. Handover (2026-11-26, work stopped on user request)

### 2.1 Conclusions so far

1. **`df_skip_` bug confirmed and measured** (E1): cold prompts project all rows; fixing it saves 2.2% of cold TTFT
   (19K: −377 ms), outputs identical. Not yet implemented as a release change. Proper fix: `on_reset()` must not
   zero `df_skip_` (it is re-set by every `request_budget()`), or call `request_budget()` after `kept.resume()`.
   Probe flag `SV5_DFSKIP_FIX` does the former.
2. **Context injection batching is not worth optimizing for prefill** after the fix (24 ms a cold prompt); per round
   the `df_kept` of kept rows is ~0.2 ms GPU.
3. **Drafter context in checkpoints: likely low value in sampled sessions** (restore with 0 context rows accepted as
   well as full context, single observation). Needs the controlled measurement (§2.3 item 2) before paying +40 MiB
   (or +9–18 MiB) per 91 MiB checkpoint.
4. **The verifier window is ~88% of a round**; at 19K it costs a fixed 6.7 ms step from T1 to T2 plus 3.65 ms a row.
   Production windows are mostly T2–T5, so the **fixed step matters as much as the marginal row**.
5. **Sampled (T = 1.0 config default) acceptance is 45–59%** of offered guesses in AgentOps sessions: the multi-
   candidate tree is the main acceptance lever under the identical-output contract (each node's acceptance = Σ of
   p_target over its children).

### 2.2 Found but not implemented (cheap, bitwise-safe verifier wins)

- **Fuse `conv2_kernel` + `head_norms_kernel` + `store2_q8_kernel` for n rows** into one launch, generalizing the
  T1 `heads_kv_kernel` (`inkling2.cu:447`; call site `:2502`, n==1 only). `store2_q8_kernel` (`:476`) runs one thread
  per 32-value block (16·T threads, serial 32 loads/stores): ~18 µs a launch × 48 = 0.88 ms a round; with conv2
  (0.26) and head_norms (0.25) ≈ 1.39 ms at T2. Design: grid = 2·n_heads + 2·n_kv blocks; K/V blocks run
  `conv_channel(..., n, i, snap, stride)` for all n rows first (thread = channel, same map as conv2), then per row
  `head_norm(..., head, row=t, waves)` (block_reduce already syncs before/after; reuse of `waves` is safe) and the
  shuffle-max Q8_0 store at `swa ? (pos_+t) % ring_ : pos_+t`; set `kv_stored_ = true` so `attention()` skips
  store2 (`:2119`). Same math as the qualified T1 path. Expected −1 ms a round (~3% of a T3 round). Check the SWA
  stage branch (`:2091`) cannot trigger for windows.
- Other flat, latency-bound small kernels per round at every T (incl. T1): `mix_kernel` 0.76 ms/68, add+rms_norm_q8_1
  0.59, rms_norm_q8_1_rows 0.45, `select_kernel` 0.41, `decode_combine` 0.63, control_in(3) 0.40, situ 0.25 —
  ~3.8 ms a round of 5–13 µs kernels: fusion candidates.
- Host tail: picks ~0.15–0.25 ms each, sequential; could be overlapped (≈1%).
- 14% of rounds ask the drafter (~3 ms) and then verify T1: controller gate / async ask.

### 2.3 Next steps (priority order)

1. **Lattice probe + offline tree replay** (decides tree work): patch
   [`patches/sv5-lattice-probe.patch`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv5-20261126/patches/sv5-lattice-probe.patch) (written by an
   agent, **not yet compiled/validated** — the agent was stopped while compiling), replay tools
   [`tools/lattice_replay.py`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv5-20261126/tools/lattice_replay.py) and
   [`tools/acc_log_replay.py`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv5-20261126/tools/acc_log_replay.py) (unvalidated); V4 acceptance logs
   copied to `logs/acc/`. Requested extensions (check whether the patch has them): `SV5_TEMP`/`SV5_SEED`/`SV5_TOPP`
   sampled trajectories with target top-16 probs (`SV5_LATTICE_TGT=1`), `SV5_CTX_DROP=<rows>` restore simulation
   (drafter context 0/128/512/2048 rows). Run at 2K/19K/64K, greedy and T = 1.0; evaluate chain vs fixed-W
   best-first trees (edge temperature 0.8–1.5), sibling at depth 1, lookup graft.
2. **Controlled drafter-context measurement** with `SV5_CTX_DROP` → decide checkpoint drafter state (F16 rings exact
   vs post-norm rows).
3. **Ship the `df_skip_` fix + the fused n-row `heads_kv` kernel** as one small release (probe parity at 2K/18K/
   65,528 like V4 §1.4, e2e `serve5.py`/`agent5.py` identical texts), deploy per RUNBOOK.
4. Kernel benches for the marginal row (only compiled/partially written):
   - dense: `bench/dense_mult_bench.hip` + `dense_build.sh`/`dense_run.sh` (compiled on benchmark host in
     `sv5/agents/dense/`, ISA and resource dumps there: `dense_isa.txt`, `dense_resources.txt`; **not run**, no summary);
   - MoE multiplicity bench and row-shared attention bench: agents stopped before writing files — restart from the
     briefs: MoE = split singletons (T1 per-pick geometry) vs multi-row experts (grouped LDS) in one launch with a
     heavy-first work table, starting from `artifacts/specv4-20261126/bench/moe_bench.hip`; attention = one CTA per key
     chunk for all T rows sharing K/V loads (full visits share chunks; SWA via union ranges), keeping each row's
     ROW_CHUNKS partition and key order (bitwise per row).
5. Tree verification implementation per `recon/tree-verify-feasibility.md` if item 1 shows ≥5%; fixed-W (same rows)
   first, then controller V4 marginal-value stop.

### 2.4 Where things are

- Local isolated worktree,
  branch `sv5-dev` (from `origin/main` 56d2bdb6), uncommitted diagnostic E1+E2 edits (= `patches/e2-rounds.patch`).
  Session-scratch path: may disappear — the patches in `artifacts/specv5-20261126/patches/` are the record.
- benchmark host `~/strata-rd/polyport25/sv5/`: `e1/`, `e2/` probe builds (`build-stage rel-56d2bdb6 56d2bdb6 sv5/<dir>
  sv5/<patch>`; ELF e1 `f307ad57…`, e2 `bcc0d61c…`), E1 session logs `e1-{A,B}.*`, E2 serve runs and rocprofv3 trace
  `e2/traced/trace_kernel_trace.csv`, analysis `round_timeline.py`, `win_kernels.py` (window kernels by T),
  `serve5.py` (serve-mode phases incl. `code_s1` T = 1.0), `agent5.py` + `agent-run5`, `e1-window`, `e2-window`.
  Window usage: `cd ~/strata-rd/polyport25 && sh window sv5/e2-window TAG SHA` (stops production, runs in
  `poly25-lab`, restores and checks production).


## 3. Execution & Results (2026-11-26, Windows #1–#9)

### 3.1 RECON Completion & Decision Gates

1. **Lattice probe & offline tree replay (Window #1, `sv5/lat1/`, `tools/lattice_replay.py`) — Tree Verification: NO-GO**
   - Collected 9 real lattices (`p2048_g0/t1`, `p18000_g0/t1/t1_s2/t08/t1_d0`, `p65528_g0/t1`) with `SV5_LATTICE_TGT=1`.
   - Fixed `B=7`: `bestfirst 7` vs `chain T8` gave only **+0.7%..+2.6%** across all 9 lattices (below the +5% gate). With marginal-value stop (`bf-mv` vs `chain-mv`): **0%..-4.8%**. Reason: verify row cost is ~25–30% of T1, so sharp DFlash2 chains beat siblings when confident and shorter chains beat siblings when uncertain.
   - **Finding**: DFlash2 walk probabilities are 1.5–2.3× overconfident (`mean prod p_<=i` vs `P(L>i)` = `0.83/0.60` at depth 0, `0.32/0.14` at depth 6 at 18K T=1.0). Offline edge-temperature calibration (`T=1.25..1.5`) improved `chain-mv` tok/s by +4.4..+6.2% without altering argmax draft tokens or target outputs.

2. **DFlash2 checkpoint context (`SV5_CTX_DROP` in Window #1 + E2E `STRATA_DFLASH2_STATE` in Window #4) — Checkpoint State: NO-GO**
   - Controlled `SV5_CTX_DROP` at fixed `P0 = 18000` showed strong short-horizon acceptance sensitivity (`drop=0` 1.165 → `drop=512` 2.426 → `drop=2048` 2.594 at T=1.0).
   - However, full E2E testing of `STRATA_DFLASH2_STATE=1` (2047 F16 rows, +40 MiB/ckpt) and `=512` (+10 MiB/ckpt) in Window #4 (`agent5` 9-turn HTTP session) regressed both prompt prefill (`+341 ms` / `+90 ms`) and decode (`76.76 → 75.67 / 76.21 tok/s`, total wall `47.10 → 47.71 / 47.35 s`): extra checkpoint save/restore copy + periodic mid-read injection + scanning 64 `attend3` chunks outweighed local context recovery, which rebuilds quickly from newly appended tool turns and generated tokens. Reverted before deployment.

3. **HIP Microbenchmarks (Windows #1, #2, #2b, #5 — all 100% bitwise parity to T1)**
   - **Dense Q4_0 (`bench/dense_mult_bench.hip`) — GO (V5-R1)**: `D1w +grp` cut 48-visit dense Q4_0 round time: `T2 1.971→1.195 ms`, `T4 2.072→1.439 ms`, `T6 3.043→1.816 ms`, `T8 3.754→2.668 ms` (`-0.63..-1.23 ms/round`).
   - **MoE multiplicity (`bench/moe_mult_bench.hip`) — GO (V5-R1)**: heavy-first descending multiplicity sort + `NC=n` specialized grouped GU/down saved `-0.70..-1.27 ms/round` on real 2K/18K route tapes. Singleton split branch was slower (no-go).
   - **Row-shared decode attention (`bench/attend_rows_bench.hip`) — NO-GO**: bitwise exact `[scOK/vOK]`, but slower than production (`+0.3..+8.2 ms`); MI50 decode attention is VALU-bound (FP32 FMA + int8→float + expf), not HBM-bound.
   - **Q8_0 grouped multi-row (`bench/q8_0_cols_bench.hip`) — GO (V5-R2)**: `lds_r2_u2` (256 threads, LDS `s.x[seg]`, R=2, 2× kb unroll, 4B unaligned weight load) cut `kv(512+512)` `21.6→13.4 µs` (T2), `54.2→22.2 µs` (T6), `70.4→26.9 µs` (T8); `qkv(1536+512+512)` `121.9→31.5 µs` (T8, **3.87×**).
   - **FP32 `gemv_rows_shared` (`bench/gemv_shared_bench.hip`) — GO (V5-R2)**: compile-time `template<NC, R>` (`R=2` on `down3` 3×64×4608, `R=1` elsewhere) beat stock on every shape and T.
   - **DFlash2 `gemv8` (`bench/dflash2_gemv8_bench.hip`) — GO (V5-R2)**: 32B-block `L8/R2` cut `head8` `480.0→342.8 µs` (**-28.6%**), `qkv8` `45.4→33.8 µs`, `gu8` `84.9→73.4 µs`.

4. **Other Rejected E2E Experiments (Windows #7, #8)**
   - `STRATA_TP2_AR_CONV_FUSE=1` (fusing `p2p_ar_pingpong_f32<true>` + `conv_add_kernel` into 1 CTA of 576 threads): bitwise exact, but slower (`+2.8%` `serve5`, `-1.0%` `agent5`) because serializing 18-CTA `conv_add` onto 1 CU hurt HBM parallelism. Reverted.
   - `STRATA_INKLING_ROUTE_GROUP_FUSE=1` (fusing `select_kernel` + `inkling_moe_group_heavy_kernel` into 1 CTA): bitwise exact, but regressed `comb_hoist` (`8327→8628 ms` `serve5`, `19309→19405 ms` `agent5`). Reverted.

### 3.2 Deployed Production Releases (all 100% identical to `--no-draft --lookup 0`)

| Release | Commit | ELF SHA | Key Changes (all opt-in except `df_skip_` fix) | Measured Delta vs Previous Prod |
|---|---|---|---|---|
| **V5-R1** | `93f8387d` | `f9b936bf…` | `df_skip_` cold prompt fix (`main.cpp`), `STRATA_INKLING_HEADS_KV_ROWS=1`, `STRATA_INKLING_Q4_0_DENSE_COLS=1`, `STRATA_INKLING_MOE_MULT=1` | W3 vs `56d2bdb6`: `agent5` T=1.0 `70.0→76.0 tok/s` (**+8.5%**), cold 19K PP `17.31→16.91 s` (**-2.3%**), 64K `long_s` **-13.5%** |
| **V5-R2** | `eb48e024` | `3c73fa6c…` | `STRATA_INKLING_Q8_0_DENSE_COLS=1`, `STRATA_GEMV_ROWS_SHARED_OPT=1` (+ `kproj/vproj` 2-seg fusion), `STRATA_INKLING_MIX_CTRL_FUSE=1`, `STRATA_DFLASH2_FAST=1`, `STRATA_GUESSES_ATONCE_V2=1`, `STRATA_DFLASH2_PROB_TEMP=1.25` | W6 vs `93f8387d`: `agent5` T=1.0 `76.40→81.46 tok/s` (**+6.6%**), `serve5` TG **-4.8%** (`code_s -10.5%`, `rep_s -9.8%`) |
| **V5-R3** (prod) | `563779dd` | `5a6c813c…` | `STRATA_INKLING_COMBINE_PAR=1` (parallel LDS `expf` in `decode_combine(_rows)_kernel`), `STRATA_INKLING_MOE_Q4_HOIST=1` (8B Q4_0 load + hoisted LDS `x/ds` in MoE experts) | W8 vs `eb48e024`: `serve5` TG `8678→8327 ms` (**-4.04%**, `code -7.5%`, `long_s -11.7%` to 109.6 tok/s), `agent5` parity (`80.43 tok/s`, acc `54.8→56.7%`) |

### 3.3 Final Same-Window Head-to-Head: `56d2bdb6` (Pre-V5) vs `563779dd` (V5-R3 Production, Window #9)

All 8 `serve5` phase token SHAs and all 9 `agent5` HTTP phase text SHAs **100% identical**.

**`agent5` HTTP (9-turn AgentOps session, production `T=1.0`, 1553 generated tokens):**

| Phase | `56d2bdb6` TG ms (tok/s) | `563779dd` TG ms (tok/s) | Delta | `56d2bdb6` → `563779dd` PP ms |
|---|---:|---:|---:|---:|
| `warm` | 160.3 (99.8) | 147.5 (108.5) | **-8.0%** | 819.3 → 850.6 |
| `cold` (19K) | 3750.6 (68.3) | 3303.0 (77.5) | **-11.9%** | 17305.0 → **16905.1 (-2.3%)** |
| `tool0` | 1919.5 (83.4) | 1806.5 (88.6) | **-5.9%** | 769.9 → 779.6 |
| `tool1` | 2423.0 (66.0) | 2064.6 (77.5) | **-14.8%** | 735.4 → 743.7 |
| `tool2` | 2130.9 (75.6) | 1852.6 (86.9) | **-13.1%** | 1761.1 → 1761.2 |
| `append2k` | 3870.1 (66.1) | 3397.6 (75.3) | **-12.2%** | 3145.5 → 3142.7 |
| `detour` | 1701.9 (75.2) | 1339.0 (95.6) | **-21.3%** | 1477.2 → 1475.6 |
| `restore` | 3759.5 (68.1) | 3381.6 (75.7) | **-10.1%** | 151.0 → 151.9 |
| `tool9` | 2409.9 (66.4) | 1940.5 (82.5) | **-19.5%** | 728.7 → 728.2 |
| **Total** | **22,126 ms (70.19 tok/s)** | **19,233 ms (80.75 tok/s)** | **+15.04% (-2.89 s)** | Wall **49.38 → 46.15 s**; acc **49.7% → 57.1%** (742/1493 → 825/1446) |

**`serve5` (8 phases, 2K/19K/64K greedy & sampled):**
- `short` (2K greedy): `585 → 560 ms (-4.3%)`
- `code` (19K greedy): `715 → 680 ms (-4.9%)`, PP `16688 → 16297 ms (-2.3%)`
- `code_s` (19K T=0.8): `1158 → 963 ms (-16.8%)`
- `code_s1` (19K T=1.0): `1696 → 1428 ms (-15.8%)`
- `rep_s` (T=0.6): `1360 → 1278 ms (-6.0%)`
- `long` (64K greedy): `2649 → 2595 ms (-2.0%)`
- `long_s` (64K T=0.7): `1331 → 1352 ms (+1.6%)`
- **Total TG**: `9494 → 8856 ms (-6.72%)`
