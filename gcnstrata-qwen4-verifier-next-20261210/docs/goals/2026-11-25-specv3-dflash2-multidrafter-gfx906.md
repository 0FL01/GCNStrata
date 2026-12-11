# Speculative Execution V3 — native DFlash2, width-invariant verifier, multi-drafter controller (Inkling 2 Mini, 4×16 GiB gfx906)

Status: **R1 done; R2 first release deployed (`159abe3`, width-invariant verifier); R3 in progress**, 2026-11-25. Source: user request of 2026-11-25 ("Native DFlash2 & Multi-Drafter Speculative Execution Architecture for gfx906 ×4"). Baseline: production `0d973ac9` (`0FL01/Strata:main`, ELF `edccff0b…`). New production: `159abe3`, ELF `73d0d783…`, JSON `…-tp2-width-invariant-20261125.json`; [runbook row](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/docs/RUNBOOK.md).

Host work used the authorized fallback after the normal management channel was unavailable. Remote benchmark scripts ran under `sh`.

Research notes: [DFlash2 primary-source spec](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv3-20261125/recon-dflash2-external.md) · [engines/papers survey](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv3-20261125/recon-spec-sota.md) · [cost model](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv3-20261125/spec_model.py) · [hardware logs](https://github.com/0FL01/strata-mi50-lain/tree/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv3-20261125/logs) · [patches](https://github.com/0FL01/strata-mi50-lain/tree/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv3-20261125/patches) · [tools](https://github.com/0FL01/strata-mi50-lain/tree/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv3-20261125/tools). Sections 1–6 are the pre-hardware RECON, kept as written except where §0 corrects them.

## Contract

| Outcome | Acceptance / primary evidence | Status |
|---|---|---|
| R1 — connected RECON + plan | Current source + previous results + external DFlash2/DSpark/engine study; rank levers by measured costs; bench specs with gates | **done**; B0 and B2 run on hardware (§0), plan revised by them |
| R2 — iterative implementation | Each mechanism separately: exact rows/state/logits of the affected path, then untraced ABBA on the same work, then sampled AgentOps tasks | **width-invariant verifier qualified and deployed**; DSpark V-reuse re-qualified as output-exact, speed ambiguous (held) |
| R3 — release + reprofile | Normal Release, commit/push `0FL01/Strata:main`, manual compose/JSON per RUNBOOK, live SHA + health/auth/401, new critical path | `159abe3` pushed and live; next critical path in §0 |

Scope rules unchanged from previous goals: one stream; Q4_0 target, Q8 KV, 256K; no change to target GGUF, sampling formula, clocks; `gpu.lock` + serial maintenance windows; restore production between windows; no customer prompts in artifacts.

## 0. Hardware iteration 1 — measured verifier cost, width variance, release `159abe3`

All runs: benchmark host, four MI50 (`05/08` owners, `0b/0e` helpers), production JSON, inside the existing `polyport25/window` maintenance guard (gpu.lock, idle check, stop, lab container, restore, live-sanity). Diagnostic ELFs are `0d973ac9` + a `main.cpp`-only probe (`SV3_PROBE`), later + an `inkling2.cu` tap (`SV3_TAP`, a stream sync + D2H row hash, no arithmetic change); their engine objects are the production ones. The probe restores one prefix, computes serial T1 reference logits, replays the same token stream through `window(T)` + `keep()` and compares every row bitwise, and times rounds by width. Tokens: the real 19,127-token code fixture (`code-cold.ids`), cyclic beyond it. [Probe source](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv3-20261125/patches/probe5.inc).

### B0 — what a verifier row costs (untraced, production ELF objects)

| Context | eval T1 | T2 | T4 | T8 | marginal / row | DSpark first ask | later ask |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 14.11 | 20.07 | 32.19 | 54.10 | ≈5.7 ms (0.40·T1) | 5.14 | 0.40 |
| 18,000 | 15.18 | 21.93 | 34.88 | 58.69 | ≈6.2 ms | 9.24 | 0.40 |
| 65,536 (+helpers) | 17.96 | 26.48 | 42.32 | 74.62 | ≈8.1 ms | **21.81 (1.21·T1)** | 0.39 |

[Raw](https://github.com/0FL01/strata-mi50-lain/tree/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv3-20261125/b0b). Correction to the RECON section below: the marginal row cost is **mostly context-independent** (≈5.7 ms at 2K); attention adds only ≈2.4 ms/row from 2K to 64K. Kernel trace by width (rank 1, 2K, [table](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv3-20261125/logs/b0t2-slope-rank1.txt)): routed experts ≈2.4–2.8 ms/row with no reuse across rows (T1 GU streams ≈385 GB/s, `down_sum` ≈214 GB/s), dense `native_mmvq_wave` 0.83, TP2 all-reduce 0.36, attention 0.37, FP32 GEMV 0.37 ms/row. The GPU is busy ≈92–100% of a round (≈1,330 dispatches/round on rank 0), so this is kernel time, not host bubbles.

### B2 — why window rows differed from serial T1, and the fixes

Production windows were **not** width-invariant: T2–4 rows matched serial T1 only before the first few windows, T5–8 never; maxabs 1–17 logits, 0–3/48 argmax flips. T2=T3=T4 were bitwise equal to each other, T5–8 too: three arithmetic classes. A bisection over 11 production flags left parity unchanged (every existing optimization is exact), so the causes were structural. Row taps and state/KV dumps at the onset ([taps](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv3-20261125/logs/tap2-diff.txt), [state](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv3-20261125/logs/st2-state.txt)) found four sources:

| Source | Evidence | Fix (opt-in flag) |
|---|---|---|
| Q8_0 projections: one token uses `native_q8_0_segments` (32-lane warp, `part/sub`, step 4), a window `native_mmvq_wave` (64-lane butterfly) | at P+4 all logits equal but K/V **ShortConv history** differs by 1e-5 rel in every visit (ao/fo history equal); one V Q8 code flipped (v5, rank 1, row 0), divergence followed at visit 10 | `STRATA_INKLING_Q8_COLS`: `native_q8_0_segments_cols_grouped`, the T1 expression per column, one launch per group |
| Attention: `factored_chunk()` from the call's widest row | only T3 windows straddling 4096/8192/65536 diverged | `STRATA_INKLING_ROW_CHUNKS`: per-row value/combine copies, only for non-uniform calls (owner and helper) |
| T5–8 MoE on the host route | first divergence at `moe` of visit 0, row 0 | `STRATA_INKLING_GPU_ROUTE_WIDE` (port of `route8.patch`) |
| FP32 router GEMV: `gemv_rows` vs `gemv_waves` chosen by `16·rows < 80` | remained after the wide route; switch exactly between 4 and 5 rows | `STRATA_GEMV_ROW_INVARIANT` (≤8 rows choose as one row; prompt batches unchanged) |

Result with all four ([wi3a](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv3-20261125/logs/wi3a.txt), [wi3k](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv3-20261125/logs/wi3k.txt)): every row of T2–T8 equals serial T1 bitwise at 2K, 18K, across 4088/8184 and at 65,528 through the KV helpers, with all rows kept and with mixed partial `keep()` (rejected rows and post-rollback windows included). Controls without the flags fail the same tests. One-token arithmetic is untouched, so serial decoding is unchanged against production.

Cost ([wi4a](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv3-20261125/logs/wi4a.txt), same ELF, flags off → on): 2K T2 20.19 → 20.45, T4 32.59 → 32.31, T5 37.76 → **35.20**, T8 54.42 → **51.58** ms; 64K T2 26.53 → 26.84, T5 49.40 → **47.00**, T8 75.07 → **72.24** ms. The first ungrouped Q8 kernel cost +1.9 ms at T4 (≈40 GB/s, 128 small CTAs); grouping all Q8_0 parts in one launch as T1 does removed it.

### E2E qualification of the release ELF (`73d0d783`, built from commit `159abe3`, byte-identical to the lab ELF)

- **Native** ([e2e1](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv3-20261125/logs/e2e1.txt), [e2elong](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv3-20261125/logs/e2elong.txt)): greedy 2K/64, 19K code/64, 64K/256 and sampled 19K code (T=0.8), repeated text (T=0.6, lookup up to T8) and 64K (T=0.7): candidate with production DSpark+lookup = candidate `--no-draft --lookup 0` = production `--no-draft --lookup 0`, in every phase. Production with speculation left its own serial trajectory at token 55 (code, sampled) and 44 (repeated text, sampled). Same-work greedy TG: 784 → 788 ms (2K), 937 → 933 ms (19K). 64K/256 greedy 3042 → 2813 ms and 64K sampled 1480 → 1531 ms (identical outputs, different adaptive work; single observations).
- **HTTP five-turn sampled session**, ABAB ([ag1](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv3-20261125/logs/ag1-agent.txt)): production P1 ≠ P2 on append and restore (wall-clock-driven widths change the text); candidate C1 = C2 on all five phases although their draft decisions differed (21/41 vs 19/36 …), and restore reproduces append's continuation. Warm decode 177 → 178 ms; sampled phases are not equal work (different texts).
- **Deployment**: pushed `0d973ac9..159abe3` to `0FL01/Strata:main`; release dir, new JSON (`888edfdf…`, only the four flags and `exe`), compose `edaad310…`, backup `compose.yaml.before-inkling2-width-invariant-20261125` (`ce726e84…`). Live ELF `73d0d783…`, health, authenticated completion, 401, flags in the process environment and engine log. The first restart still ran the old ELF because the server takes `exe` from the JSON, not from the `/qualified-strata` mount; fixed before any measurement and recorded in the runbook.

### Iteration 2 screen — DSpark V-reuse on the invariant verifier

`artifacts/polyport25/dspark/reuse-v.patch` applies unchanged. With the invariant verifier its outputs are identical in all arms (ABBA, [reuse-long](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/specv3-20261125/logs/reuse-long.txt)): 64K/256 greedy 2807/2811 → 2882/2879 ms (+2.6%), 64K sampled 1527/1532 → 1491/1493 ms (−2.5%); repeats within 0.2%. The cheaper first ask makes the wall-clock policy ask more (229 → 231, 112 → 118 offered), which is not always worth it. **Held**: V-reuse needs the cost-model controller, not the clock policy. This is the first measurement where a drafter change could be judged on equal output, as the plan intended.

### Revised next steps (from the measured critical path)

1. **Controller V3** (now output-safe by construction): deterministic cost table by (context, T, source, first/later ask) from these B0 curves instead of wall EMAs; acceptance learned per source; shadow scoring of every source each round. Target cases already visible: repeated-text sampled run where drafting was slower than serial (31/73), V-reuse over-asking.
2. **Marginal row cost**: routed experts (≈2.5 ms/row, no cross-row reuse, 214–385 GB/s) — grouped per-expert multi-row GU/down with the T1 lane order (keeps invariance), then dense `mmvq_wave` multi-column efficiency and the per-row TP2 all-reduce.
3. **DFlash2** after 1–2: its value is the flat first ask (DSpark 21.8 ms at 64K); with m≈0.40 the model in §2 caps it near 1.2×, with m≈0.25 near 1.5×.

## 1. What the baseline actually spends (measured, archived)

| Quantity | Value | Source |
|---|---|---|
| 64K verify round vs width (rocprof-traced, so inflated) | T1 **19.7**, T2 **27.7**, T7 **66.0**, T8 **78.8** ms → **m ≈ 0.40 of a T1 round per extra row** | [`profile64.tsv`](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/phase25/policy/profile64.tsv) (112 windows, 26 draft blocks) |
| DSpark first ask (whole 3-layer 8-row block + `ds_base` 3 rows) | median **9.61 ms** (agent tape) / **23.82 ms** (72K tape); traced 64K **21.5 ms**. Later asks **0.39 ms** | [policy README](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/phase25/policy/README.md) |
| Width mix chosen by controller | 19K code: **T1/T2/T4 = 42/5/4** of 51 rounds; 64K repeated-source: 13×T1, 89×T2, 1×T4, 6×T7, 3×T8 (lookup-dominated, 166/175) | [loop goal](2026-11-25-inkling-loop-implementation.md), [polyport goal](2026-11-25-polystrata-port-gfx906.md) |
| DSpark full-attention leaf at 64K | **17.99 → 4.62 ms** with V-reuse; L2-external reads unchanged **71.58 MB** | [phase-adaptive goal](2026-11-25-inkling-phase-adaptive-gfx906.md) |
| Target Q6_K vocab head (TP2), rows 1/2/3/4 | **681 / 890 / 1199 / 1454 µs** (≈0.26 ms per extra row; 4-way sharded: 432 / 626 / 827 / 1035) | [head RESULTS](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/phase25/head/RESULTS.md) |
| Target factored attention, 64K, 112 windows / 261 rows (rank 0, traced) | value/score/combine **578.6/397.4/67.3 ms** → **≈4.0 ms per verify row** | loop goal, profile |

**Derived (model).** One 64K full visit reads ≈71.3 MB of Q8 KV per rank (1088 B/position × 65,536), so 8 full visits come to ≈0.57 GB/row/rank. At realistic ~800 GB/s that is ≈0.36 ms per row per GPU with helpers taking half. The measured ≈4 ms/row is **~10× off the HBM roofline**. The DSpark leaf moves 71.6 MB in 4.6 ms, i.e. **~15 GB/s (≈2% of HBM)** and ≈10% of FP32 FMA peak for its 3.2 GFMA. These kernels are **instruction/latency bound**, not bandwidth bound.

**Source facts behind that (read at `0d973ac9`).**
- `decode_q8_score_kernel` / `decode_q8_value_kernel` (`src/poly/inkling_attend.cu:790+`) launch `dim3(chunks, rows)` with `row = blockIdx.y`. **Each verify row is a separate CTA that re-reads and re-dequantizes the whole KV span**; cross-row sharing is only incidental L2 (4 MB).
- Per element: byte extract, `cvt_f32`, then 3 FMAs (kGroup=3). There is no `v_dot4`/`sdot4` anywhere in `inkling_attend*.cu`, `inkling_dspark.cu` or `inkling_kv_helpers.cu`.
- The round is strictly serial (`src/poly/main.cpp:663-730`): optional lookup proposal → DSpark `ds_block` (8 rows, 3 layers) → up to 7 sequential `Engine::draft()`, each with **two `cudaStreamSynchronize`**, a host `markov_w1` row lookup + H2D, joint/recur and a vocab head → `window(T)` (T×201,024 FP32 logits D2H) → host `pick` per row → `keep` → `drafter_kept` (K/V injection of kept rows).
- `kMaxT = 8`. Drafts are greedy. Acceptance is exact-match against the target's own sample, and each position consumes exactly one sampler draw.

## 2. Economics: which lever matters (model, `spec_model.py`)

Chain with per-token acceptance *a*, *k* guesses: E = (1−a^{k+1})/(1−a); cost = 1 + m·k + D + d·k (units of one T1 round). Best-k speedup over T1:

| a \ (m, D) | 0.40, 1.10 (DSpark @64K) | 0.40, 0.15 (DFlash2-class, today's verifier) | 0.40, 0 (free drafter) | 0.25, 0.15 | 0.15, 0.15 | 0.10, 0.10 |
|---|---|---|---|---|---|---|
| 0.6 | 1.00 | 1.02 | 1.13 | 1.16 | 1.32 | 1.49 |
| 0.7 | 1.00 | 1.10 | 1.20 | 1.30 | 1.53 | 1.76 |
| 0.8 | 1.00 | 1.23 | 1.33 | 1.51 | 1.84 | 2.17 |
| 0.9 | 1.13 | 1.45 | 1.53 | 1.88 | 2.43 | 2.94 |

Conclusions that order the whole plan:
1. **The verifier's marginal row cost `m` is the binding constraint.** At m=0.40 even a free drafter with 80% acceptance caps at 1.33×. This explains the T1-dominated schedules better than drafter quality does.
2. **Drafter first-ask cost `D` matters at long context.** DSpark's full-attention layer makes D≈1 at 64K and speculation is then never profitable. DFlash2's 5×SWA(2048) makes D flat in context. That is DFlash2's main gfx906 advantage, together with acceptance (published: 3.90–4.97 vs 2.95–3.66 for the built-in drafter on H200/BF16; expect less on a Q4_0 target).
3. Trees (Splash, DDTree) only pay once m is small. With m=0.40 every extra node costs 40% of a round.

## 3. Target architecture

### 3.1 Width-invariant, row-shared verifier (WIRV) — the foundation

**Numerical contract (proposed):** the arithmetic of logical causal row *p* (every reduction order, chunk boundary, quantization and kernel choice) is a function of *p* and the committed prefix only, never of the window width T or of which other proposals share the window. Consequences:
- **Speed:** one CTA loads and dequantizes a KV tile once for all T rows (3T queries per KV head on gfx906), so the marginal row cost drops toward the FMA cost of its queries.
- **Correctness/qualification:** combined with "one sampler draw per position", the **emitted token stream becomes independent of drafter, policy and width**. Every speculative change (DFlash2, V-reuse, new controller, trees, helper placement) can then be qualified by **bitwise identical output IDs against serial T1**, sampled included. That removes the A/A divergence that blocked DSpark V-reuse and the fixed-cost policy.

Why it is feasible: a key's score in `decode_q8_score_kernel` depends only on (row's query, key), so sharing the tile across rows does not change any per-row operation order. Previously measured: per-row canonical chunk selection matched isolated T1 on **390/390** rows (scores, partials, FP32, Q8_1). The per-row grid cost was **+0.8–6.9%**, but that was still row-per-CTA; row sharing should turn the cost negative.

**Width-variance audit (source, `inkling2.cu` at `0d973ac9`).** Each item must either be proven row-invariant or be given a canonical T-independent path:

| Branch | Location | Risk |
|---|---|---|
| T1-only GU R4 resident kernel | `:1166` | different kernel than T2–4 rows |
| tail-MoE record (`n == 1`) | `:2323` | different expert-sum placement |
| Q8 K/V store/project for `n == 1` | `:2368`, `:2375`, `:2400` | quantize-then-project vs project-then-quantize |
| fused norm+Q8 for `n == 1` | `:2358` | |
| GPU routing only T1–4, host routing T5–8 | `:2202` | router arithmetic host vs device |
| ShortConv `n <= kConvSpan` split | `:1946` | |
| fused vs non-fused `n < kStageRows` | `:2451` | whole visit path switch |
| attention chunk step from call span | `inkling_attend.cu` | **measured** cause of 30/140 FP32 differences |
| vocab head row tiling, softcap | `project_logits`, `finish_logits` | |

Archived evidence that attention alone is not enough: the first T4 anchor matched serial T1 on all 200,058 words, but 26/28 later causal rows differed ([policy README](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/phase25/policy/README.md)).

**Canonical choice:** pick **the T>1 (multi-row) arithmetic as canonical and run T1 through the same kernels**, rather than forcing wide rows into T1-specialised kernels. That makes T1 bitwise different from the current production, so it is a *new numerical contract* and needs quality validation (fixed tapes, sampled AgentOps graded tasks), not a bitwise A/B against `0d973ac9`. The alternative (wide rows replicate every T1 kernel exactly) keeps production bits but forfeits the shared-row speedup in GU/down. Decide after B2 measures the cost of each.

### 3.2 Native DFlash2 drafter

Spec from the reference `z-lab/dflash/dflash/model.py` + HF weights header (details and sources in the notes):
- 5 layers, d=2304, 32 Q / 8 KV heads × 128, SwiGLU 6912, RMSNorm 1e-6, RoPE θ=10000 (DSpark: 1e6). **Non-causal block, SWA 2048** (DSpark: SWA/full/SWA with the target's 1024 ring).
- Context: taps at visits [5,23,41,48] (the same as DSpark's `kTap` + `hn_`), **concatenated** 9216 → `fc` → 2304 → RMSNorm. DSpark uses a softmax-weighted *sum* per layer instead. Each layer injects K/V of kept rows into its own cache (KV prefix only).
- **Dynamic conv:** 2-tap depthwise (current + previous token), before and after attention and FFN, block-local, zero-padded before the anchor. Taps = per-channel base + per-token coefficient per 16-channel group from `kernel_projection` 2304→576 (`[stage][tap][group]`).
- Block `[anchor, MASK×7]`, mask id **200056 through the target embedding + token norm**. There is no own head: it uses the target's head truncated to 200,058 rows.
- **Selector:** top-16 raw logits per position; edge score S_t(a,b) = 30·tanh((U_t(b) + Σ_r A[a,r]·H_t[r]·B[b,r]) / 30), with A, B = 201,024×256 codebooks and H = 2304→256. **One pass, no sequential host steps:** the 7-step greedy walk (or a small tree) over 16×16 edges is a few µs on one wave.
- 494,983,424 BF16 params; layers 370M (≈393 MB Q8_0).

**DSpark vs DFlash2 on gfx906 (model, per round, one stream):**

| | DSpark (production) | DFlash2 |
|---|---|---|
| Attention keys per round | 1024 + **pos** + 1024 (grows with context) | 5 × 2048 (flat) |
| Full-layer cost at 64K | 4.6 ms (V-reuse) / 18 ms (stock) measured | none |
| Dense weights | ≈262M params Q8 | ≈370M params (Q8 ≈ 393 MB → ~0.5–0.7 ms) |
| Proposals after the block | sequential Markov steps: 2 syncs + H2D + head each | **one fused head+top16+selector, one sync** |
| Vocab head rows per ask | 3 eagerly (`ds_base`), +4 later | 7 (largest single cost: fuse head + top-16) |
| Context-injection state | 2 SWA rings + full cache (2176 B/position; 136 MiB at 64K) | 5 rings × 2048 (≈40 MiB F16, ≈20 MiB Q8) |

Estimate (model, to be replaced by B4): D ≈ 2–3 ms flat, i.e. ≈0.15–0.2 of a T1 round, versus DSpark's ≈1.1 at 64K.

**Reuse map in Strata.**
- Loader: `load_drafter_shape` already validates `general.architecture == dflash` and `target_layers [5,23,41,48]`; add a DFlash2 branch keyed on `dflash.selector_*` / `dflash.target_visits`.
- Kernels: reuse the taps capture (`ds_taps_`, `run_visits` at `:2287`), `store_q8` rings, `head_norm_rope`, `lin()` / dense Q4/Q8 MMVQ, `swiglu_clamp`, and the DSpark V-reuse attention structure (SWA-only, 32 heads ⇒ 4 Q per KV group).
- New kernels: dynamic conv (fused with the preceding norm), `fc` tap concat, fused head→top-16 (a drafter-private head copy, see 3.4), and a selector walk kernel that emits chain + per-node probabilities.
- Engine path: `guesses_at_once()` / `block_guess_` already models "a block yields all guesses from one pass with one sync". DFlash2 plugs into that shape, not into the sequential `draft_step` loop.
- GGUF: convert the HF safetensors with the `renoirvieir4/llama.cpp@0280b55a` converter (arch `dflash`, keys `dflash.selector_softcap_after_correction`, `dflash.target_visits`; Q8_0 ≈ 538 MB). This is a manual weight download per INFRASTRUCTURE.md, a new file next to the DSpark GGUF, with no change to the target GGUF.
- Risk to check first: the mask-row (200056) magnitude in our quantized target embedding. Splash reports a damaged mask row halving acceptance on another model.

### 3.3 Proposal layer and controller (multi-drafter)

- **One proposer interface:** each source (lookup/suffix, DSpark, DFlash2, later a cross-request suffix tree) returns candidate nodes with *calibrated* acceptance probabilities. Sources can be *fused*: a lookup prefix with a DFlash2 continuation, or DFlash2's second-best edges as a branch.
- **Controller objective:** maximise E[committed tokens] / predicted round cost. Cost comes from a **release-frozen table** keyed by (context bucket, T, helper mode, first-ask/marginal-ask per source), calibrated offline on untraced fixed-work schedules. The previous fixed-cost policy changed 0/112 recommendations under clock perturbation. Acceptance is learnt online per source × match-length × position.
- **Shadow scoring at zero target cost:** after each verify, every source's proposal can be scored against the committed tokens. The controller learns acceptance for sources it did not run that round. This is also the offline evaluation tool (B5).
- **Why WIRV comes first:** with a width-invariant verifier, controller changes cannot change output. Without it, every controller improvement is a new sampled distribution path that needs semantic grading (the reason the fixed-cost policy and V-reuse were not shipped).

### 3.4 Auxiliary GPU roles for speculation

Facts: GPU2/3 hold ≈1.3 GB each (≈14 GB free) and are busy only inside full-attention visits (KV helpers, bulk Flash). The round is serial, so during drafting **all four cards are idle except the drafter's**.
- **Drafter placement:** keep DFlash2 on one card fed by taps over P2P (kept rows × 4 × 2304 FP32 ≈ 36 KB/row, negligible). Prefer a helper only if the B4 timeline shows contention with owner work; tensor-splitting a 0.5B drafter over PCIe will not pay (the measured DSpark Markov 4-way split went 165 → 359 µs).
- **Drafter vocab head:** a drafter-private head copy is allowed because drafter numerics affect acceptance only, never output. Shard Q8_0 4-way, fused with top-16, so only 4×16 candidates per row cross P2P, not 201K logits. The measured target-head 4-way shard with gather cut T1–8 by 21.6–36.5%; a top-16 return also removes the gather.
- **Overlap (Saguaro / speculative speculation):** draft round n+1 for the top few bonus-token candidates while round n verifies. It needs target taps of the not-yet-verified rows, so test lag-1 context acceptance offline (B5) before building it. Expected value is bounded by D, which DFlash2 already makes small, so this ranks below WIRV and DFlash2.
- **Looped core:** core weights repeat across visits 6..41 (three passes), but expert selections and KV do not. Row sharing (3.1) is the cross-row reuse that HBM can actually exploit; cross-visit weight reuse cannot live in a 4 MB L2.

## 4. Bench plan (hardware, in order; each with an exit gate)

All benches run under `gpu.lock` in a maintenance window, production restored afterwards. Use the frozen 64K tape, the 19,127-token code fixture, the 2K fixture, the 72,958 sampled five-turn session and the 147,599-byte source-reading tool task from the previous cycle.

| # | Bench | Measures | Gate / decision |
|---|---|---|---|
| B0 | Verify-width decomposition: fixed-tape T1…T8 × pos {2K, 19K, 64K, 128K}, rocprof kernel trace + untraced wall | m per kernel family (attention score/value/combine, dense MMVQ, GU/down, router, head, launches/syncs) | establishes m(ctx) per component; picks targets for B1/B3 |
| B1 | Row-shared Q8 decode attention prototype (score+value+combine, per-row canonical chunk) vs stock, PMC: `SQ_INSTS_VALU`, `VALUBusy`, `MemUnitBusy`, `FETCH_SIZE`, `L2CacheHit`, VGPR/SGPR/LDS/occupancy, ISA | marginal row cost; bitwise per row vs T1 | ≥40% lower attention marginal cost at 19K/64K, bitwise vs its own T1 |
| B1b | `sdot4` score path (Q quantized to Q8_1) as a **drafter-only** kernel | DSpark/DFlash2 attention speed | drafter only; target use would be a formula change and is out of scope |
| B2 | Width-invariance audit harness: for recorded positions run serial T1 vs T2…T8, dump each visit's outputs (attention, projections, router ids/weights, expert sums, ShortConv state, residual messages, head, softcap), find the first differing visit and component | list of non-invariant components and the cost of the canonical path for each | full invariance at the final logits and committed state on all tapes |
| B3 | MoE expert union per window from GPU-route ids (T1–8): unique experts, bytes, and a fused per-expert multi-row GU/down | expert-side m | decides whether per-expert row grouping is worth implementing |
| B4 | DFlash2 leaf + chain: conv, attention (SWA 2048 V-reuse), dense, fused head+top16 (private Q8 4-way vs target head), selector walk; then the whole drafter call on the live engine timeline | D(ctx), syncs, launches | D ≤ 0.25 of a T1 round at 19K and 64K |
| B5 | Offline shadow acceptance on the Q4_0 target: serial T1 decoding of all fixtures (code, reasoning, tool calls, long-context agent turns), each step scoring DSpark, DFlash2 (block 8 and 5), lookup and fused chains; lag-1 context variant | acceptance length per source/position/context | which source wins where; calibrates the controller |
| B6 | End to end: same work, ABBA untraced; sampled AgentOps tasks; TTFT, round latency, task wall | committed tok/ms, task completion | release gate |

## 5. Ordered implementation releases (each its own commit, qualification, release and rollback)

1. **Instrumentation only:** B0 trace tooling + B2 audit harness (diagnostic ELF, never deployed).
2. **WIRV attention:** row-shared canonical-chunk decode attention for T1–8, local and helper branches. Gate: bitwise per-row vs own T1 on every tape, ABBA wall gain on fixed tapes. Deploy only if T1 output bits are unchanged, or after quality validation if T1 moves to the new canonical path.
3. **Remaining invariance:** the components B2 flags (n==1 specializations, T5–8 routing, ShortConv split, head tiling). Gate: serial-T1 vs any-width bitwise on all fixtures, sampled included.
4. **Native DFlash2** (opt-in `--draft-model` DFlash2 GGUF, guesses-at-once path, fused head/selector). Gate: DFlash2 vs DSpark on the same verifier is bitwise in output (by 2–3), faster task wall on long and code cohorts, no short-turn regression.
5. **Controller V3:** frozen cost table, calibrated per-source acceptance, shadow scoring, lookup+DFlash2 fusion; DSpark V-reuse re-qualified on the invariant base (expected bitwise-neutral now).
6. **Then, by measured m:** small trees from selector second-best edges and suffix branches; drafter head on helpers; Saguaro-style pre-drafting if B5 lag-1 acceptance supports it.

Re-profile after every release; the critical path will move from verifier attention toward MoE, dense and launches, and then toward the drafter.

## 6. Risks and open questions

- Q4_0 target lowers DFlash2 acceptance (llama.cpp H200: 2.06× BF16 → 1.15× Q4_K_M, secondary source; z-lab advises block ≤5 on quantized targets). B5 decides block size and whether DFlash2 beats DSpark below ~8K.
- No published DFlash2 numbers for tool calls or long context; the llama.cpp fork shows a small gain at 26.7K. On gfx906 the flat D is expected to change that, but this is unverified.
- WIRV may require moving T1 off its specialised kernels (GU R4, tail MoE), which costs T1 speed. B2 quantifies the trade before committing.
- RoPE θ 10000 with absolute positions up to 256K in the drafter: check that drafter acceptance does not collapse at very long positions (B5 at 64K/128K).
- The Reddit "3×" claim could not be read (blocked); the llama.cpp fork's own numbers are 1.47–1.55× overall and ~2.7× on one code prompt (2×RTX 3090, Q4_K_M).
