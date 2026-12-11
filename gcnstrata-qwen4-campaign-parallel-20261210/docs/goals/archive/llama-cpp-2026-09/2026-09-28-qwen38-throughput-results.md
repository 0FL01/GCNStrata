# Qwen3.8 throughput hypothesis results

Execution contract: [2026-09-28-qwen38-throughput-hypotheses.md](2026-09-28-qwen38-throughput-hypotheses.md).
This is an evidence report, not a separate execution contract. Update each R before moving to the next one. R0-R3/R6 measurements are complete; R11 now deploys the latest streaming source on explicit user approval. R4 cap2, R5/R7/R8 and R9 attribution remain unresolved; R10 primary is blocked by batch-dependent arithmetic. Remote access was restored on2026-09-29; the historical outage is recorded below.

## Evidence location and common baseline

Remote source: `/home/bench/src/mx-llama.cpp-b10808`, master, with isolated source worktrees identified per experiment. Raw records, commands, fixtures, binary hashes and bounded profiles: `build-throughput-qualification/` under that source tree. GGUF, production preset and API secret remain unchanged. Initial experiments retained the originally stopped service; later explicit R2/R11 rollout sections describe production image changes. ComfyUI remains disabled by user order.

Real preset: Qwen3.8 Flash Next legacy GGUF, layer split1,1, canonical CPU routed experts, ranked cache112/inserts2, MTP2 on ROCm1, context131072, batch/ubatch1024, t/tb16, FA on, q4_0 KV, DIO/lazy off. Production's seven whitelisted environment settings are fixed. Q4 planar remains off. Requests use greedy/seed42, no prompt-cache reuse and fixed token arrays; automatic warmup is uniformly disabled in isolated benchmark containers and replaced by explicit identical requests. The server's rollback-capability probe still admits experts before requests, even without MTP; server startup-only is not empty-cache cold.

## R1 - reset and no-copy: verified CPU win, not a TG win

Changes: `23e349eb81` resets only per-request ngram context/cache_size; `358b8ed7b0` removes three drafting map copies through const references and an empty fallback. Both pushed. Dynamic/static persistence, hash, thresholds, format and draft8 are unchanged.

Checks: supplied stale-slot regression failed before reset and passed after; four deterministic non-tie cache modes passed; representative build and parser CTest passed; host ASan+UBSan parser passed. Raw evidence: `r1-red-green.json`, `lookup-summary.json` and the20 lookup records.

Five repeats per version/mode, same corpus/tokenizer and same static cache:

| Lookup mode | Old median us/drafted token | New median | Speedup |
|---|---:|---:|---:|
| No static cache | 1.913874 | 0.980003 | 1.95x |
| Same12.7 MB static cache | 15.645911 | 1.616644 | 9.68x |

Drafted/accepted counts match in all repetitions:244734/64249 without static,253185/75867 with static. Cache load time did not improve (median253.96 vs378.68 ms); whole-model loading dominates wall time. Peak RSS118.2-118.6 GiB under the identical CPU/mmap micro load. Decision: keep correctness/no-copy changes; do not claim an end-to-end gain or import the deferred full container stack.

## R0 - representative baseline and bounded profile: verified

Source tracing `fa5b52efd1` pushed. Tracing is opt-in and does not remove producer waits. Two fresh MTP2 loads with equal explicit warmup, diagnostics off:

| Fixed fixture | Weighted PP tok/s | Weighted TG tok/s | MTP acceptance |
|---|---:|---:|---:|
| PP512 then TG512 | 97.414 | 20.796 | 97.95% |
| PP4096 then TG512 | 170.961 | 23.545 | 100% |
| PP16384 then TG512 | 164.016 | 19.100 | 100% |
| Novel8220 then TG512 | 176.625 | 14.157 | 69.51% |

Weighted TPS uses summed tokens/time; generation uses predicted_n-1 to match the server timer. All repeat requests,512-token outputs and speculative counters match exactly. These are baseline numbers, not an optimization win and not transferable to the prior TP2/CPU36 planar configuration.

Separate8196-prompt/64-generated profile:8259 target hidden-row getter drains total4.576 ms, all with no queued tokens;21 cache updates upload5.508 GB across all projections and take268.582 ms. Necessary producer waits remain. Aggregated API durations are not additive request savings. All wide-prefill cache fingerprints remain unchanged. `common_context_can_seq_rm()` decodes two zeros and admits96 slots even with `--no-warmup` and TARGET_ONLY. True-empty R2 probes therefore require direct target-context initialization without that server-only capability probe.

Haswell CPU plugin observed in all blocks. No OOM/collector errors. Sampled GPU1 max16,301,522,944 of17,163,091,968 bytes leaves about0.80 GiB aggregate free, not the largest contiguous block or exact transient peak. Major faults in measured requests were0-2 and not attributed to PLE; no PLE fault bottleneck established. Artifacts: `r0-summary.json`, `r0-candidate-manifest.json`, `request-fixtures.json`, raw request/resource/server files.

## R2 - same-device cache D2D reuse: verified warm PP win, cold neutral

Default-off `LLAMA_MOE_CACHE_PREFILL_D2D` uses a private read-only scheduler hook. Same-owner hits copy exact canonical expert slices asynchronously into the existing full-layout temporary; misses/unmatched owners retain H2D. Original group tails come from the canonical host neighbour, never the next cache slot. No new GPU storage, policy/routing/ID/layout/kernel change.

Final build and CTest2/2 passed, job1790619785857-182. The GPU gate has144 comparisons (192 total graphs) over Q4_0/Q4_1, widths1/4/64, broadcast/per-expert channels, disabled/cold/hit/owner-mismatch paths. All144 numeric results bit-exact; max NMSE and abs error0. Exact selected bytes and tails, successful real async D2D calls and unchanged cache payload/zero dummy verified.

Rejected fixture: duplicate [5,5] for one token races in existing wide `mmid.cu`; pure H2D repeat NMSE0.147234706 proves it is not a D2D defect. Tests now repeat IDs across tokens with distinct top-k per token. No helper change or threshold relaxation. See `r2-fixture-diagnosis.json`.

Four real-model profiles qualified using all ubatches within each recorded monotonic request window. PP512 is508+4, not one512-token decode; the collector's initial `StopIteration` was corrected without changing binary or data. Metadata/fingerprints are immutable throughout PP and equal between A/B; first token1032 is equal.

| PP512 cache state | A H2D bytes | B H2D bytes | B D2D bytes | Canonical tail bytes, both |
|---|---:|---:|---:|---:|
| TARGET_ONLY startup probe,96 resident slots | 41,842,470,400 | 41,716,928,000 | 125,542,400 | 8,486,400 |
| MTP2 after fixed warmup,5199 resident slots | 42,542,158,336 | 36,172,263,936 | 6,369,894,400 | 8,679,936 |

H2D+D2D byte budgets are exactly conserved. Warm D2D replaces about15% of total expert transfer bytes;6849 actual cached-slice copies,17373 misses in eligible same-owner entries. This is mechanism evidence, not a throughput win. Raw profiles: `r2-profile-summary.json`, `r2-profile-diagnosis.json`.

Diagnostics-off server A/B/B/A completed in job1790620930804-195, exit0,38m24s, eight fresh loads on the same frozen binary. All24 measured responses are valid. Warm MTP2 has equal warmup,512 output tokens, speculative counters and actual verify histograms in all four variants:

| Warm MTP2 fixture | A PP tok/s | B PP tok/s | PP change | A post-PP TG | B post-PP TG | TG change |
|---|---:|---:|---:|---:|---:|---:|
| PP512 + TG512 | 96.976 | 104.111 | +7.36% | 23.396 | 23.035 | -1.54% |
| PP4096 + TG512 | 170.896 | 182.952 | +7.05% | 23.568 | 23.642 | +0.31% |
| PP16384 + TG512 | 164.064 | 176.013 | +7.28% | 19.067 | 19.071 | +0.02% |

Both B PP repeats beat both A repeats for each warm fixture. This establishes a workload-specific PP gain, not a TG gain or universal speedup. Two repeats per variant do not establish broad statistical significance. Startup-only TARGET_ONLY controls retain96 probe-admitted slots: PP4096 +0.24%,PP16384 +1.20%; PP512's apparent +27.99% is confounded by large first-request A/A variance (81.65 vs55.62 tok/s) and is not accepted as a feature benefit.

`r2-summary.json` and `r2-manifest.json` preserve all requests, binary identities and arithmetic. No rebuild occurred during the measured series. After it finished, job1790622915853-236 verified frozen identities, built the new manual `test-moe-cache-prefill` and rechecked all existing binary/library hashes unchanged. This direct harness creates a fresh target context per PP512/4096/16384, retains cache112/inserts2, avoids the server-only rollback probe and performs post-PP greedy TG512. No sidecar or custom common threadpool is attached; compare manual A/B within this category, not its absolute TG against HTTP/MTP2.

Cold orchestration completed with exit0 after40m12s. Both empty-map profiles have resident/steps/admissions/evictions0 throughout wide PP, one unchanged fingerprint, identical861446333440 H2D bytes and174167040 canonical-tail bytes, and zero D2D bytes. Every initial full-vocabulary F32 snapshot is byte-exact across A/A, B/B and A/B. All512 generated tokens match in each of the12 timed cold records.

| Truly empty target-cache fixture | A PP tok/s | B PP tok/s | PP change | A inclusive post-TG | B inclusive post-TG | TG change |
|---|---:|---:|---:|---:|---:|---:|
| PP512 + TG512 | 81.868 | 81.139 | -0.89% | 15.944 | 15.876 | -0.43% |
| PP4096 + TG512 | 176.952 | 177.548 | +0.34% | 13.809 | 13.576 | -1.69% |
| PP16384 + TG512 | 167.952 | 168.069 | +0.07% | 10.229 | 10.132 | -0.95% |

Cold post-TG uses generation wall time, normalized by predicted_n-1. `llama_perf.t_eval` excludes synchronous cache-step uploads and CPU argmax, so its higher perf-only rates are retained in raw evidence but not reported as whole-generation throughput. The final collector `summarize-r2-final.py` passed (`1790625391886-247`, exit0), rechecking logits/tokens, byte budgets and all12 resource blocks; outputs `r2-final-evidence.json`.

Resources: all12 blocks observed the Haswell plugin and had no collector errors or OOM. Sampled GPU0/1 peaks12,984,393,728/16,298,373,120 of17,163,091,968 bytes; host RSS peak80,291,979,264 bytes, minimum MemAvailable46,620,119,040 bytes; power limits190W, edge temperatures at most50/42C. These are sampled peaks and aggregate free memory, not exact transient peaks or the largest contiguous GPU block. One cold B2 load had a7,171,264,512-byte system swap peak and major faults before measured PP; residual request faults were also present. This is a cold-control limitation, not a demonstrated PLE cause or a prefault speedup.

Decision: retain the qualified default-off opt-in for this warm-prefill workload (+7.05-7.36% PP); cold PP is neutral at this repetition count, and no TG win is established. No production rollout. Source documentation was added at `docs/development/moe-cache-prefill.md` on the canonical host.

Final repeat before the outage: GPU test passed0.82s (`1790625715715-254`); parser failed in its network download check (`cannot make GET request`). After recovery, frozen binary hashes were unchanged and host-network parser/GPU2/2 passed in4.22s (`1790662667791-3`). Source/tests/doc committed/pushed as `8329049797ca5172d5ef5191bf3a79c73515879c` (`1790662713506-5`); clean HEAD=origin/master confirmed. R2 documentation and delivery are complete before R3.

## R3 - restricted shared Q6_K draft head: mechanism verified, no universal TG win

Only Qwen4EXP MTP reads the default-off `LLAMA_MTP_DRAFT_VOCAB_RANGES`. Full-K row views are projected before reconstruction into full F32 logits with excluded original token IDs at negative infinity. The target graph/head/verifier and pre-final-mixer hidden export remain unchanged. LoRA/scaled-head use is rejected explicitly rather than bypassing its transformations. Initial ranges `0:65536,248044:248320` project65,812 of248,320 rows; shared weights remain Q6_K and are not copied or requantized.

Build/parser/mask/R2 CTest3/3 passed (`1790664621768-65`,2.64s). The mask test performs90 CPU/ROCm0 comparisons across widths1/2/3/4/8, three masks and three replays: kept rows are bit-exact, all omitted IDs are negative infinity, max NMSE/abs0. `r3-unit-evidence.json` uses separate stdout/stderr to avoid one interleaved log line; no test or threshold was disabled.

An initial collector rejected raw drafter bookkeeping acceptance versus server API acceptance. Source proves that the callback receives replay's corrective token before the server subtracts it. Metadata-only accounting now preserves the original callback/state and exposes raw callback acceptance, replay corrections, true proposal acceptance and corrected per-position totals. Every new request's proposed/accepted/position totals and committing-call counts reconcile with the API. The old rejected profile is retained, not mixed into the rebuilt `r3v2` measurements.

Bounded full/restricted profiles: head medians1400-1405 ->385-386 us, about3.6x. These are scheduler/subgraph/completion-inclusive intervals, not GPU-only kernel times. Throughput runs disable the head callback; source end-of-request statistics are enabled equally in both variants. Production preset/env, identical warmup128, greedy seed42 and frozen binaries remain constant; D2D and planar Q4 are both off.

Four fresh A/B/B/A loads with512 generated tokens per class completed in `1790664731053-69`, exit0,23m21s:

| Class | A observed TG tok/s | Narrow B observed TG | Change | A / B acceptance | Baseline tokens covered |
|---|---:|---:|---:|---:|---:|
| English | 14.706 | 15.588 | +6.00% | 62.90 /65.22% | 96.29% |
| Russian | 16.260 | 13.795 | -15.16% | 67.58 /46.25% | 52.93% |
| Rust/C++ | 21.799 | 22.200 | +1.84% | 89.88 /88.51% | 98.83% |
| JSON/tool | 20.807 | 23.781 | +14.29% | 88.03 /93.64% | 99.22% |

**Every AA and BB stream repeats exactly, but every AB stream differs. These observed variant runtimes are not strict matched-output TG wins and cannot be attributed solely to head bandwidth.** Aligned AB positions out of512 are13/13/252/124 respectively. Mean source draft us/proposed token falls3801 ->2660,4329 ->2630,3829 ->2655,3893 ->2661, but changed proposals, replays, target verification widths and cache histories affect whole generation. No universal/default-on or production rollout is qualified.

Resource collector passed (`1790666239783-77`): Haswell plugin present, no collector errors/OOM, sampled peak RSS79,973,675,008 bytes, minimum MemAvailable47,169,875,968, system swap peak327,680; GPU0/1 sampled peaks12,560,134,144/15,838,957,568 of17,163,091,968 bytes each, power limits190W. Fault brackets are10-second samples, not PLE-attributed; some final requests lack a complete bracket. These are not exact transient peaks/largest free blocks. Raw `r3v2-manifest.json`, `r3v2-summary.json`, per-class requests/source summaries, resources and `r3v2-resources-summary.json` are preserved.

The separate same-binary `0:196608,248044:248320` control keeps196,884 rows (79.29%). Its coarse prefix covers92.77% of Russian baseline output IDs, whereas131072 covers only56.45%; it is not a fitted token whitelist. Profiles plus fresh A/B/B/A completed (`1790666524563-80`,exit0,23m09s), without a rebuild or stacked optimization. Head medians1401-1403 ->1122.5-1125.5 us, about1.25x, with exact source/API accounting.

| Class | A TG tok/s | Wide B TG | Change | A / B acceptance | Equal aligned A/B tokens |
|---|---:|---:|---:|---:|---:|
| English | 15.001 | 14.579 | -2.81% | 62.90 /62.90% | 512/512 |
| Russian | 16.208 | 15.683 | -3.24% | 67.58 /63.96% | 32/512 |
| Rust/C++ | 21.821 | 18.779 | -13.94% | 89.88 /81.36% | 208/512 |
| JSON/tool | 20.989 | 21.044 | +0.26% | 88.03 /93.37% | 52/512 |

All wide A/A and B/B streams match; only English A/B is identical. English B repeat TG15.058/14.130 itself varies substantially, so its negative weighted change is not asserted as a statistically established loss. Other classes have changed target/verify/replay/cache histories; observed rates are not clean head-only effects. Baseline coverage is100% for English/Rust/JSON and92.77% for Russian, but baseline output coverage does not guarantee unchanged draft proposals. Source us/proposed falls3790 ->3538,4351 ->3905,3836 ->3567,3869 ->3656.

Wide resource collector passed (`1790668751954-119`): all four blocks have Haswell, no collector errors/OOM, sampled RSS peak79,975,534,592 bytes, minimum MemAvailable46,757,437,440, system swap peak327,680; sampled GPU0/1 peaks12,560,183,296/15,838,953,472 of17,163,091,968,190W limits, edge temperatures at most44C. Sampling/major-fault limitations are the same as the narrow run. `r3-wide-summary.json`, `r3-wide-resources-summary.json` and frozen manifests preserve complete raw timings, per-source calls/positions, verify histograms and resource samples.

**Final decision: R3's head-cost mechanism is verified; neither tested range qualifies as a universal or strict matched-output TG improvement. Retain only a clearly experimental default-off knob, with language/acceptance warnings; no production rollout.** Final unchanged-binary parser/mask/R2 CTest3/3 passed (`1790668893047-126`,2.65s), and both measured manifests' binary/library/fixture/configuration identities were rechecked (`1790668862664-125`). Metadata increment `1ce666ca5d` and helper/model/profiler/test/doc increment `fa017e1889` were committed/pushed; clean HEAD=origin/master `fa017e1889aa45f7d7d1f94696c636d3add0ecc0` confirmed (`1790668986949-129`). Source usage/evidence is in `docs/development/mtp-draft-vocab.md`. R3 is documented before R4.

## R4 - four speculation arms and slot reuse: in progress

Metadata-only increment `43dec4acba` exposes successful target-decode calls/tokens/widths, replay verification and separately classified target/draft rollback restores and draft pre-verify checkpoint loads. It is gated by default-off `LLAMA_SPECULATIVE_STATS`; dispatch, checkpoints, sampling and ngram8 are unchanged. Build/parser/mask/cache CTest3/3 passed (`1790671235520-165`,2.71s). All four bounded profiles independently reconcile these fields against context/cache traces and source proposal/acceptance counters. Pre-verify draft loads are not rollback events; replay corrections, committing steps and actual verify calls are distinct.

Independent64-output profile counters (diagnostics, not primary throughput):

| Arm | C++8196 generation decode calls | Calls wider than3 | Draft proposed / accepted | Novel8220 generation decode calls | Calls wider than3 | Draft proposed / accepted |
|---|---:|---:|---:|---:|---:|---:|
| TARGET_ONLY | 63 | 0 | 0 /0 | 63 | 0 | 0 /0 |
| MTP2 | 21 | 0 | 42 /42 | 38 | 0 | 45 /29 |
| NGRAM8 | 15 | 11 | 63 /48 | 63 | 3 | 15 /0 |
| NGRAM8_THEN_MTP2 | 13 | 10 | 63 /50 | 33 | 1 | 48 /32 |

The NG8/hybrid copy profiles reduce target calls but often leave the1-3-token expert-cache path. In the novel hybrid profile, ngram proposes8 tokens with zero accepted; MTP contributes40 proposed/32 accepted. This is measured policy behavior, not a final TG claim. Complete per-source calls, timers, accepted positions, event counts and cache snapshots are in `r4v2-profile-*-source-summary.json` and `r4v2-profile-*-profile-summary.json`.

The frozen `r4v2` comparison has TARGET_ONLY, MTP2, NGRAM8_CONTEXT_ONLY and NGRAM8_THEN_MTP2. Non-MTP arms omit every sidecar option; no external lookup caches are supplied. Six immutable JSON/C++ copy-edit and novel8K/16K fixtures each generate512 tokens after the same explicit warmup. Two fresh interleaved repetitions per arm are followed by separate fresh-B/A->B checks and full-length tagged cache-accounting blocks. Primary throughput disables tracing; diagnostics are not substituted for its timing.

An MCP channel closure interrupted the first primary block. Process/container absence and unchanged boot/binary identities were verified; incomplete records were archived and excluded rather than pooled into results. Detached controller PID95186 completed all48 primary responses, eight separate slot-reuse blocks and24 full-length tagged cache responses, terminal complete2026-09-29T12:30:43Z. Its process/container are absent; log/status and launch metadata remain. Primary frozen binaries/libraries/plugins/fixtures were not rebuilt or changed.

| Fixture | TARGET_ONLY TG | MTP2 TG | NG8 TG | NG8 then MTP2 TG |
|---|---:|---:|---:|---:|
| JSON8233 | 13.086 | 22.317 | 15.509 | 15.484 |
| JSON16434 | 10.776 | 19.584 | 14.668 | 14.641 |
| C++8196 | 12.410 | 21.622 | 16.059 | 18.138 |
| C++16404 | 10.518 | 18.902 | 15.056 | 17.463 |
| Novel8220 | 13.137 | 13.984 | 9.886 | 12.462 |
| Novel16388 | 11.097 | 11.060 | 8.574 | 10.834 |

Weighted committed TG uses summed predicted_n-1 over generation time, two fresh repeats per arm. Every within-arm repeat stream matches. All four copy/edit classes also match across all arms (512/512 tokens); MTP2 is faster than both NG8 modes despite their fewer target calls. Novel cross-arm streams differ (aligned matches to TARGET_ONLY: MTP59/54, NG43/23, hybrid45/12), so novel variant rates are not strict matched-output speedups. Full PP/wall/source/acceptance/verify/event records remain in `r4v2-summary.json`.

The initial-primary resource collector passed (`1790681735705-369`): Haswell observed in every block, no collector errors/OOM; sampled RSS peak79,970,750,464 bytes, minimum MemAvailable46,800,068,608, system swap peak225,943,552; GPU0/1 sampled peaks12,996,587,520/16,323,571,712 of17,163,091,968,190W limits, edge at most52/43C. CPU/fault estimates use10-second sample brackets, not exclusive critical-path or PLE attribution; VRAM peaks are not exact transient peaks/largest free blocks. See `r4v2-resources-summary.json`.

### Separate real-server slot-reuse check

The same JSON copy/edit B request has2103 prompt tokens and512 output tokens. Eight fresh-load probes compare fresh B against unrelated A(2072 prompt/1024 output)->B, with no explicit warmup and identical startup probe96. Tagged diagnostics are enabled equally; these rates are not mixed into primary throughput.

| Arm | Fresh B TG | A->B TG | Proposed / accepted per B | Target generation calls | Wider than3 |
|---|---:|---:|---:|---:|---:|
| NG8 | 16.550 | 16.802 | 487 /418 | 93 | 86 |
| NG8 then MTP2 | 15.796 | 16.527 | 491 /418 | 93 | 84 |

**Every repeated and fresh-vs-A->B B stream is identical, with identical proposal/acceptance counts, per-position accepted counts, verification widths and replay counts. No stale-slot proposal/acceptance regression remains in this probe.** Both arms have15 target rollback/replay events per B. Hybrid source contributions stay NG485/412 and MTP6/6; its78 draft pre-verify loads and15 draft rollback restores remain separately classified. NG acceptance positions are72/71/68/66/44/43/27/27; hybrid NG72/70/66/64/43/43/27/27 plus MTP3/3.

Expert-cache persistence is intentional: fresh B starts with96 residents, A->B with5376. B's cache-hit delta increases773->2143 for NG and2099->4213 for hybrid, while routing/acceptance remains unchanged; this is not a requirement for cache fingerprints to match across histories. Source context-reset time after A is351/357 us (NG) or522/505 us (hybrid), versus1 us fresh. Full source/API/cache traces and both repeats are preserved in `r4v2-reuse-summary.json` and per-block raw artifacts; strict validation completed before the cache follow-up (`1790682701570-398`, `1790682716241-399`).

### Separate full-length cache accounting

Four fresh tagged blocks repeat every six-case512-output workload on the same frozen binary. All24 diagnostic streams match both primary repeats; successful target-decode/state/source counts reconcile independently. The following are exact per-request cache-counter deltas, **not primary timings or all PCIe traffic**. Upload GB is decimal; update ms is the cache-step counter, not recoverable DOWN overlap. Cache hits/routes observe only cache-enabled widths1-3; wide MMQ bypass and its host-weight transfers are not included in those counters.

| Arm / fixture | Observed hits / routes | Admissions / evictions | Upload GB | Update ms | Gen calls / wider than3 |
|---|---:|---:|---:|---:|---:|
| NONE JSON8K | 206527 /245280 | 25883 /25797 | 72.032 | 4187.066 | 511 /0 |
| NONE JSON16K | 202404 /245280 | 27530 /27530 | 76.591 | 4404.409 | 511 /0 |
| NONE C++8K | 190613 /245280 | 31612 /31612 | 87.962 | 5019.958 | 511 /0 |
| NONE C++16K | 189255 /245280 | 32467 /32467 | 90.333 | 5204.910 | 511 /0 |
| NONE Novel8K | 198673 /245280 | 27407 /27407 | 76.231 | 4188.885 | 511 /0 |
| NONE Novel16K | 205458 /245280 | 25634 /25634 | 71.288 | 3993.798 | 511 /0 |
| MTP2 JSON8K | 202060 /245280 | 13900 /13723 | 38.635 | 2028.648 | 171 /0 |
| MTP2 JSON16K | 200613 /245280 | 13878 /13878 | 38.574 | 2044.526 | 171 /0 |
| MTP2 C++8K | 192359 /245280 | 14595 /14595 | 40.556 | 2108.779 | 171 /0 |
| MTP2 C++16K | 192029 /245280 | 14646 /14646 | 40.699 | 2124.430 | 171 /0 |
| MTP2 Novel8K | 291989 /370080 | 20353 /20353 | 56.566 | 2918.633 | 267 /0 |
| MTP2 Novel16K | 336600 /403680 | 21096 /21096 | 58.640 | 3106.635 | 306 /0 |
| NG8 JSON8K | 4733 /8160 | 962 /910 | 2.673 | 134.968 | 98 /87 |
| NG8 JSON16K | 6309 /8160 | 689 /661 | 1.915 | 99.070 | 98 /87 |
| NG8 C++8K | 6543 /8160 | 925 /919 | 2.569 | 139.139 | 91 /76 |
| NG8 C++16K | 25120 /29280 | 1637 /1637 | 4.545 | 248.426 | 102 /65 |
| NG8 Novel8K | 198946 /246240 | 25311 /25311 | 70.393 | 3873.315 | 502 /42 |
| NG8 Novel16K | 208685 /252000 | 24259 /24259 | 67.478 | 3763.345 | 512 /44 |
| HYBRID8 JSON8K | 11903 /21120 | 1499 /1340 | 4.164 | 206.630 | 98 /82 |
| HYBRID8 JSON16K | 16753 /21120 | 1308 /1291 | 3.634 | 190.980 | 98 /82 |
| HYBRID8 C++8K | 13567 /17760 | 1106 /1106 | 3.073 | 156.560 | 79 /66 |
| HYBRID8 C++16K | 29494 /34080 | 1673 /1673 | 4.646 | 239.656 | 79 /55 |
| HYBRID8 Novel8K | 280614 /351840 | 19527 /19527 | 54.283 | 2852.992 | 285 /22 |
| HYBRID8 Novel16K | 300877 /354240 | 19011 /19011 | 52.840 | 2799.700 | 292 /26 |

Full before/after metadata fingerprints, counters, original token/width traces and equality results remain in `r4v2-cache-summary.json` and per-block profile summaries. Terminal status/process absence and clean canonical source were verified (`1790685228526-446`); all24 paired token checks and the table above were revalidated (`1790685389186-449`). No cache-size, admission, target-output or priority change was made in this initial series.

**This triggers the frozen conditional cap2 follow-up:** hybrid loses MTP2 on all required copy classes, and NG8 loses TARGET_ONLY on both novel classes. Preparation is isolated in `qwen38-ngram-cap-43dec`, with default8, priority/fallback, MTP2 and state-allocation semantics retained. Its separate production-feature build/parser gate started only after initial controller completion (`1790685346562-448`). The prepared six-arm controller will use one new binary for contemporaneous cap8/cap2/none/MTP2 comparisons, separate cap2 slot-reuse and tagged cache accounting; it is not yet launched. R4's final decision/documentation remain pending; these are complete initial numbers, not final cap results.

## R2 production rollout (deployed during R4 pause): working API with +7% PP

User selected rollout-first: preserve the completed cap2 block, pause the remainder, deploy the verified R2 PP win as the working API (new pinned image, D2D flag on in compose, Qwen/MTP2 loaded, API on 8080).

The cap2 controller (PID199008) was paused with SIGSTOP only after its current block (`r4cap-mtp2-1`) fully validated; its container was stopped/removed. It remains resumable via SIGCONT at the next scheduled block (`r4cap-ngram8-1`).

Release image built from a detached worktree at the exact pushed pin: `git worktree add --detach /home/bench/src/worktrees/qwen38-release-832 8329049797`, then `docker build -f Dockerfile-build-llama -t llama.cpp-gfx906:prefill-d2d-8329049797 .`. Image ID `sha256:ba40fad172ae...`; `--version` reports `0.3.0-dev` (build/commit show as unknown because the docker COPY context has no git history; the tag embeds the pin). The old image supports every preset flag used by the benchmark harness, so P/A arms run identical CLI arguments.

### P/A/B/B/A/P production-image benchmark (two fresh repeats per arm)

Arms: P = old production image `dflash-mtmd-zero-fill-30d15c9117`; A = new image with `LLAMA_MOE_CACHE_PREFILL_D2D=0`; B = new image with `=1`. Identical manifest preset (MTP2, layer112/inserts2, q4_0 KV, batch/ubatch1024, t/tb16), identical fixtures, explicit 128-token warmup, greedy seed42, fresh load per block, order P1/A2/B3/B4/A5/P6.

| Fixture | P PP tok/s | A PP tok/s | B PP tok/s | B vs A | B vs P |
|---|---:|---:|---:|---:|---:|
| PP512 + TG512 | 96.417 | 96.900 | 104.090 | +7.42% | +6.82% |
| PP4096 + TG512 | 170.806 | 170.934 | 182.794 | +6.94% | +7.02% |
| PP16384 + TG512 | 163.946 | 163.925 | 175.885 | +7.30% | +7.28% |

A vs P is within noise on every fixture (max |0.55%|): the new image without the flag is performance-identical to production. Post-PP TG is unchanged within run-to-run variation (e.g. PP4096: P 23.53, A 23.54, B 23.39). Every A vs B 512-token output stream is exactly equal (parity assert in summarizer). Both B repeats beat both A repeats per fixture. Raw evidence: `rollout-summary.json`, `rollout-image-manifest.json`, per-case `rollout-*.json`, `rollout-*-server.log`, resource samples.

### Compose rollout and live verification

`/home/bench/llama/docker-compose.yml`: image replaced with `llama.cpp-gfx906:prefill-d2d-8329049797` (comment records rollback = `dflash-mtmd-zero-fill-30d15c9117`), `LLAMA_MOE_CACHE_PREFILL_D2D: "1"` added to environment. `docker compose config -q` passed. Service started: `llama-server` Up on the new image; `docker exec` confirms the D2D env var inside the container; model loaded ("model loaded", "all slots are idle") with the real preset (MTP2 sidecar loaded per `/v1/models` args).

Live API check via authenticated request from inside the container: `/v1/models` lists `current` as loaded; `/completion` (model `current`, 48 tokens, temp0/seed42) returned coherent Fibonacci content with finite timings. `rocm-smi`: both GPUs hold the model (VRAM 12.54/15.81 GB of 16 GiB), temps 37-46C, idle after the request. Server logs contain no errors.

Production status: the compose service now runs the qualified R2 win (warm prefill +~7%). The user-facing API on port 8080 is live. The cap2 conditional experiment remains paused at a clean boundary and can be resumed independently.

## Focused PP: source preservation and R9 diagnostics

Before new experiment edits, all29 llama worktrees were audited (27 clean, two dirty). All12 existing source/test changes were committed and atomically pushed as separate snapshots: `wip/qwen38-async-down-snapshot-20260929` at45b3774e1d5c01ec522eab79f902879c41f3e663 and `wip/qwen38-ngram-cap-snapshot-20260929` at24f22bee88d1c626290578bc170241badf4f46ef. The original detached worktrees, cap manifest HEAD/diff/binary identities, canonical master43dec4acba and protected refs were retained unchanged. Snapshots do not establish qualification or merge approval.

### Iteration 1: deployed-image device trace failed during warmup

The owned diagnostic harness `build-throughput-qualification/run-pp-owner-profile.py` used the exact deployed image `prefill-d2d-8329049797` (image ID `sha256:ba40fad172ae3f0f6d05dc37f93096ab06f2abcf4cd7c293ab304dd532d0a998`), existing fixed fixtures/preset, MTP2 and D2D=1. Requests/GPU idle were checked before stopping production. No source, preset, model, image or graph-mode change was made. Diagnostic environment: `GGML_SCHED_DEBUG=2`, `GGML_SCHED_TIMING=1`, interval1, `LLAMA_THROUGHPUT_TRACE=1`, verbosity5. Entry point: `rocprofv3 --kernel-trace --memory-copy-trace --hip-runtime-trace --output-format csv --stats ... -- /app/llama-server`.

Job `1790706275653-12` loaded the model in117.18s, but its controlled128-output warmup stalled: request/slots did not respond, GPU use stayed0%, and no profiler files were flushed. The server process remained alive with CPU activity. This establishes failure under this instrumentation, not its root cause or a PP/TG regression. The owned container was stopped (`1790706611724-21`); its final state was exit137, `OOMKilled=false`. Cleanup raced that stop and failed on the closed `/slots` endpoint, so automatic restoration did not execute. Manual recovery (`1790706700564-25`, exit0) collected logs/final state, removed only the test container and restored the original production image/model. Compose/models.ini hashes and image ID matched preflight; authenticated model-loaded and idle checks passed.

Evidence: `pp-owner-profile-1-{manifest,command,load,status,resources,final-state,restored}.json` (resources are `.jsonl`), `pp-owner-profile-1-server.log`, empty `pp-owner-profile-1-rocprof/`. Status is `failed_recovered`; no timed response or performance win is accepted. The next iteration removes only `rocprofv3`, preserving graph mode and scheduler diagnostics to obtain a current-model placement census independently of device tracing. The harness now explicitly stops its failed owned request before cleanup to avoid the observed shutdown race.

### Iteration 2: current-model owner mismatch confirmed without the profiler

`pp-owner-profile-2` removed only rocprofv3 from the deployed-image diagnostic. With the same graphs/preset/fixtures and scheduler tracing it completed128-output warmup, then PP512/4096/16384 with one output each. Original production was restored with matching image/config hashes and model-loaded/idle checks. `summarize-pp-owner-profile.py` reconciles every target decode with monotonic request windows, all prompt tokens and unchanged cache fingerprints.

| Fixture | Wide ubatches | Logged expert assignments, all ROCm0 | ROCm1-owner mismatches | H2D bytes | D2D bytes |
|---|---:|---:|---:|---:|---:|
| PP512 | 1 (508; tail4) | 144 | 69 | 36,172,263,936 | 6,369,894,400 |
| PP4096 | 4 (1024/1024/1024/1020; tail4) | 576 | 276 | 150,159,776,768 | 19,861,401,600 |
| PP16384 | 16 (15x1024/1020; tail4) | 2304 | 1104 | 588,884,572,160 | 70,193,766,400 |

The router/cache owner map is layers0-24=ROCm0,25-47=ROCm1, not an assumed24/24 split. Each wide decode logged exactly48x3 expert assignments; all were ROCm0. Warm resident5199 and fingerprint5dbbe01cefec401d remain unchanged across PP. This confirms the current Q4_0 placement problem independently of the historical UD-Q3 trace. Counts describe scheduler assignments, not a device-kernel census. Bytes exactly reproduce the prior warm PP512 budget, but per-peer eligible resident-byte accounting is absent in this image;69/144 mismatches is not a predicted gain.

Haswell plugin confirmed; sampled GPU0/1 peaks12,852,658,176/16,229,445,632 bytes, RSS79,970,668,544 bytes. GPU1 headroom is aggregate/sampled, not an allocator-fit proof. Instrumented PP times5.185/25.191/98.210s are not A/B speedups. Scheduler host intervals put non-graph waits at4.108/20.521/78.147s, but include required producer/copy/compute waits; they are not removable savings or isolated device-transfer times. Device timeline remains uncollected after iteration1 and must not be inferred from these aggregates.

Evidence: `pp-owner-profile-2-{manifest,command,load,warmup,pp_512,pp_4096,pp_16384,summary,status,final-state,restored}.json`, resources `.jsonl`, server log and collector. Decision: proceed with a separately controlled default-off owner-aware candidate using existing cache-owner metadata; preserve offload thresholds, MMQ, bytes/tails and fallback. Add only the missing peer-resident/peer-H2D accounting to existing opt-in scheduler diagnostics. First verify on two GPUs and qualify real-model memory fit before throughput. No staging/cache-policy/microbatch change is stacked.

### Iteration 3: owner placement fits, but broad warmup parity fails

The isolated `feat/qwen38-pp-owner-43dec` prototype adds default-off `GGML_SCHED_MOE_PREFILL_OWNER=1` in the existing host-weight offload selection, using the private cache-owner lookup and unchanged supports/offload checks. Explicit assignments and unsupported owners retain their original paths. Existing opt-in timing now separates peer-owner H2D bytes and resident slices missed because of placement; the D2D same-owner rule, canonical grouping/tails and MMQ code are unchanged. Only `ggml/src/ggml-backend.cpp` and the nearest `tests/test-moe-cache-sched.cpp` changed. The initial prototype is preserved/pushed as WIP commit179607c2d4, not merged or qualified for rollout.

The isolated production-feature build passed (`1790707712764-57`,51s). The existing GPU test ran with owner0 and owner1: each retained144/144 bit-exact comparisons, NMSE/absolute error0, and passed the added two-device placement/canonical-byte/cache test. `pp-owner-fit-1` (owner1, `1790707908778-62`) loaded the real model/preset in107.39s, completed warmup128 and PP512/4096/16384, and restored production unchanged. Runtime libraries/Haswell plugin were verified from the isolated build, not accidentally loaded from canonical binaries. At16K, assignments are1200 ROCm0 and1104 ROCm1 with zero owner mismatches; H2D495.344GB and D2D163.613GB. Memory fit is observed for this run, not a universal allocation guarantee.

`pp-owner-fit-2` (owner0, `1790708252759-68`) used the same frozen binary/patch and reused the unchanged successful GPU gates. It reproduced all128 production warmup tokens and its speculative counters. Owner1 instead matched only108/128 tokens, first differing at position108; resident cache state before PP512 was4992 versus5199. Both variants matched the32 PP512 output tokens and the single first tokens at4096/16384, but this does not erase the warmup/history difference. The short instrumented diagnostic timings are NOT accepted as a pure PP/TG speedup; no TG512 comparison has run.

The new owner0 diagnostics quantify the opportunity without inferring it from operation counts:

| Fixture | Peer-owner H2D bytes | Of these, valid resident-slice bytes |
|---|---:|---:|
| PP512 | 20,010,283,008 | 5,814,374,400 |
| PP4096 | 84,939,078,144 | 23,439,974,400 |
| PP16384 | 337,160,033,280 | 90,563,788,800 |

4096/16384 follow the32-token PP512 response here, unlike iteration2's one-token response; their cache histories must not be pooled. All production restorations matched configuration/image and model-loaded/idle checks. Evidence: `pp-owner-fit-{1,2}-{manifest,command,load,libraries,warmup,pp_512,pp_4096,pp_16384,summary,status,final-state,restored}.json`, resource `.jsonl`, server logs, gate0/1 logs, and the collector. Device timeline remains unavailable.

Decision: reject the broad prototype as a clean matched-state performance comparison. The materially different next candidate limits owner preference to wide batches >=64, leaving the small42+4-token warmup and decode placement unchanged; the offload eligibility threshold itself is unchanged. Extend the same two-device test with the observed42-token fallback, repeat affected gates, compare real warmup, and use the existing direct-prefill full-vocabulary F32 snapshots before primary throughput. Wide arithmetic/routing parity is not presumed from the small unit test and will not be relaxed to claim a gain.

### Iteration 4: wide-only policy fails real-model full-logit parity

The refinement limits owner preference to `MUL_MAT_ID` width>=64 and leaves the existing offload eligibility unchanged. The same nearest two-GPU test now checks both42-token fallback and64-token owner selection with byte-exact float comparison. The affected production-feature server/scheduler/direct-prefill targets built successfully (`1790708937444-87`); both owner flags passed the GPU gate (`pp-owner-cold-1-gate{0,1}.log`). The source is preserved/pushed as isolated WIPb6a7f5f38e, not merged or rollout-qualified.

`run-pp-owner-cold.py` reuses the existing `test-moe-cache-prefill` and `run-r2-cold.py` machinery, fixed token fixtures and one frozen binary/library set. Both arms keep D2D=1, original fusion/graphs, and fresh target-only contexts with truly empty cache. This is a correctness diagnostic, not HTTP/MTP TG or primary throughput. Each case snapshots all248320 finite F32 vocabulary logits before its one generated token.

| Fixture | Full logits byte-exact | NMSE | Maximum absolute difference | First token, both |
|---|---|---:|---:|---:|
| PP512 | No | 0.0208224991 | 1.48616219 | 1032 |
| PP4096 | No | 0.0238667376 | 1.68605042 | 1032 |
| PP16384 | No | 0.0202611636 | 1.29058236 | 1032 |

Job `1790709154431-92` completed as `gate_failed_recovered`: cache resident/steps/admissions/evictions stayed0 and the fingerprint stayedf7e0790f207a0da5 in both arms. Thus unequal warmup/admission history alone cannot explain this failure. Original production was restored with unchanged configuration/image, loaded model and idle slot/GPU checks. The same first token is insufficient to establish arithmetic parity; no apparent diagnostic timing delta is accepted as a PP gain.

Evidence: `pp-owner-cold-1-{manifest,comparison,status,restored}.json`, flag0/1 raw records/logs/resources, per-case `.f32` files, existing GPU-gate logs and the ignored controller. Next diagnostic (`pp-owner-cold-2`, job1790709991666-101): repeat the real-model owner0/1 comparison with existing `GGML_CUDA_DISABLE_FUSION=1` in BOTH arms, preserving all other controls. This localizes whether graph fusion accounts for the arithmetic difference; disabling fusion is not a qualified fix or speedup. Unchanged elementary GPU gates are reused by binary identity, not rerun; production restoration remains part of the controller.

### Iteration 5: fusion control isolates the failing arithmetic path

`pp-owner-cold-2` (`1790709991666-101`, exit0,10m45s) used the unchanged wide-only binary, fresh empty target contexts and exactly the same three token fixtures, with existing `GGML_CUDA_DISABLE_FUSION=1` in BOTH owner0/1 arms. All248320 F32 logits are byte-exact on PP512/4096/16384: NMSE0 and maximum absolute difference0 in every case. Original production was restored with its unchanged image/config and model-loaded/idle checks. Elementary GPU gates were reused only after frozen binary identities matched iteration4. This is a successful causal diagnostic, not a fusions-off rollout or throughput win.

Comparison of iteration3's first508-token scheduler-assignment blocks (`pp-owner-fit-{1,2}-server.log`) finds4989 common non-view node IDs;322 change backend, including69 expert matmuls and253 non-expert nodes. The latter are23 layers of SWIGLU, weighting MUL and nine expert-combine ADDs. Placement expansion therefore changed more than just the requested matmuls. Together with the fusion control this justifies a narrower next source iteration: choose the ordinary baseline assignments first, then apply the owner preference only to eligible unforced wide expert matmuls, keeping the other operations' placement unchanged and maintaining views on their actual source backend. Do not globally disable fusion or change MMQ/reductions to hide the failure; repeat full-model default-fusion parity before primary throughput.

Evidence: `pp-owner-cold-2-{manifest,comparison,status,restored}.json`, flag0/1 records/resources/logs and per-case F32 files; current prototype remains default-off/unqualified. Copy/compute device timeline and primary TG512/performance are still pending.

### Iteration 6: deferred matmul-only owner policy passes default-fusion arithmetic

Owner preference now runs after ordinary placement, before split construction, only for eligible unforced/unallocated wide expert matmuls. Views follow their reassigned sources; GLU/weighting/reductions retain baseline placement. No CUDA/HIP kernel, fusion switch, routing, cache policy or ubatch change. The nearest two-GPU regression adds a reshape and identity scale, asserting matmul owner, original auxiliary placement, correct view backend, canonical payload/tails and bit-exact output. Its first attempt checked the scale's already-rewritten copy input instead of the original view and stopped before model inference (`1790711154435-119`); the assertion was corrected to retain the original view pointer, without weakening the invariant. Production restoration passed after that test failure.

Builds `1790711019012-114` and `1790711247348-123` passed. Both flag0/1 GPU gates passed, including the original144 bit-exact comparisons and the42-token fallback/64-token owner cases. `pp-owner-cold-4` (`1790711383561-127`, exit0,11m29s) then compared fresh empty target contexts with DEFAULT fusion settings and D2D=1 in both arms:

| Fixture | Full F32 logits compared | Bit-exact | NMSE | Max absolute difference |
|---|---:|---|---:|---:|
| PP512 | 248320 | yes | 0 | 0 |
| PP4096 | 248320 | yes | 0 | 0 |
| PP16384 | 248320 | yes | 0 | 0 |

Flag0 hashes also match the earlier iteration4 flag0 snapshots. Mechanism remains active, not a no-op: paired cold logs conserve861446333440 H2D bytes and174167040 canonical-tail bytes, with zero D2D in both empty-cache arms; `peer_h2d_bytes` changes431701696512 ->0. Thus owner reassignment occurs without changing the selected canonical weight budget or full-model arithmetic. These aggregated diagnostic counters are not time savings. The original production image/config and model-loaded/idle checks passed again.

Source tree committed/pushed as `d32455ee15` on `feat/qwen38-pp-owner-43dec`, without rebuilding or changing the already-frozen binaries. Raw manifests retain their precommit parent/patch identity. No merge or production rollout. Evidence: `pp-owner-cold-4-{manifest,comparison,status,restored}.json`, flag0/1 records/resources/logs/F32 snapshots and GPU-gate logs; the failed test attempt remains under `pp-owner-cold-3-*`. Next: `pp-owner-fit-3` (`1790712526261-138`) reuses gates only after binary/library/patch identity checks, validates warmup128 tokens and speculation against the packaging-qualified flag0 reference, then checks real MTP2 memory/placement before uninstrumented primary A/B.

### Iteration 7: warm MTP2 parity and owner mechanism qualify; primary speed unresolved

`pp-owner-fit-3` (`1790712526261-138`, exit0,6m48s) completed the actual MTP2 preset and restored production unchanged. Warmup128 output tokens and all four speculation fields match the packaging-qualified flag0 reference: draft86/accepted75,43 verify steps, widths2:7/3:48. PP512's32 output tokens and the single outputs for PP4096/16384 also match. The first508-token assignment window has5120 common nodes; only69 non-view nodes change backend, all `MUL_MAT_ID`. The253 unintended auxiliary changes from the initial prototype are absent.

| Fixture | Flag0 H2D bytes | Flag1 H2D bytes | Flag0 D2D bytes | Flag1 D2D bytes |
|---|---:|---:|---:|---:|
| PP512 | 36172263936 | 30357889536 | 6369894400 | 12184268800 |
| PP4096 | 148924115968 | 125484141568 | 21097062400 | 44537036800 |
| PP16384 | 584596469760 | 494032680960 | 74481868800 | 165045657600 |

H2D+D2D and canonical tails are exactly conserved against `pp-owner-fit-2`. Cache fingerprints also match:5199 residents/5dbbe01cefec401d before PP512,5332/fb5380049dae7321 for later fixtures. All wide matmuls match their owners (75/69,300/276,1200/1104 on ROCm0/1); peer H2D counters are0. PP itself leaves the cache unchanged. Peak sampled VRAM12921282560/16305500160 bytes and RSS79969689600 bytes fit the model; sampled GPU1 headroom is not an allocator guarantee.

Diagnostic PP speeds101.83/159.02/165.57 tok/s versus the preceding control approximately98.83/174.76/167.15 are NOT a primary gain or regression: this is one instrumented pass, not fresh balanced timing repeats, and it has only32/1/1 output tokens. Activation P2P and device copy/kernel durations remain unmeasured. Evidence: `pp-owner-fit-3-{manifest,libraries,warmup-parity,summary,status,restored}.json`, raw requests/log/resource samples, paired flag0 artifacts. Frozen candidate source tree is `d32455ee15`; no production rollout.

User paused for a profit report after the last diagnostic request had finished and automatic restoration had already begun; no new experiment was launched during the pause. On "Продолжить", next is diagnostics-off A/B/B/A on this unchanged tree/binaries, D2D=1 in both arms, identical warmup128 and PP512/4096/16384 each followed by TG512. No compilation or competing workload during measurement.

### Iteration 8: diagnostics-off owner A/B/B/A — small PP win, long PP neutral

`pp-owner-primary-1` (`1790713895477-156`, exit0,23m57s) completed four fresh MTP2 loads in owner0/1/1/0 order on the unchanged `d32455ee15` binary/library set. Both arms retain D2D=1, original fusion/graphs, batch/ubatch1024/cache112/inserts2, the same fixed fixtures,128-output warmup and512 outputs after each PP. Scheduler/throughput/speculation diagnostic switches were off. No build or competing benchmark ran during the series. Every warmup and all12 primary responses have identical tokens and the four speculation counters across repeats/arms.

| Fixture + TG512 | Owner0 PP tok/s | Owner1 PP tok/s | PP delta | Owner0 TG tok/s | Owner1 TG tok/s | TG delta | Full wall delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| PP512 | 103.613 | 106.941 | +3.211% | 22.906 | 24.860 | +8.531%* | -6.988%* |
| PP4096 | 182.785 | 182.810 | +0.014% | 23.847 | 23.603 | -1.023% | +0.497% |
| PP16384 | 175.916 | 175.848 | -0.038% | 19.151 | 18.975 | -0.923% | +0.241% |

PP/TG are token/time-weighted over two repeats; TG uses511 evaluated intervals for512 outputs. Full wall is the mean inclusive request time. Both owner1 PP512 repeats (107.198/106.685) beat both owner0 repeats (103.226/104.004). Long PP is neutral. *PP512 TG's first owner0 repeat is21.254 versus24.837 for its second and24.891/24.828 for owner1: the aggregate8.531% and wall delta are dominated by that unreplicated slow control, so are NOT a qualified TG gain. Later fixtures show approximately1% lower TG with owner1, not a TG improvement. No repeat is discarded or silently substituted.

Decision: owner reassignment is correctness-qualified and has a limited measured PP512 win, but does not accelerate the focused4096/16384 prompts. Retain the isolated opt-in/default-off source; do not merge/roll out as a broad PP winner. Substituting90.564GB of diagnostic H2D with D2D did not imply a primary long-PP gain. Keeping auxiliaries at their arithmetic-qualified baseline placement introduces cross-device edges; activation bytes/device critical path are still unmeasured, so cancellation by P2P remains a hypothesis, not a proved cause.

Original production was restored with its exact image/config, loaded model and idle slot/GPU checks. Evidence: `pp-owner-primary-1-{manifest,summary,status,restored}.json`, per-block completion markers, command/load/requests/resource `.jsonl`/server logs and the ignored controller. Cap preflight also found old PID199008 absent despite stale saved running status; first validated block and original frozen source survive, no signal/relaunch/build attempted. Next is a separately controlled R6 transfer/compute pipeline, not global fusion changes or a compounded owner+staging performance claim.

### Iteration 9: R6 bounded group-streaming prototype and GPU gate

Separate branch/worktree `feat/qwen38-pp-stream-d324` / `/home/bench/src/worktrees/qwen38-pp-stream-d324` starts at `d32455ee15`, with owner preference fixed0. Native `GGML_CUDA_MOE_PREFILL_STREAM=1` is default-off and accepts only wide >=64 Q4_0 gfx906 MMQ. The private scheduler/backend dispatch keeps descriptors within one graph call; ordinary placement, arithmetic, graph observers and unsupported paths retain their original behavior. Only the streamed split runs uncaptured; no global graph/fusion switch. The first prototype partitions the existing full-layout temporary into16-expert logical ranges, not a new large ring or borrowed cache storage.

The dedicated copy stream queues the next selected range while main computes the current one. Host-bounded readiness retains HWQ8 SDMA safety without draining current main compute. A canonical <=512-byte neighbour head is copied before the previous range reads its tail and is not overwritten by the next range. Cache slots/dummy/table are never written; no restoration cost is omitted. Quantized activations/ID maps stay global; later workspace token chunks reuse already uploaded weights.

Production-feature build (`1790716579199-198`,exit0,3m33s) produced server, existing scheduler GPU test and direct-prefill harness. Both stream0/1 GPU gates passed: original144 comparisons are144 bit-exact with NMSE/max_abs0. New48-expert fixture crosses15/16 and31/32 boundaries and checks selected canonical bytes, output memcmp, cache/dummy immutability and cold/hot/owner-mismatch fallback. Stream1 logs prove3 native groups in all3 cases, with34304 H2D bytes for cold/fallback and25088 H2D +9216 D2D bytes for hot, conserving total bytes.

`pp-stream-cold-1` completed both direct empty-cache arms on unchanged binaries: all248320 F32 logits are byte-exact on512/4096/16384, NMSE/max_abs0, and flag0 hashes equal the earlier qualified controls. Both arms keep D2D1, owner0 and default fusion. The MCP channel closed after both successful binaries wrote their snapshots; controller stdout raised `BrokenPipeError` before production restoration. Direct process/container checks proved neither experiment remained. A first recovery script failed before lifecycle action due to a module-reference error; its corrected durable owned-log run restored the original image/config/model and idle state, independently checked both ExitCode0/OOMfalse records and unchanged binary identities, and wrote `gate_complete_recovered`. No successful response or repeated run was fabricated. Evidence: manifest, both final-state/results/logs/F32 files, comparison/status/restored JSON and recovery log. Source committed/pushed as `75b67b7098` on the isolated feature branch, not merged or deployed.

### Iteration 10: streamed warm-MTP and memory-fit qualification

`pp-stream-fit-1` completed on `75b67b7098` without rebuilding: warmup128 tokens and speculation (86 drafted/75 accepted,43 steps, widths2:7/3:48) exactly match the control. Subsequent32/1/1 output tokens on512/4096/16384 also match `pp-owner-fit-2`. Cache metadata is immutable throughout every PP, with matched resident5199/5332/5332 and fingerprints. Existing scheduler counters plus separately logged native streaming bytes conserve the control totals exactly:42542158336/170021178368/659078338560 bytes. Canonical group-boundary heads only shift129536/375296/1184768 bytes from D2D to H2D; there is no claimed traffic reduction. Logged wide assignment counts144/576/2304 stay entirely ROCm0; native streaming handles138/552/2208 calls, with remaining operations using the original path. Actual mapped libraries/Haswell plugin come from the isolated build.

Diagnostic PP was116.229/209.082/197.473 tok/s, but these instrumented single blocks are NOT the primary throughput decision. Production was restored and verified (model loaded, same image/config, idle slot and GPUs). Frozen diagnostics-off stream0/1/1/0 PP+TG512 is next, using the existing controller/fixtures with owner0/D2D1 fixed and no builds during measurement. Device-critical-path profiling remains a separate required evidence surface; no overlap percentage is inferred from source, enqueue timing or byte totals.

### Iteration 11: R6 primary A/B/B/A — repeatable long-PP win

Frozen `75b67b7098`, source/binaries unchanged throughout `pp-stream-primary-1`; stream0/1/1/0, owner0/D2D1, preset/fusions/graphs unchanged,128-output warmup, fresh load per block, existing3 fixtures each with512 outputs. All12 primary responses (6144 tokens) and all4 warmups match exactly, including draft/accepted/verify counters. All4 independently validated block markers and final `series_complete` exist; original production image/config/model restored and idle verified.

| Fixture | Control PP tok/s | Stream PP tok/s | PP change | TG change | Request wall change |
|---|---:|---:|---:|---:|---:|
| PP512 + TG512 | 103.694 | 122.745 | +18.373% | -5.177% | +1.411% |
| PP4096 + TG512 | 182.983 | 220.691 | +20.607% | -0.414% | -8.513% |
| PP16384 + TG512 | 176.005 | 209.683 | +19.135% | +0.649% | -12.615% |

Both streaming PP repeats beat both controls on all3 fixtures. Raw control/stream PP pairs:512104.048/103.341 versus122.529/122.962;4096182.922/183.044 versus220.707/220.675;16384176.039/175.970 versus209.673/209.692. Long-PP wall improves43.878->40.143s and119.868->104.746s, without a material observed TG loss on these classes. This is a measured gain over already deployed D2D-on, not over the old flag-off image.

The PP512 TG aggregate is NOT hidden: controls24.801/24.682, streams24.921/22.161 tok/s. One slow second streaming block dominates the -5.177% aggregate, while the first streaming block is faster than both controls. Sparse10s resources/logs do not prove the cause; no response is discarded. Next: reverse-order fresh-load stream1/0/0/1 repeat of ONLY the affected PP512+TG512 class, with identical frozen binaries and no diagnostics, before any broad adoption. Sampled peak VRAM12943876096/16308592640 bytes; RSS79968735232 bytes. These samples are not an allocator/transient-peak guarantee. Evidence: `pp-stream-primary-1-{manifest,summary,status,restored}.json`, per-block completion/command/load/requests/resource logs.

### Iteration 12: device profiler smoke rejected; native timing next

After primary completion and idle checks, `pp-stream-device-1-0` attempted ONLY the nearest GPU test under installed rocprofv3 with kernel+memory-copy tracing, HIP runtime tracing disabled. The smoke exceeded its existing120s test budget before any full-model profiling; its owned container was stopped and original production/model/config restored (`candidate_failed_recovered`). No valid CSV timeline or speed result is claimed. This differs materially from the earlier HIP-API+kernel+copy server attempt but still fails; root cause is not established. Installed `/opt/rocm/bin` lacks legacy `rocprof`/`rocprofv2`, so do not rerun the unchanged SDK route or add a profiler dependency.

Device-clock calibration alone succeeds: `rocprofiler_get_timestamp` lies within the host CLOCK_MONOTONIC before/after bracket (`pp-stream-device-clock.json`); this is NOT a collected GPU trace. The next diagnostic uses native same-device CUDA/HIP timing events in a separate `feat/qwen38-pp-trace-75` worktree, retains HWQ8 host readiness and all arithmetic/geometry, and remains unbuilt/unverified. Source preparation is independent of the frozen short timing repeat; no competing build or GPU task during that repeat. R6/R9 remain in progress until device timing is measured and the short-TG caveat is resolved.

### Iteration 13: short-class reverse repeat does not reproduce TG loss

`pp-stream-short-1` uses unchanged frozen75b67 binaries, owner0/D2D1 and identical128-output warmup, but only PP512+TG512 in fresh stream1/0/0/1 order. All4 independently validated markers and terminal `series_complete` exist; all2048 primary tokens and speculation match exactly. Production image/config/model restored and slot/GPU idle verified before the diagnostic build started.

| Metric | Control | Stream | Change |
|---|---:|---:|---:|
| PP tok/s | 103.549 | 123.347 | +19.120% |
| TG tok/s | 24.681 | 24.729 | +0.196% |
| Request wall seconds | 25.660 | 24.825 | -3.252% |

Raw PP pairs are103.369/103.729 versus123.253/123.441; TG pairs24.578/24.785 versus24.701/24.758. The earlier22.161 tok/s streaming observation is retained, not discarded or explained by this repeat. A systematic short-TG penalty is not reproduced; neither repeat establishes a TG acceleration. Evidence: `pp-stream-short-1-{manifest,summary,status,restored}.json`,4 completion markers and the original requests/resources/logs. Next: qualify native device-event timing separately; no further unchanged primary rerun or candidate rollout.

### Iteration 14: native event probe passes; controller name check corrected

The isolated diagnostic build completes in204.717s with the same production-feature toolchain. Both GPU gates pass, including the original144 exact comparisons and streamed boundary/payload tests. Trace1 also exercises a pinned18,875,392-byte H2D probe: device copy bracket0.037278->1.464158ms (1.426880ms), compute1.477758->1.915678ms, completed/queryable events and valid ordering. This passes the deliberately generous32 GB/s timing floor under HWQ8; it is a device-event bracket, not exclusive DMA activity.

`pp-stream-trace-cold-1` stops BEFORE model diagnostics because its controller incorrectly expects the raw tensor name, while the scheduler emits `ROCm0#device_trace_large_h2d#0`. Production restoration passes (`gate_failed_recovered`). The controller now decodes the formal hex name and checks the exact probe component, bytes and timing; unchanged binary identities allow reuse of the successful GPU gates. `pp-stream-trace-cold-2` compares native streaming in both arms with only DEVICE_TRACE0/1 varied. Real-model full-logit/event evidence remains pending; no speed result is attributed to tracing and no runtime correctness threshold is relaxed.

### Iteration 15: real-model device brackets and traced arithmetic qualify

Corrected `pp-stream-trace-cold-2` completes DEVICE_TRACE0/1 with STREAM1/OWNER0 in both arms: all248320 full-vocabulary F32 logits are byte-exact on512/4096/16384, NMSE/max_abs0, and also match the previously qualified75b67 snapshots. Both binaries exit0, identities remain frozen and production is restored/idle. The reused manifest formatter mislabeled the variable as STREAM; the original manifest is retained with `-manifest-erratum.json`, and both actual command JSON files prove DEVICE_TRACE0/1 with STREAM1 fixed. Formatter corrected without runtime changes or remeasurement.

`pp-stream-trace-fit-1` then completes on the same diagnostic build: warmup tokens/speculation and32/1/1 subsequent outputs match the qualified control. Resident counts, cache fingerprints and total H2D/D2D bytes equal `pp-stream-fit-1` exactly, including the canonical-head reclassification. Actual mapped Haswell/libraries come from the isolated trace tree; original production image/config/model restored and idle verified.

Native event records are complete and ordered, pass the large-H2D timing checks and reconcile to all135/540/2160 cold and138/552/2208 warm streamed operations. Warm request windows are matched using decode monotonic timestamps, not inferred from one ubatch. All observed operations use one workspace chunk; later-chunk trace emission is implemented but not exercised by these workloads.

| Warm fixture | Traced operations | Copy brackets, summed s | Compute brackets, summed s | Intersecting brackets, summed s |
|---|---:|---:|---:|---:|
| PP512 | 138 | 2.760 | 1.177 | 1.140 |
| PP4096 | 552 | 11.344 | 5.278 | 5.100 |
| PP16384 | 2208 | 44.581 | 20.871 | 20.153 |

Every traced real-model operation has intersecting copy/compute brackets. Cold intersections are1.116/5.075/19.785s. These device-relative event windows include dispatch/stream gaps: they are NOT exclusive DMA/kernel activity, NOT a directly subtractable wall-time saving, and NOT an additional throughput result. Primary speed evidence remains the diagnostics-off75b67 series and short reverse repeat. The SDK's exclusive baseline/owner critical path is still unavailable; these streamed-path brackets do not establish the cause of R9's neutral long-PP result.

Decision: R6's bounded full-layout streaming candidate is qualified for the measured Q4_0/gfx906 path, with preserved resident cache (restoration not applicable), exact arithmetic, repeated PP gain, short-repeat TG neutrality, memory records and device-event overlap evidence. Keep default-off and isolated; no automatic production rollout or global-goal completion. Native diagnostics committed/pushed as `dcd685463d` on `feat/qwen38-pp-trace-75`; canonical master43dec and deployed8329049797 remain unchanged. Evidence: `pp-stream-trace-{cold-2,fit-1}` manifests/status/restored/logits/requests/resources plus `-events-summary.json`; trace build JSON, GPU logs and source commit. Next approved focus: R10's separate batch/ubatch1024/1536 memory/correctness check on the already frozen75b67 streaming path, before primary timing.

### Iteration 16: R10 larger batch/ubatch fits target memory but changes logits

`pp-ubatch-cold-1` reuses the existing direct-prefill harness on unchanged75b67 binaries, fixed stream1/owner0/D2D1 and original token fixtures. Parameters alone change from the qualified1024/1024 reference to1536/1024 and1536/1536. Both target-only processes complete512/4096/16384 with finite248320-logit snapshots, ExitCode0, no cache admissions and immutable empty fingerprint `f7e0790f207a0da5`. PP512 is byte-exact; all first greedy tokens remain1032, but that does not establish full arithmetic parity.

| Batch/ubatch | PP4096 NMSE / max abs | PP16384 NMSE / max abs |
|---|---:|---:|
| 1536/1024 | 0.0355759 / 1.66641 | 0.0892859 / 3.28056 |
| 1536/1536 | 0.0376730 / 1.83102 | 0.0518803 / 2.00332 |

The full-logit gate rejects both comparisons (`gate_failed_recovered`); diagnostic timing is not a qualified speedup and warm-MTP/primary timing is not launched. Target-only sampled peak VRAM is12919263232/12348727296 bytes for1536/1024 and13819428864/13476704256 for1536/1536; RSS75457867776/75087106048 bytes. This does not establish MTP2 memory-fit or transient allocation headroom. Original production image/config/model was restored and slot/GPU idle verified.

Next causal check holds each1536 configuration fixed and disables only native streaming, comparing its full logits to the same-parameter stream1 snapshots. This distinguishes an existing batch-partition arithmetic effect from a regression caused by R6; do not weaken parity or infer model-quality degradation solely from this diagnostic. Evidence: `pp-ubatch-cold-1-{manifest,comparison,status,restored}.json`, per-arm command/results/F32/server/resource files and durable controller log.

### Iteration 17: same-parameter control excludes an R6 arithmetic regression

`pp-ubatch-cold-2` repeats ONLY the causal control: identical1536/1024 and1536/1536 settings on unchanged75b67, but stream0 instead of stream1. All248320 logits are byte-exact against their corresponding iteration16 snapshots on512/4096/16384 (NMSE/max_abs0 in all6 comparisons). Both processes complete successfully; original production image/config/model is restored with idle slot/GPU checks (`gate_complete`). Source and binary identities remain frozen; canonical master43dec and qualified streaming branch75b67 are clean.

Conclusion: the observed difference from1024/1024 already exists in the original non-streaming path at these batch parameters; it is not introduced by R6 on these fixtures. The result does not establish the cause of batch-dependent arithmetic, model-quality degradation, or equivalence of generated answers under changed parameters. The parameter experiment is rejected for the result-preserving PP focus. Keep1024/1024; no1536 warm-MTP/primary timing or production tuning is qualified, and no new source/model-math fix is implied. R10's parameter hypothesis has a negative decision, not an unmeasured performance win. Evidence: both cold manifests, comparisons, per-arm command/results/F32/server/resource files, restored/status JSON and durable logs.

### R11 production rollout: latest streaming source deployed without backups

User explicitly requests the latest streaming code in production, permits downtime and says no backups. Idle authenticated slot/GPU checks pass before stopping the service. Clean source pin `dcd685463d597d31f5ca759d32c94592a2740fa4` builds via `Dockerfile-build-llama`, with the same qualified toolchain image `b2adc5414798...`. Build completes exit0 in399.4s. Image `llama.cpp-gfx906:pp-stream-dcd685463d`, ID `sha256:e6be1a2fcba82c64a9f44c5fb08cacbff1fbed7ce1328a10c3bd0802e301df0a`, carries the exact OCI revision label. `--version` reports0.3.0-dev/build0/commitunknown because the worktree COPY lacks accessible git history; source identity comes from the clean pinned tree, tag and label, not that version string.

The real `models.ini` is accepted by a throwaway router with no devices and no `/models` mount: one `current` preset is rendered with cache112/inserts2, batch/ubatch1024 and MTP2/ROCm1. Model load is intentionally unavailable there, not a production failure. After rereading the exact runtime compose, only its image/comment and four env entries change: `GGML_CUDA_MOE_PREFILL_STREAM=1`, `GGML_SCHED_MOE_PREFILL_OWNER=0`, both native trace flags0. D2D stays1. No backup, preset/weight/credential change or WIP merge; compose syntax passes and `docker compose up -d --force-recreate llama` runs the new image on8080.

Actual production verification passes: healthok, authenticated `/v1/models` shows `current` loaded with original1024/1024/cache112/inserts2/MTP2 args; authenticated warmup128 and PP512+32 requests return coherent Rust/C++ content and finite timings, with idle slots afterward. PP512 tokens and speculative counters exactly match the qualified75b67 fit reference. Warmup differs from that isolated benchmark reference (whose automatic startup warmup was disabled); exact warmup parity and its cause are NOT claimed. This live smoke is not a new A/B speed result. Post-apply logs have no error-level lines or native diagnostic traces. GPU use0%, VRAM12632248320/15929901056 bytes, sensor temperatures28-36C. `models.ini` SHA256 remains `f7c043c830c6dd372d19b48fccc653057c9d9aaa9eb373545420b7725e97316d`.

R11 is deployed and verified; leave the new streaming API running, do not restore the old image. Canonical master43dec and committed feature source dcd685463d stay clean. Evidence: `pp-stream-production-{build,preset,api,final}.json`, build/verification/preset/server logs, actual image flags and compose. The broad hypothesis goal remains active; this rollout does not resolve R4/R5/R7/R8/R9 or blockedR10.

## R5-R8

Remaining outcomes pending. R6's measured streaming outcome is verified above. R5's private-backend readiness/capture atom and deterministic replay test source are prepared only in isolated `qwen38-async-down-43dec`; compilation, runtime dependency checks, model integration and throughput remain unverified. R9's owner comparison is decided; native streamed-path timing is collected, but exclusive baseline/owner critical-path attribution remains open. R4 cap2 remains suspended with its old controller absent. Do not infer results from code design, external GPU headlines, traffic reduction or CPU-only lookup speedups.

## External blocker after R2

At2026-09-28 22:56+03, `benchmark management channel` failed with `jump forwarding failed: Failed to open channel (ConnectFailed)`. The bridge remained accessible and `gost-mosh-quic` active, but `ss` showed no2222/18080/18188 listeners; journal recorded closed pipes/connections and QUIC `timeout: no recent network activity` (`1790626071849-2`, exit0). This proves loss of the target-side reverse route, not a source failure. No alternate public target route is documented. No tunnel/service restart was attempted, and no R3-R7 implementation or completed source push is claimed.

On2026-09-29, restored access was verified (`1790662491571-0`): source fa5b52 and all intended R2 files survived, diff-check passed, GPUs idle, original service stopped and ComfyUI disabled/inactive. The host had rebooted. Saved binary identities and parser/GPU gates passed, and R2 was pushed as8329049797. Prior completed measurements were not rerun or relabeled.
