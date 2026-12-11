# Goal: verify every Qwen3.8 throughput hypothesis on MI50

Status: active
Source: user 2026-09-28: "Делай копию плана в цель и итеративно проверить каждую гипотезу по факту, время бесконечно, пока не проверишь всё"; the accepted plan is copied verbatim below.
Latest source: user 2026-09-29: "Делай копию плана в цель и начинай итеративную проверку на практике и так же документируй всё / перед началом работы закомить все правки llama cpp в форке и начинай работу". The focused PP plan is copied verbatim in the second annex; it changes execution priority, not the unresolved older outcomes.
Last updated: 2026-10-01

## Objective

Iteratively implement and empirically decide every hypothesis in the accepted plan against the actual Qwen3.8-Flash-Next layer-split/cache112/MTP2 preset. Preserve raw correctness and performance evidence, report useful TG/PP improvements and costs, and finish only after all hypotheses are resolved. A first winner is not completion. A negative, neutral, or correctness-rejected experiment is a valid evidence-backed hypothesis decision, not a fabricated performance win.

**Downtime llama.cpp разрешён пользователем; тестовый стенд можно останавливать и перезапускать сколько угодно раз. Произвольного лимита времени или попыток нет. Перед lifecycle action всё равно проверяются активные requests и GPU use. ComfyUI остаётся disabled по явному требованию пользователя.**

## Execution Directive

Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied. Continue meaningful experiments while an unresolved outcome has an approved falsifiable next action; only a proven external dependency can block progress.

## Frozen Contract

### Required Outcomes

- R0: Freeze the real baseline, fixtures, and critical-path profile.
  - Source: accepted plan, "Что подтвердилось на стенде" and "Порядок работы" item 1.
  - Acceptance: manifest records exact source/image/binaries/build CPU and HIP features, preset/environment/model identities, fixed request token arrays, warmup policy, PP/TG/wall time, MTP widths/replays, cache traffic, and CPU/GPU resources on layer112/MTP2 before performance attribution.
  - Primary evidence: goal-owned baseline manifest, raw responses, and bounded tagged profile.
  - Status: verified
  - Evidence: immutable baseline worktree `/home/bench/src/worktrees/qwen38-throughput-base-99add` pinned at99addffa6d; representative production-feature builds passed with HIP graphs/RCCL/RPC and CPU_ALL_VARIANTS ON. `manifest-built.json`, exact `models-base.ini`, `r0-candidate-manifest.json`, immutable `request-fixtures.json` and raw resource/response files saved. Fresh A1/A2 and separate bounded profile completed (`1790614434001-103`, exit0,17:27); actual Haswell plugin confirmed in every block; repeated token streams and speculative stats identical. Weighted PP/TG:512=97.4136/20.7962,4096=170.9610/23.5447,16384=164.0165/19.1002,novel8220=176.6250/14.1575 tok/s, each measured output512. `summarize-r0.py` validated `r0-summary.json` (`1790616338476-130`, exit0). Profiling source snapshot committed/pushed asfa5b52efd1. This establishes the real baseline, not a throughput improvement.
- R1: Verify stale-slot reset and isolated no-copy patch.
  - Source: accepted plan section 3 and user Context #1 sections 1-10, 24-25.
  - Acceptance: the supplied same-sequence regression fails before reset and passes after it; static/dynamic caches survive; no-copy removes only the three lookup map-value copies without thresholds/hash/format changes; focused tests and available host sanitizer checks pass. Old/new lookup-stats runs have at least five repetitions, median us/drafted-token, no-static and one identical representative static cache, draft/accept counts, load time and RSS.
  - Primary evidence: red/green test logs, exact two diffs, lookup microbenchmark raw results and summary.
  - Status: verified
  - Evidence: regression red on noop (`1790609173530-8`, exit8, `result2.empty()` assertion), reset-only green (`1790609256345-12`, 1/1), reset23e349eb81 and isolated no-copy358b8ed7b0 committed/pushed. Non-tie context/dynamic/static/context+static checks passed (`1790609655391-21`); Debug host ASan+UBSan passed (`1790609681218-23`, 1/1, 2.02s); representative build/test passed (`1790610063625-38`). Microbenchmark `1790611853037-58` exited0 after29:45: five old/new repetitions per mode, median no-static1.913874 ->0.980003 us/drafted token (1.952927x), fixed-static15.645911 ->1.616644 (9.678019x). Proposed/accepted counts identical in all repeats:244734/64249 no-static,253185/75867 static. Fixed25MiB source corpus produced12697480-byte cache; cache-load medians253.96/378.68ms and peak process RSS123914956-124349632KiB retained, not presented as load-time improvement. Actual candidate lookup mapped `libggml-cpu-haswell.so` (PID251039). Raw20 records, immutable corpus/cache hashes and full summaries are in `build-throughput-qualification/lookup-summary.json`; this is CPU lookup improvement, not yet whole-request TG.
- R2: Measure same-device hot-cache D2D prefill reuse.
  - Source: accepted plan section 1.
  - Acceptance: a default-off branch reuses same-device canonical cache slices in the existing full-layout temporary; misses/peer-owner retain H2D, routing/layout/compute unchanged. Preserve the original group-tail padding. Byte/output parity and cold/warm PP512/4096/16K followed by TG512 have measured traffic, cache fingerprints, resources, and an adopt/reject/neutral decision.
  - Primary evidence: cache-source copy test plus fixed-model A/B raw results, H2D/D2D byte counters, and summary.
  - Status: verified
  - Evidence: default-off prototype built; parser/GPU CTest2/2 passed,144/144 comparisons bit-exact with exact payload/tails and unchanged cache/dummy (`1790619785857-182`). Real profiles conserve total bytes and metadata while warm PP512 replaces6369894400 H2D bytes with D2D. Eight-load server A/B/B/A completed (`1790620930804-195`, exit0): warm PP512/4096/16384 improves7.36/7.05/7.28%, all512-token outputs/MTP counters match; post-TG-1.54/+0.31/+0.02%, no TG win. True-empty direct-context qualification completed (`1790622915853-236`, exit0,40:12): resident/steps/admissions/evictions0, D2D0, equal H2D/tails, all full-vocabulary logits and512-token streams exact; cold PP-0.89/+0.34/+0.07%, inclusive post-TG-0.43/-1.69/-0.95%. Final collector passed (`1790625391886-247`) and documented12 resource blocks plus cold B2 swap/fault limitation. Decision: retain qualified default-off opt-in for warm PP, cold neutral, no production rollout. After access recovery, existing frozen binaries verified unchanged and parser/GPU2/2 passed (`1790662667791-3`,4.22s). Source/tests/doc committed/pushed as8329049797; HEAD=origin/master and clean tree confirmed (`1790662713506-5`). Report updated before R3.
- R3: Measure draft-only restricted shared Q6_K vocabulary head.
  - Source: accepted plan section 2 and user Context #2 section 3.
  - Acceptance: configurable opt-in ranges prune rows before the Qwen4EXP MTP projection, reconstruct full logits with excluded IDs masked, and leave target head/verifier untouched. Compare full versus restricted on English, Russian, Rust/C++, and JSON/tool-call fixtures; record head/draft time, acceptance, actual verify widths, committed TG and greedy output. Broaden ranges only as a separate controlled iteration when evidence requires it.
  - Primary evidence: selected-row projection/mask correctness plus fixed-model per-class A/B and token coverage summary.
  - Status: verified
  - Evidence: default-off `LLAMA_MTP_DRAFT_VOCAB_RANGES` implemented only on Qwen4EXP MTP. Strict parser/full-K Q6_K views/original-ID masked reconstruction pass90 CPU/ROCm0 comparisons with exact kept rows and negative-infinity omissions. Replay metadata reconciles source/API counts without changing state updates. Narrow profiles/A/B/B/A completed (`1790664731053-69`): head1400-1405 ->385-386 us, observed TG English+6.00%,Russian-15.16%,Rust/C+++1.84%,JSON+14.29%; all AB streams differ. Separate coarse196608-prefix profiles/A/B/B/A completed (`1790666524563-80`,exit0,23:09): head1401-1403 ->1122.5-1125.5 us; TG-2.81/-3.24/-13.94/+0.26%, only English AB tokens identical, AA/BB exact. Both resource collectors and frozen identities pass. Decision: mechanism verified, no universal/matched-output TG gain; keep only explicit experimental default-off knob. Final CTest3/3 passed (`1790668893047-126`,2.65s); source/doc increments1ce666ca5d andfa017e1889 committed/pushed, clean HEAD=origin/master. Full R3 report updated before R4.
- R4: Measure the four speculation arms and true server slot reuse.
  - Source: accepted plan section 3 and user Context #1 sections 11-22, 26-27.
  - Acceptance: fresh-server blocks compare TARGET_ONLY, MTP2, NGRAM8_CONTEXT_ONLY, NGRAM8_THEN_MTP2 on repetition-heavy copy/edit and novel generation, greedy fixed seed. Non-MTP arms do not load the sidecar. Preserve target/cache/env parameters and identical warmup requests. Record per-source drafting cost/proposals/acceptance and target verify/decode/replay counts. Fresh B versus A->B confirms request-local context reset while accounting for intentionally persistent expert cache. If ngram8 loses, separately test its cap/policy without mixing it into the initial no-copy comparison.
  - Primary evidence: four-arm raw requests/results, per-drafter counters, slot-reuse comparison, and conditional cap experiment decision.
  - Status: in_progress
  - Evidence: ngram8 and priority/fallback remain unchanged; non-MTP arms omit every sidecar option. Corrected metadata build/CTest3/3 passed (`1790671235520-165`,2.71s); all four bounded profiles reconcile source/API/trace counters. Metadata-only43dec4acba pushed. Interrupted first block archived/excluded; detached PID95186 completed48 valid initial-primary responses, eight slot-reuse blocks and24 full-length tagged cache responses on frozen binaries, terminal complete2026-09-29T12:30:43Z. All copy/edit streams match across arms; MTP2 wins all four copy classes, while NG8/hybrid reach wide cache-bypassing verifies. Novel cross-arm streams differ. Fresh B/A->B outputs, proposal/acceptance and verify/replay counters match; persistent expert-cache histories are distinguished from request-local lookup state. All24 tagged token streams match both primary repeats. Resource collector passed (`1790681735705-369`); `r4v2-summary.json`, `r4v2-reuse-summary.json` and `r4v2-cache-summary.json` preserve the initial result. The recorded loss condition triggers isolated cap2 qualification; build/test started only after initial controller completion (`1790685346562-448`). Final R4 decision pending.
- R5: Measure asynchronous cache-admission/down overlap.
  - Source: accepted plan section 4 and user Context #2 proposed overlap experiment.
  - Acceptance: keep CPU-miss computation and admission policy unchanged in the first opt-in prototype; preserve ready up/gate/map publication, per-slot ownership, source lifetime, and a down-ready dependency. Device timeline proves actual overlap or its absence; exact output/routing/acceptance, cache-update tail and TG at occupied 16K/64K produce an evidence-backed decision, including ROCm graph-capture behavior.
  - Primary evidence: dependency/capture correctness checks, device trace, and isolated fixed-model A/B.
  - Status: pending
  - Evidence:
- R6: Measure streamed in-layer expert groups with cache restoration.
  - Source: accepted plan section 5 and latest focused PP plan stage 2.
  - Acceptance: double-buffer selected expert groups after current-layer routing is known, reuse existing cache backing where feasible, retain the zero dummy, and restore overwritten resident slots before decode. Canonical payload/output parity, cold/warm prefill and restoration-inclusive wall time, VRAM, transfer overlap, and subsequent TG have measured results and a decision.
  - Primary evidence: streaming/restoration correctness and isolated PP+post-PP TG A/B with device timeline.
  - Status: verified
  - Evidence: `75b67b7098` uses existing full-layout storage, never overwrites cache/dummy; GPU/full-logit/warm-MTP gates and conserved bytes pass. Diagnostics-off primary PP+18.373/+20.607/+19.135%; long request wall-8.513/-12.615%. Short reverse repeat PP+19.120%, TG+0.196%, wall-3.252%; earlier slow B retained and unexplained, not reproduced. Diagnostic `dcd685463d` passes exact cold full logits and warm outputs/cache/bytes; all warm138/552/2208 streamed operations have valid intersecting device-event brackets. They include dispatch gaps, not exclusive engine activity or extra speed evidence; later workspace chunks not exercised. Native default remains off; explicitly enabled in the approved R11 production image dcd685463d with diagnostics off.
- R7: Empirically verify dependency-preserving host-wait cleanup.
  - Source: accepted plan final work-order item and user Context #2 section 4; six-explore wait-site findings.
  - Acceptance: reason-tagged profile separates necessary producer waits from redundant sampling/hidden-row getter/restore drains. Implement and A/B the applicable redundant-wait cleanup while retaining public getter contracts and required transfer/state dependencies; report non-overlapping critical-path time rather than summed API durations. An already-inactive control is resolved with exact source/runtime evidence, not a fictitious A/B.
  - Primary evidence: tagged wait counters/profile, focused correctness checks and fixed-model A/B.
  - Status: pending
  - Evidence:
- R8: Deliver all decisions and qualify useful throughput changes.
  - Source: latest user "пока не проверишь всё", earlier "нужно поднять TG или PP", accepted plan final criterion, repository commit/push rule.
  - Acceptance: every R0-R7 is evidence-resolved; report CPU-only mechanisms separately from end-to-end gains, reproduce useful TG/PP wins beyond observed run noise and document workload-specific costs. Commit/push completed source increments; retain rejected experiments only as clearly default-off qualified evidence or remove failed experimental changes. Preserve the original authoritative runtime unless an explicit rollout is requested.
  - Primary evidence: final hypothesis matrix/report, current verification, source HEAD=origin/master and intended diff check.
  - Status: pending
  - Evidence:
- R9: Measure wide-PP backend/owner placement and its independent candidate.
  - Source: latest focused PP plan, "Что протестировать первым" and stage 1.
  - Acceptance: current-model diagnostic records expert matmul execution backends, cache owners, mismatch transfer bytes, copy/compute critical-path evidence and per-device workspace. If a material mismatch exists and memory permits, independently compare owner-aware PP placement with the same MMQ, IDs, layouts, tails, grouping, cache, split and ubatch. Record an adopt/reject/neutral or evidence-backed inapplicability decision; do not infer current placement from the old UD-Q3 trace.
  - Primary evidence: bounded current-model profile and, when justified, fixed-fixture D2D-on A/B with payload/logits/tokens and PP/post-TG/wall/resource records.
  - Status: in_progress
  - Evidence: `pp-owner-profile-2-summary.json` confirms144/576/2304 wide expert assignments on ROCm0, with69/276/1104 ROCm1-owner mismatches. Deferred matmul-only `d32455ee15` passes GPU, default-fusion full248320-logit and warm MTP2 gates, with conserved bytes/tails/cache metadata. Frozen diagnostics-off `pp-owner-primary-1` A/B/B/A (1790713895477-156,exit0) gives PP+3.211/+0.014/-0.038% on512/4096/16384 and exact tokens/speculation on all12 responses. Decision: limited PP512 benefit, long PP neutral; keep opt-in/default-off, no rollout. PP512 aggregate TG+8.531% is dominated by one slow control and is not qualified; later TG-1.023/-0.923%. Original production restored. Placement comparison resolved, but required device critical path remains open for R6's targeted trace; do not mark R9 fully verified yet.
- R10: Measure microbatch under the qualified PP path.
  - Source: latest focused PP plan stage 3.
  - Acceptance: memory-qualified, separately controlled 1024/1536 experiment on current Q4_0 after the preceding path decision; report actual batch/ubatch, PP, subsequent TG, full wall and resource costs. Historical Q3_K_L +18% is not current-model evidence.
  - Primary evidence: fixed-fixture fresh-load comparisons, preserving R9/R6 path and remaining preset.
  - Status: blocked
  - Evidence: negative prerequisite decision. `pp-ubatch-cold-1` fits both target-only1536/1024 and1536/1536 cases on frozen75b67, but changes full4K/16K logits relative to1024/1024 (NMSE0.0356-0.0893). Same-parameter stream0 control `pp-ubatch-cold-2` matches every full snapshot exactly (all6 comparisons NMSE/max_abs0), excluding an R6 regression on these fixtures. Retain1024/1024; larger parameters are rejected before warm-MTP/primary, not treated as a speedup. Production restored. MTP2 memory-fit, subsequent TG/full wall and answer quality at1536 remain unqualified, not waived or inferred from target-only diagnostics. Unlock requires evidence resolving the existing batch-dependent arithmetic before a result-preserving primary comparison; no broader model-math change is implied.
- R11: Deploy the latest streaming source to production.
  - Source: latest user "Деплой посленднюю версию кода со стримингом на прод, downtime допустим тупо на похуй деплой без бекапов, тарань".
  - Acceptance: pinned latest streaming source `dcd685463d` is built and running in compose with streaming1/D2D1, owner0 and diagnostics0; original1024/1024 preset, model weights and credentials preserved. No backups created. Candidate accepts the real preset; model and authenticated API work after recreation.
  - Primary evidence: image build/source label, real-preset throwaway check, compose syntax/runtime flags, model/health/completion and logs/GPU checks.
  - Status: verified
  - Evidence: `pp-stream-dcd685463d` image `sha256:e6be1a2fcba82c64a9f44c5fb08cacbff1fbed7ce1328a10c3bd0802e301df0a`, exact source OCI label, build exit0 and real-preset no-device check pass. Compose recreated with stream1/D2D1/owner0/trace0; original1024/1024/MTP2 preset SHA unchanged, no backups. Authenticated model loaded/health/warmup128/PP512+32 pass, PP512 tokens/spec counters exact to qualified reference, idle GPUs/slots and no error/diagnostic logs. Warmup reference differs and is explicitly recorded, not claimed as exact parity or a speed result. Evidence `pp-stream-production-{build,preset,api,final}.json` and logs.

### Constraints

- C1: Canonical source `/home/bench/src/mx-llama.cpp-b10808`, `master`, origin; isolation uses worktrees, never parallel clones. Preserve `dflash-tensor-b10808`.
- C2: No GGUF alteration/requantization/deletion, no secret/.env reads/copies/prints, no unrelated config/artifact changes.
- C3: Target baseline is the real `models.ini`: DIO, lazy off, routed experts and PLE on CPU, cache112/inserts2, layer split1,1, context131072, one slot, batch/ubatch1024, threads16, FA on, Q4_0 KV, MTP2 ROCm1. Existing environment stays identical between arms. Q4 planar remains default-off and is not stacked into these experiments.
  - Latest PP focus uses deployed R2 D2D=1 in BOTH arms. Production image pin8329049797 and experimental source43dec4acba must be distinguished and packaging/binary parity qualified before attribution. A 20% PP gain is an ambitious target, not a promised result or permission to relax correctness/TG checks.
- C4: One controlled variable per comparison; fixed token fixtures, temperature0/seed, equivalent warmup requests, fresh-server interleaved blocks. Do not run CPU microbench/build traffic concurrently with measured end-to-end DDR/GPU workloads.
- C5: Keep target correctness and producer/consumer, slot, capture and memory-lifetime guarantees. Correctness rejection cannot be converted to a performance claim; no fake cache-hit counts or accepted-token denominator.
- C6: Use isolated benchmark presets; do not permanently edit production `models.ini` or switch its image. Original llama-server was already stopped; retain that state at closure unless explicitly changed by user. ComfyUI remains disabled.
  - Updated runtime boundary: R2 rollout now provides a running API. Approved idle-window experiments may stop/restart it under the existing downtime authorization, but restore the same deployed image/config at the measurement boundary. Cap2 experiments stay suspended: PID199008 was previously SIGSTOP-paused but is now absent; saved status is stale, and frozen source/binaries/results are preserved. Do not signal that PID, resume cap2 or rebuild its frozen binaries during the PP focus.
  - Latest runtime boundary: explicit R11 rollout replaces that production baseline with `pp-stream-dcd685463d`, streaming1/D2D1/owner0/trace0. Future approved experiments restore THIS current image/config, not the former R2 image. No backup was created for R11.
- C7: First ngram stage preserves hashing, file format, thresholds, hardcoded8 and containers. No stacked unordered_dense/sorted-vector/fastconstmap patchset in this stage.

### Non-goals

- Porting Ampere Tensor-Core W4A16/Marlin/Triton, FP8 PLE, unrelated FA/AllReduce/cache-size/placement changes (except explicitly approved R9 expert-PP owner placement), replacing model/drafter, or reopening historical goals. Multi-GPU chunk pipeline is conditional future work, not a required first implementation; no KV streaming, TG shared-expert or GPU-miss dispatch work in this focus.
- Treating the earlier TP2/-ncmoe36 planar timings as this layer/cache112 preset's baseline.
- Adding unrelated generic infrastructure, dependencies, or benchmark requirements from review findings.

## Change Envelope

- Local: this goal and a final repo-local results report; unrelated local changes are preserved.
- Remote source: `common/{speculative,ngram-cache,sampling,arg,common}.{cpp,h}`, existing `tests/test-arg-parser.cpp` and directly applicable backend tests; `src/{llama-context,llama-graph,llama-moecache,llama-model}.{cpp,h}`, `src/models/qwen4exp.cpp`; `ggml/src/ggml-backend.cpp`, relevant backend headers, CUDA/HIP copy/MMQ/MUL_MAT_ID code; server stats and lookup tools only when needed to expose required evidence.
- Explicit material envelope: narrow read-only cache-source scheduler hook, draft-only configurable ranges/mask inputs, dedicated copy-stream/events and in-layer streaming dispatcher are allowed when their respective R requires them. Reuse current backend/allocator/event infrastructure; record concrete scope decisions before edits.
- Latest PP addition: R9 may inspect/change wide host-expert backend assignment in the existing scheduler using real cache-owner metadata; narrow default-off instrumentation and owner policy, existing tests and goal-owned diagnostic harness artifacts. No extra RAM-to-pinned copy for already pinned weights. No full Strata subsystem or generic autotuner.
- Artifacts: goal-owned ignored remote directory `build-throughput-qualification` for manifests, presets, fixtures, binary identities, raw results and bounded profiles. Test binaries/build trees follow canonical Docker toolchain; no new standalone source clone.
- Budget: no arbitrary time/attempt cap. Every iteration must change a falsifiable condition or produce new direct evidence; do not repeat identical failed work without new information.

## Current Checkpoint

- Closes: R11 verified; latest streaming production remains running. R10/R9 unresolved evidence is retained separately.
- Smallest next action: no further rollout action. Preserve running dcd685463d with stream1/D2D1/owner0/trace0 and1024/1024. Remaining hypothesis work must not silently restart/revert this deployment or adopt rejected1536 settings.
- Expected evidence: saved image/preset/API/flags/logs/GPU proof already passes. No new performance percentage inferred from live smoke.
- Replan if: a subsequent user instruction redirects remaining hypothesis work or changes the production boundary. No backup or automatic restoration of the old image.

## Current State

- Resolved: R0-R3/R6/R11 documented and verified; latest dcd685463d streaming source is deployed on8080. R10 prerequisite rejected, primary blocked; R4 cap suspended, R5 uncompiled, R7 pending. R9 owner comparison decided; exclusive baseline/owner critical-path evidence remains open, not replaced by streamed-path brackets.
- Last relevant evidence: R11 build/preset/compose/model/authenticated wide-PP/API/GPU/log checks pass. Source dcd685463d and canonical master43dec are clean. Preset/models/credentials unchanged; no backup created; new production image remains running.
- Blocker: R10's result-preserving primary requires unresolved existing batch-dependent arithmetic at1536; target-only snapshots do not establish acceptable MTP/answer equivalence. No in-scope parameter adoption or claimed timing gain bypasses this gate.
- Next: R11 rollout delivered. R10/R9 and R4 cap2/R5/R7 remain unresolved, not silently completed or discarded; no further deployment action is required.

## Material Decisions

- 2026-10-01: latest user explicitly requests production streaming rollout and permits downtime without backups. This supersedes the previous no-automatic-rollout boundary for R11 only. Deploy the latest committed diagnostic-capable source dcd685463d with diagnostics off, streaming on, owner off and preserved1024/1024; do not deploy rejected1536 settings or merge unrelated WIP.
- 2026-10-01: identical1536-parameter stream0/1 logits establish no R6 regression on these fixtures. Do not expand this parameter experiment into repairing pre-existing batch-dependent model math or relaxing equivalence. Record rejection before warm/primary, retain1024/1024 and all evidence. Global goal remains active because R4/R5/R7/R8 and R9 attribution are not resolved.
- 2026-10-01: R10 parameter changes fail full-logit equivalence before warm/primary. Keep the rejection and all snapshots; a same1536-parameter stream0 control is the minimum causal check for a risk potentially introduced by R6. Neither a matching first token nor faster diagnostic time permits relaxing correctness or claiming throughput profit.
- 2026-10-01: primary demonstrates a long-PP win, not goal completion. Preserve the PP512 TG outlier and repeat only that supported class in reverse order; no unchanged broad gate rerun. SDK fails even on a bounded GPU smoke without HIP runtime trace. Use approved native timing events in a separate diagnostic build, retaining copy/reader completion and verifying large-H2D timing validity; do not infer overlap from enqueue durations or replace exclusive activity with event-bracket claims. No automatic rollout or other knobs stacked.
- 2026-10-01: resume confirms completed cold and warm-MTP gates on the frozen R6 build. Measure primary speed independently with diagnostics off before further source changes; device-critical-path profiling remains required and separate, not waived. All future long controllers write to an owned durable log (nohup/stdin closed), because MCP channel closure caused stdout BrokenPipe despite completed binary outputs. Do not repeat already verified loads/logits merely to obtain a controller exit code.
- 2026-09-29: R9 primary result is neutral on the focused long PP, despite reduced H2D. Next R6 prototype uses the already allocated full-layout temporary as disjoint current/next group storage, rather than immediately borrowing cache VRAM/remapping experts. This avoids resident eviction/restoration and additional large buffers. Q4_0 gfx906 MMQ uses non-stream-K tiles, permitting an expert-range driver without changing reduction arithmetic; validate rather than assume parity. Reuse existing side-stream infrastructure, but retain documented HWQ8 SDMA completion safety (host-bounded per-group readiness if needed), source/output/reuse dependencies and supported graph fallback. Device events are diagnostic only; no unrelated profiler dependency or global graph/fusion switch.
- 2026-09-29: resume preflight finds cap PID199008 absent (ps exit1), despite its saved "running" status; uptime13253.92s, original cap HEAD43dec and validated first-block artifact survive. No cap signal/relaunch/source/build change made. This is not a PP blocker: production slots/GPU idle checks passed, and the fresh frozen primary series is isolated. Retain the absence explicitly for any future cap recovery.
- 2026-09-29: deferred matmul-only placement restores exact real-model arithmetic with DEFAULT fusion, unlike early assignment. Original-view regression, both GPU gates and all3 full-logit cold fixtures pass; preserved H2D/tails plus peer counter431701696512 ->0 establish real relocation. Proceed to unchanged-binary warm MTP qualification, not global fusion-off or performance attribution from diagnostics.
- 2026-09-29: fusion-disabled paired control restores exact full-model arithmetic, and existing assignment logs prove early owner preference moved253 auxiliary nodes. Next correction defers eligible matmul-only reassignment until after baseline placement; preserve explicit/preallocated assignments and view-source consistency. This is the first evidence-backed narrowing of the failing path, not permission for global fusion-off or changed arithmetic.
- 2026-09-29: >=64 restriction does not establish real arithmetic parity: direct empty-cache full-logit comparison fails all3 fixtures. Next is a materially different fusion-disabled diagnostic in both arms on the unchanged binary; its result is causal evidence only, not permission to adopt a changed-arithmetic/fusions-off candidate. Keep production's qualified image and correctness threshold unchanged.
- 2026-09-29: owner placement is memory-feasible, but the initial >=32-offload prototype changes small warmup output and cache history. Preserve it as WIP179607c2d4, not a qualified win. Restrict the new preference to the explicitly targeted wide >=64 class, retain old small-batch placement, and independently gate full-vocabulary logits/routing before throughput; changed output cannot be counted as a pure scheduling speedup.
- 2026-09-29: current-model placement census confirms the R9 condition (1104/2304 mismatches at16K). Proceed with native default-off scheduler owner preference backed by existing cache metadata and supports/offload checks, not a staging rewrite. Per-peer byte diagnostics are necessary because existing same-owner counters cannot quantify the missed opportunity. Memory-fit, correctness and independent A/B remain prerequisites; device timeline is still required for R6 overlap claims.
- 2026-09-29: user selected the copied owner-aware in-layer PP streaming plan and requires empirical iteration plus documentation. Existing broad downtime approval remains in force with idle/request checks; no production rollout of a new candidate is implied.
- 2026-09-29: before new edits, audited all29 llama worktrees:27 clean,2 dirty. Saved ALL12 existing changed/untracked source/test files via isolated Git-index snapshot commits and atomically pushed `wip/qwen38-async-down-snapshot-20260929`=45b3774e1d5c01ec522eab79f902879c41f3e663 and `wip/qwen38-ngram-cap-snapshot-20260929`=24f22bee88d1c626290578bc170241badf4f46ef. Snapshot commits are not merged or performance-qualified. Original worktree HEAD/status/bytes stayed unchanged: cap controller's immutable HEAD43dec4a+diff714e55bf identity and measured binaries remain resumable. Canonical master43dec4a and protected refs/image unchanged.
- 2026-09-28: latest instruction requires every plan hypothesis to be checked; do not stop after the first winner. Negative/neutral results remain explicit outcomes; output corruption rejects that candidate.
- 2026-09-28: "всё" is the accepted six-direction plan and its explicit conditional ngram-cap follow-up, not the previously deferred full42x container stack or unrelated historical backlog.
- 2026-09-28: build feature mismatch must be resolved in R0 before interpreting CPU-miss or whole-request throughput. Preserve the actual production build feature set for baseline attribution.
- 2026-09-28: lookup-only microbench uses the original model/tokenizer with mmap, explicit canonical CPU weight overrides, no GPU or MTP sidecar, identically in old/new; end-to-end retains DIO and the actual preset. Lookup-stats does not call speculative `begin()`, so the immutable99add lookup binary also represents the reset-only lookup algorithm.
- 2026-09-28: R0/R7 profiling will use default-off reason-tagged synchronization spans and structured cache snapshots in existing context/cache logging, not a new service or public API. Throughput runs keep diagnostics off. Source-only preparation may proceed during the lookup runs, but their measured binaries/libraries are not rebuilt or changed.
- 2026-09-28: isolated server blocks uniformly use `--no-warmup` and identical explicit warmup requests. Startup profiles show a two-token rollback-capability probe admitting96 slots even in TARGET_ONLY; neither server arm is truly empty. Startup-only and warm comparisons retain identical histories. Authoritative preset and production sampling remain unchanged.
- 2026-09-28: R2 uses the existing private scheduler-controls header, no new public API or GPU storage. Temporary copy descriptors are limited to the inspected CUDA/HIP enqueue implementations; unmatched owners/backends retain original H2D. Original consecutive-group tails come from the canonical host neighbour, never the next cache slot.
- 2026-09-28: user requested "пауза, отчитайся есть ил какой профит на текущих этапах?". Stop new implementation/build/benchmark actions; record honest current gains and preserve active objective without claiming completion.
- 2026-09-28: user resumed: "Продолжить, так же не забывай документировать после каждого R (внеси правки в todos текущий)". Todos now include documentation in every R. Before moving to the next R, update this goal and the applicable report with hypothesis, exact changes, actual checks/commands, binary/artifact identities, numbers, limitations and adopt/reject/neutral decision.
- 2026-09-28: R2's repeated-ID fixture now repeats experts across tokens but uses distinct router top-k IDs within each token. A duplicate [5,5] within one token made pure H2D repeat nondeterministic (NMSE0.147234706); existing `mmid.cu` stores only one entry per expert/token. This helper is unchanged. Exact-byte/tail and numeric thresholds are unchanged; diagnosis is saved in `r2-fixture-diagnosis.json`.
- 2026-09-28: R2 collector must cover every ubatch in the recorded monotonic request window (PP512 is508+4), not assume one512-token decode. `common_context_can_seq_rm()` called unconditionally by server slot initialization explains its two-token cache fill. To meet the original true-empty cold criterion without skipping rollback validation or changing inserts2, minimally add a manual test harness that initializes the same target context but does not invoke server capability probing; use the identical fixed token arrays, verify resident0 throughout wide PP, and keep its timings separate from HTTP server results. No production or public API change is authorized by this harness decision.
- 2026-09-28: manual cold post-TG is inclusive generation wall time, not `llama_perf.t_eval`, which omits cache-step uploads. Preserve both in raw evidence and do not compare the direct no-sidecar category absolutely with HTTP/MTP2.
- 2026-09-29: R3 uses a process-start environment range string, strict ordered half-open bounds, full-K canonical row views before projection, and F32 fill(-inf)/set reconstruction at original token IDs. A small internal graph helper is shared with a focused CPU/HIP selected-row test. The target and hidden-state branch remain unchanged; active LoRA/scaled-head cases must not silently bypass their transformations. Bounded head profiling may use the existing eval-callback mechanism; its scheduler/sync-inclusive interval is separate from diagnostics-off throughput. All other performance flags, including qualified R2, remain off for R3 A/B.
- 2026-09-29: R3's first full-head profile exposed an accounting distinction, not a model failure: `common_speculative_accept()` receives replay's corrective token before server decrements its reported draft-accepted count (`server-context.cpp:4005,4012-4015`). Required per-source acceptance cannot use that bookkeeping count blindly. Minimally add a metadata-only overload preserving the original three-argument API and all drafter state transitions; count/subtract replay corrections only in structured source statistics. Preserve the original failed-equality profile and re-freeze the rebuilt candidate under a new experiment label before measurement. No generation/rollback algorithm change.
- 2026-09-29: narrow R3 range reduces head time about3.6x but Russian acceptance drops67.58 ->46.25% and observed TG drops15.16%. Token-ID coverage—not a text heuristic—selects one separate coarse196608-prefix control; no fitted token whitelist, source/binary change or stacked optimization. All narrow AB streams differ despite exact AA/BB repetition, so observed runtime changes are distinguished from matched-output speedups. This evidence and the follow-up are recorded before its execution.
- 2026-09-29: R4's existing API exposes verify widths but not all successful target decodes or explicit replay/checkpoint events. Add only metadata fields in existing server slot stats, gated by the existing default-off `LLAMA_SPECULATIVE_STATS` switch; count sequence-ID-owned rows after successful decode and existing restore/replay branches. Validate these against separate context/cache trace markers. Do not infer replay counts from accepted-token corrections, change the initial ngram8 limit, add external lookup caches, or alter target sampling/admissions.
- 2026-09-29: first R4 MTP profile proves draft state loads have two distinct sources: existing pre-verify trimming (`server-context.cpp:3085`) and partial-acceptance rollback. Warmup trace55 loads=43 pre-verify+12 rollback; copy profile21=21+0; novel38=23+15. Add the missing explicit pre-verify metadata counter rather than equating all state loads with rollbacks or weakening the accounting check. Preserve the first profiles/manifest, rebuild and freeze a fresh experiment label before throughput. Count only live request stats; no restore/state behavior changes.
- 2026-09-29: required exact per-arm cache traffic for all six512-output fixture classes is collected in separate fresh full-length tagged blocks on the same frozen binary after the diagnostics-off four-arm/reuse series. Primary throughput stays uninstrumented; existing64-output profiles establish counter correctness, but are not substituted for512-output cache totals. Use existing context/cache markers, compare diagnostic token streams with primary repeats, and label the diagnostic timing/counters separately; no new algorithm or source instrumentation.
- 2026-09-29: an MCP background-channel closure does not establish workload exit. Verify process/container state before resuming. Here both were absent, while remote uptime showed no reboot. Preserve the incomplete first primary block, retain qualified profiles and frozen identities, and launch the remaining sequential benchmark controller in a new target-side session with stdout/stderr in an owned artifact file. This changes only execution durability, not binaries, workload, timing or experimental variables.
- 2026-09-29: the conditional ngram follow-up is evaluated after the complete initial series, not from a64-token diagnostic. If NG8 or its hybrid loses against its non-ngram reference on a required workload, test a separate NG cap2 (verification width at most3). Keep default8, MTP max2, remaining-budget truncation, drafter priority and recurrent-state allocation semantics unchanged. A narrow1..8 CLI/programmatic cap is sufficient; no source or measured binary changes are made during the initial series. Read-only cap/banked-MMQ design work is preparation, not an empirical hypothesis decision.
- 2026-09-29: while the long R4 controller runs, prepare only R5's private backend readiness/capture code in a separate worktree at43dec4acba. This is within the existing dedicated-stream/event envelope, not a new hypothesis. Do not build, execute GPU tests, change canonical measured binaries, or claim an R5 outcome. R4 documentation remains a prerequisite to R5 runtime qualification. R5 must preserve the synchronous default and encode fresh event epochs on every graph replay, not only capture-time dispatch.
- 2026-09-29: all48 initial primary R4 responses now qualify. Copy/edit streams match across all four arms; hybrid TG loses to MTP2 on every copy class (JSON8K15.4843 versus22.3169 tok/s), and NG8 loses to TARGET_ONLY on both novel classes. This satisfies the recorded cap-follow-up condition. Prepare cap2 only in a separate worktree at43dec4acba, preserving default8/priority/state allocation and strict1..8 validation. Do not build or run it until the unchanged initial reuse/cache controller finishes. Novel cross-arm streams differ, so its runtime comparisons retain that limitation.
- 2026-09-29: initial controller completed all primary/reuse/cache phases and its process/container are absent. Cap qualification uses one separately built binary across six arms, including contemporaneous cap8/none/MTP2 controls; fresh forward/reverse blocks, the same request fixtures/warmup and strict source/API/trace checks remain. Two cap2 tagged full-length blocks collect exact cache effects separately from untraced primary timings. The prepared artifact controller verifies original frozen identities and refuses launch before initial completion; no source/default/priority change is stacked into the initial evidence.

## Checkpoint History

- 2026-10-01: R11 build exit0, real-preset schema accepted without devices/models, compose recreated without backups, exact image/flag/model/API/PP512 parity/GPU/log checks pass. Latest streaming API stays running; warmup benchmark-reference difference retained. No broader goal completion or unmeasured rollout speed claim.
- 2026-10-01: iteration17 completes same-parameter stream0 controls, all6 full-logit comparisons byte-exact, and original production loaded/idle recovery. R10 larger-parameter prerequisite rejected and primary remains blocked; no qualified1536 speed result. R6's result-preserving1024/1024 win remains intact; no rollout or global completion.
- 2026-10-01: iteration16 completes both larger-parameter target contexts and finite full snapshots, detects4K/16K parity failures, and restores the original loaded/idle production. Next: stream0/1 comparison at identical1536 parameters, not an unchanged speed series.
- 2026-10-01: R6 iteration15 completes native-event cold/warm qualification, exact model outputs and conserved cache/bytes, valid intersecting brackets on all traced operations; source diagnosticsdcd685463d pushed. Event windows are not exclusive activity or wall savings, and do not explain R9's neutral placement. R6 measured outcome verified/default-off; production restored. Next R10 memory/parity before parameter throughput.
- 2026-10-01: R6 iteration14 passes native-event build/GPU/large-H2D timing checks. A controller-only scheduler-name mismatch stops before model inference; original production restored, formal-name parsing corrected and frozen GPU gates reused. Real-model trace/logit gate remains pending, not an inferred overlap or speed result.
- 2026-10-01: R6 iteration13 completes reverse-order PP512+TG512 on unchanged binaries: PP+19.120%, TG+0.196%, wall-3.252%, exact outputs/speculation. Earlier TG outlier is retained and unexplained, not reproduced. Original production restored; next is bounded native device-event qualification, not another primary rerun.
- 2026-09-29: R9 iteration8 completed diagnostics-off A/B/B/A and all6144 primary output tokens/speculation checks; PP512+3.211%, long PP neutral, no qualified TG gain. Original production restored. Next is independently gated R6 streaming with owner0 fixed; preserve the limited win and negative/neutral results, not a broad rollout.
- 2026-09-29: R9 iteration7 completed warm MTP2/memory/placement gates, exact warmup/speculation and32/1/1 outputs, conserved weights/tails/cache fingerprints, and source-only relocation. Diagnostics are not speed evidence. Production restored before user resume; next is frozen diagnostics-off A/B/B/A with TG512.
- 2026-09-29: R9 iteration6 corrected the test's copy-input/view confusion, passed both GPU gates and all3 default-fusion full-logit snapshots, verified active owner relocation and restored production. Tree `d32455ee15` committed/pushed separately; primary speed remains unqualified.
- 2026-09-29: R9 iteration5 completed same-binary fusion diagnostic, all full logits exact and production restored. Ordinary owner policy remains rejected with default fusion; next is matmul-only deferred placement and repeat of affected parity gates.
- 2026-09-29: R9 iteration4 passes amended elementary GPU checks but fails full-model F32 parity with cache resident0; restored production and pushed WIPb6a7f5f38e. `pp-owner-cold-2` now runs the isolated fusion control to choose the next correction before any throughput series.
- 2026-09-29: R9 iteration3 built/ran unit and real-model gates, confirmed zero wide owner mismatches, quantified peer-resident byte opportunity, and restored production after both arms. Same-binary owner0 matches production warmup; owner1 differs after108 tokens. Full artifacts retained and WIP179607c2d4 pushed. Next: wide-only refinement and arithmetic/parity qualification, not a primary speedup claim.
- 2026-09-29: R9 iteration2 without rocprofv3 completed warmup and all three PP fixtures, reconciled assignments/bytes/token windows/cache fingerprints and restored production unchanged. Owner map25/23; all2304 wide16K experts onROCm0 with1104 peer-owner mismatches. Next: separate owner-aware candidate, two-GPU gate and model memory-fit, not an assumed +20% gain.
- 2026-09-29: R9 iteration1 loaded the deployed image in117.18s, then stalled under rocprofv3 with idle GPUs. Controlled test-container stop exposed a cleanup/closed-slots race; manual recovery passed with original image/config/model and idle checks. Failed profile/log/resource artifacts retained; no PP/TG win inferred. Next: identical placement diagnostics without the profiler, not a repeat of the failed instrumentation.
- 2026-09-29: pre-work source preservation completed and remote refs re-read; both snapshot branches match their commit hashes. Full latest PP plan copied below before focused experiment edits. Next: R9 real-model diagnostic, not an asserted owner/overlap win.
- 2026-09-28: preflight pinned source/runtime, confirmed reset noop and three map copies; discovered old test-build CPU SIMD flags off. New active contract created before implementation.
- 2026-09-28: R1 red/green reproduced stale state; reset23e349eb81 pushed. No-copy/non-tie checks and host ASan+UBSan passed; representative baseline/candidate builds passed. Next checkpoint is measured lookup microbench, not a performance claim from code inspection.
- 2026-09-28: R1 five-repeat medians confirmed1.95x CPU lookup gain without static and9.68x with the same12.7MB cache; all proposal/accept totals equal. No-copy358b8ed7b0 pushed. Next is real layer112/MTP2 baseline and bounded profile; no end-to-end gain claimed.
- 2026-09-28: R0 real preset loaded and completed two repeat blocks plus bounded profile; all AA output/spec stats match, actual Haswell backend observed. Collector's initial `tokens_cached` assertion was corrected to the actual reuse counter `timings.cache_n` and the whole fresh series rerun. Profilingfa5b52efd1 pushed; private D2D prototype/tests prepared without changing measured libraries. Paused before R2 build/test on user instruction.
- 2026-09-28: resumed R2. Server/core compiled; test pointer-wrapper and numeric device-group launch issues corrected. Final build/parser/GPU CTest2/2 passed in job1790619785857-182;144/144 comparisons bit-exact, max NMSE/abs0. Real-model mechanism profiles then cold/warm A/B/B/A launched on the same frozen binary; performance decision pending.
- 2026-09-28: four R2 profiles completed; initial collector stopped on its false single512-ubatch assumption. Monotonic-window parsing qualified exact H2D+D2D conservation, canonical tails and immutable cache metadata in startup96 and warm5199-slot states. Warm PP substitutes6.37GB of42.54GB; this is traffic evidence, not a throughput claim. Frozen diagnostics-off server series resumed; true-empty direct-context control is next.
- 2026-09-28: R2 server series completed with warm PP+7.05-7.36%, exact512-token streams/spec stats and no established post-TG gain. Startup-only PP512's large A/A variance is explicitly not accepted as benefit. Manual cold harness built only after server completion; existing binary/library hashes remained unchanged. Complete cold qualification and document the final R2 decision before R3.
- 2026-09-28: R2 cold profiles and A/B/B/A completed, exit0; zero resident/D2D, conserved canonical bytes, byte-exact logits and all512-token streams. Correct wall-inclusive summary confirms cold neutral; warm opt-in retained, default off. GPU repeat passed; parser download failed on network, not reset/no-copy. During its retry the target reverse route disappeared; bridge diagnosis proves external access blocker. R2 report and goal completed locally before any R3 work.
- 2026-09-29: user resumed after connectivity recovery. Preflight verified the saved R2 diff and unchanged stopped-service/disabled-ComfyUI state. Retry gate launched against frozen existing binaries with host networking; no benchmark repetition or source change is inferred from recovery.
- 2026-09-29: restored-network parser/GPU2/2 passed in4.22s, frozen R2 identities unchanged. Qualified R2 increment8329049797 committed/pushed, clean HEAD=origin/master. Documentation updated before beginning R3; all other optimization knobs remain off for its attribution.
- 2026-09-29: R3 strict parser and Q6_K selected-row/mask graph passed90 CPU/HIP comparisons plus parser and R2 regression. Default-off bounded eval-callback head intervals and end-of-request structured cumulative source stats added for the required decomposition; no sampling/verifier or producer dependency changed. Initial unit-log collector saw stderr interleave in a stdout measurement; split-stream capture fixes evidence collection without source/test changes. Real-model profiles and matched four-class A/B/B/A are next; implementation alone is not a throughput result.
- 2026-09-29: first full-head profile stopped on callback40 versus API30 accepted tokens (English); source inspection proved server excludes replay's corrective token after the drafter state update. Metadata-only correction keeps both counts and corrects per-position summaries. Build/CTest3/3 passed; a fresh `r3v2` series now checks exact source/API equality plus correction identities before any throughput acceptance. The original profile is retained, not mixed into the new measurements.
- 2026-09-29: R3 narrow profiles and16 timed responses completed, exit0. Selected-row/mask and head mechanism are correct; all source/API counters reconcile. Head1400-1405 ->385-386 us; mixed observed per-class TG and differing AB output streams are documented in the report. Resource collector passed (`1790666239783-77`). Next is the separately labeled broader-range control, not production rollout or a premature R3 win.
- 2026-09-29: R3 wider control completed, exit0,23:09; head about1.40 ->1.12ms, mixed/non-positive observed TG and changed AB outputs except English. No universal TG gain qualified. Final unchanged-binary CTest3/3 and frozen identity checks passed;1ce666ca5d/fa017e1889 pushed, tree clean. Both range decisions/resources/limits documented before R4.
- 2026-09-29: R4's metadata-only counters compiled and regression CTest3/3 passed; unchanged dispatch still uses ngram8. Frozen driver started bounded profiles before throughput blocks. Native target-only responses expose exact successful-decode widths/counts without a sidecar; independent trace reconciliation and all four-arm results remain pending. No TG win is claimed from these profiles.
- 2026-09-29: R4 initial driver stopped before throughput on its false draft-load/rollback equality. TARGET_ONLY profile and all source/API proposal/accept counts pass; MTP target decoder/restore counts match traces. Source proves43/21/23 extra draft loads are existing pre-verify checkpoint trimming, not model failures. Correct the event categories, preserve raw profiles, and re-freeze the metadata-only rebuilt candidate.
- 2026-09-29: corrected R4 metadata/parser source passed production-feature build and CTest3/3 in2.71s; no state transitions or algorithm changes. Fresh frozen `r4v2` driver started (`1790671465037-167`) with independent per-arm profiles before throughput/reuse blocks. No gain or successful full four-arm accounting is yet claimed.
- 2026-09-29: all four R4 bounded profiles independently reconciled counters; diagnostic-off primary blocks started. Metadata-only82-line increment43dec4acba committed/pushed, clean source; frozen measured binaries are unchanged. A separate conditional full-length cache-counter follow-up is prepared, not concurrent. Primary/reuse/cap decisions remain unresolved; no R4 TG gain is claimed.
- 2026-09-29: primary job167 reached four of six first-block responses before channel loss; process/container absence confirmed by175, and conditional174 correctly refused missing final summaries. Frozen identities still match. Partial block archived; `launch-r4-detached.py` started controller PID95186 with file-backed output and status/boot identity. Qualified profiles are not rerun; fresh primary/reuse/cache blocks remain sequential. No source or library rebuild, performance claim, external blocker or hypothesis change.
- 2026-09-29: all48 initial R4 primary records qualify, with exact within-arm repetition and cross-arm copy/edit streams. MTP2 TG22.317/19.584/21.622/18.902 exceeds hybrid15.484/14.641/18.138/17.463 on the four copy classes; initial novel outcomes retain differing-stream limitations. Resource collector passed; full primary table documented. Reuse/cache controller continues unchanged. Conditional cap2 source is prepared in an isolated worktree; no runtime qualification or final R4 claim yet.
- 2026-09-29: initial R4 reuse and full-length cache follow-up completed on unchanged frozen binaries; detached controller terminal complete12:30:43Z, PID absent and no candidate container. Both NG arms preserve all512 B tokens and proposal/accept/verify/replay stats after unrelated A; expert-cache warmth changes are intentional. All24 tagged full-length streams match both primary repeats. Initial result documented before cap qualification. Isolated cap production-feature build/parser gate launched; original canonical source/binaries remain unchanged.

## Completion

- Resolved outcomes: R0-R3 verified; R4-R10 unresolved. Existing source preservation verified; focused PP experiments are not complete.
- Commands and artifacts: R1 red/green, representative builds, ASan+UBSan and20 lookup records; R0 baseline/profile; R2 build/144 comparisons/24 server and12 cold records; R3 90 unit comparisons, two frozen range profile/A/B/B/A series,32 timed four-class responses, source/API/resource collectors and final gates. Source increments through43dec4acba pushed; raw artifacts retained. Initial R4 has48 primary, eight reuse blocks and24 tagged cache responses; conditional cap2 is still pending.
- Constraint and diff-scope check: no runtime/model/secret changes made during preflight.
- Final status: active; target access restored, remaining hypotheses unresolved.

---

# Copied accepted plan (verbatim)

**Да, есть что брать. После шести `explore` я бы поставил первыми два performance-эксперимента: reuse горячих experts для PP и restricted shared LM head для MTP.** Reset/no-copy для ngram тоже беру — там подтверждены конкретные дефекты, но CPU drafting win нужно измерять отдельно от TG.

## Что подтвердилось на стенде

Проверил текущий source и реальные runtime-файлы:

- Source: чистый `master`, `99addffa6d`.
- Preset действительно **layer split, cache112/inserts2, MTP2 на ROCm1**, context131072, batch/ubatch1024.
- CPU: **E5-2698B v3, 16 физических ядер, AVX2**, четыре модуля DDR3-1600.
- Архитектура GGUF — **`qwen4exp`**.
- Target `output.weight` — **Q6_K**, 521,5 MB. MTP sidecar собственного head не содержит и использует shared target head.
- У первого блока up/gate — Q4_0, down — **Q4_1**. Форматы в модели смешанные.
- PLE — Q4_0, **3,6 GB**.

Предыдущие planar A/B были на другом placement — TP2 с 36 CPU expert layers. Для нынешнего ranked112/MTP2 нужна свежая baseline-серия.

## 1. Первый PP-кандидат: использовать уже загруженные cache experts

**Это самый интересный короткий прототип.**

Сейчас на широком prefill scheduler копирует выбранные host experts во временный GPU weight buffer. При этом часть тех же experts уже лежит в cache112, но широкий путь её не использует.

Предлагаемый путь:

```text
selected expert:
    cached на том же GPU -> async D2D в существующий temporary
    остальные            -> текущий H2D

далее тот же MMQ, те же expert IDs и layout
```

### Почему ставлю первым

- Уже есть GPU-копии нужных весов.
- Дополнительный VRAM ring не требуется.
- Compute kernels и арифметика остаются прежними.
- Можно доказать снижение H2D bytes напрямую.

Основные места: `src/llama-moecache.{h,cpp}`, `src/llama-context.cpp`, `ggml/src/ggml-backend.cpp`.

Первый вариант ограничить **same-device hits**. Исторический trace показывал wide MoE MMQ на ROCm0, а cache принадлежит GPU своего слоя: для peer-owned slices пока сохраняется текущий H2D.

**Обязательный edge case:** старый staging добавляет до 512 байт хвоста после группы experts. Этот хвост нужно воспроизводить из canonical host source — следующий cache slot может содержать совершенно другого expert.

Проверка: cold и warm PP512/4096/16K, затем TG512; bytes H2D/D2D, cache fingerprint, tokens/routing/acceptance. Ожидаемый выигрыш здесь прежде всего **warm PP**.

## 2. Первый TG-кандидат: restricted MTP head

Делать в MTP-ветке **`src/models/qwen4exp.cpp`**, на фактическом shared **Q6_K head**.

Начальный opt-in диапазон:

```text
0:65536,248044:248320
```

Это 65 812 из 248 320 строк — **26,5% полного head**.

Ключевой момент: сокращать строки **до matmul**. Затем восстанавливать полный logits layout с исключёнными IDs, замаскированными `-inf`, чтобы существующий sampler сохранял правильные token IDs. Target projection и verifier остаются полными.

### Что измерять

- время draft head и полный `t_draft`;
- proposed/accepted tokens;
- фактические verify widths;
- committed TG;
- greedy output.

Отдельные классы: English, Russian, Rust/C++, JSON/tool calls. Если диапазон плохо покрывает русский, это проявится через acceptance и TG. Само сокращение head на 73,5% **не означает** такой же прирост скорости generation.

## 3. Контекст №1: оба маленьких патча подтверждены

### Reset state

`common/speculative.cpp`: `ngram-cache::begin()` действительно остаётся no-op. Сбрасывать только context cache и `cache_size`, сохраняя static/dynamic.

Regression из твоего сообщения подходит существующему `test-arg-parser`:

1. добавить test;
2. подтвердить failure до fix;
3. reset;
4. подтвердить pass.

### No-copy

В `common/ngram-cache.cpp` действительно есть **три копирования follower maps** в draft lookup. Предложенные `const&` корректны: во время lookup эти maps не изменяются.

Два отдельных логических изменения, затем old/new `llama-lookup-stats`: минимум пять повторов, median µs/drafted-token, сначала без static cache, потом с одним одинаковым cache file.

### Главная развилка для end-to-end

**MTP2 verify укладывается в ширины 1–3, где работает cache112. Полный ngram8 proposal даёт verify шириной 9 и выходит из этого cache path.**

Проверил server cap: он ограничивает draft оставшимся context/output budget, а `spec-draft-n-max=2` ограничивает MTP implementation, не hardcoded ngram8.

Поэтому четыре arms нужны обязательно:

- TARGET_ONLY;
- MTP2;
- NGRAM8;
- NGRAM8_THEN_MTP2.

Copy/edit и novel workload считать отдельно. Если ngram8 проиграет, следующий **изолированный** эксперимент — его cap или policy выбора proposal.

## 4. Следующий TG-трек: asynchronous cache admission

Исходный совет про `w2 upload ↔ gate/up` требует адаптации.

В текущем коде:

```text
miss -> полный CPU up/gate/down
decode завершён
cache step -> upload up/gate/down -> synchronize
```

То есть первое реалистичное изменение — **скрыть admission uploads за работой следующего decode**. Использовать только что загруженный down для текущего CPU miss потребует более глубокой переделки.

Узкий прототип: up/gate и map готовы перед следующим использованием; down переносится side stream; перед cached down стоит ready-event dependency. Нужны корректные slot ownership, lifetime upload buffers и ROCm graph-capture handling.

Приоритет определяется измеренным временем cache-update tail и device trace. Один факт наличия `MemcpyAsync` overlap не доказывает.

## 5. Крупная PP-переделка: streaming внутри слоя

Если нужен следующий большой шаг, я бы делал **double-buffered groups выбранных experts внутри текущего MoE layer**.

Для следующего слоя routing IDs ещё неизвестны, поэтому literal prefetch на 1–2 слоя вперёд требует предсказания или лишних transfers.

Вариант:

```text
DMA group B || compute group A
DMA group A || compute group B
```

Переиспользовать cache backing, сохранить zero dummy slot, а перед decode восстановить затронутые hot slots. Проверять PP вместе со стоимостью restoration и последующим TG. Это уже существенная переделка scheduler/MoE execution, но потенциально полезная и на cold PP.

## Порядок работы

1. Зафиксировать свежий baseline на реальном layer112/MTP2 preset и снять короткий critical-path profile.
2. Reset/no-copy: regression и CPU microbench.
3. **PP cache D2D reuse** — первый performance-прототип.
4. **Restricted Q6_K MTP head** — независимый TG-прототип.
5. По измерениям выбрать async admission, streaming ring или host-wait cleanup.

Для каждого performance-кандидата: одна переменная, одинаковые token fixtures и warm-up, fresh-server A/B/B/A blocks, diagnostics отдельно от throughput. Сохранять PP/TG/wall time, acceptance, actual verify/replay counts, CPU/GPU state и cache traffic.

**Первый результат считаем по реальному воспроизводимому приросту TG или PP.** Lookup µs, уменьшение H2D bytes и сокращение head work будут доказательствами механизма; итоговый критерий — скорость полезного запроса.

---

# Copied focused PP plan (verbatim, accepted 2026-09-29)

**Я бы выбрал один фокус: ускорение длинного PP через новый путь загрузки и вычисления экспертов — на GPU-владельце слоя, с перекрытием передачи следующей группы весов и вычисления текущей.**

Это развитие **R6 с предварительной проверкой размещения вычислений**. По нашим данным здесь наиболее обоснованная возможность получить **существенный выигрыш**, если допускается большая инженерная работа. Ранний shared expert я рекомендовал как небольшой TG-кандидат; для поиска максимального профита я бы поставил его ниже.

## Почему я выбираю PP

### 1. Мы уже нашли дорогостоящую работу, которую можно сокращать

На нынешней модели даже **PP512** после прогрева передаёт примерно:

- **36.2 GB из RAM в GPU**;
- ещё **6.4 GB внутри GPU** благодаря уже включённому D2D.

То есть обработка всего 512 входных токенов сопровождается десятками гигабайт перемещения экспертных весов.

**Замена части передач уже дала проверенные +7% PP.** Это важное основание: работа с экспертными весами влияет на реальную скорость, а не только на красивые счётчики.

Следующий шаг — одновременно проверить две оставшиеся потери:

1. **Не отправляем ли мы вычисление на другую карту относительно кеша слоя?**
2. **Не простаивает ли вычисление, пока передаются веса, которые можно было загружать заранее?**

### 2. Нынешний путь не реализует нужный конвейер

Сейчас селективная загрузка весов и вычисление используют вычислительный stream. Вызов `async` сам по себе не создаёт полезного перекрытия.

Хотим перейти от:

```text
Загрузить A → Посчитать A → Загрузить B → Посчитать B
```

к:

```text
Загрузить A
Посчитать A  ||  Загрузить B
Посчитать B  ||  Загрузить C
```

**Это уже изменение способа исполнения PP**, с потенциально большим охватом, чем отдельная оптимизация одного маленького узла графа.

### 3. У TG пока слабее доказательства большого резерва

Перспективные TG-направления есть, особенно GPU-обработка части CPU-промахов. Но пока неизвестно, сколько времени она действительно сможет убрать с критического пути.

История уже показала:

- существенно меньше загрузок кеша — не обязательно существенно быстрее TG;
- более дешёвый draft-head — не обязательно быстрее генерация;
- меньше verify-вызовов — тоже не обязательно быстрее генерация.

Поэтому **TG сейчас требует сначала доказать размер доступного резерва**. У PP есть более прямое подтверждение: изменение обслуживания экспертных весов уже ускорило те же контрольные запросы.

## Цель для фокуса

> **Ускорить PP4096 и PP16384 на текущем `keep1-Q4_0`, устранив лишние host-передачи и перекрыв загрузку экспертных групп с их вычислением, при сохранении корректности и полезной резидентности кеша для последующего TG.**

**Амбициозный ориентир — +20% PP относительно уже развёрнутого D2D-on.** Это цель эксперимента, а не прогноз.

Например, на нашем контрольном PP16384:

| | Скорость PP | Приблизительное время самого PP |
|---|---:|---:|
| Сейчас | 175.9 tok/s | 93 секунды |
| При +20% | 211.1 tok/s | 78 секунд |

Это около **15 секунд экономии на обработке такого промпта**. Реальный TTFT дополнительно зависит от остальных частей запроса.

## Что протестировать первым

**Первый эксперимент — короткий профиль размещения и критического пути текущего PP.** Он должен ответить на четыре конкретных вопроса:

| Что измеряем | Какое решение это определяет |
|---|---|
| На какой GPU выполняется каждый экспертный матмул | Есть ли перекос на ROCm0 |
| Где расположен кеш соответствующего слоя | Сколько D2D мы теряем из-за несовпадения владельца |
| Сколько времени занимает передача, вычисление и ожидание | Какой резерв доступен для перекрытия |
| Какие временные буферы нужны на каждой карте | Поместится ли owner-placement и ограниченный staging |

Это **обязательный вход в большую работу**, а не отдельная бесконечная разведка: текущие профили уже подтверждают байты, но не дают полного распределения операций и открытых ожиданий.

Если передачи почти полностью определяют время, а вычисления слишком короткие, **один overlap не даст большого ускорения**. Тогда фокус внутри той же цели смещается к уменьшению повторных передач и увеличению числа токенов, обслуживаемых одной загрузкой весов.

## Как развивать выбранную цель

### Этап 1. GPU-владелец — отдельный контроль

Назначить экспертный PP на GPU слоя, сохранив прежние ядра, группировку и размер микробатча.

Проверить:

- дополнительное использование локального D2D;
- изменение H2D;
- PP и последующий TG;
- рабочую память, особенно на GPU1.

**Это может дать самостоятельный выигрыш, но не считаю его конечной целью.** Само распределение операций между картами ещё не создаёт параллельного конвейера.

### Этап 2. Настоящий in-layer streaming — основная работа

После определения routing текущего слоя:

- разбивать выбранных экспертов на ограниченные группы;
- загружать следующую группу отдельным потоком;
- начинать её вычисление только после readiness event;
- переиспользовать буфер только после завершения читателей;
- использовать существующий HIP MMQ;
- учитывать восстановление кеша перед TG.

Проверять **полное время PP с восстановлением**, а не только ускорившийся внутренний участок.

### Этап 3. Микробатч под новый путь

После отдельной проверки конвейера — сравнить `1024` и `1536`.

Крупный микробатч может позволить выполнить больше работы на одну загрузку экспертных весов. Старый выигрыш на Q3_K_L оправдывает проверку, но на нынешнем Q4_0 его нужно измерить заново.

**Межкарточный pipeline оставил бы продолжением этой цели**, если предыдущие этапы покажут, что карты действительно простаивают и память позволяет держать несколько чанков в работе.

## Главные ограничения

- **PCIe и RAM общие:** больше параллельных копий не создаёт дополнительной пропускной способности.
- **GPU1 почти заполнена:** нельзя проектировать большой staging-ring из предположения, что память найдётся.
- **Экспертные веса уже pinned:** дополнительный RAM→pinned `memcpy` из Strata здесь не нужен.
- **Ускорение PP нельзя оплатить незаметным опустошением кеша перед TG:** это входит в измеряемое время и критерии принятия.

**Итог: я советую сфокусироваться на PP, конкретно — на owner-aware in-layer expert streaming.** Первый шаг — измерить размещение и доступное перекрытие; основной объём работы — перестроить загрузку/вычисление экспертных групп. Это самый обоснованный сейчас большой проект, а не просто самый простой следующий патч.
