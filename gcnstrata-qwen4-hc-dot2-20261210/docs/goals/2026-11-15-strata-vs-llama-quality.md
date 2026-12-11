# Goal: Strata versus official llama.cpp Q3 accuracy on gfx906

Status: complete
Source: user-approved comparison plan, amended to forbid FP16 KV; user: «Делай копию плана в цель и приступай к работе, жду результат; прод можно остановить что бы не мешал».
Last updated: 2026-11-15

## Objective
Compare answer correctness and common-prefix numerical behavior of the deployed gfx906 Strata fork with the latest official llama.cpp on the same Q3_K_XL + IQ4_NL GGUF; localize reproducible divergence and produce a minimal evidence-backed fix plan, then restore the unchanged production service.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied. A proven blocker is not completion.

## Frozen Contract

### Required Outcomes
- R1: Freeze and qualify comparable gfx906 builds, weights, inputs and actual eight-bit KV.
  - Source: approved plan stage 1; user's explicit int8/q8_0 correction.
  - Acceptance: pinned latest official master, separate unmodified official engine build, actual four-shard/PLE load, same token IDs, recorded config/pack/precision differences; Strata int8 and llama.cpp q8_0 K/V only.
  - Primary evidence: task build/input manifests and startup smoke artifacts.
  - Status: verified
  - Evidence: pinned newer official master de32b268c4ad55d45f3b7b16c029f4e077f4ba74; clean engine/server/public-API builds (`ops/quality_vs_llama_20261115/llama_build_manifest.json`). All four fresh hashes match (`artifacts/weights.json`). Strata runtime de499eac/SHA2c3da126, unchanged config SHA0a67728b, INFO int8. Official cpu4 startup/native allocation reports confirm q8_0 K/V and indexer, ctx262144,49/49 core GPU layers with explicit four routed-expert CPU overrides; all24 common prompts' TOK IDs match exactly (`llama-tasks-cpu4/tokenizer-proof.json`).
- R2: Compare correctness on the frozen 24-task set and common-prefix logits, including actual production paths.
  - Source: approved plan stage 2.
  - Acceptance: 8 code / 8 math-logic / 8 instruction-context tasks, criteria frozen before outputs, identical rendered input IDs/thinking/budgets, per-task correctness and truncation; short, 4–8K and one controlled 64K context. Full-vocabulary FP32 logit comparisons, KL/top1+margin/target NLL/nonfinite; batched prefill, validated T2 capture and live/parked reuse. No unvalidated T2 evidence substituted by GEN1.
  - Primary evidence: immutable task/ID manifest, paired outputs/grading and aligned numerical summary.
  - Status: verified
  - Evidence: dataset SHA270fce9b and common inputs fixed before outputs. Both11/24, identical pass/fail IDs; code5/8, math0/8, instruction6/8, three long retrieval tasks pass; truncations3 each. `task-grades.json`. Official forced replay completed1794749004779-137:265 aligned full-vocabulary rows,101 actualT2,8 uncommitted excluded; cold corpus155 KLmean0.0303855/top1=145/155/NLL Strata3.312465 versus llama3.320505; real trajectories110 KLmean0.00192211/top1=109/110. No nonfinite. `reuse-proof.json`: live192/read1 and parked200/read1,24 IDs and bitwise logits match the same-cache-profile cold C01 control (job1794750356622-145).
- R3: Establish supported cause of divergence and produce a focused fix plan, or explicitly report that a defect/quality gap was not established.
  - Source: user's root-cause/fix-plan request and approved stage 3.
  - Acceptance: separate input/frontend, effective pack weights, native KV approximation, operator arithmetic and recurrent/speculative state; investigate a reproducible example using identical operands and an independent scalar/CPU oracle where needed. Report owner, minimal reproduction, proposed diff/test/verification and limits; do not infer a formula bug from text or logit disagreement alone.
  - Primary evidence: focused reproduction/operator artifacts and final causal report/fix plan.
  - Status: verified
  - Evidence: `ops/quality_vs_llama_20261115/REPORT.md`: no observed task-score gap; aggregate independent-target NLL is slightly lower for Strata, with mixed per-segment signs. Nonzero logits divergence is measured, not called a formula defect. Known effective-weight/KV/placement differences documented; individual contributions and all-operator scalar parity not measured. No new defect or runtime fix proposed. The original conditional fix-plan branch was not triggered by a demonstrated Strata-specific accuracy failure.
- R4: Restore and verify the original production binary/config after all test GPU holders exit.
  - Source: approved experiment safety/restore plan and current downtime permission.
  - Acceptance: unchanged compose/Q3 JSON and release, loaded/healthy, running-process hash matches preflight, authorized smoke passes; no test job holds GPUs at start.
  - Primary evidence: before/after deployment identity and verification artifact.
  - Status: verified
  - Evidence: `artifacts/production-after.json`: original Q3/qualified binary SHA2c3da126 loaded/healthy, restart0, auth text smoke passes and unauthorized API rejected. Compose/config/logs hashes unchanged; clock tables/exposed RAS counts and vm.compact_unevictable_allowed=0 checked before start; only strata-api runs and all KFD holders belong to it. Startup1794750804839-148 exit0. No diagnostic binary deployed, weights/model selection unchanged.

### Constraints / non-goals
- Only gfx906; Strata uses its int8 KV, llama.cpp its q8_0 K and V. No FP16 KV, full shadow cache or simultaneous engines; FP32 diagnostic logits and bounded operator oracles are not KV conversions.
- Use existing four GGUF read-only, including the same shared IQ4_NL fourth shard. Do not download, duplicate, alter or delete model weights; no full model requantization.
- Preserve Q5 fix, stop-bound, FP16 activation profile, MTP/pipeline, memory locks and vm.compact_unevictable_allowed=0; no clocks/voltage changes or timeout weakening.
- Stop is authorized, but do not interrupt active requests. Clients must remain paused during lifecycle changes; guarded idle checks are not an atomic drain. Never overlap production with GPU experiments.
- No API secrets, .env or Docker environment dumps. Preserve dirty production source; runtime changes only in isolated audit copies.
- Do not implement/publish/deploy a discovered fix under this goal: deliver the fix plan first. No llama.cpp migration, full256K/vision qualification, broad optimization or new framework/service.
- Record memory/placement and native format differences. Do not silently lower context, substitute precision or claim bitwise parity across different quantization formats.

## Copy of approved execution plan
1. **Prepare comparable launches.** Pin the latest official master and build gfx906 with the existing HIP image, independent of Strata's bundled llama.cpp. Verify all four shards/PLE, input tokenizer/template/IDs, thinking, sampling and actual int8 versus q8_0 caches. Record memory and placement. Stop/replan on OOM, not FP16 fallback; no full weight copies.
2. **Measure correctness and numerics.** Freeze 24 tasks (8 executable code, 8 exact math/logic, 8 instruction/context) before outputs. Greedy, equal thinking/output budgets, explicit penalties/stops; report failures/truncation separately. Include short, 4–8K and one controlled64K input. Feed common fixed prefixes and capture raw full-vocabulary FP32 logits; compute KL, top1/margins, true continuation NLL and nonfinite. For actual T2 windows capture input IDs, positions, row-to-prefix mapping and eventual committed/rollback status before buffer reuse; compare only validated committed rows. Check batched prefill and continuation/restore. Validate diagnostic capture against the uninstrumented engine.
3. **Localize and plan a fix.** Follow the first reproducible unexplained discrepancy through inputs, effective weights, HC/PLE/GDN/routing/QSA, KV and speculative/reuse state. Change one variable at a time. For pack rounding compare source Q8-decoded and pack BF16 weights on identical real activations, then actual output against an oracle using those same effective weights. For KV replay bounded native int8/q8_0 code+scale fragments independently, not a full high-precision cache. Official GPU is not an infallible oracle. Deliver root cause/minimal repro/owner/regression/fix/verification plan, distinguishing a numerical defect from demonstrated task-quality impact; retain eight-bit KV and memory limits.

## Change Envelope
- Local: this goal; task-specific scripts, fixtures, evidence and report under `ops/quality_vs_llama_20261115/` and `exports/quality-vs-llama-20261115/` (raw artifacts remain untracked).
- Remote: `/home/bench/strata-rd/quality-vs-llama-20261115/` for official source/build, diagnostic Strata source/build, runners and artifacts; unchanged production is stopped/started with stratactl.
- Reuse nearest Q5/stop-bound audit mechanisms and installed dependencies. Only minimal task-local C++/Python code/instrumentation needed for the frozen comparison. No production source/config edits or new public API/dependency/service.
- No commit/push was requested for this goal; do not publish raw user data. Task prompts are synthetic and inspectable.

## Current Checkpoint
None. Closure passed; no further benchmarks, arithmetic audits, fixes or model/config changes under this goal.

## Current State
- Resolved: R1/R2/R3/R4, including full official replay, matched-cache reuse proof and original production restore. No demonstrated Strata-specific accuracy degradation or new arithmetic defect in this bounded experiment. Detailed report written; no runtime fix/promotion.
- Blocker: none established.
- Next: none. Production is running its original configuration; all experiment jobs finished.

## Material Decisions
- 2026-11-15: user rejected FP16 KV controls; every model run must retain native eight-bit KV. A format difference is a measured factor, not automatically a bug.
- 2026-11-15: user authorized execution and production stop. No authorization to implement/deploy an eventual fix; restore original production after experiments.
- 2026-11-15: all-GPU official startup loaded four shards and49/49 layers, allocated q8_0 K/V3264MiB, then OOM on ROCm1's204MiB indexer cache (model buffer15149.76MiB there). R1/R2 require a usable reference within memory: explicitly CPU-place routed experts of layers0/12/24/36 for headroom across stages. Keep context262144, q8_0 K/V, HC/attention GPU, original GGUF, batch512/ubatch256. Record this CPU/GPU implementation difference; it is not evidence of an arithmetic defect.
- 2026-11-15: current quality/numeric primary runs are explicit cold-cache controls (only host prompt/conversation caching disabled). Source generate.cpp14261–14370 splits prefill at assistant turn boundaries when prompt-cache is enabled; disabling it removes that split and can change floating-point computation. Therefore cold/cache-on logit identity is not a valid restore oracle. Reuse IDs/counts passed already; one same-cache-profile cold C01 control is the minimal falsifiable check of this observed confound. Do not expand to a new benchmark matrix or call a logit discrepancy a state bug without matched computation.

## Completion
- R1/R2/R3/R4 verified. Final artifact/source/scope closure check passed on2026-11-15.
- Result: both11/24 with identical pass/fail IDs; corpus155 NLL Strata3.312465/llama3.320505;265 validated raw-logit rows including101 actualT2;24 matched-profile reuse rows bitwise identical. No new Strata-specific accuracy defect established, so no runtime fix/promotion.
- Production restored: original Q3 JSON SHA0a67728b and release SHA2c3da126, healthy/authenticated/restart0; no test GPU holders. No FP16 KV, weight changes, GPU clock changes or production source/config edits.
- Report: `ops/quality_vs_llama_20261115/REPORT.md`; primary raw evidence in the remote lab and local exports. Limits are explicit, not unfinished scope: thinking-off/cold control, small corpus/task set, four official CPU expert overrides, no exhaustive formula audit or general-equivalence claim.
- Diff scope: one control-repo goal plus task-local tools/fixtures/report; fork HEAD7c3dccd7 remains clean. No commits or push requested/performed.
- Final status: complete. Stop.

## Checkpoint History
- 2026-11-15: idle/API-connection/GPU-holder guards passed, original healthy Q3 identity captured; production stopped and GPUs released. Prepared bounded diagnostic capture at final-stage verdict before commit/buffer reuse, including exact per-row prefix and accepted/kept/committed metadata. Isolated gfx906 Strata audit build passed. Official build and pre-output task freezing are independent workstreams; no production runtime edit.
- 2026-11-15: official all-GPU OOM retained, explicit cpu4 placement succeeds without changing q8_0/context. Both24-task runs complete; frozen graders produce11/24 each, identical pass/fail IDs and no grader errors. Added only the observed M01 wrong-answer trajectory to diagnostic selection (criteria unchanged); source corpus remains155 positions. Full numerical validation remains open.
- 2026-11-15: all265 rows replayed/aligned; corpus155 NLL delta−0.008040 (Strata−llama), top1=145/155; real paths110 top1=109/110 with101 actualT2 rows. Matched-cache C01 control proves all24 reuse rows bitwise identical; prior unmatched oracle failure retained, not relaxed. Original production restored and verified; report prepared. No new runtime defect/fix established.
