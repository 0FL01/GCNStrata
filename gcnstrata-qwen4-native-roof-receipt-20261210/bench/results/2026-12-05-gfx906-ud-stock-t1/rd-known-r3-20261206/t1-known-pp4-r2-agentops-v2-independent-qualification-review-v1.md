# Independent qualification: KNOWN_PP4 R2 policy-only scope

**PASS — the bounded KNOWN policy is qualified for preparation of an R3 production release using the unchanged canonical R2 runtime.** This is a gate decision for the existing7..64-row mechanism and fixed policies. Production build, release creation, rollout and actual successor recovery verification remain separate root-owned steps. No AgentOps speedup is attributed to KNOWN because its dispatch count was zero in both fixed AgentOps arms.

## Reproducible evidence

All paths below are under `/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203`.

- Independent machine-readable review: `t1-known-pp4-r2-agentops-v2-independent-qualification-review-v1.json`, SHA `f92a731d88017d947faa7efe03d8e5c1da9189ee464f5fc1728c057d38ea2296`.
- Reproducer: `review_t1_known_pp4_r2_agentops_v2.py`.
- Actual archive: `t1-known-pp4-r2-agentops-v2-receipts.tar.gz`, SHA `b475beb2fcd79628e34f04d911af5f9f596ac11ddc680dc9db3c193600cffb44`.
- Root semantic replay: `t1-known-pp4-r2-agentops-v2-semantic-root-replay.json`, SHA `31e2c31fb6ea20afc318b155c2764437b7e7c01874d32c37618e2429b23153a9`.
- Independently executed semantic replay: `t1-known-pp4-r2-agentops-v2-semantic-independent-replay-v1.json`; its full report equals root's report, including actual/expected values and all failed cases.

The review matched every one of978 archive files byte-for-byte against the collected raw tree, rejected non-file/non-directory members and duplicate/unsafe paths, checked exact collected path inventory, and rehashed all320 frozen packet files against both local and collected manifests. Actual job0/lease0, run identity and summary SHA were verified.

## AgentOps application, native and recovery checks

Both frozen tasks passed in both arms: the original13 SAVE golden tests and12 logit-bias golden tests. Each arm used19 turns and23 tool calls with zero tool-argument errors and unchanged12-turn/4096-token/900s-task/240s-request/45s-test limits and sampling. Initial failing checkouts, complete golden test identities, successful tool receipts, unchanged test checkouts, final full-worktree hashes and allowed-write restrictions were independently replayed.

The original raw/model feedback normalizer was replayed against all actual tool records, model-facing trajectories and subsequent HTTP requests. Every earlier tool result was present, unchanged according to the frozen normalizer, and correctly ordered in the next actual request. Normalization did not replace source correctness or test outcomes.

There were21 native transport legs per arm. Full prompt IDs, output IDs including drained output, caps, options, finish, MTP counters, reused/read prefixes and PP partitions passed the unchanged logical oracle. Normalized application histories, full final worktrees, allowed source hashes and usage were exact. Raw asynchronous work-counter differences remain in the report. Source/frontend/runtime flags, HC observers, fixed profile and slot counts were checked. The inherited field named `resident_placement_exact` compares these observed slot counts; this is not a newly measured resident-ID hash.

Both native processes exited naturally through QUIT; two distinct actual process/container identities were checked. HTTP unload/idle and actual selected R2 recovery, configuration hashes, exact command/environment, authentication and401 behavior passed. R2 canonical source admission checked5533 files and705 directories using the pinned Git executable-class/type/size/hash/path verifier; observed POSIX permissions were unchanged from the recorded inventory.

Tests-pass sums were264.563049s and261.438545s, an observed difference of−1.181%. This single C0/N1 order had **zero KNOWN segments in both arms**. It supports nonregression of these unchanged tasks and gives no measured target-mechanism E2E speedup.

## Complete semantic result, including retained failures

After reading the actual model-generated sources, the reviewer independently executed the original pinned CPU probes. No model request, GPU, HTTP service, native process or real-time sleep was used by these probes. Full results equal root's replay, not only its totals. Both arms have identical case results and the same pass/fail inventory as historical qualified C0.

**Logit-bias:21/29 passed in each arm. These eight cases still fail:**

- `negative_to_positive_zero_values`
- `pair_false_to_dict_false_outer_shape`
- `positive_to_negative_zero_engine_transport`
- `positive_to_negative_zero_values`
- `unhashable_bias_dict`
- `unhashable_bias_list`
- `unhashable_token_dict`
- `unhashable_token_list`

The signed-zero cases preserve the existing cache-key/value/transport mismatch. The container cases preserve the existing unhashable-input failure behavior; the outer-shape case preserves the list-pair-versus-dict distinction bug. These are existing failures of the evaluated model-generated logit-bias solution, not corrected by selecting KNOWN. They were not removed, renamed, reclassified as passing or introduced into production serving code.

**SAVE:16/16 passed in each arm.** The complete set includes success, refusal/RESTORE/publication restrictions, unknown RAM/poll errors, deadline and retry limits, engine/process replacement and ended/dead process behavior. Case names and actual/expected values were compared in full. There were no probe execution errors or incomplete inventories. Logit cache reuse, bounded cache and returned mapping independence also passed their recorded checks.

The qualification is semantic nonregression of this fixed baseline and workload; it is not universal model correctness and does not claim29/29 logit success.

## Relationship to exercised KNOWN gates

The already reviewed native clean36 gate exercised the original append32 mechanism and reproduced PP1511.90→1264.35ms and full request wall2441.87→2196.86ms. The97-row negative path had no dispatch and has no speed claim. Main58 checked matched committed state, reset/remount and completed64K/256K requests. Partial40 supplied three actual partial STOP cuts and checked drain/retry behavior.

Their exact limitations remain: physical MTP/unused state was retained rather than declared universally bitwise; completed256K requests do not establish positive KNOWN dispatch at256K; the original main packet's later partial-observer FAIL remains separate from its passing main subgate and corrected partial followup. AgentOps v1's source-mode preflight FAIL is preserved separately from v2. Neither C stage backing nor MTP_STAGE0 is included in this promotion scope.

For R3, change only release selection of `STRATA_KNOWN_PP4` to1. Preserve all runtime source, original weights, precision, KV, budgets, placement, split, HC, CPU grouping, PW2/spec6/W2, PP4096,pipe0 and reserves. The existing7..64 admission stays unchanged. Use a fresh canonical build/readback and a new immutable qualified release and recovery kit; do not relabel an R&D candidate or mutate the R2 recovery kit.

No frozen packet, source or goal was modified. No GPU/build/lease/STOP or production action was performed by the reviewer.
