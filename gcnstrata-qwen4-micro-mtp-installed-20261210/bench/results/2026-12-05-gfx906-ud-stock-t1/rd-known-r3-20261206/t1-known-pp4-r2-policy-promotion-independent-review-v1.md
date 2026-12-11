# KNOWN_PP4 policy-only promotion — independent scope and release review

## Decision at this checkpoint

The exact R2 runtime already contains KNOWN_PP4. A production change can therefore be restricted to the qualified serving policy `STRATA_KNOWN_PP4=0 -> 1`, with the original admission and all other policies unchanged. Native clean/state evidence supplies exercised-mechanism correctness and the bounded append benefit. The completed AgentOps v2 run supplies frozen-workload nonregression evidence; **it had zero completed KNOWN segments in either arm and does not establish a KNOWN AgentOps speedup.**

Promotion remains pending root archive replay, unchanged29/16 semantic-probe replay, and the fresh canonical build/release/recovery work described below. This review does not select production, authorize an unqualified ELF, modify gates, or expand the native admission.

## Independently observed AgentOps result

Read-only inspection of actual run `/home/radneon/strata-rd/qwen38-looped-20261201/mtp-serve-run-20261206-194031` found job0/lease0 and status `KNOWN_R2_HELDOUT_FROZEN_TESTS_AND_LOGICAL_EXACT_PASS`.

- Actual summary SHA: `e7cb842c7edbcbc720d5a525c191b44f40ed4391b8ae013216c9b7a27a782893`.
- Independent live-observation receipt: `t1-known-pp4-r2-agentops-v2-independent-live-observation-v1.json`, SHA `17e438549c1a28a3a5c6c306187e0e327a49e5ab89a38971a5831a66fe60404b`.
- Both arms used R2 ELF `322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188`.
- Both frozen tasks passed in both arms:19 turns,23 tool calls, zero tool-argument errors per arm. Native leg counts were21/21, including the actual transport behavior recorded by the unchanged observer.
- Native input/output IDs, finish, MTP counters, prefix reuse/read and PP partitions were exact. Normalized histories, full final worktrees, allowed-source hashes and usage were exact. Physical asynchronous work differences remain recorded separately.
- Tests-pass sums: C0 `264.56304885601276 s`, N1 `261.4385451230046 s`, observed difference `-1.1810053393770281%`. This was a single C0/N1 order and neither arm exercised KNOWN, so this number is not attributed to the optimization or promoted as an E2E speedup.
- Both actual model outputs have SAVE source SHA `50b3e7da29214790c907cb37d73d2111b2e8a03a320e2019d0e11bd5451d0337` and logit-bias source SHA `a306c58187e1cbf468cb2ddb66eb2b98fd058ee255431343aaf527f22bda2ab3`.

This observation is not a substitute for checking the complete collected archive and replaying its pinned validators. Root owns collection and semantic execution.

## Semantic gates remain unchanged

The packet retains probe SHA `6c0e7d04149f7e3db96dee655be11399f41d9e354ae807462a462118a548c8f6`, all29 logit cases and16 SAVE cases. After inspecting actual final sources, root must replay these original probes and retain every result and execution error. Both arms must have complete case inventories with identical case names; compare actual case results and pass sets, including any inherited failures. No dropped/renamed cases, changed budgets, repaired model outputs, or substitution of golden-pass for semantic evidence.

Because final source bytes are identical across the two observed arms, semantic execution should agree, but this is an expectation rather than a completed result. Do not mark the semantic gate passed from the hash equality alone. A partial probe or execution error is not nonregression evidence. Existing semantic failures must remain visible and are not converted into universal model correctness.

## Scope of the existing optimization

Canonical `src/program/generate.cpp` SHA is `029dfd7387da91c1e3e2596878ac8a60cb66964f36b648b2ed68fc2508396953`. Source lines15287–15297 admit only literal environment value1 on gfx906, four stages, PW2, active native MTP on the last owner, no batch, verification width6/MTPwidth2, known window length7..64,48 layers, no images or incompatible KV/alias/peer/remote/swap states, idle auxiliary state, incomplete expert residency, no eviction-sync/residency check and no logpos observer. The existing serial/ordinary route remains for other sizes and contexts. No runtime source change is needed to select this opt-in.

The native speed evidence is the original known-row mechanism: clean36 append32 PP `1511.90 -> 1264.35 ms` and request wall `2441.87 -> 2196.86 ms`, with both paired reductions reproduced. Negative append97 had no mechanism hit and does not claim benefit. Main58 checked matched committed state, reset/remount and completed64K/256K requests; partial40 supplied the three actual STOP cuts and subsequent retry/drain behavior. Their exact raw scope is retained; long-context completion is not relabelled as evidence of a positive KNOWN hit at256K.

The original main58 packet's later partial-observer FAIL remains preserved separately from its passing main subgate and corrected partial40 followup. AgentOps v1's preflight mode FAIL also remains preserved; v2 fixes source admission using the exact canonical verifier and does not alter model/task/oracle behavior.

## Release work required before changing the selected baseline

1. **Canonical source and commit.** Record the accepted policy, gates, limitations and reproducible receipts in main. Build from the resulting explicit canonical commit/tree with a fresh full tracked-file manifest. Keep runtime source bytes identical to qualified R2 and retain the original weights,48 layers,four owners,HC194 BF16,INT8KV,working256K and all budgets. Documentation/policy changes must not silently import C staging, MTP_STAGE0, profile transplantation or other experimental source.
2. **Fresh isolated production build and actual readback.** Use the pinned image/configuration and canonical tree, not an R&D candidate binary. For an unchanged runtime, compare all nine actual static libraries, the N4 object and serving dependencies with R2; read the actual final ELF. If any numerical/runtime object or ELF differs, explain the difference and do not inherit R2 qualification merely from a commit label. Preserve the canonical verifier's Git executable-class semantics and full path/type/size/hash checks; POSIX group-write bits are provenance, not Git mode.
3. **Immutable qualified release.** Create a new named release with exact build/source/qualification receipts and serving configuration. The intended policy delta is only KNOWN_PP4=1. Preserve original UD/native assets, old expert profile, split10/23/36,roleviews/defaultCPU,HC flags,PW2/spec6/W2,PP4096,pipe0,KV32768,context393216,reserves1600/2300 and MTP_STAGE0=0. Keep tested7..64 admission intact and do not claim attainment of2000PP/100TG from append-only gains.
4. **Owned rollout and actual verification.** The current selected R2 remains recovery until the new release is fully qualified and actually selected. Use the existing idle/status/lease protocol; do not interrupt user requests. Verify actual running ELF, command/environment, readonly source mounts, config/compose/qualification hashes, health/authentication/401, owners, static slot counts and the original model/precision before declaring the successor selected. AgentOps-generated Python task solutions are evaluation artifacts and do not belong in production runtime.
5. **New recovery identity and kit.** After actual selection, create a new immutable successor lease kit and pins; do not mutate the frozen R2 kit or leave automatic T2/R1 fallback. Pin release, ELF, canonical source/build, deployment receipt, config/compose, qualification and selected verifier. Any subsequently queued experiment must be rebound to that explicit current recovery and must recheck actual selected identity under lock immediately before STOP. A queued C packet's R2 base-build provenance is independent of whichever release is now selected for recovery.

The user has already authorized committing, pushing, building and rollout for reproducibly qualified improvements; this review adds no permission step. It describes the evidence needed to make that selected production identity concrete and recoverable. Root owns those actions.

## Remaining limits and review boundaries

This is a small eligible-window optimization. It does not improve the bulk long-prefill critical path by itself, and the fixed AgentOps workload did not hit it. Physical-work counters are not bitwise gates; logical state and exact native outputs remain the applicable gates within this fixed baseline. C's independent output failure is unrelated to promotion of this unmodified R2 runtime with KNOWN selected and must not be hidden or imported.

No frozen packets/source/goal were edited, and no build, GPU experiment, lease, STOP, Docker action or production change was performed by this review. A local git readback during review found HEAD `cf28e2d4fee455eb72ddc2093a7b59a4c4d3ba2f` with the goal document modified by root; that in-progress document was not changed here.
