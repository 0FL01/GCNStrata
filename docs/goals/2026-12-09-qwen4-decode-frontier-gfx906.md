# Qwen4 gfx906 decode frontier — 200+ tokens/s

Status: active implementation and hardware research. Started 2026-12-09.

## Owner execution reset — ship native decode, stop infrastructure churn (2026-12-11 15:19 UTC+3)

**Solve the 200+ t/s single-stream decode goal. Stop turning qualification and compatibility infrastructure into a separate research project. The deliverable is a faster working text-first production engine, not more profiles, campaign owners, bindings, seals, receipts, or reports.**

R17 already established useful Coeff16 and Front32 component gains and QSA-output state, prefill and actual 350K capacity. The latest QSA decode job 094 failed before measurement because a diagnostic environment variable was inherited. Fix the clean launch environment once and execute the missing measurement; do not rebuild unchanged candidates, repeat successful tests, or invent another coordination layer for this. Reuse existing evidence. If a candidate or its harness stalls, use the simpler already successful Phase/G16 text target as the incremental release path rather than letting it block all progress.

Select the fastest currently viable native text runtime using unchanged real AgentOps task outcomes, own-state correctness, actual warm prefix reuse and measured TTCR. Legacy vision, alternate drafter compatibility, old numerical parity and obsolete release matrices are explicitly not release blockers. Evaluate prefill costs in the real workload rather than requiring arbitrary historical profile parity. Use the existing AgentOps harness and a minimal direct installed smoke/continuation check; preserve meaningful evidence without expanding the test framework. Publish and deploy the first qualified improvement now, then continue.

Immediately reprofile complete decode windows from the new baseline. Put engineering effort into the largest measured costs: dense/mixer, routed expert execution, verifier dataflow and useful speculative acceptance. Pursue substantial architectural and native-arithmetic gains, not endless isolated small changes. Run independent useful component work in parallel on separate GPUs where feasible. The agent chooses the implementation and scheduling strategy.

Consolidate the new text-first execution path and remove obsolete compatibility code, duplicate wrappers and inactive experimental infrastructure rather than adding more knobs. Archive significant negative evidence and preserve live inputs. Keep the 80 GiB host-state opportunity secondary to the decode objective. Do not start new report-only or CPU-preparation-only cycles; when hardware is available, obtain hardware results. Each research cycle must advance implementation, measured performance, or actual deployment. Continue until the real 200 t/s objective is achieved.

## Owner directive — clean-slate text-first production (2026-12-11, supersedes compatibility constraints)

**The owner explicitly withdraws backward compatibility as a design or promotion requirement. Build a new, lean AgentOps production runtime, not another compatibility layer around the historical engine. The primary goal remains at least 200 generated t/s single-stream on correctly completed real AgentOps tasks; improve actual TTCR and prefill as well.**

Stop spending research cycles rescuing obsolete MMQ numerical semantics, old profiles, fixed32 vision compatibility, modality bank rebinds, and Resident Dual/host-one work whose only purpose is maintaining that compatibility. Vision and the legacy MTP1207 alternate are not required in the new text-first production; keep a drafter only if it earns its place by measured performance and quality. Old CLI/config/state formats, historical release recipes and compatibility-specific tests need not survive. Remove superseded paths, knobs, adapters and redundant qualification wrappers from the maintained new runtime rather than adding more flags around them. Do not preserve old arithmetic as an oracle or an obligatory fallback. Retain meaningful historical measurements and source history; an independently archived old release need not be supported by the new runtime.

Finish the useful already-running R17 measurements and reuse their results. Prioritize a real full-model text-only release from the proven W4A4 Phase/G16 arithmetic and profitable Coeff16, QSA-output and Front32 results. Select on measured complete-model and real task outcomes, not on preservation of legacy behavior. Do not block a useful text release on an image smoke test or an obsolete compatibility matrix. A cold-prefill regression is a tradeoff to evaluate against actual warm AgentOps TTCR and prefill cost, not by itself a veto inherited from an old profile.

Keep only the functional requirements of the new product: real task correctness, its own deterministic numerical/state semantics, coherent speculative commit/rollback, working long-context (350K) continuation, and the repaired production prefix reuse. Cold benchmark measurements remain separate from warm production measurements. The owner permits necessary downtime, architectural rewrites, removal of obsolete features, and direct integration/deployment of qualified gains. No extra compatibility approval or report-only milestone is needed.

After selecting the first improved text release, reprofile complete decode windows immediately. Attack the largest remaining dense/mixer, routed-expert, verifier and drafter costs using native Vega20 arithmetic and more efficient dataflow; parallelize independent experiments. Host RAM up to 80 GiB may be used where it demonstrably reduces actual AgentOps work, but RAM parking is not a substitute for the single-stream decode goal. Keep the worktree and experiment set focused; retire negative branches and redundant infrastructure when their useful evidence is retained. Do not delete active experiment inputs or irreplaceable evidence during cleanup.

This directive takes precedence over all earlier requirements to preserve vision, old drafter alternates, legacy compatibility, or historical arithmetic and their associated promotion gates. The implementation strategy belongs to the executing agent. Deliver measured improvements in production, then continue toward 200 t/s.

## P0 production prefix-cache repair and R17 continuation — 2026-12-11

The production e12 arithmetic source and ELF are unchanged. Serving has been
migrated from the inherited cold `--prompt-cache 0` to an explicit production
profile: **six checkpoints, periodic interval 16384, native root default 2048,
and zero host conversation-parking budget**. The clean selected config is
`126a3c6ef576835c3968434f589e2ce8fd6747b7966cb38f3979432fb410b761`;
Compose is `ab8a7d554d2170cc1610e603fe4f6c1a60314f38951bbc13f7f61900dd7fd85b`.
The new MTP1207 alternate is independently cache-enabled. All historical cold
profiles, existing candidate ELFs and cold receipts remain unchanged.

[Independent actual OpenCode evidence](../../bench/qwen4_decode/receipts/20261211-production-prefix-cache-opencode-independent.json)
contains nine real OpenCode 2.5.1 tool turns, growing from 43,510 to 58,173
rendered tokens. HTTP `cached_tokens`, renderer IDs, native summaries and
read/reused work agree. The run read 50,436 fresh tokens and reused 402,481;
its first cold prefill took 15.4121 seconds and the eight warm prefills took
8.1212 seconds together. Native decode was 8,540 tokens / 79.5188 seconds
(**107.396 t/s**). The stream-usage artifact passes the unchanged independent
28-case oracle. This is one actual OpenCode task with extra public source
context, not the full unchanged eight-task promotion suite or a matched
cold-versus-warm TTCR comparison. The separate controlled HTTP tool sequence
grew from 47,537 to 77,102 tokens and reused the committed live frontier.

HTTP lifecycle checks pass a long decode STOP followed by an identical own
384-token result, A/B/A isolation with parking disabled, and a full backend
unload/load reset. The actual MTP1207 switch retains `--prompt-cache 6` and
reuses 47,562 tokens on its second long tool turn. The clean installed DFlash
profile has a completed long-prefix regression gate; its initial replay
canonicalized JSON object key order and is explicitly a separate input
variation, retained without rewriting its receipt.

**Exact-wire gate completed.** [Installed serving proof](../../bench/qwen4_decode/receipts/20261211-production-prefix-cache-installed.json)
replays the original UTF-8 bodies and reproduces all input-ID hashes at
43,510 / 44,120 / 44,726 tokens. The two continuations reuse 43,506 / 44,116
and read 614 / 610 tokens, with 1,092.8 / 1,072.3 ms prefill. These are the
compatible preceding turn checkpoints: replay-generated assistant text can
differ from the original captured replies, so the next frozen request must
restore its compatible checkpoint. No incompatible live state is forced.
The clean native observer supplies completed summaries; absent direct live-LCP
and selected-source traces remain explicitly null.

**Fresh warm reference completed.** [Unchanged official AgentOps](../../bench/qwen4_decode/receipts/20261211-production-warm-agentops-baseline.json)
passes both four-task rounds: 8/8, 21,026 generated tokens / 181.8669 s native
decode = **115.612022 t/s**, total successful **TTCR 420.781434 s**. The 56
requests comprise eight cold task starts and 48 warm turns, reading 19,280
fresh tokens and reusing 142,398. Cold-start prefill totals 10.9041 s; warm
prefill totals 29.4127 s. These task shapes remain unchanged and are distinct
from the separate actual long-context OpenCode task above.

Both rounds and own replay begin with a guarded native unload/load reset.
The 28-request own replay passes exact committed application text, usage and
stable token-work counters. Its raw MISMATCH is preserved for 19 valid adaptive
draft-only differences. A post-round reporting KeyError is retained separately;
the scoped continuation verified immutable successful rounds and executed only
the missing replay. Neither measured live round was repeated. The pinned
loopback relay/capture transport overhead is included in HTTP and TTCR.

The installed control plane now rejects all twelve retained cold production
configs before a start/rollback can stop the selected service. Its source is
[the cache preflight change](https://github.com/0FL01/strata-mi50-lain/commit/153fd3c81ecaeec4c9a9aa63b1276ad2fbf42ce3);
the exact installed controller hash is
`9ec799d3eb30d47a33be2e38ab6373bdb2e99889a27b964ac81955107fcbd213`.
New native launcher configurations also distinguish `production` from explicit
`cold-benchmark` cache semantics; see [the deployment gate](../PREFIX_CACHE_QUALIFICATION.md).

**Native cache6 qualification completed.** [Own state and filled-capacity proof](../../bench/qwen4_decode/receipts/20261211-production-prefix-cache-native.json)
binds the actual installed serving configuration to closed R17 jobs 097/098.
T1, real DFlash2, a fresh-process replay and forced B8 rejection cover the
actual tool prefixes, complete own live append, an edited tail with compatible
periodic fallback, and recovery after decode/prefill STOP. Independent review
checks 41 recorded rows, 38 complete 30-layer GDN inventories and 44 equal-frontier
own-output/committed-state comparisons. The edited tail first differs at token
41462 and correctly restores checkpoint 16384; incompatible state is never forced.
The diagnostic full-state observer adds material wall time, so these rows are
state evidence, not clean task-performance measurements.

Actual filled-capacity execution reads 349000 tokens and generates 16. Its next
349016-token prompt reuses 349015 and reads one; warm prefill is 1.6 ms, or 2.0 ms
in the independent fresh-process replay. Both produce the same own output IDs,
retain all experts, use no host parking and exit zero. Capacity output and
prefill-boundary replay are checked; full recurrent-state equality is established
by the separate state gate rather than claimed for this capacity run.

**R17 first window closed.** The first owner window closed with all nine
jobs at exit zero and restored the exact cache6 production selection. Coeff16
071/072, Front32 081/082 and QSA state/performance 091/092 completed without
rebuilding the ready candidate ELFs. A subsequent coordinator-only BadFD failure
occurred after fresh-target 001 and before any candidate work; its failed control
receipt and successful recovery remain retained. Its successor uses independently
tested read-only observation of the live worker's lease; actual native children
still validate their inherited descriptors. The owner-confirmed text-first
continuation omits fixed32 vision as a release gate while retaining own state,
350K capacity, unchanged task quality, warm prefix reuse and own replay. R17
keeps original cold scientific identities separate from cache-enabled operational
selection and recovery, and never relabels its older cache4/parking gate as cache6.
The [closed first-window receipt](../../bench/qwen4_decode/receipts/20261211-r17-first-window.json)
recomputes component medians from retained ratios and checks 31 QSA raw-file pins.
Coeff16 complete-operator candidate/control ratios are 0.946203 at actual T2,
0.962661 at cyclic T3 replay, and 0.993549 at actual T512 with synthetic common
combine. Front32 layer0 actual T2/T3 ratios are 0.641252 / 0.602212; its T512
ratio 0.794627 uses the explicitly retained layer10 routing/activation proxy.
These are component costs, not qualified full-model speedups. QSA's same-ELF
cold 64K prefill ratio is 0.997869 and its own state gate passes. The remaining
native measurements and the HTTP qualification outcome are recorded below.

### R17 closes: native QSA evidence retained; Phase text release takes priority

[Closed capacity, decode and HTTP evidence](../../bench/qwen4_decode/receipts/20261211-r17-qsa-capacity-decode-closed.json)
preserves the unchanged `b7f7b435` candidate ELF and all successful prior jobs.
Actual job 093 reads 349000 tokens and generates 16 in each arm. The same-ELF
Phase-only control takes 147276.2 ms prefill and 891.7 ms decode; Phase plus
QSA-output takes 146744.3 ms and 957.5 ms. Both retain all experts with zero
streamed experts. This short capacity execution does not establish task
throughput or quality.

The repaired job 094 completes the original 28-request clean corpus. Phase-only
generates 11083 tokens in 94443.9 ms: **117.350088 t/s**. QSA-output generates
11484 in 99742.8 ms: **115.136130 t/s**. Their 16 equal-generated-work requests
each produce 5901 tokens, at 118.389612 and 118.737411 t/s respectively, only
**+0.294%** for QSA without a significance claim. The complete corpus provides
no QSA decode gain over Phase. These are cold native replays, with no live task
TTCR claim. The earlier 094 refusal was a classifier defect: the functional
`STRATA_DFLASH2_QWEN_PROFILE=mixed` selector was mistaken for a diagnostic
control. The repair retained the actual environment, arguments and precision.

Job 096 starts a healthy candidate container but its first trusted HTTP client
ends with `ConnectionResetError: [Errno 104] Connection reset by peer` before a
round result or native DONE record. The missing `run.json` is the subsequent
reporting symptom. Its result remains **FAIL_INFRASTRUCTURE**, not a task-quality
negative or a successful quality run. No QSA own HTTP replay, warm state,
warm capacity or warm AgentOps qualification followed. The owner drains and
closes with lease exit zero, restoring exact e12 cache6 healthy, loaded and
idle. All failed control/transport evidence and original raw receipts remain.

Following the owner execution reset, QSA continuation stops here. The direct
text-release choice is the already-built R13 Phase source `96d59d26`, ELF
`53630831`, whose [separate qualification](../../bench/qwen4_decode/receipts/w4a4-phase-r13-qualification.json)
contains own state/rollback, actual 349000+16, 8/8 live tasks and own replay.
R17/091 uses QSA arithmetic even in its T1 reference and cannot qualify
Phase-only state. R13's cache4/parking state gate and cold task measurements
also do not prove the new production policy: fresh Phase cache6 warm
qualification is the remaining release work. No unchanged candidate rebuild
or repeated successful R17 component/native measurement is needed.

The single-stream **at least 200 t/s** goal remains open; no historical
cold-only TTCR is presented as warm production performance.

### Phase cache6: actual long OpenCode task and retained window failures

[The installed long-context observation](../../bench/qwen4_decode/receipts/20261211-phase-cache6-long-opencode.json)
uses the unchanged Phase source `96d59d26`, ELF `53630831`, with production
config `4277441e`: six checkpoints, interval 16384, native root default 2048
and no host parking. Actual OpenCode 2.5.1 completes the stream-usage task with
the canonical initial runner and public tests present. The generated `app.py`
passes all 28 unchanged external oracle cases in the pinned CPU sandbox;
the other initial files, client controls and attached context remain unchanged.

The 13 main requests grow from 43,495 to 61,648 rendered tokens. All 12 warm
continuations preserve the previous input prefix, and native reuse equals the
entire preceding committed frontier on every turn. Input IDs, HTTP usage,
`cached_tokens` and native read/reuse counters agree. The main task reads 52,504
fresh tokens and reuses 652,905. Cold prefill takes **15.8492 s**; the 12 warm
prefills total **10.7363 s**. Native decode produces 10,595 tokens in
117.3292 s: **90.3015 t/s**. A separate auxiliary title request reads 39,081
tokens and generates 73; its different system prompt shares only 11 input
tokens with the main request, so the subsequent cold main start is correct.
The checkpoint source is inferred from the exact reused frontier length;
this clean run does not directly log checkpoint-source or full-state equality.

The actual client takes **178.694 s**, including the title request and local
tools. This is one completed task with extra source context. The earlier P0
sample lacked the canonical runner/public-test fixture, and its time is not a
matched TTCR control. No comparative speed gain, full eight-task promotion,
own warm-state/capacity gate or own output replay is claimed by this observation.
Fresh matched warm qualification remains required; the 200 t/s goal is open.

Both helper failures remain explicit. Attempt v1 fails readiness before client
admission because of the container/host trace-ownership boundary. Attempt v2
completes the client and external oracle but records `FAIL_WINDOW_CLEANUP`.
The separate manual closure verifies the original proxy is gone, its port is
closed, the original native PID/birth is retained, the service is loaded/idle
and both original locks remain held. The task was not rerun, and neither failed
helper receipt is relabeled as an automatic clean close.

The independent CPU reproduction also explains R17/096's first-request reset:
the loopback Docker proxy opens a new host connection to container:8080 that
matches the maintenance OUTPUT rejection. Container-local HTTP and a relay on
another container port work; the failed route increments the exact reject
counter. All five maintenance rules remain in place. Maintained commit
`4a6991fe` changes only warm qualification transport to an owned raw TCP relay
on container:18080, verifies actual port bindings and requires host HTTP 401
before `READY`. The CPU cause proof and source fix do not substitute for its
next actual native qualification window.

## Current execution priority — native arithmetic implementation (owner, 2026-12-10)

CPU continuation on 2026-12-11: [Coeff16 runtime integration](../../bench/qwen4_decode/QWEN4_COEFF16_RUNTIME.md)
adds an explicit `g16-g32pp-coeff16` profile with compact resident/cache extents,
transactional finite-RNE coefficient conversion, full reachable GU/Down
dispatch and a distinct immutable numerical identity. Generic defaults and
ready R17 candidate artifacts are unchanged. CPU proofs cover rounding,
overflow-before-publication, layout budgets and old/new dispatch; HIP build,
hardware and full own-quality qualification wait for a useful measured
R17/071–072 complete-operator outcome. The 2.25 GiB payload reduction is a
storage calculation, not a measured memory-admission or throughput claim.

Finish the already-running campaign, retain its result, and use the qualified
e12/MICRO4 production as the old-arithmetic baseline. Do not start another
optimization campaign whose purpose is to preserve historical MMQ arithmetic.
**The primary implementation track is now Vega20-native numerical execution,
for both decode and prefill.** Start implementation immediately; preparation
and independent component work can overlap the current campaign.

Choose the fastest useful arithmetic first, then make that arithmetic
deterministic. Treat the legacy reduction order, intermediate FP32 bits,
quantized representation and old-target token IDs as reference observations,
not design constraints. The owner explicitly accepts arithmetic divergence:
numerical differences alone are not a rejection criterion. There is no
mandatory 0.5% tensor-error ceiling. The decision is measured AgentOps task
quality and actual completion time, together with useful prefill/decode speed.

Build the new native path around the existing RECON, not another report-only
cycle: start with affine W4A8 using packed DOT8 planes on the actual Q4_K GU
layers (8..31), and compare direct native DOT4 with precomputed group sums.
Develop packed W8A8 for other expert formats and FP16 DOT2/FP32 accumulation
for HC in parallel. The existing moe-w8a8 and hc-dot2 worktrees are useful
implementation tracks. Use calibrated W4A4, residual/outlier handling,
changed reduction trees, local expert sums and reduced-precision exchanges
where they improve complete execution. Select the most profitable representation
by real device evidence; DOT8 is a priority candidate, not an already-measured
winner. Reuse the prepared native roof patch and actual-weight CPU evidence
in the existing private RECON directory. Measure narrow T1/T2/T3 and bulk
prefill, not just large synthetic tiles. Delegate independent implementation
and GPU component jobs across all available ranks.

Integrate each useful native arithmetic slice into the working engine and
qualify it as a new explicit numerical profile. Its own deterministic target,
state and speculative semantics must be coherent; it does not have to
reproduce the old MMQ output. Judge quality on unchanged real AgentOps tasks
and held-out work, not numerical parity alone. When task quality is retained
and measured end-to-end execution improves, commit, push and deploy the
qualified slice; reprofile from that new baseline. No separate owner approval
is needed for accepted numerical divergence. Do not hold all improvements
until a complete rewrite is finished. Keep the existing >=200 t/s single-stream
objective, 350K functionality, supported MTP1207 and independent multilingual
work. The previous prefill results remain a baseline; native arithmetic
changes may improve prefill as well as decode.

This direction supersedes older exact-arithmetic restrictions and historical
optimization priorities below, without rewriting the meaning of retained
receipts or abandoning already completed functional qualifications.

## Qualified production checkpoint — 2026-12-10

The selected release is now source `e12e899feb9d40353267c149f2876946aa184e56`,
ELF `ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2`,
config `860168c06d5ca213d7853bf7291dfe827617c5cd00117364eead536f5f75b37a`:
adaptive DFlash2, Q8 shape policy and minimum-two-row MICRO4, original target
head, PP4, context350000 and all10240 experts resident. Fresh live AgentOps
passes8/8 tasks at **117.226996t/s** versus104.021808t/s, with the same task
trajectories and final artifacts; total TTCR falls512.906→478.499s.
Fresh HTTP replay is114.175896t/s. The installed exact frozen28 replay is
**113.596027t/s** (12993 generated/90331 fresh tokens;114379ms decode),
0.994921×the fresh HTTP result, above the predeclared0.95 installation gate.
All28 installed requests report no expert streaming or reasoning recovery.

The installed release also delivers **MTP1207 as a separate supported alternate
profile** on this exact e12 ELF: five runtime files totaling621788070B,
provenance manifest and two profile copies. Fresh same-ELF actual-T1/state/STOP,
350K capacity and exact28 native gates precede installation; native clean TG
is98.541408t/s. The alternate has spec4/PW0, no MICROPIPE and no DFlash. Its
seven container-visible runtime/manifest/profile hashes and all eight installed
files were verified by the rollout. Active DFlash does not load MTP; there is
no live AgentOps claim for the alternate and no forced-reject claim for its
state gate. Multilingual Fix v3.2 remains prepared but rejected for selection
after its retained live/semantic failures; the original target head stays active.

Final qualification/manifest/promotion SHA256 is
`a83eb7deb58cdbac1136af710a6e7695c5dc69aa7847e24a0bc7a3dea847fd7b`;
selected compose SHA256 is
`d9d8f38b4155354573af4e0ca7bd4ac9b28be4965927c028284e59365cb388bd`.
The owner rollout exits0/PASS. Installed renderer/input witness, authenticated
loaded/idle readback, original canonical application/usage/finish/work and the
functional vision fixture pass. Raw harness `MISMATCH` is retained: only the
predeclared draft counters differ from the original MTP4 reference. Independent
review reproduces the comparator and verifies49 retained metadata/raw files,
plus the current selected container/config/mount/health binding. It uses the
rollout's actual large-payload byte proofs, without a second performance run or
large-weight rehash. [Production closure](../../bench/qwen4_decode/receipts/20261210-micro-min2-mtp1207-production.json)
pins the evidence and exact limits. **The>=200t/s goal remains open.**

## Goal and acceptance

Reach **at least 200 pooled generated tokens/s, single stream, on actual
AgentOps tasks** with the current Qwen4-35B-A3B UD-Q4_K_M abliterated target on
four gfx906 cards with 16 GiB each. Parallel-request aggregate throughput and
selected synthetic prompts do not satisfy this goal. Measure live task TTCR,
frozen exact request replay and prefill, retaining explicit task failures.

The outcome must include the working binary, actual production deployment,
implementation and reproducible evidence in `main`, and maintained task quality,
capacity, residency, tokenizer identity and operational functionality. New
quantization and arithmetic are explicitly authorized. Retained prefill
results are the baseline for the native arithmetic path, not a restriction
against improving prefill.

## Execution contract

The user explicitly authorizes production downtime, architecture changes and
direct integration of qualified improvements into `main` and production.
Operate autonomously in long cycles:

**Profile → hypothesis → executable prototype/benchmark → measure → analyze →
implement → E2E → commit/push main → production → profile again.**

Continue from qualified DFlash2/Q8/MICRO4 production. After closing the
already-running experiment, prioritize native arithmetic implementation as
specified above; architecture and scheduling work should support that path.
The plan is a navigation aid and may change with measurements. Research includes code and execution, not only reports.
After failures, establish the mechanism and revise the hypothesis; do not repeat
rejected variants without new evidence. Reprofile substantial improvements and
use the deployed result as the new baseline. Use the independent `general` agent
to review important hypotheses, implementation and interpretation, and delegate
parallel RECON when it shortens the critical path. Continue architectural research
toward the actual throughput goal. Preserve significant evidence and remove only
owned, exhausted temporary artifacts.

Keep isolated worktrees and the installed guard/lease/identity/recovery contract.
Do not interfere with an existing owner. Prior authorization covers this goal's
necessary lifecycle operations; a stale selection binding is not permission to
bypass its check. CPU models and donor measurements are not hardware evidence on
this target. A declared arithmetic change is qualified against its own
deterministic numerical contract and real task quality, not old-target bitwise
equality. Retain the old exact checks only for unchanged arithmetic.

## Starting identities and evidence

- Main at task start: `fcfd761b1b748d15010076f3e80b7a41cb4f2e66` (newer than
  supplied `e3d5227fe864721c9f42b04a38cafb75163a3cc9`). The newer main fixes
  deterministic AgentOps tool feedback and fresh selected references.
- Qualified HC source: `6a9d326bc2dbf5e52d28d6a436cabd4428495e70`.
- Production ELF SHA256:
  `f78908ac11dcafd5f9c3579fc3f30bcd973df15c9ff0fda8a90dafd7d3dedc8d`.
- Production config SHA256:
  `24a11209df5557c685870457b2e017285ca03f15214db528f15b02f22b765276`.
- PP4 split10/20/30; spec4; pipeline-windows0; INT8 KV; context350000;
  all10240 experts resident; HC SMALL+weights-only HPA. Production PP64K ~2824.
- Supplied qualified frozen AgentOps replay:28 requests,12993 generated tokens,
  7888/15315 accepted/offered,184946.9 ms decode, **70.2525968264 t/s**.
  Context678–6701, acceptance51.51%. Pooled rate is total actual generated
  tokens divided by total native decode time.
- Anchor proxy5105 rounds,2.545 output tokens/round,36.229 ms/round is an
  offline estimate. Replace with counted runtime windows and depth distribution.
  The200 target requires5 emitted tokens/25ms or4/20ms. Perfect spec4 acceptance
  at the old estimated latency cannot close the goal.
- Historical closure and private original replay are retained under the supplied
  nc-lab paths. New private raw inputs, traces and lifecycle receipts belong in
  `qwen4-decode-frontier-private-20261209`; publish compact evidence without
  credentials, private request content or access routing.
- Harness v4 now has a fresh qualified HC live/replay reference. Preserve the
  old frozen28 request corpus, but do not relabel old live TTCR as harness v4.

## Current plan and discriminators

### P0: measured round and hardware critical path

Run the actual production ELF on actual AgentOps input IDs and the exact replay.
First collect low-perturbation `STRATA_DECODE_TIMING`, `STRATA_SPLIT_TIMING` and
`STRATA_SPEC_DEPTH`, then diagnostic `STRATA_VERIFY_PROFILE` and clean-path GPU
trace. Attribute draft, verifier by owner/operator, GDN/QSA, HC, routed/shared
experts, head, commit/rollback, host launches, P2P and waits. Record actual T1/T2/
T4/T8 routes, accepted depth, unique expert reuse, resources and device timelines.
Write and execute kernel/chain benchmarks. Keep diagnostic timing separate from
clean end-to-end performance and quantify their relationship.

Known profiler caveat: `prof_on_` disables several GDN/shared/fused fast paths.
The existing commit timer's process-static event pair is not an adequate
per-device PP4 timing oracle; inspect or fix ownership before interpreting it.

### P1: Qwen4 DFlash2 and speculative architecture

Port the donor at `webzone/strata-gfx906@57471502fcea7db6c958c67e86915ee92ab50b7d`
and the checkpoint `RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`.
Actual header:395.16M BF16 parameters, hidden2048,5 layers,Q16/KV2/D128,block8,
window2048,selector rank256/top16. Required block-input taps20/24/28/32/36
belong to GPU2/3. These are the donor's HC-mixed inputs, not residual means or
an additional normalization of those inputs. The existing width2560 Qwen3.8
implementation cannot be enabled unchanged. Confirm target/drafter tensor and
tokenizer compatibility, quantized selector/head, tap lifetime/transport and
commit-only context. Obtain actual AgentOps acceptance/latency early. Explore
depth/window/placement and a stronger speculative design when measurements
support it. Donor137.6–138.5 t/s uses another checkpoint/quantization/hardware.

### P2/P3: verifier architecture and narrow execution

Historical exact EP2×PP2, EP4 and selective TP findings remain baseline evidence.
New native paths may change expert representations and replace the old top-k
reduction with deterministic rank-local sums or other faster reductions.
The retained ordered-gather experiment (4194304 exact comparisons; naive
regrouping changed908879 words) is an arithmetic diagnostic, not a prohibition
on that mechanism. Measure whole-window latency and task quality. Do not
resume the unchanged negative exact EP/TP dataflows.

Measure narrow K-quant MMVQ/DP4A, persistent layouts, activation quant reuse,
grouped experts, fused GDN, QSA, HC and whole-window graph execution. Prior
prefill4096 failures do not reject T1–T8. Adapt distributed head only after
checking actual Qwen4 geometry/quant format. Do not spend the main budget on
small kernel gains while a dominant architecture bottleneck remains.

Donor pins: `mxxm-t/mx-llama.cpp@557a6068f4c5c8fb0ba9982d2a912eeeb2dcaa08`,
`sixvolts/llamacpp-gfx906-furnace@9e48825174260fe90190fbfeb80db46e024bcfe9`,
and llama.cpp PR33695. Retained native-planar fixtures and compressed layouts
are reproducible component inputs, not decode-speedup evidence.

### P4: overlap and parallel speculative windows

Revisit retained decode-arch/TP/specv6/wide-verifier/penalty-aware goals and
amude experiments for mechanism reuse: PW2/MTP, provisional context, zero-lag
drafter/verifier overlap, early taps and independent drafter placement. Qwen3.8/
Inkling observations do not establish Qwen4 results. Count wasted speculative
work and verify STOP/reset, rollback and canonical committed state.

## Journal

### Initial source and operational reconciliation

Created a separate worktree from current main. Independent DFlash2 implementation,
verifier executable RECON and `general` review are active. Read-only host check
found the earlier final-combined harness-v4 qualification still holding the GPU
lease; production selection remained qualified HC, while its service was absent
during the candidate window. This goal does not interrupt that owner. Prepare
profiling and implementation, then re-read the actual selection and recovery
binding before acquiring hardware. No speedup or deployment is claimed here.

### Initial executable implementation checkpoint

The fresh harness-v4 HC replay repeats12993 generated tokens and7888/15315
accepted/offered in184945.3ms (70.253204596 t/s); prefill reads90331 tokens in
62310.3ms (1449.6961 t/s), with zero reused tokens. All28 CPU-rendered input ID
hashes and the installed renderer identity match its qualified witness.

The first DFlash2 port includes actual width2048/Q16:KV2 geometry, HC-mixed
block-input taps, theta10000000, actual Q5_K embeddings and Q8_0 target head.
Q4/Q8/BF16 drafter artifacts are separate. A reference follow-up adds per-query
sliding masks and an FP32 KV ring; the fast arm retains its documented FP16
approximations. CPU mapping, packing, metadata and6360368 window/head mapping
comparisons pass; device forward and acceptance remain unmeasured.

Actual verifier MoE capture now has instance-specific filenames for PW parity,
and retains original slot weights, shared/gate/output and token rows. Its host
writer/parser tests pass. A native AgentOps driver drains both DONE/summary and
the later depth-report boundary, avoiding attribution of one request's trailing
diagnostics to the next. Ten combined host tests pass. Device graph compatibility
and measured clean/diagnostic deltas remain next gates.

The prior owner completed its own window and recovered HC. This goal's first
guarded GPU packet is being staged. Source archive transfer timeout was an
operator transport failure, not a model or runtime failure; no partial archive
is admitted for execution.


Local publication access note: before publishing, read `git-access.private.md` in the existing local private evidence directory referenced above. Operational access details stay outside Git.

## P0 measured checkpoint — selected production changed independently

The initial HC-bound lease refused before stopping production because another
completed qualification cycle promoted the final combined profile. Readback
verified source `f7b51137a13adf3c8f0203f83111ac3c10702c7b`, ELF
`6df697afc1c65b1b0c7571a091406ed54aaed4178d87f750b0dbd7a09b5f8b67`,
config `15a0bee466c432b5c4f197cea8e90a3a56fc0cb60bd2427170934c55c2a0d364`
and compose `39d11062723cc402a71d5db90bd3c32999065312d0298236b8b2add8403c0d1b`.
The installed qualification status is PASS, context is 350000, KV INT8, and
all 10240 experts remain resident. The changed controls are MTP prefill pipe2
and cooperative QSA prefill. This goal did not perform that promotion.

A new isolated lease binds the actual selected release, preserving the prior
lock, idle, owned-process cleanup and same-selection recovery checks. Its SHA
is `0f8182446e2cba031d8dd6380d694fe06911681edb14ad7e86bebf07d2b7f88e`.
All 28 requests were rendered again with the actual selected config and have
identical token IDs and renderer identity to the HC witness. General also
independently compared the unchanged HC-rendered corpus to the final v4 input
witness: all request and token-ID hashes match.

The complete native timing replay emitted 12993 tokens, accepted 7888 of 15315
proposals, and spent 185309.7 ms decoding: **70.115056 t/s**. It read 90331
prompt tokens in 60662.9 ms (1489.064980 t/s). These are native cold replay
diagnostics; they do not replace HTTP TTCR or live task qualification.

The actual counter is **5133 windows**, with **2.531268 emitted tokens/window**
and **36.101636 ms/window**. Weighted components are verifier 31.989256 ms,
commit/emit 0.849293 ms and draft 3.257643 ms. The original 5105 proxy equals
the number of noninitial T4 windows here; the counter also includes 28 initial
T1 windows. Raw accepted counts precede stop/cap truncation, so N minus accepted
is not a valid general estimator of executed windows. At unchanged latency,
even four emitted tokens/window would be only about 110.80 t/s.

The short matched corpus (28 requests, caps at 128, 2556 emitted tokens) records
36817.0 ms clean and 36822.1 ms with timing observers, a 0.014% duration change.
All output IDs, finish reasons and speculative counters match. The separate
verifier-event profile is still being collected; its initial rows increase
verifier time from roughly 32 to 37 ms. Initial operator data places routed
experts near one fifth of the instrumented verifier, with substantial dense,
HC, shared-expert and head work. Consequently EP-only expert sharding is not
assumed to be the main acceleration; clean-path SDK tracing and selective
dense parallelism now have higher priority.

Private campaign evidence resides in this goal's `selected-final-p0` directory
on amude; the initial rejected binding is preserved separately. The first
combined source snapshot `2a745735` is staged with 1075 per-file hashes for
HIP compilation after the clean/diagnostic comparison. DFlash2 reference and
fast acceptance screens, actual T1/T2/T4/T8 MoE captures, and the EP hardware
probe are the next executable gates.


## Owner addition — Dec-7 MTP refresh and multilingual Q8_0 head (2026-12-09)

Two additional deliverables are required inside this decode goal. Execute them
in parallel with the architecture frontier; the MTP refresh is an early
decode baseline improvement, the head correction is a Quality of Life task.
Do not reopen the prefill project or replace the abliterated trunk with a
different model. Local inspected paths, exact offsets and bounded sample
hashes are in `dec7-mtp-multilingual-weight-recon.private.md` in the existing
local private evidence directory. Keep that operational note outside Git.

### MTP-1207: replace only the obsolete drafter tensors

Qwen updated MTP on Dec 7, official commit
https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d .
Read the upstream comparison and implementation context:
- https://www.reddit.com/r/LocalLLaMA/comments/1yfsvs7/qwen435ba3b_mtp_update_beforeafter/
- https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/MTP/README.md
- https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/MTP/graft_mtp.py
- https://github.com/Niko1221/Strata/issues/8749

Unsloth reports per-position acceptance .87/.49/.16 -> .85/.68/.54,
mean emitted length2.51->3.07 and built-in TG192.1->220.8 on B200.
Reddit draft-depth sweeps and Strata issue measurements are different
hardware/quantization, not expected gains on our AgentOps corpus.

Use HTTP Range to retrieve just the updated native MTP tensor payloads:
https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf

Verified header: data_start11006560; all30 blk.40 tensors match current
shard1 shapes/types, contiguous bytes=22180463712-22774349919 inclusive,
593886208 B (17 Q5_K,11 F32,2 BF16). Bounded samples of attn_q, expert down
and nextn.enorm differ from the old local shard. Validate all actual tensor
descriptors and payload hashes, verify HTTP206/Content-Range/extent; do not
download the entire model or use a stock whole-file SHA check as if it were
the abliterated target. Reuse unchanged token IDs/embeddings/trunk/PLE.

Build a new native blk40 MTP runtime using the actual production derivation
and donor `terminal/tools/qwen4_mtp_rt.py --experts native` where compatible.
The live engine reads a separate --mtp runtime, not blk.40 in the original
GGUF. Change the actual loaded dense.bin/experts.bin/runtime identity;
updating only the unused original shard is not completion. Preserve the
draft vocabulary contract. The user's Fedora IQ3_S multilingual v2 model
has Q4_K MTP and is a reference, not a byte-compatible Q5_K MTP donor.

Measure old/new MTP on the same target and existing AgentOps corpus,
accepted-depth distribution, actual emitted tokens/window, full round
latency, TG/TTCR. Explore draft depth/spec and min-p adaptively, including
the updated longer acceptance tail; distinguish proposal count from
Strata's anchor-inclusive window size. MTP-only changes must preserve
target output/state correctness; draft counters are expected to change.
Integrate the winning native MTP weights/profile as the baseline for
further decode research, alongside DFlash2 where it is useful.

### Multilingual QoL: replace output.weight with a corrected Q8_0 head

Use LPFchan's output-head-only fix, not a global Hanzi token ban:
https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA/tree/b34eb577a3a488f593a992c8f7a2f82cbf940a67
Pinned Global v3.2, rank=alpha=37, scale1, A[37,2048], B[248320,37].
It conditions foreign-script suppression on the active language, with
v3.1 Cyrillic improvements and v3.2 Traditional Chinese correction. Legitimate
Chinese/Japanese, intentional quoted Unicode, technical terms and code must
remain possible. Publisher reports strong leakage reduction; verify locally.

A directly transplantable Q8_0 v2.0 merged head exists at
https://huggingface.co/Josyhf/Qwen4-35B-A3B-Multilingual-Fix-v2.0-GGUF/resolve/c972af108be6198d1a14dd780ff7b114a78e2aff/Qwen4-35B-A3B-Multilingual-Fix-v2.0-Q4_K_M.gguf
Verified HTTP206 header: output.weight shape[2048,248320], type8,
bytes=11006240-551350559 inclusive, 540344320 B. This is v2.0 rank29,
not current v3.2. The Fedora reference also contains a different Q8_0 head.
Check exact tokenizer row identity and merge provenance before transplanting
any premerged head. No need to fetch the donor's other weights.

Prefer current v3.2 if directly reproducible: HTTP Range the original BF16
lm_head.weight only from
https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/model-00032-of-00033.safetensors
(actual verified BF16 range bytes=59192-1017177911, shape[248320,2048]),
and the pinned LPFchan peft/adapter_model.safetensors A and B payloads
(bytes=222-151773 and 151774-18527453, respectively). Merge W'=W+BA in
FP32, then quantize once with the pinned compatible GGML Q8_0 quantizer.
Alternatively use a verified ready-merged compatible Q8_0 donor; v2.0 is a
known fallback. Avoid applying a second delta or requantizing the IQ3_S trunk.
Record the actual chosen adapter version and head identity.

Current target output.weight is Q8_0 [2048,248320], exactly540344320 B.
Replace only this tensor in a versioned target/derived artifact or native
head binding. Preserve every non-target tensor, metadata/tokenizer/row
mapping and weight identity. Actual derived trunk40 and native head must
load the corrected bytes; refresh dependent MTP shortlist, DFlash2 head
bindings/pack as necessary. Do not assume a separate drafter inherits a
patched head automatically.

Qualify MTP-only independently from the head change. The multilingual
correction intentionally changes target logits and may change generated
tokens: do not require old head's exact output trajectory for that change.
Establish the corrected target's own reference, verify speculative
execution against it, run live AgentOps and focused Russian/other non-Chinese
prose leakage tests (unwanted Hanzi/mixed-script rate, intentional Unicode,
English/code/tool JSON and legitimate Chinese controls). Demonstrate actual
QoL improvement without material decode/TTCR or task-quality regression.
Deliver both weight updates into the selected production profile, with
reproducible tensor-range/packing tools, version/hash evidence and code/docs
in main. Keep the primary >=200 t/s AgentOps decode target unchanged.


## First actual decode frontier checkpoint — adaptive DFlash2

The integrated Qwen4 port compiled as source `2a745735`, ELF `ea30e773`.
On all 28 frozen actual AgentOps inputs, adaptive `STRATA_DFLASH2_T=0`
with spec8 capacity emits all 12993 baseline token IDs exactly, including
every finish reason and generated count. Pooled native decode is **88.4841 t/s**
(146840.0 ms), compared with **70.1151 t/s** (185309.7 ms) for selected-final
MTP4. This is a candidate result; target-state, lifecycle, live AgentOps and
HTTP TTCR qualification remain open. No production promotion is claimed.

Actual windows fall from 5133 to 4437, emitted tokens/window rise from 2.5313
to 2.9283, and mean verifier time falls from 31.9893 to 28.8477 ms. Draft
time is 3.3785 ms/window, including context work. Native replay prefill is
90331/59610.4 ms = 1515.36 t/s, versus 1489.06 t/s in the P0 baseline arm;
the candidate removes MTP prefill, so this is a profile effect. TTCR is pending.

Fixed T8 is rejected for deployment: despite 3.5012 emitted tokens/window,
its 49.9426 ms verifier yields only 64.4710 t/s. The mixed drafter's two-input
screen costs about 2.97 ms/ask, versus about 20.5 ms for BF16 reference, with
similar accepted depths. BF16 and mixed screen output IDs equal baseline.
PW2 MTP with incompatible prefill controls explicitly removed yields 53.08
versus matched MTP4 59.10 t/s on two short actual inputs; this does not justify
enabling PW2. The first PW2 admission refusal is retained separately.

Actual T1/T2/T4/T8 routing was captured on eight layers. The hardware EP
prototype passes original-slot and canonical FP32 output comparison for all
16 tested layer/width/rank cases (layers0/32, four widths, EP2/EP4), but every
measured complete chain is slower than its single-device reference. For
example, layer32 T8 is 441 us reference versus 609 us EP2 and 468 us EP4
(striped). The earlier weight-only placement model is therefore insufficient.
Next architecture work must eliminate per-layer host scheduling and measure
the actual communication/compute phases; distributed dense/HC execution is
more consequential than expert-only speedup at the observed P0 attribution.

An opt-in HC experiment preserves the admitted BF16 row arithmetic while
splitting T5..T8 into stream-ordered chunks of at most four rows. It retains
other precision/dispatch paths and remains default off. Its geometry-aware
benchmark compares all outputs, repeated graph replay and sync reuse; HIP
build and device gates are queued. This is a dispatch hypothesis, not a gain.

The next cycle qualifies adaptive DFlash2, verifies actual taps against an
independent mathematical oracle, compares the isolated Dec-7 MTP refresh,
and implements a verifier with parallel dense/HC/expert execution. The
**200 t/s goal remains open**. Compact source-bound evidence is in
[the first checkpoint receipt](../../bench/qwen4_decode/receipts/20261209-p0-dflash2.json).


## Owner direction — verifier-first decode architecture (2026-12-10)

Keep the >=200 t/s AgentOps goal, the MTP1207 and multilingual deliverables,
and the existing autonomous execution contract. Reprioritize the main
research budget now: verifier cost and actual concurrent GPU execution,
not more marginal drafter-precision/depth tuning. Close and integrate
already-useful candidates without making the frontier wait on them.
The following is evidence and a hypothesis map, not a fixed sequence.

Fresh independent review: local `verifier-critical-path-recon-20261210.private.md`
in the existing private evidence directory contains source-bound artifact
references and reproducible calculations. Read it and the latest actual
receipts; do not re-run the already answered component questions merely
because this direction is new.

**Measured diagnosis.** Adaptive DFlash2 gives88.48 t/s (clean repeat88.45),
2.928 emitted tokens/window,33.094ms total,28.848ms verifier. FixedT8 gives
3.501 emitted/window but49.943ms verifier and64.47 t/s. MTP1207 adaptive
full28 reaches85.34 t/s. Corrected DFlash2 state/rollback and capacity
checks passed; finish its existing qualification and use useful deployed
gains as the next baseline. At current adaptive acceptance,150/200 t/s
require verifier about15.28/10.40ms (1.89x/2.77x), allowing the measured
draft+commit cost. These are budgeting targets, not a predicted speedup.

The fixedT8 SDK trace with shared-stream fork disabled shows essentially
serial GPU kernels: 2141.674ms wall,2008.625ms union,2008.678ms summed
kernels, aggregate active device-time23.45% of four-device wall capacity.
Outside-kernel time only6.2%. This diagnostic is not clean occupancy.
Grouped kernel-time shares: Q8_0 MMVQ27.13%, routed MoE25.67%, HC16.53%.
These three dominate. Do not frame the problem as just host launch gaps,
PCIe payload bandwidth or a slow drafter. Revalidate attribution under
the actual chosen decode widths and clean dispatch.

**Priority A — fast narrow verifier kernels.**
Exploit real reuse, not just more GPU copies of the old slow kernels.
Actual T1/T2/T4/T8 MoE captures (32 per width, eight layers) give mean
unique expert counts8/12.94/21.03/33.31. At T8 there are64 routed entries
but only33.31 distinct experts: potential1.92x weight/decode reuse within
a window. In `src/kernels/cuda/iq_kernels.cu` the observed scalar native
GU/down kernels call row_dot for each entry. Generalize or replace the
existing multi-column paths for actual Qwen4 K2048/FF512 and Q4_K,
IQ4_XS,Q5_K,Q6_K. Compare register-level reused compressed weights,
small-N grouped MMVQ/MMQ, activation quant reuse and persistent native
layouts. Price the complete route/GU/SwiGLU/down/combine chain at
T1/2/3/4/5/6/7/8, weighting by measured runtime distribution; inspect
actual dispatch, not theoretical occupancy or prefill proxy. Preserve
the original numerical reduction where required.

Q8_0 wave MMVQ R1 is the largest single traced signature. It already
reuses a loaded weight across token columns, so target the remaining
activation loads, row/lane tiling, dot/reduction cost, cache and LDS
pressure. Source24ec0fb has now passed720 cases/114130944 comparisons:
use actual matrix/width-specific R1/R2/R4+LDS results, not one blanket
flag. Some T4 configurations regress; T8 R4+LDS has promising cases.
Confirm ambiguous baseline timings and integrate selected wins. Consider
persistent planar layout, Q8 grouped projections and quantization reuse;
compare actual LM head and GDN/QSA/shared projection shapes. HC T8
gr_down_staged uses64KiB LDS; investigate smaller-footprint exact
low-rank kernels, split/staged row tiles, and selective projection
parallelism, including the already-tested HC chunk4 path.

**Priority B — genuinely concurrent target dataflow.**
Make several GPUs do useful work at the same time within a window.
Treat existing PP4 as a memory placement, not an execution requirement.
EP2/EP4 host-scheduled single-layer prototypes lost to local despite
exact ordered gathers. The newest dense graph transport matrix already
localized a concrete failure: peer_async produces missing remote
quarters, whereas explicit device wordcopy and captured DMA each pass
all four owners, T1/2/4/8, eight epochs,23731200 compared words per
transport. Use these working alternatives and measure whole-chain
latency, synchronization and actual overlap; stop revisiting the
known-failed transport unchanged.

Prefer persistent parallel per-rank graphs with device-side coordination,
native resident weight shards, minimal exchange and head-local state.
Investigate EP2 x PP2 and EP4 with selective output-row TP for
Q8 projections/HC and LM head, GDN/QSA partitioning where it reduces
dependencies. Avoid forcing a gather at every operator if a local
partition can flow into the next consumer. Consider a hybrid
prefill/decode execution over the same physical weights. Evaluate
placement by full-window latency and capacity, not isolated GEMV or
EP speedup. The actual tensor inventory suggests substantial room:
nominal active weight payload3.19GB at T1, extrapolated unique5.18GB
at T8, versus measured verifier24.75ms/49.94ms respectively. This is
a payload lower-bound model, not measured HBM utilization. Use actual
per-rank bytes and graph timelines to price the new architecture.

**Priority C — speculation co-design, after reducing verifier cost.**
The actual tap acceptance diagnostic64 anchors yields mean output
proxy3.02 mixed Q4/Q8 head versus3.06 native Q8/BF16, with asks
2.97/3.33/20.36ms. Top32/64 adds no accepted-prefix improvement
in that sample; most first failures already have gold in top16.
Do not burn the main budget on higher precision or selector width
without a new mechanism. Do not assume five accepted tokens as a
prerequisite for200; make3–4 outputs/window cheap first. Reprice the
depth policy once W(T) changes, especially T4/T8, and revisit true
drafter/verifier overlap. The new MTP1207 PW2 short matched screen
is70.96 versus69.98 PW0, not yet a strong speedup. Preserve both
drafter options, compare using real AgentOps rather than isolated
acceptance, and continue larger speculative architecture changes if
the measured opportunity supports them.

**Execution vector.** Run the promising narrow-kernel and persistent
parallel-verifier work concurrently. Bind hypotheses to absolute
milliseconds saved in a measured window and to expected effect at
actual emitted length; prioritize experiments capable of moving the
verifier from~29ms toward15ms, then10ms. Land verified intermediate
improvements and reprofile rather than accumulating a large speculative
patch stack. Work aggressively; move off a disproven mechanism promptly.
The150 milestone is a useful diagnostic waypoint, not the closure target.
Keep200 t/s single-stream AgentOps as the final goal; preserve the
independently required weight/head updates and actual production delivery.


## R1 measured checkpoint: native qualification and verifier discriminators

Source `19975338cd660091da0692dea1958decd026831e`, ELF
`c9caf6060a7f989694c100561c19214bc50f03a930a7e762dd57f0a6578a884f`,
adaptive mixed-Q4 DFlash2 config
`21028ee75b60fce91eeb124e13787288a95076be575335da14555b951daecc0c`
repeats the full 28-request native AgentOps replay at **88.4471 t/s**:
12993 actual generated tokens / 146901.3 ms. All emitted IDs, prompt/read/
reuse counts and finishes match the frozen reference. Prefill is
90331 / 59628.1 ms = 1514.9066 t/s. This remains below the 200 t/s goal.

The actual four-owner committed-state and rollback gate passes. It includes
forced rejection (64 emitted tokens, zero accepted of 441 offered), cold/
append/park-remount paths, decode/prefill STOP and subsequent reset, and the
profile's explicit disk-session refusals. Two earlier harness attempts are
retained: prompt-cache disable suppressed the observer; then mismatched
checkpoint scheduling changed prefill FP32 history. Matching the checkpoint
geometry resolves that confound without changing engine arithmetic.
Clean PP64K is 3029.4/3039.6 t/s versus 2987.4/2980.9 for the selected
reference. The 349000-token capacity gate retains all 10240 resident experts
and exact output, but its short decode takes1038.3ms versus838.3ms reference.
Do not extrapolate the short-context AgentOps speed to maximum context.

A completed SDK trace now has an explicit clean-dispatch bridge. Disabling
the shared-stream fork adds2.36% duration on the matched128-token request;
SDK instrumentation adds21.31% over that bridge. All128 IDs, work, finish
and speculative counts match both clean arms. After first emission,
2141.674ms wall contains2008.625ms union of GPU kernel intervals and
2008.678ms summed kernels across four GPUs: execution is essentially
serial. These are diagnostic intervals, not clean adaptive occupancy or
measured HBM traffic. Q8 MMVQ, routed experts and HC are the main targets.

The captured PeerAsync transport defect is reproduced: owner rows are
correct, remote quarters stay zero, and the owner graph contains no memcpy
nodes. Captured ordinary D2D copies and explicit device wordcopy each pass
23731200 words across all four owners, eight changing epochs andT1/2/4/8.
The chosen DMA fix is source `00243f77aaf1f45e28e8b8c30ce296186015663b`.
Full-engine emitted IDs now match. FixedT4 has identical159/288 acceptance
and98 windows in the two arms; warmed verifier falls31.92 to31.21ms/window,
but first-request decode grows by1289.8ms. This is not a deployment winner.
Persistent expert-rank window graphs are a new mechanism to investigate;
the previous host-scheduled EP single-layer negatives still stand.

The explicit Q8 R1/R2/R4, global/LDS component API passes720 actual-weight
cases and114130944 fullword comparisons, including graph replay, padding
and inactive rows. Timed wins depend on full matrix geometry and width.
The original runtime dispatch remains unchanged at this checkpoint; a
measured, opt-in policy and full-engine verification are next.
Grouped routed K-quant work targets repeated decoding of the same expert
weight across routed tokens while preserving the original reduction.

MTP1207 adaptive-depth full replay is exact at85.3420 t/s, below DFlash2.
Its PW2 screen improves69.9769 to70.9588 t/s, but total wall grows0.94%
and prefill grows7.60%; no useful E2E gain is established. Actual-tap DFlash2
precision and top32/64 candidate studies show no large accepted-prefix
gain. Untrained own-prefix second passes double ask time (about2.98 to
5.95ms) with zero or negative net accepted tokens, so they are parked.
The budget now prioritizes narrow kernels and concurrent target execution.

All33 R1 jobs have closed and the selected f7b5113 production identity was
restored with healthy/loaded/idle and authenticated/unauthenticated checks.
Adaptive DFlash2 HTTP/live qualification and promotion are separate gates;
the first HTTP attempt failed during candidate startup before any task.
Its failure and successful production recovery are retained. No live TTCR
or production gain is claimed by this native checkpoint. All53 Python
decode-harness tests pass after the diagnostic-source integration.

The [R1 receipt](../../bench/qwen4_decode/receipts/20261209-r1-native.json)
binds metrics, input hashes, gate receipts and the distinct source/ELF
identities. Raw prompts, tap vectors, traces and ownership logs remain in
the private evidence directories. The goal remains open.


## DFlash199 live qualification: primary AgentOps gain and deployment correction

The actual live workload now has two complete serial repetitions, four tasks
each. Both arms generate30504 tokens with the same application trajectories
and final artifacts. DFlash199 produces **90.9666 t/s** (335331.9ms decode)
versus selected f7 **70.4134 t/s** (433212.8ms), a **29.19%** pooled TG gain.
Total live TTCR is556.8178s versus685.8234s, **18.81% shorter**. Live prefill
is1525.7505 versus1499.7715t/s on175212 fresh tokens. The primary metric is
these actual live generated tokens; it is not concurrent aggregate throughput.

The separate frozen28 replay is exact for all target work, canonical outputs,
usage and finishes:12993 tokens/146136.0ms = **88.9103t/s**, versus70.1940t/s
for the fresh f7 reference. Prefill is1524.4015t/s. Raw harness status remains
MISMATCH because changing MTP to DFlash changes offered/accepted counters;
the explicit predeclared drafter policy compares every target-work property
and retains raw observations. The live8+exact-target replay wrapper reports
PASS and restores the exact selected f7 release, healthy/loaded/idle, lease0.

HTTP startup failures v3/v4 identified a concrete packaging error: mixed
profile derives both Q8_0 and BF16 companions from its Q4_0 path. Native
qualification mounted the entire artifact directory; the initial HTTP
packet bound only Q4_0. All three original generated-file hashes match,
and an actual CPU native GGUF loader reproduces the old failure and maps
all243 tensors with the complete three-file closure. The successful v5
uses the same source199/ELFc9/config21028 and native state qualification.

Production attempt v1 loaded the qualified engine and completed replay,
then failed when the host reader encountered root-owned private outputs.
The immutable owner automatically restored f7. The correction runs replay
and vision writers with the host UID/GID; the unchanged qualified writer's
atomic0600 replacement and nested0700 outputs pass a CPU roundtrip in the
actual selected container. Installed target-work/finish comparison is
also executed against retained real records before retry. This HTTP
checkpoint does not yet claim successful production promotion.

The [live receipt](../../bench/qwen4_decode/receipts/20261209-dflash199-http.json)
records both metrics, TTCR, original evidence hashes and all three drafter
artifact pins. The goal remains open below200t/s. Next hardware work is
the measured Q8 policy, actual HC whole-chain row tiling, grouped K-quant
reuse and device-coordinated40-layer EP windows. A fresh research lease
must bind the actually selected post-promotion release.


## Owner direction — parallel GPU experimentation (2026-12-10)

Optimize research throughput as aggressively as model throughput. A single
four-GPU host is not a reason to serialize independent component tests.
The current campaign worker starts one subprocess and blocks in
current.wait(); the Q8 component launcher also runs its layer cases
sequentially on device0. This is a scheduling limitation, not a hardware
requirement.

Within an owned research campaign, use independent GPU workers and
schedule jobs by their actual device-set/resource requirements. Run
single-device Q8, K-quant, HC, drafter and other component experiments
concurrently on distinct physical GPUs; shard independent fixture/shape
matrices across the cards. Use disjoint pairs for suitable two-device
experiments. Do not expose or allocate four devices to every independent
one-device benchmark by default. Keep ready jobs running rather than
leaving three GPUs idle while one benchmark completes. The campaign-wide
lease can coordinate the pool; it does not require serial execution of
the pool's jobs.

Reserve all four GPUs for experiments that actually require them
(full-model PP4, EP4/distributed verifier, AgentOps qualification).
Separate functional/component screening from decisive timing: compare
matched arms on the same physical device, account for shared PCIe/host
and thermal contention, and confirm ambiguous or deployment-critical
performance measurements in a clean window. Do not multiply GPU time
or count aggregate test throughput as single-stream model TG.

Adapt existing launchers to device-set scheduling and minimize needless
service restart/model reload cycles. Measure campaign wall time and
per-device utilization before/after; deliver evidence of real concurrent
component execution, not just concurrent CPU builds. Choose the simplest
working implementation and keep the decode200, MTP1207, multilingual and
production deliverables moving. No new hardware is required for this work.


## DFlash199 installed production: new qualified baseline

Promotion v2b completes with source19975338, ELFc9caf606, unchanged
config21028ee7 and installed composeabf53644. The release contains the
original Q4_0, Q8_0 and BF16 drafter files as a read-only closure. The
selected service retains PP4 split10/20/30, adaptive spec capacity8, PW0,
350000-token INT8 KV, all 10240 resident experts and prefill pipe512.

The installed frozen 28-request replay emits 12993 tokens in 146063.2ms:
**88.9546t/s**, or 26.73% above its matched f7 replay. Fresh-token prefill
is1516.4452t/s on 90331 tokens. All 28 application results and usage records
match; the explicit drafter policy checks canonical output and finish.
Raw harness MISMATCH is retained: A8597/O10942 are observations, not equality
requirements. This is an installed replay confirmation; the preceding live
AgentOps and TTCR result remains the separately recorded primary measure.

The functional red-image request passes, followed by an exact selected
ELF/config/compose/artifact readback and the same container healthy, loaded
and idle. The installed qualification and rollout receipt have identical
SHA7019a6f6. V1's output-ownership failure and verified rollback remain
retained; v2b uses the CPU-qualified host UID/GID for private evidence.

The [production receipt](../../bench/qwen4_decode/receipts/20261209-dflash199-production.json)
binds the full source, ELF, config, compose and owner-plan hashes to actual
installed replay, vision and final-state evidence. This release is the new
research baseline. The 200t/s goal remains open; the prior native state,
PP64K and capacity qualifications keep their original scope and caveats.

### R2: measured Q8 widths and full native AgentOps gain

The selected source199 DFlash production baseline is qualified at90.9666t/s
actual live and88.9546t/s installed frozen replay. The next candidate retains
that target/drafter/spec8 profile and changes only `STRATA_Q4_Q8_POLICY=1`.

- Same-ELF fixed-T4 screen:256 identical IDs, A159/O288 and98 actual windows;
  verifier36.9671→31.2606ms/window and TG63.3930→73.5738t/s.
- The first20 measured T1/2/4/8 rules gave93.6851t/s on all28 frozen native
  requests. Actual all-width component timing then admitted24 additional
  T3/5/6/7 rules, preserving all20 original selections.
- Published source64fd156 /ELFa87abb1 /configdccea036 gives **100.970853t/s**:
 12993 actual emitted tokens in128680.7ms, all IDs/input-work/finishes exact.
 This is1.14159× source199's88.4471t/s native replay. PP1512.7628t/s versus
 1514.9066t/s (about−0.14%). A8472/O10495 remains observed, not relabeled exact.

[Native receipt](../../bench/qwen4_decode/receipts/20261209-r2-q8-native.json)
pins both full replay stages and the selected native comparator.
[All-width operator evidence](../../bench/qwen4_decode/receipts/q8-policy-allwidth-component.json)
retains720 cases/114130944 exact words and all44 timing choices. Neither
component ratios nor this native result close the200t/s actual-live goal.
New-source state/STOP/reuse, PP64K/capacity, live TTCR and deployment proceed
under a separately declared spec8→spec8 kernel transition; the old MTP4→DF8
admission is retained unchanged.

### R2 closed: Q8 native state, capacity and measured GPU budget

Source64fd156 /ELFa87abb1 passes the explicit DFlash8 kernel-transition
state suite, including real proposals,63 forced B8 rejection windows, hot
target checkpoint/continuation, STOP and reset. The asynchronous STOP frontiers
differ (9 vs10 tokens); common and own-control prefixes are exact, without
claiming state equality across different frontiers. All15 applicable target
comparisons were independently recomputed.

- Paired PP64K pooled3035.3107 vs3038.7588t/s (ratio0.998865).
- Context349000+16: exact IDs/full input work, PP2423.5118 vs2423.0895t/s.
- Every arm retains context350000, INT8 KV and10240 resident experts.
- All30 queued R2 jobs finished successfully. The lease exited0 and restored
  the selected source199 healthy, loaded and idle before the new HTTP window.

Fresh source64 SDK profiling has an exact work bridge across clean, SH0 and
SH0+SDK:128 identical IDs, A82/O135,46 actual windows (initial T1 +45 T4).
TG durations1885.6/1924.8/2510.7ms quantify SH0 and SDK perturbations. In the
45-window interval after first emission, GPU union1418.094ms essentially equals
kernel sum1418.095ms: the four GPUs remain sequential for decode.
Diagnostic per-window GPU budgets are routed GU/down7.5142ms, target Q8 dense/
shared/head5.8705ms, fused HC4.6893ms, named drafter3.0880ms, QSA1.9111ms,
BF16 projections1.7634ms, GDN1.6361ms and GDN commit0.4417ms. The Q8 target
head is separated by actual grid/call count:1.0250ms/window.

These are diagnostic durations, not clean latency or HBM/occupancy counters.
The EP component reference14.578ms differs from the actual routed7.514ms
budget; its5.77ms saving cannot be directly projected onto the engine. Native
EP qualification will decide its real effect. Full shapes, raw SDK and clock
mapping remain private evidence; the public receipt preserves hashes and scope.

[Q8 qualification and profiling receipt](../../bench/qwen4_decode/receipts/20261209-r2-q8-profile-and-qualification.json)
records the strict work bridge and native gates. HTTP64/live TTCR and installed
release gates continue; the actual-live200t/s goal remains open.

### Source64:104.02t/s on live AgentOps, exact replay gate passed

The complete owned HTTP window passes the separately declared DFlash8 Q8
kernel transition. Across8 successful live tasks it emits30504 tokens in
293246.2ms: **104.021808t/s**, versus90.966592t/s selected199 (+14.3517%).
Application trajectories, final artifacts and token work match. Aggregate
live TTCR512.906315s versus556.817800s (ratio0.921139).

All28 frozen requests preserve target outputs/work/usage/finishes. Replay emits
12993 tokens in127578.1ms:101.843498t/s, versus88.910330t/s selected199.
Replay PP1526.771876t/s; actual live PP1528.124460t/s. Observed replay A8538/
O10700 differs from the earlier proposal counts; raw `MISMATCH` is retained
and is not relabelled. The explicit target-work comparison passes.

The HTTP lease exited0 and restored selected199 healthy/loaded/idle. The first
source64 production packet was refused at CPU admission, before service
mutation, because its published-source evidence used an incompatible schema.
A fresh fetch/remote-main/ancestor proof and a separate V2 packet fix that
evidence mismatch without changing the deployment owner or performance gates.

[Actual live and replay receipt](../../bench/qwen4_decode/receipts/20261209-q8-64-http.json)
records counts, timings, task results, raw-status scope and hashes. Installed
source64 qualification continues; the200t/s goal remains open.

### Source64 installed: qualified production and new R3 baseline

Source64fd156 /ELFa87abb1 /configdccea036 is actually installed and qualified
in the distinct `gfx906-qwen4-decode-q8-64fd1568-20261209-v2` release. Its
installed28-request replay generates12993 tokens in128110.4ms:
**101.420337t/s**, PP1517.905304t/s, exact target work and finishes. The actual
live qualification remains104.021808t/s with30504 generated tokens and
512.906315s aggregate TTCR. The raw installed A8483/O10515 and `MISMATCH`
proposal-counter status remain recorded, with explicit target equality.

The red224 vision probe passes. Final configured/launched/actual ELF and
config agree; service is healthy, loaded and idle at qualification completion.
Context350000, INT8 KV and all10240 experts remain. Qualification SHA42814738
and Compose SHAdd64e982 bind the actual installed release. V1's CPU evidence
schema failure is retained; V2 passes the unchanged owner193 contract.

[Installed release receipt](../../bench/qwen4_decode/receipts/20261210-q8-64-production.json)
is the new baseline. R3 uses a fresh guarded lease with these actual pins;
EP4, combined HC and measured-cost candidates still need hardware/E2E results.

Profiling scope refinement: the earlier45-window interval starts after target
T1 emission and still includes initial DFlash prefix reconstruction. Excluding
the first DFlash window leaves44 T4 windows, GPU sum1369.1677ms and observed
interval1496.2253ms. HtoD copies fall from83.72 decimal MB across
the45-window interval to5.12 decimal MB. The reported context45.95ms/45 must
not be interpreted as a recurring1ms append cost. The large verifier budgets
remain; this refinement avoids overstating a context-overlap opportunity.
[Warm-round addendum](../../bench/qwen4_decode/receipts/20261210-q8-warm-rounds.json)
keeps the original diagnostic evidence and timing perturbation caveats.

### R3: measured HC gain and the first EP epoch failure

Combined HC sourcef584c70/ELFb039855 preserves all256 fixedT8 output IDs,
work and A177/O574. Same-ELF clean pooled TG54.3975→56.3988t/s (+3.679%).
The full adaptive28 replay preserves12993 target IDs/work/finishes and
reaches102.614121t/s (126620.0ms), +1.6275% versus the qualified native64
reference. PP is1514.8964t/s. This is a native result, not a new live baseline.
State/rollback/hot/STOP/reset gates pass, including63 forcedB8 rejections;
the9-versus10-token STOP frontiers do not establish state equality. PP64K,
capacity and actual live/production gates remain separate.

EP sourcec7165ab/ELF247346d passes copied foreign-weight byte proofs and all
T1/T4 owner captures, with2243MiB still free onGPU3, but fails its firstT4
epoch with device-wait error1. It drains to emptyKFD; no EP engine speedup
is established. The old component gain is retained with its distinct scope.
Source review identifies a possible queue cycle: the current owner's peer
graph waits for a future stage before that owner's graph is submitted.
Retained actual gfx906 queue tests support this mechanism; priority/queue-limit
tuning is not a proven fix. The revised implementation uses three foreign
peer graphs for each ten-layer owner stage and drains before advancing:
16launches/window, still zero host scheduling per layer, unchanged timeout
and canonical top-k contribution order. Hardware proof remains pending.

[R3 checkpoint evidence](../../bench/qwen4_decode/receipts/20261210-r3-hc-native-ep-epoch.json)
keeps the failure, successful HC data and qualification boundaries. The
selected104.021808t/s actual-live source64 remains the production baseline;
the200t/s objective remains open. Default-off measured per-width DFlash cost
is published with exact default-behavior CPU proof, awaiting device tests.

### Causal prompt lookup: executable CPU discriminator, parked

The new causal lookup probe scores all28 actual inputs and12993 frozen target
outputs. Proposals use only prompt and already emitted tokens, selecting the
latest fully known seven-token continuation of the longest suffix among
4/8/12/16/24/32. Future labels only score proposals. Independent brute-force
checking passes10000 prefixes. A minimum8-token match covers11.36% of eligible
positions and emits3.897 tokens per lookup window in the lookup-plus-T1 CPU
schedule; minimum12 covers5.44% with4.638 tokens/window. Minimum4 covers26.89%
but yields3.219. These anchors differ from DFlash, so neither a combined
acceptance rate nor hardware TG follows. The path is parked as a primary
architecture: limited long-match coverage does not justify diverting GPU work
from EP and dense dataflow. [Probe and source-bound evidence](../../bench/qwen4_decode/receipts/20261210-causal-prompt-lookup.json).

### HC native qualification complete; actual-live gate remains open

Sourcef584c70/ELFb039855 passes the complete native state/performance/capacity
suite. PP64K pooled3032.4385→3033.6668t/s (+0.0405%);349K prefill143880.2→
143901.3ms is unchanged within this comparison. The349K sixteen-token decode
regresses968.1→1000.8ms and remains explicit. Context350000, INT8 KV and all
10240 resident experts are preserved. Full actual28 replay stays102.614121t/s
with12993 exact IDs/work, +1.6275% against the selected64 native reference.
The matched-frontier state/rollback/hot/STOP checks are distinct from clean
performance runs, which carry no state-observer claim. [Native qualification](../../bench/qwen4_decode/receipts/20261210-hc-native-qualification.json)
records actual counts, raw evidence hashes and independent review. Actual
live TTCR and installed qualification are still required before selecting HC.

### R3: stage-local EP4 is exact but negative on actual decode screens

Source525e28b fixes the first-epoch failure by launching peer graphs only for
the current ten-layer owner stage. Same-ELF off/on gates preserve all256 output
IDs and request work. FixedT4 preservesA159/O288, fixedT8A177/O574.

- T4:3450.4→3500.1ms pooled decode,74.1943→73.1408t/s (−1.42%).
  The warm second request also regresses1568.7→1588.0ms.
- T8:4710.1→4925.9ms,54.3513→51.9702t/s (−4.38%).
- Adaptive:3604.0→3663.6ms,71.0322→69.8766t/s (−1.63%).
  Actual proposal counts change129/154→139/178; target IDs/work stay exact.

All four expert-bank activations and post-process empty-KFD checks pass. These
are two-prompt diagnostic screens, not the primary full AgentOps metric. No
EP4 live, state/capacity qualification or production promotion follows a
negative screen. The earlier component gain used a local scatter baseline
that differs from the engine and did not transfer to this architecture.

[Exact screen receipt](../../bench/qwen4_decode/receipts/20261210-ep-stage-screens.json)
retains raw hashes, cold/warm timings and all three scopes. The next EP
hypothesis is adjacent two-rank participation, reducing three foreign returns
and joins per layer to one while retaining canonical top-k slot reduction.
Selected production remains source64/Q8 at104.021808t/s actual AgentOps.

### R3 closure: width-specific cost does not improve full AgentOps

The new cost policy's same-ELF two-prompt screen gains2.727%, but the full
actual28 replay is neutral:12993 exact IDs/90331 read tokens,128687.4ms decode,
100.965596t/s versus source64's100.970853t/s (ratio0.99994794). PP1511.46175t/s
versus1512.76278. Actual noninitial widths T1..8 are
[7,1162,1630,821,77,265,151,268],4381 windows; A8625/O11300.
The policy changes allocation without reducing total decode time.

[Full cost evidence](../../bench/qwen4_decode/receipts/20261210-width-cost-full.json)
retains exact width/sample counts and the positive short screen separately.
The feature remains default-off; state/capacity/live qualification and
promotion are not pursued for this unchanged neutral candidate. Repricing
can be revisited after a materially different verifier cost curve.

R3 submitted33 jobs,31 returned0, two research failures were retained, and
no job timed out. The guard exited0 and restored source64/Q8 healthy, loaded,
and idle. [Recovery receipt](../../bench/qwen4_decode/receipts/20261210-r3-closure.json)
pins the closed job ledger. Selected actual-live remains104.021808t/s.
HC's1.627% full-native gain still needs live TTCR/installation qualification.

R4 has a fresh selected64 lease. Execute independent EP2 and local Kquant
screens from coherent source df37199, then full/native gates only for actual
winners. Selective TP moves from a promising uncached component to the real
verifier; its cached-output device-consumer failure is preserved.


### R4 reconciliation: adjacent EP2 parked; Kquant native gates pass

Retained source df37199a / ELF dc7d97a5 completed the R4 campaign. Adjacent
EP2 preserves the 256 fixed-screen output IDs, input work and speculative
counts, but T4 decode grows 3455.5 to 3693.9 ms (74.0848 to 69.3034 t/s,
-6.45%), and T8 grows 4715.1 to 5481.0 ms (54.2937 to 46.7068 t/s,
-13.97%). This architecture is parked together with stage-local EP4.
Another EP attempt needs a materially different full-target dataflow.

Local Kquant reuse improves the same-ELF T4 screen from 3468.2 to 3381.5 ms
(+2.56% TG). All 28 native AgentOps requests preserve 12993 output IDs,
work and finishes: 127046.9 ms / **102.269319 t/s**, +1.286% against the
historical qualified source64 native replay. PP is 1515.9642 t/s.
State/rollback, hot append/remount, STOP/reset and 63 forced B8 rejection
windows pass. The asynchronous STOP frontiers are 9 and 10 tokens: only
matched-frontier and own-control equality is asserted. PP64K pools
3034.0179 versus 3034.1092 t/s; capacity349000+16 preserves output IDs,
INT8 KV, context350000 and all10240 resident experts. Capacity decode is
973.0 versus972.4 ms. Actual live TTCR and installed qualification remain
open; this native result does not replace selected104.021808 t/s live.

GDN tree parent-state GPU oracles pass both native arithmetic paths, each
with36 cases,204 nodes and134234112 compared words across changing A-B-A
payloads. The initial executable-permission failure is retained. QSA tree
and full runtime integration remain unfinished at this checkpoint.
Capture T3 failed during export with too many open files; bounded T5/T6/T7
capture jobs succeeded, and no successful T3 export is inferred.

R4 drains15 jobs:13 successful,2 retained failures,0 timeouts. Its worker
and unchanged lease exit normally and restore exact selected64 production,
healthy, loaded and idle. The retrospective closure binds every original
job/start/result/log hash. Empty KFD is evidence from the completed job and
recovery boundary, not a claim about the subsequently running service.
Selective TP source a6fe5e1 was staged but not built or GPU-qualified.
[R4 reconciliation receipt](../../bench/qwen4_decode/receipts/20261210-r4-reconciled.json).

### R5 execution direction

Resume from the actual source64 deployment, with isolated concurrent work
on a device-set campaign scheduler, selective TP hardware qualification,
QSA/tree runtime closure and the required MTP1207/multilingual v3.2 weights.
Use disjoint GPUs for independent component oracles; reserve all four only
for full target runs. Continue toward the measured 10-15 ms verifier budget
and >=200 t/s actual single-stream AgentOps; small native gains remain
intermediate candidates until live and production gates close.


### R5: concurrent device-set campaigns and selective TP screen

The campaign worker now launches independent native jobs on disjoint physical
GPU sets and retains exclusive admission for full-model jobs and daemon-owned
Docker descendants. Immutable launch pins, inherited owner locks, PID/start
identity, bounded cleanup and shared resource labels remain enforced.

Four actual QSA parent-state component jobs pass concurrently on GPUs0..3.
Matched serial jobs pass too: the worker-boundary wall span falls from
110.102146 to 31.676586 seconds
(3.476x campaign speedup). The observer records
four GPUs simultaneously busy and a CPU preparation job overlaps them.
Per-job contention is visible; this is R&D throughput, not model decode TPS.
[Concurrent hardware receipt](../../bench/qwen4_decode/receipts/20261210-r5-parallel-campaign.json).

Selective TP source a6fe5e1 / ELF0a94579c passes exact output/work/acceptance
on the two real diagnostic requests, but is slower. FixedT4:3461.0 to5568.2ms,
73.9671 to45.9754t/s; warm second request1567.6 to1686.6ms. FixedT8:
4731.7 to5824.6ms,54.1032 to43.9515t/s; warm second2412.5 to2448.4ms.
The first request includes graph setup, while both warm comparisons still
regress. Keep this implementation default-off; no full/live qualification or
promotion follows. New MoE tensor distribution uses channel partitioning,
canonical local top-k combine and compact final-vector returns, rather than
repeating the previous EP/large-Q8 exchange.
[Selective TP negative receipt](../../bench/qwen4_decode/receipts/20261210-selective-tp-native-negative.json).

QSA component success does not close tree runtime integration. Review found
an initial actual-T1 commit could read tree-only buffers before initialization;
a captured active gate and inactive/active transition oracle are required.
ABI-changing tree state requires a coherent full engine build. Selected
production remains source64/Q8; the R5 maintenance lease is still open here.


### R5: tree QSA parent-state and canonical commit hardware closure (2026-12-10)

- Isolated runtime prototype `6e20b3916231534e0fb57c71cf37461c8fd1d4ed` completes the missing QSA ancestor path: native rounded indexer keys, unchanged block scores/top-k and INT8 attention, per-node quantized KV, 24 spare pages per QSA pool and branch page-table metadata. The 350K canonical prefix is shared and immutable until the selected path is committed. GDN/PLE and retained residual/tap planes are canonicalized in ancestor order before the native linear commit replay.
- `bench/qwen4_decode/receipts/20261210-tree-qsa-r5.json`: all four gfx906 cards PASS the native parent-path oracle for widths 1–8, bases 0/1/2/3/2045/2048/349992 and 350000-cell capacity. Coverage is 168 same-address A-B-A graph frames plus 56 eager frames, 1008 total node oracles, exact codes/scales/attention and every selected ancestor path. Independent four-card shards ran concurrently; matched serial runs used the identical binary/cases/cards and produced identical native log hashes. Measured worker elapsed time improved 3.4758×. This is R&D scheduling speed, not inference throughput.
- Review found a real initial-T1 hazard: a shared captured commit graph could publish unstaged tree KV. The prototype now copies an explicit active epoch flag into that graph and checks it before reading any tree-only input. The updated four-card oracle PASS includes inactive poisoned keep=99/path=-1 → active selected path → reset inactive. Commit error status is copied after the commit graph and synchronized before acceptance.
- Host discriminator PASS: 5914 tree topologies, 46233 ancestor/conv/PLE paths and 362879 canonical-acceptance cases; candidate-only selector tie/finite checks and strict diagnostic proposal-file admission. Separate `STRATA_QWEN4_TREE_RECORD/REPLAY` records only candidate parents/IDs keyed by position/anchor/width; the target oracle remains live, allowing forced rejected and non-adjacent partial paths without mislabelling the linear replay gate.
- Fresh coherent CMake build PASS: 156 build tasks, 146 fresh objects, including all 11 observed consumers of changed `QsaState` layout and all 4 consumers of changed `Verifier` layout. Candidate ELF `0399d7284db6115973553b480c506975b11e0219506ce689dbdf94583b94424e`. HIP compiler/LLVM and gfx906 options are pinned; C/CXX Clang23 and portable AVX2 GGML differ from production GCC15/native, so runtime claims require same-ELF OFF/ON plus historical target IDs. No old ABI objects were reused.
- Scope remains a component-qualified runtime prototype. Full model state/STOP/hot-cache/350K capacity, AgentOps quality and live throughput have not yet passed. No production promotion or >=200 t/s claim follows from these component receipts. Tree8's existing row18 CPU proxy improves mean accepted inputs only 12.44%; target verifier latency and concurrent multi-GPU dataflow remain the main limit.

### R5: full routed MoE TP and ordered worldgraphs are exact but negative

The new output-row MoE TP distributes every routed expert group in all 40
layers across four cards: full-K GU128 channels, exact Q8_1 block allgather,
full-K down512 columns, canonical top-eight sum and compact T*N return. The
original PP4 recurrent/KV owners stay intact. This is a complete runtime
candidate, not a projection from an isolated component. The earlier diagnostic
routed budget7.514744 ms/window bounds an ideal TP4 saving to5.636058 ms,
before communication; this mechanism alone cannot close the200 t/s objective.

The first9071755 executable refuses the actual front-eight IQ4_XS GU format
at startup. Its baseline preserves canonical output, but there is no candidate
decode or speed claim. Sourcecf475669 corrects the format/diagnostic closure;
its complete same-ELF T4/T8 screens preserve256 historical output IDs, input
work and A159/O288 or A177/O574. The warm second T4 request grows1566.6 to
1778.3 ms, with noninitial windows26.989 to31.137 ms (+4.148 ms). T8 grows
2412.7 to3091.4 ms, with windows47.076 to61.516 ms (+14.440 ms). Pooled
two-request TG ratios are0.882076 and0.793770. The unchanged dataflow is parked.

Ordered worldgraph sourceda7d46e7 launches one four-stage composite graph per
rank with device epoch barriers and all owner inputs staged before launch.
Both arms already enable MoE TP; only the worldgraph flag changes. Target
IDs/work/acceptance remain exact. Warm T4 windows31.200 to32.802 ms add1.602 ms;
T8 windows61.497 to64.312 ms add2.815 ms. Warm request decode grows1781.7 to
1862.9 ms and3090.3 to3223.1 ms respectively. Removing host stage joins in
this implementation does not compensate for its added device synchronization.

All four weight-copy byte proofs, feature activations and post-process empty
KFD checks pass for each completed pair. State/rollback/STOP,350K capacity,
full28 AgentOps and live/installed gates were not run for these negative
screens. They do not replace selected source64 at104.021808 t/s actual live.
The [combined sanitized receipt](../../bench/qwen4_decode/receipts/20261210-moe-tp-worldgraph-screen.json)
binds source/ELF/plan/log hashes, each request and noninitial window counts.

A distinct cached-consumer follow-up20687a96 is built, staged and admitted on
CPU. Before GU/down it copies published input and gathered HQ into each rank's
cached scratch, reusing existing allocations and preserving the arithmetic.
Repeated uncached reads are a hypothesis, not a proven attribution. Hardware
screening follows the tree runtime gates under the remaining owned lease, or
the next lease if the time budget is insufficient. The >=200 t/s goal stays open.

### R5: cached MoE consumer follow-up also parked

The distinct20687a96 cached-input/HQ prototype completes its T4 pair in68.4s
after tree job083, before the original R5 deadline. The bounded publisher
requires at least130s remaining and publishes with153.14s left; no later MoE
job is queued. Both arms use ELF3416bf68 and preserve all256 canonical output
IDs, input work and A159/O288. All four copied-weight proofs and final empty
KFD pass. Warm second-request decode grows1566.2 to1785.6 ms (+219.4 ms);
mean noninitial windows grow26.981 to31.286 ms (+4.305 ms). The two-request
TG ratio is0.890326 (73.628807 to65.553621 t/s).

Copying published Q8 input and gathered HQ into each rank's cached scratch
did not remove the MoE TP regression. No exact cache-cost attribution follows
from comparing separate ELFs/runs. This candidate is parked without T8,
state/STOP/capacity/live or production gates; another MoE attempt needs a
materially different dataflow. The combined screen receipt now includes090
with the immutable packet, raw-log, scheduler decision and cleanup evidence.
The next independent dense TP candidate preserves original cached owner
histories/logits, using uncached remote mirrors only; its full coherent build
and independent review are complete, but hardware qualification is pending.


### 2026-12-10 R5 — tree runtime exact; parent-state cost defeats the topology gain

Source `6e20b3916231534e0fb57c71cf37461c8fd1d4ed` is now an executable
PP4 DFlash tree verifier, beyond the earlier GDN/QSA component oracles.
A fresh coherent CMake build (156 tasks, 146 objects; all actual consumers of
`layer.hpp` and `verify.hpp` rebuilt) produced ELF
`0399d7284db6115973553b480c506975b11e0219506ce689dbdf94583b94424e`.
The exact gfx906 HIP SDK is retained; host Clang23/portable AVX2 GGML differ
from production GCC15/native. Same-ELF OFF/ON and historical selected64
AgentOps target IDs/work passed on real indices2/18 at caps64 and128.
Source-bound evidence: `bench/qwen4_decode/receipts/20261210-tree-runtime-r5.json`.

The full runtime state gate passed against a fresh same-ELF no-drafter
actual-T1 reference: all four owners' committed GDN, PLE and QSA state,
hot append, park/remount with all-owner readbacks, disk-session refusal,
STOP decode/prefill, post-STOP cold reset, and deterministic sampling with
penalties. Separate hash-bound proposal-only fixtures forced 63 all-reject
B8 windows (accept0/offered441) and21 nonadjacent paths `[0,2,5]`
(accept42/offered147). Output IDs and committed state matched the live target
oracle; the fixture supplies proposed tokens, never target predictions.
Initial T1 -> tree -> reset T1 is covered at both GPU-component and full-model
levels. These diagnostic runs do not establish clean performance.

Clean same-ELF screens are negative. At T4, pooled TG on the two128-token
requests is65.40 versus70.61t/s. Warm index18 saves two verifier windows
(49 versus51), but each verifier/commit round grows31.107 versus27.058ms:
~54.1ms saved, ~198.4ms added, matching measured TG+144.5ms.
At T8, pooled TG is49.44 versus53.08t/s. Warm index18 improves47 ->40 windows,
but round cost47.138 ->55.599ms consumes ~338.4ms against ~330.0ms saved;
TG2407.4 versus2416.0ms is effectively a tie. Initial graph capture remains
inside pooled TG; these are bounded discriminators, not full-corpus results.

Decision: keep tree mode default OFF; do not promote it as a production gain.
The next concrete dataflow hypothesis is to run GDN nodes depth-first, retaining
contiguous state in registers and writing checkpoints only for fork parents.
Current code writes a full2MiB state for every node although canonical commit
replays retained inputs and never consumes leaf/chain checkpoints. The measured
extra cost scales from+4.049ms atT4 to+8.461ms atT8; this is consistent with
that traffic hypothesis but not yet a stage-profile attribution. Preserve
matrix-row order, proposal topology and target semantics; require native
per-path output/fork-state oracles and repeat full runtime state/T8 measurements.
Full engine349K prefill/capacity and a separately forced EOS target case remain
unqualified for this prototype. The >=200t/s goal remains open.

### R5 operational closure and required weight qualification

The R5 worker closes after3233.207s with36 submitted jobs:34 exit zero,
one original MoE-TP startup format refusal and one dependent non-launch.
There are no timed-out, unresolved or cleanup-failed jobs. The bounded final
cached-MoE screen completes before the original deadline. The owner drains,
exits0 and restores the exact selected64 source/ELF/config/compose/qualification;
fresh readback is healthy, loaded and idle, and authenticated/unauthenticated
API checks pass. Both old owner processes are gone. Production owns the GPUs
after recovery; this is not a claim that current KFD is empty.
[Closure receipt](../../bench/qwen4_decode/receipts/20261210-r5-closure.json).

MTP1207's supported converter and all five runtime files are now measured on
the selected64 ELF, independently of the DFlash path. Both original-head and
corrected-head target-state/hot-cache/STOP/reset comparisons pass. Actual
349000+16 work passes for MTP1207 with both heads. Its full original-head
28-request fixed4 replay emits the same12993 target IDs at98.47180t/s,
accept8655/offered13062, decode131946.4ms. This is neither an isolated old/new
MTP speedup nor corrected-head live qualification. The existing negative
MTP1207 PW2 result remains binding; do not repeat it without a new mechanism.

Multilingual Fix v3.2 now has the Range-acquired pinned tensors, tokenizer
row proof, exact Q8 quantization oracle and immutable output.weight graft.
A complete46GB old/new file read confirms the unchanged prefix/suffix and both
head images, bound to actual file identities. Corrected-head DFlash passes
actual-T1 target state, forced rejection, STOP/reset,350K capacity and64K
prefill. Its full28 replay emits12103 tokens at99.41034t/s,
accept7649/offered9200 and121747.9ms decode. Changed target outputs are retained
as such; the original-head corpus is not relabelled an exact new-head oracle.
[Weight qualification](../../bench/qwen4_decode/receipts/20261210-r5-weight-qualification.json).

After R5 recovery, a separate owned HTTP window begins with actual T1 on the
new head and verifier capacity2, without a drafter. Its outputs will define a
new independent frozen oracle. The subsequent DFlash candidate must complete
actual2x4 AgentOps, exact same-head replay and20 paired quality cases, followed
by independent semantic review and installed replay. Before measurement the
head-only budget was fixed at live TG ratio>=0.95 and TTCR ratio<=1.10;
ordinary kernel promotion gates are unchanged. The proposed release also
carries the independently state/capacity-qualified MTP1207 runtime and alternate
profile; its active DFlash process does not load MTP. Neither deliverable is
claimed deployed at this checkpoint.

The selected production performance baseline remains104.021808t/s live and
101.420337t/s installed frozen replay. The>=200 objective is open. The next
runtime packet includes the independently reviewed and coherently built
cached-consumer selective TP sourced77a3fe, ELF d5e3714e, with hardware tests
pending. Tree work now removes unnecessary parent-state checkpoint traffic;
the architecture track moves to persistent rank ownership across dense/HC,
MoE and recurrent/KV consumers, pricing complete communication and state
lifetimes. Neither a source prototype nor the3.4758x R&D scheduling speedup
is a target-inference throughput result.


### 2026-12-10 R6 preparation — DFS fork-only GDN checkpoint prototype

Source `c0c49eeb0194b83f6690c8f1ca8fba1c1c5277d1` adds the default-off
`STRATA_QWEN4_TREE_GDN_DFS=1` discriminator. The validated descriptor carries a
stable DFS order and a mask of parents with multiple children. GDN execution
keeps direct-child state in registers and writes only fork-parent checkpoints;
matrix inputs, outputs, gates, retained history and canonical acceptance keep
their original row IDs. Returning to a sibling restores exactly its fork-parent.
The bound is one stored state at width4 and three at width8, versus four/eight
in the existing mode; chains store none. Canonical native accepted-path replay
is unchanged. Tree mode now also rejects dense-peer/selective-TP combinations.

CPU oracles PASS:5914 trees,46233 parent paths/DFS states,362879 acceptance
cases and11121 fork checkpoints. The separate proposal-only forced-EOS fixture
builder passes97 target lengths/1713 records, with97 accepted EOS children then
canonical truncations. This is fixture construction evidence, not an actual
target EOS hardware gate. Independent source review found no concrete DFS
dataflow blocker and emphasized that the larger tree descriptor requires a
complete rebuild of every consumer, including `qwen4_tree_window.cu`.

A fresh coherent CMake build includes148 objects and9 archives; observed header
consumers are11 for `layer.hpp`,4 for `verify.hpp` and8 for the changed token-tree
descriptor. Final runtime ELF is
`a8cb069f738edbc921e5e34a4b51431624a23303f2b43d305195bb0f771e394f`,
native GDN probe `ca4b18ce925e988ee8b0333d90b2b8c6ad0c5c7053bb0a5e319fc873ce8622bf`.
HIP Clang/LLVM match the hardware SDK; host Clang23, portable OFF and ISA floor
none (SSE4.2 GGML; no AVX/FMA/BMI2) differ from production GCC15/native. An
initial unused HC CMake option was caught and corrected through tracked
reconfigure/rebuild; final clone/N4/F16 options are all OFF. Fresh same-ELF
OFF/TREE/DFS plus historical selected64 target IDs remain mandatory.

R6 is CPU-prepared, not launched by this receipt. R5 closure has36 terminal
jobs, zero timeout/unresolved,34 successes, one startup failure and one dependent
rejection. All retained terminal evidence and job hashes were verified. The
concurrent worker/resources exactly match published830e42b; only the outer lease
timeout changes3600->5700s for a5400s worker. Selected identity pins, healthy/idle
preflight, both inherited owner locks, owned cleanup and recovery guards remain
intact. Current service identity is deliberately not asserted during the separate
HTTP campaign; startup must freshly verify selected64 after that owner recovers.

The immutable queue contains four disjoint one-GPU GDN shards, then an exclusive
T8 three-arm actual AgentOps screen, actual-T1/canonical state gate including
forced rejection/partial/EOS, and fresh same-ELF349K+16 capacity gate. All use the
original trunk40/historical target; operational production selection is a separate
identity. The prior+4.049/+8.461ms tree overhead motivates this dataflow change
but is not yet a causal GDN stage attribution. R6 hardware, throughput, quality
and production qualification remain pending. [Preparation receipt](../../bench/qwen4_decode/receipts/20261210-tree-dfs-r6-prepared.json)
pins CPU/build/admission evidence and an independent source review of the dense
cached Q8 full-shape discriminator8e3b670 (24 policy tests PASS; no GPU claim).

### R6: cached selective TP and original-shape Q8 dispatch falsifier (2026-12-10)

The three-arm fixed-T4 same-ELF screen compares selected local execution,
cached selective TP with its original R1 row kernels, and cached selective TP
with the original full-matrix-aware R2/LDS Q8 policy. The latter closes a real
dispatch difference in earlier TP screens. Source `8e3b6705`, ELF `4902dbb8`,
all three arms match the historical 256 target IDs, target input/work and
accepted159/offered288. All four cached consumers and twelve copied weight
banks are observed; the R2/LDS activation appears on all four cards only in
its declared arm. Worker020 returns0 and drains KFD.

The result remains negative. Warm second-request TG is1567.5ms selected,
1692.1ms cachedR1 and1592.7ms cachedR2. Native noninitial warm window latency
is27.009,29.431 and27.489ms respectively: original-shape dispatch removes
1.942ms of the R1 loss, but R2 still costs0.480ms/window over selected.
First-request TG includes graph capture and is1948.6,3113.7 and2990.8ms;
cold-inclusive pooled TG is72.8079,53.2690 and55.8525t/s. These short native
screens do not substitute for the installed frozen replay or live AgentOps.

Keep the controls default-off and stop unchanged T8/state/capacity/live
qualification for this dataflow. The next ownership prototype retains GDN
head partitions through recurrence and output quantization, imports/exports
canonical state only at explicit request boundaries inside TG, and measures
the remaining HC/MoE/QSA owner barriers. It is not yet a full distributed
verifier result. [Dense cached receipt](../../bench/qwen4_decode/receipts/20261210-dense-cached-q8-screen.json).


### 2026-12-10 R6 actual — DFS saves2.288ms, QSA row serialization dominates the residual

The prepared campaign above actually ran under the guarded R6 concurrent worker.
Source `c0c49ee`, runtime ELF `a8cb069f738edbc921e5e34a4b51431624a23303f2b43d305195bb0f771e394f`
and the original trunk40/historical selected64 oracle were held fixed. Four
physical-GPU GDN shards PASS:96 graph A-B-A cases,552 node/path oracles and
125829120 untouched checkpoint words. Worker starts span5.574ms, all four jobs
overlap for about2.58s, and the total envelope is2.869s. This is actual parallel
R&D execution; local conv+step graph timings are not model decode throughput.
The width8 component savings are roughly66–97us/layer, predicting only2–3ms
across30 GDN layers rather than the whole earlier8.46ms tree penalty.

Fresh same-ELF fixed-T8 AgentOps indices2/18,128 output tokens each, preserve
all historical output IDs and input/work accounting. Linear/full-node tree/DFS
pooled decode rates are54.172/51.089/52.511t/s. DFS improves the existing tree
by2.78%, but remains3.07% behind linear on this small pooled screen. The first
request includes process/graph cold effects: its TG is2317.3/2604.4/2561.0ms,
with35 noninitial windows in every arm. Warm index18 is2408.4/2406.5/2314.2ms;
linear takes47 windows, both trees40, with native noninitial verifier means
46.986/55.649/53.361ms. DFS therefore saves2.288ms per tree window (92.3ms
actual warm TG), while a6.375ms penalty against linear remains. Tree selection,
accept/reject counters and topology are unchanged by DFS. Checkpoint writes
fall280->39 and320->61 per layer across the two requests. No production gain
or full-corpus result is claimed.

The actual-T1 versus DFS state gate PASS includes all four canonical owner
GDN/PLE/QSA witnesses, hot append, detour/park/remount with all-owner readbacks,
reset, sampled penalties, decode STOP, forced rejection and partial acceptance.
PP4 disk SAVE/RESTORE remain explicitly refused. Decode STOP has nine common
output tokens and exact committed state at equal frontier. Interrupted prefill
has no partial-state equality claim; subsequent reset is exact. The new forced
EOS gate uses real AgentOps index0 (52 tokens, finish=stop):17 proposal-only
windows with35/119 acceptance, and the final accepted EOS child6 truncates the
canonical commit to original row path[0,2,5],keep3. Output IDs and canonical
state equal fresh T1. Target predictions always run live. These witnesses are
the established aggregate owner hashes; they are not the later all-30 full-byte
GDN observer.

A separate matched three-arm verifier profile preserves IDs/work/counters, but
adds GPU timestamps/readback and disables several fusions. Its latency is
**diagnostic**, never substituted for the clean measurements above. The
profiler includes initialT1, unlike the native noninitial width means. Summed
across four GPUs, index2 with36 profiler windows in every arm isolates QSA
attention at2.18/6.51/6.52ms per window and KV/index append at0.26/1.26/1.26ms.
Warm index18 reports2.24/6.79/6.81ms attention and0.26/1.24/1.26ms append.
GDN recurrence falls3.63->1.52ms from full-node tree to DFS; PLE/HC0 norm adds
only about0.02ms against linear. QSA per-row execution is consequently the
largest measured residual: about4.3–4.6ms/window attention plus1ms append.
Source inspection confirms the generic row API serializes each row into its own
chunk+merge pair, while native linear attention batches the rows.

Next prototype: a narrowly admitted G8 INT8 tree attention entry point reusing
the exact native chunk body and decode merge selection, but launching all tree
rows together. Keep it default off, retain the generic API, and require four
independent GPU component shards followed by new same-ELF native/state tests.
This changes the measured dataflow rather than the proposal topology. The
negative pooled DFS screen does not justify automatic capacity spending:
immutable job032 was held outside the queue and **has not run**. Full-engine
349K+16 capacity, adaptive full corpus, live AgentOps and production promotion
remain open; the >=200t/s goal is unchanged.

[Actual DFS/component/state/profile receipt](../../bench/qwen4_decode/receipts/20261210-tree-dfs-r6-actual.json)
pins all job/results and clean-versus-instrumented scopes. It supersedes the
preparation section's hardware-pending status, without turning its unexecuted
capacity plan into evidence.


### 2026-12-10 R6 QSA row batch — measured tax removed; pure tree remains default off

Source `49bcac196d666f1038c367528f7e87170fc75239` adds the default-off
`STRATA_QWEN4_TREE_QSA_BATCH=1` entry point. This addresses the preceding
profile's largest residual: eight sequential QSA chunk/merge pairs become one
row-batched pair. Admission is limited to gfx906 wave64, G8/H16/KV2/HD256/page4,
INT8 shared code/scale pools, stable per-row page tables and at most eight rows.
The native chunk body, reduction order, scratch layout and decode merge choice
are unchanged; lane-cell/pre75 and other layouts are refused. The generic
`qsa_decode_attn_batch_rows` remains per-row. The measured candidate explicitly
enables TREE, TREE_GDN_DFS and TREE_QSA_BATCH together; T1 remains ordinary native.
Root and an independent general agent reviewed the exact five-file change with
no concrete layout, arithmetic or lifetime blocker.

Fresh coherent build PASS:148 objects,9 archives,22 consumers of the attention
header; source manifest verifies2295 files. Runtime ELF is
`179e82529e9c59e33a5e2889a128d7c566f4d4ce1745c8d64c27c1be6c64253d`,
probe `13d49fde4a8f6bf7fb3544fd838cef38441d13c53013697351c3da794ca4a8a1`.
Same pinned HIP SDK, host Clang23 and ISA floor none deviations remain declared.
Four physical-GPU component shards PASS:168 A-B-A graph frames plus56 eager,
1008 total node oracles, widths1–8 and seven prefix positions through349992 at
capacity350000. Native parent-path attention/indexer/topk, accepted KV commits,
poisoned inactiveT1 and reset boundaries are exact. All four jobs overlap for
31.048s; their total worker envelope is32.157s. This is parallel R&D evidence,
not model throughput or a full-model350K capacity claim.

T8 job038 completed all three native arms, including exact historical selected64
IDs and work, then failed a final **reader** check: the harness expected numeric2
for mergeV2. Native `decode_merge_variant` returns the boolean selector1, and
`launch_merge` dispatches the V2 kernel when that selector is nonzero. All four
owners correctly reported1. Job038 remains FAIL, dependent039 remains
DEPENDENCY_FAILED, and their immutable receipts were preserved. A separate
CPU-only worker job045 independently revalidated every retained output/config,
tree topology/counter, source/ELF and marker with selector1. Its receipt
`0e57b333fa7bf5d98c90da27d437bf1d2a2fba72663023764759927d69313dd3`
is distinct from the failed run. No source or ELF changed for this correction.
A capture activation marker alone is not claimed as executed-window proof.

The audited clean fixed-T8 three-arm screen (linear / DFS per-row / DFS batched)
is54.217/52.416/56.344t/s pooled, +3.92% for the batched tree versus linear and
+7.49% versus the per-row tree. On warm index18, noninitial verifier means are
47.092/53.488/48.637ms: the batch removes **4.851ms/window**, leaving1.545ms of
tree overhead. Linear uses47 windows and the trees40; actual TG improves
2413.3->2125.3ms, saving288.0ms. Index2 has35 windows in all arms and still
regresses2308.5->2418.2ms, despite4.496ms/window saved against the per-row tree.
The first request includes cold process/graph effects; pooled results retain it.
These are clean same-ELF single-dataflow comparisons, not instrumented profile TG.

Fresh job046 state PASS uses the same ELF against actual T1: all four canonical
owner GDN/PLE/QSA witnesses, hot append, park/remount and readbacks, reset,
sampling penalties, decode STOP, forced rejection and partial branches, and
accepted EOS followed by canonical-path truncation. Decode STOP has nine common
tokens and equal committed state; interrupted prefill has no partial-state
identity claim, and its later reset is exact. Forced reject is0/441, nonadjacent
partial path42/147; the forced real EOS case emits52 tokens with35/119 and
canonical last path[0,2,5],keep3. These are aggregate owner witnesses, not the
new all-30 full-byte GDN protocol. PP4 disk SAVE/RESTORE remain explicitly refused.

Fresh fixed-T4 job047 is numerically exact but does **not** improve the pooled
screen: linear73.646 / DFS per-row68.080 / DFS batched72.955t/s, −0.94% versus
linear. Warm verifier means26.944/30.097/27.856ms show2.241ms removed, with0.912ms
remaining. The warm window count falls51->49 but TG improves only1563.5->1554.3ms
(9.2ms); the first request regresses1912.6->1954.7ms. A fixed-T8 gain therefore
has not established a gain at the useful narrower execution widths.

**Decision:** retain the implementation and evidence in main as a default-off
research capability; park pure-tree production qualification. No full-corpus,
live AgentOps, full-engine349K capacity or production promotion is established.
The earlier032 capacity job remains held and unexecuted. In this implementation
TREE deliberately bypasses the linear width controller: TREE=1 with DFLASH2_T=0
means a fullB8 tree, not an adaptive tree. It must not be admitted as an unchanged
adaptive-policy kernel delta. A future transition needs an explicit fixed-budget
contract or a separately validated tree budget policy. The useful architectural
continuation is integration with a qualified concurrent micro-pipeline, with
explicit ancestry/state ownership across row chunks; the >=200t/s goal remains
open. [QSA batch receipt](../../bench/qwen4_decode/receipts/20261210-tree-qsa-batch-r6.json)
pins build, source review, all hardware jobs, the preserved reader failure and
separate audit, fresh state and the clean T4/T8 limitations.


## Owner direction — targeted multilingual head correction (2026-12-10)

Supersede the full-strength Global v3.2 promotion attempt, not the multilingual
objective. The pinned rank37 adapter is broader than the actual Hanzi leakage
problem. Its merge, Q8_0 quantizer and immutable head graft are verified:
requantized original BF16 matches the original production head byte-for-byte,
all non-head bytes match, and all28 corrected-head DFlash replays match the
independent corrected-head T1 target. Yet live AgentOps drops8/8 to4/8:
cache-audit exhausts the12-turn budget twice; retry-debug creates the forbidden
app.py.orig twice. Independent semantic review rejects language nonregression.
The20-case mechanical screen improves19->20 only on Traditional Chinese; the
original Russian/European responses already had no unwanted Hanzi. Do not
ship or rerun the unchanged full-strength global merge as a winner.

Investigate a targeted vocabulary-row merge using the same pinned BF16 base,
Global v3.2 A/B tensors and exact tokenizer mapping. Compare unmodified target,
global alpha0.25/0.5 and Hanzi-only alpha0.25/0.5/1:
W'_i = W_i + alpha * m_i * (B @ A)_i, with adapter alpha/r=1.
Use a documented, tokenizer-aware Unicode Han row mask; distinguish pure Han
rows from mixed-script/byte-fragment tokens, exclude specials/padding, and
report coverage of actual unwanted emissions. For unselected rows copy the
original Q8_0 bytes exactly; selected rows are merged from BF16 in FP32 and
quantized once. Verify head-only graft and every consumer's vocabulary/head
binding. A row mask cannot determine whether a Han token is legitimate prose,
Japanese, code or a quoted literal in context; do not claim that all code rows
are protected or impose a blanket Hanzi logit ban. If mask coverage is poor,
choose a more appropriate targeted correction from evidence.

First obtain a reproducible corpus of real unwanted Hanzi leakage on the
original selected target, including Russian agent reasoning and final prose.
Keep independent held-out examples and legitimate Chinese/Japanese,
translations, intentional Unicode, code/JSON/tool-call controls. A baseline
with zero leakage cannot establish a fix. Use paired actual outputs and
semantic review, not just character counts. Reuse prepared donor tensors,
weight-refresh tooling and existing receipts; parallelize CPU preparation and
independent component work. Narrow the candidates on measured leakage and
quality before spending full GPU windows; do not let this independent track
block the concurrent decode200 research or original-head MTP1207 delivery.

Acceptance: demonstrate a meaningful reduction in unwanted Hanzi on held-out
reproductions without losing AgentOps capability, language semantics, legitimate
Unicode or code/tool behavior. Require the unchanged live AgentOps task suite
to pass, a fresh candidate-head T1 exact replay oracle for DFlash, and the
existing head-transition performance/capacity budget. No loosening task limits
or treating changed-target output as a kernel regression. Promote the strongest
evidence-backed correction only; if none qualifies, retain original head and
record the remaining hypothesis. See docs/QWEN4_WEIGHT_REFRESH.md and
bench/qwen4_decode/receipts/20261210-head-http-qualification.json for the
rejected baseline and established weight provenance.

### R6: persistent GDN rank ownership closes exact state, misses latency budget (2026-12-10)

Implemented a default-off full-runtime discriminator: one ordered 40-layer
graph on each of four GPUs, with all 30 GDN mixers distributed as complete
projection → conv/AB → recurrence/gate → whole-Q8-block gather → output
projection chains. Each rank retains paired HK4/HV8 head partitions, canonical
native reductions and its own recurrent/convolution histories. HC, routed MoE
and ten QSA layers remain measured owner islands. All 10,240 expert slots stay
resident. This is a closed distributed state/mixer chain, not a claim that the
entire verifier is tensor-parallel.

The first actual-T1 candidate in job 050 refused startup: the correct GGUF FP32
epsilon expands to double 9.999999974752427e-7 and failed a double-literal
comparison. Retain the failed receipt and no inference claim. Source 1ce9ea0
changes only admission to exact native-FP32 equality; adjacent FP32 values
remain rejected. Job 051 then passed the original 256 target IDs and work with
no drafter, and proved all four packed banks and state generations. It was
slower at T1: 50.78 versus 58.83 native t/s.

Job 052 passed actual-T1 reference versus adaptive DFlash2 and forced all-reject
B8 with a strict full canonical GDN observer. Each nonempty request witnesses
30 arrays on four physical owners, 65,863,680 recurrent/conv bytes. At matching
frontiers all 64-bit full-array hashes and existing target state fields agree:
actual base, hot append, detour/park restore, reset, STOP recovery and 63 forced
rejected windows. This is hash equality, not returned-state byte dumps.
Decode STOP produced the same common prefix with 9 versus 10 observed tokens,
so cross-arm state equality is not claimed at that differing frontier. Prefill
STOP carries no state claim; unsupported disk SAVE/RESTORE still refuse.
The real candidate observed 197 accepted of 258 offered drafts. Full state
hardware evidence is pinned to source 1ce9ea0 / ELF 07a79558, not inferred from a
component oracle.

Job 053 used source 3f2259c / ELF fb4a76a0 on both arms, adding only host clocks
around the existing synchronous request boundaries. The coherent dependency
build changed one CU, retained 146 identical object hashes and changed no ABI
or GPU arithmetic. Fixed T4 matched historical 256 IDs, work and A159/O288.
Pooled native throughput 73.18→70.68 t/s; warm second request 1566.6→1632.9 ms.
The same 51 noninitial windows averaged 26.978→27.662 ms, a 0.684 ms/window loss.
Warm import 10.904 ms + export 16.925 ms = 27.829 ms/request, already inside TG.
Even hypothetically removing this entire boundary leaves 1605.071 ms, still
38.471 ms slower than the ordinary verifier. The unchanged chain is parked;
no T8, 350K capacity or live qualification is justified for this variant.

The source-derived T4 payload is 5,345,280 bytes/window across the 30 GDN layers,
plus 131,727,360 bytes/request for canonical state import/export. Persistent
histories carry zero per-window payload. The remaining architectural target is
10–15 ms/window: integrate HC and MoE ownership so downstream consumers retain
the partitioned or replicated cached values, replacing repeated owner-input
publishes and output returns rather than composing more helpers. Production
remains unchanged and the ≥200 t/s goal stays open. Evidence, compiler scope,
independent reviews and exclusions are recorded in the
[rank-owned GDN receipt](../../bench/qwen4_decode/receipts/20261210-rank-owned-gdn-screen.json)
and [architecture note](https://github.com/0FL01/GCNStrata/blob/c365d49f00403e6ad92461c24e4414f3a55b83b9/docs/QWEN4_RANK_OWNERSHIP.md).

Architecture and executable commands remain on research branch `rd/qwen4-rank-owned-20261210` at `c365d49`; the unchanged GDN-only runtime is not selected for production.

## 2026-12-10 R6: full-stage micro-pipeline has a measured native gain; SDK trace failed

Reconciled jobs040/041/042/060/061 from the retained45-file collection
SHA-256 `8d4351151dea53bc6ac925d5e03e448388d02467788f45cdf4624ea4c579fc6c`.
Runtime `8ad93315b0eff6604fc39d5f5a4377a8ce3422e9`, coherent ELF
`e1b1ffb8ca95c5ff96b3db7a53a36a67d0a402fd209cb7c2107961d912ca0b6f`,
keeps the original trunk40 target. This default-off architecture splits an
already-proposed verifier window into contiguous row groups and hands completed
groups to the next full stage. It creates a pipeline within one window; it does
not predict an uncommitted next window. Native OFF/G2/G4 arms use the same ELF,
fixed width, input IDs and remaining configuration.

The two real AgentOps inputs (indices2 and18,128 generated tokens each) are exact
across all three arms in output IDs, input/work/finish, and accepted/offered
counters. These are one matched screen per arm, not a live-service throughput
claim or a repeated-trial confidence interval. The first request includes cold
process/graph effects; the second has warmed graphs. Both start with cold prompt
state, and the pooled numbers retain both requests.

- FixedT8, job040: OFF53.235 / G2 68.141 / G4 69.047t/s, giving G4 **+29.70%**
  pooled TG. All arms retain177/574 accepted/offered. Warm verifier means fall
  47.037->34.627->34.003ms/window with47 noninitial windows in every arm.
  G4 saves13.034ms/window and actual warm TG2410.5->1797.5ms (613.0ms);
  first-request TG improves2398.4->1910.1ms. This is a substantial absolute
  verifier saving, though34ms/window still exceeds the10–15ms objective.
- FixedT4, job041: OFF73.047 / G2 81.195 / G4 73.373t/s. G2 improves pooled TG
  **+11.15%**, with159/288 accepted/offered unchanged. Warm verifier means are
  27.058/23.518/26.587ms; G2 saves3.540ms/window and warm TG1570.4->1388.9ms.
  Four one-row groups give only+0.45% pooled, while two two-row groups improve.
- FixedT2, job060: OFF68.141 / G2 68.552 / G4 68.238t/s. Warm TG is
  1638.4/1639.0/1640.2ms and verifier means18.948/18.944/18.969ms. One-row
  groups provide no useful measured gain. This motivates the separate minimum
  two-row grouping policy; it is not evidence that more groups always help.

Job042 state PASS used the same runtime ELF and explicit full-GDN observer tools
`2a960cc`:21 requests,19 complete all30-layer witnesses (65,863,680 recurrent and
convolution bytes per witnessed request), plus four-owner GDN/PLE/QSA state.
Actual T1 supplies the oracle. Same-frontier checks cover actual DFlash acceptance,
hot append, detour/park/remount with owner readbacks, reset and recovery after STOP;
forced B8 rejection adds63 windows with0/441 accepted/offered. Decode STOP emits9
reference versus10 candidate tokens: common9 match, and **canonical equality is
not claimed across those different frontiers**. Interrupted prefill has no complete
canonical witness; the subsequent reset is exact. PP4 disk SAVE/RESTORE remain
explicitly refused. Accepted EOS at each odd width is a separate qualification,
not an implied property of this generic state gate.

Job061 SDK instrumentation **failed** with a30-second handoff timeout into layer30;
its window was not used. All failure logs and worker receipts are retained; KFD
drained to EMPTY. The failure occurred under external tracing, but that does not
establish its cause. Useful simultaneous four-GPU kernel execution is **not
trace-proven** by this attempt. Clean native timings above remain separate from
this failed instrumented run.

**Decision:** advance the measured micro-pipeline architecture with width-aware
minimum two-row groups (`e12e899`), requiring its own state/odd-prefix/EOS,
full-corpus, capacity and performance evidence. Results from `8ad9331` are not
transferred to that new ELF. This receipt establishes no live AgentOps gain,
full-engine350K capacity, production promotion or achievement of>=200t/s.
[Original micro-pipeline receipt](../../bench/qwen4_decode/receipts/20261210-micro-pipeline-r6-original.json)
pins every retained file, source/ELF/build closure, per-request timings and work,
all state limitations, and the failed SDK evidence.

## 2026-12-10 R6: minimum-two-row micro-pipeline odd-prefix and accepted-EOS gate PASS

Job070 completed under the inherited owner lease in214.833s, exit0, no timeout
or cleanup error, KFD EMPTY. The executable is the new coherent `e12e899`
ELF `ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2`;
this evidence is separate from the preceding `8ad9331` measurements. The gate
depends on job063's generic full-GDN state PASS. Public qualifier commits
`22f0a81`, `aab5908`, `de31862` bind the source/config/ELF, complete derived tools
manifest, corpus, inherited lease and historical selected64 input/output IDs;
the ELF/config are rehashed after each arm. Root and an independent general
agent reviewed the protocol. Four CPU tests include280 accepted-EOS simulations.

A fresh same-ELF actual T1 process supplies five live-target oracles. Six fresh
candidate processes force T2/T3/T5/T6/T7/T8 with micro group cap4, testing actual
row partitions 2; 3; 3+2; 2+2+2; 3+2+2; 2+2+2+2 respectively. Thus requested mode at T2/T3
executes one whole group; ragged T5/T7 boundaries also execute. All35 requests
(1372 generated tokens) pass exact output/finish, all four canonical owner
GDN/PLE/QSA witnesses and all30 full recurrent+convolution GDN witnesses. That is
1050 layer witnesses,65,863,680 hashed canonical GDN bytes per request, and30
cross-arm exact request comparisons. These are final request-frontier witnesses,
not a per-window memory dump.

Each tested width covers every kept prefix1..T through controlled accept/reject
proposals on the real base task. The five-request sequence also covers hot append,
cold reset, a real52-token AgentOps EOS completion, and reset after EOS. The final
EOS window accepts T−1 drafts but commits only T−1 input rows: the accepted EOS
and its bonus are not committed as new input. The following reset is exact at
every width. The concatenated replay keys force the actual accepted frontier
progression; target predictions remain live. Per-request accepted/offered counts
and executed-width counters match the fixtures; all four owner capture markers
match the minimum-two-row group policy. Capture markers alone are not treated as
execution evidence.

An earlier CPU admission failure (`aab5908`, missing optional corpus field
`input_sha256`) is retained and launched no GPU job. `de31862` compares the
computed token-ID digest against the pinned historical digest; the new immutable
packet passed admission and ran070. This was a reader correction, not a runtime
or target change.

The gate makes no drafter-latency, sampled-penalty, clean-speed, live-service,
full350K-capacity or production-selection claim. T4 and broader clean/capacity
results belong to the separate parent gates. Private45-file evidence collection
SHA-256 `b63bbe9148313b4c23fe599c701c29113e9c129b02bfdefb2c073faf257524e4`
and final summary SHA-256
`5b99ffb819138a4f2d8e9112578d98622fe685e8f48fc7e0a75d219dc536fd00`
are bound in the [odd-prefix/EOS receipt](../../bench/qwen4_decode/receipts/20261210-micro-min2-odd-eos-r6.json).

### R6 MTP1207 qualification on the minimum-two-row micro ELF

The supported original-head MTP1207 alternate was qualified afresh on source
`e12e899feb9d40353267c149f2876946aa184e56`, ELF `ae46a9d6…291d0b2`.
Its profile retains MTP4, pipeline windows zero and context350000; DFlash2 and
`STRATA_Q4_MICROPIPE` controls are absent. The active DFlash profile does not
load these MTP weights.

- Job090 state PASS: same-ELF actual T1 (capacity2, actual width1, no drafter),
  canonical output/state, live append/detour/remount and STOP/reset coverage.
  Real MTP coverage was236/348 accepted/offered. DFlash forced-rejection coverage
  is explicitly not claimed for MTP.
- Job091 capacity PASS:349000 input tokens plus16 decode, context350000, INT8
  state,10240 resident expert slots and zero expert streaming. This is the new
  ELF's own capacity proof, not a transfer from source64.
- Job092 clean actual28 PASS:12993 generated and90331 read tokens,
  8655/13062 accepted/offered, TG131853.2ms, PP60686.5ms and pooled
  **98.5414t/s**. All28 canonical original-head native outputs and work match
  retained source64 MTP067. This comparison anchors target output IDs only;
  the old ELF's state and capacity gates are not reused.

The explicit kernel+MTP release annex requires these independent fresh gates
alongside the ordinary winning DFlash kernel's live HTTP, replay, capacity and
installed readback gates. It installs versioned runtime files and a supported
inactive MTP profile. Production selection and a live MTP AgentOps claim remain
pending; this native alternate is not evidence that the>=200t/s goal is reached.
[Fresh MTP1207 e12 receipt](../../bench/qwen4_decode/receipts/20261210-mtp1207-e12-native.json)
pins the state, capacity, INFO, clean requests and canonical28 receipts.


### R6: minimum-two-row pipeline qualifies112.77 native t/s; dominant T2/T3 remain serial (2026-12-10)

Measured source `e12e899` keeps at least two rows per micro-pipeline group.
Requested max4 therefore chooses G1 for T1–T3, G2 for T4–T5, G3 for T6–T7,
and G4 for T8. This follows the unchanged one-row-group T2 timings and the
T4 regression with four one-row groups. Source publication uses an ordinary
merge of the measured branch into main; its resulting tree is identical to
the already integrated tree, and the exact measured source is now an ancestor.

The coherent dependency rebuild changed only verify.cpp.o: **145 other object
hashes are identical,146 objects total**. Do not confuse total with unchanged
count. Its ELF is ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2.
The retained build manifest and prior full-build receipt bind this scope.

R6 job062 fresh same-ELF T4 OFF/G2/G4 matched256 target IDs, actual work and
A159/O288. Pooled throughput was74.1406/81.8990/81.5520 native t/s; both enabled
settings now use two groups atT4. Job064 completed all28 native AgentOps replay
requests:12993 exact historical target IDs,90331 input tokens, A8813/O11958,
TG115218.7ms and112.7682 pooled t/s. This is +11.68% against the historical
selected native100.9709, not a fresh same-ELF full28 OFF timing or live HTTP
qualification. Preserve cold initial windows and full request work.

Job063 independently proves the candidate against same-ELF actualT1:
21requests,19 full30-row canonical GDN witnesses across four physical owners,
actual/hot append/detour/restore/reset and63 forced all-reject B8 windows.
The real drafter accepted195 of265 offered tokens. Decode STOP has9 versus10
observed tokens, so only common-prefix/reset closure is claimed there, not
cross-arm equality at different state frontiers. Prefill STOP carries no state
claim. Separate job070 covers odd widths, every accepted prefix, acceptedEOS,
reset-after-EOS and full canonical state; its existing receipt remains separate.

Job065 passed349000 input+16decode with context350000 and all10240 experts
resident: same-ELF reference/candidate prefill144309.6/144115.1ms and
TG986.2/977.3ms, exact outputs, no streamed experts. Job066 passed paired64K
prefill; reference21616.6/21617.9ms versus candidate21630.9/21629.2ms, exact
outputs. These clean capacity/performance runs make no unobserved state-hash
claim; job063 supplies the explicit state proof.

Actual full28 timing has4195 noninitial verifier+commit windows. Counts T1–T8
are40/1163/1168/690/330/208/143/453; weighted mean milliseconds are
14.876/18.566/22.409/23.512/27.532/28.864/32.909/34.369. T2+T3 account for55.57%
of windows and47.79% of measured noninitial verifier+commit time, while T8 is
10.80% of windows. The tw0→tw2 interval excludes the next drafter tw2→tw3;
rounded per-request means are not a complete TG breakdown. Optimization must
address dominant narrow execution. No measured four-GPU useful-compute overlap
claim follows from source schedules, capture markers or these timing means.

The existing HTTP/production owner additionally requires native comparisons
against the actually selected64 ELF. Jobs063/065/066 deliberately used the
candidate ELF on both arms; keep them intact and run separate cross-ELF gates.
R6 job083 failed before GPU execution because its private wrapper omitted
pass_fds=(8,9) when invoking the qualifier. Preserve that failure. R7 retries
with a fresh wrapper and explicit inherited descriptors, then fresh selected64
capacity/performance comparisons. Do not rewrite same-ELF receipts into a
selected-production comparison. Fresh live8, frozen HTTP replay and installed
qualification remain required before selecting the micro release.

R6 closed with selected64 restored and authenticated healthy/loaded/idle;
its closure retains the SDK trace failure, reader rejection and wrapper failure.
The original target head remains selected. The >=200t/s real-AgentOps goal
remains open. [Native min2 receipt](../../bench/qwen4_decode/receipts/20261210-micro-min2-native-r6.json)
pins107 retained files and the exact build, jobs, measurements and limits.

## Targeted head correction — retained corpus has no leakage reproduction (2026-12-10)

A CPU-only audit froze the retained original-head live task corpus before
scanning emissions: seven completed windows,387 request/response pairs and914
pinned files. Selected64 contributes54 responses;333 belong to earlier
original-head kernel/profile identities. Entire task families determine the
fixed split: admission/retry-debug are discovery (205 responses), while
cache-audit/stream-usage are held out (182). Repeated runs never move a task
family across the split. Corrected-head outputs, incomplete windows, frozen
replay duplicates and the already reviewed synthetic20-case screen are excluded.

Both a Unicode Script=Han scan and an independent CJK-name/codepoint scan find
zero Han emissions. All387 adjacent request/response digest bindings pass.
The recorded output contains311 reasoning fields (463454 characters) and415
tool-argument fields (308223 characters), but only41 distinct reasoning texts
and39 distinct argument texts across four repeated task families. There are
zero retained final-content fields.76 records have absent/null reasoning,
including10 selected64 records; only provided reasoning was inspected.

The inputs and outputs also contain zero Cyrillic and zero Kana. This corpus
therefore provides neither Russian active-task reasoning coverage nor natural
Chinese/Japanese controls or final-prose coverage. It is not387 independent
language prompts. No unwanted token IDs exist for evidence-backed Han-row mask
coverage, and this zero-leakage baseline cannot establish a fix. No new merge,
GPU campaign, candidate ranking or quality-improvement claim follows. Keep the
targeted correction hypothesis open and the original head selected; do not
invent a reproduction to justify a broad adapter. The frozen corpus, empty hit
files and checker provenance remain private; the
[sanitized audit receipt](../../bench/qwen4_decode/receipts/20261210-retained-hanzi-audit.json)
records their hashes and these limits.


### R7 observer target discriminator: matched geometry exact, historical failure retained

The first observer qualification (040) stopped in the original, uninstrumented
`e12e899` arm: the first actual/cold request differed from its historical cache0
output after 83 identical tokens. Diagnostic OFF and ON never ran. Preserve
that result as **FAIL**; it supplies no model compute-overlap evidence.

Fresh-process discriminator 041 used the same actual AgentOps input (index23,
3751 tokens), cap128, greedy sampling, checkpoint1 and state/cache geometry in
four arms: selected source64 actualT1, e12 actualT1, e12 linearT8 and e12
micro4T8. All four emitted exactly the same 128 IDs and matched the four-owner
committed-state fingerprints. The three e12 arms additionally matched all30
full canonical GDN fingerprints, covering 65,863,680 recurrent+convolution
bytes at frontier L3878. Selected64 has the legacy four-owner observer only;
no full30 witness is claimed for that executable.

All four measured PP boundaries were `[768,1536,2304,3072,3747,3750]`.
The retained historical cache0 reference instead has
`[768,1536,2304,3072,3750]`. Selected64 actualT1 itself reproduces the same
historical divergence; therefore this bounded matched-geometry experiment
finds no e12-specific or micro-specific regression. The extra PP3747 boundary
is an observed difference, **not an independently isolated causal mechanism**.
The historical oracle is unchanged, and 040 remains a failed comparison.

[Sanitized source/ELF-bound discriminator receipt](../../bench/qwen4_decode/receipts/20261210-micro-target-geometry-r7.json)
retains all arm/request hashes, exact comparisons, historical divergence and
private evidence digests. Source `fda2937` persists rows before assertions.
This single input does not establish full task quality, live performance,
350K execution, STOP/reset or production qualification. Cold arm timings are
retained only for audit.

The corrected observer must use the explicitly pinned fresh same-geometry T1
target from041, keeping the historical comparison separate. The native
protocol has no RESET command: a second identical request is **hot/repeat**,
and its actual reuse, work, IDs and canonical state must match across arms.
Cold diagnostic ON/OFF bounds the whole request containing focused recording;
hot diagnostic OFF/original separately bounds code-generation cost. Neither
bounds an isolated focused window. The diagnostic runtime12f/ELF remains
frozen, and a build-time opt-in with default stubs is required before source
integration so normal Q8 code generation omits observer instrumentation.


### R7 closes selected64→e12 native gates; full 40-layer ownership and fused transport are negative (2026-12-10)

R7 used the exact R6 selected64 guard and a fresh owner/lease binding. The
cross-ELF wrapper now passes both inherited lock FDs 8/9 to the native child;
its actual process-launch function passed a CPU same-inode inheritance test
and a negative check-only test. Old R6/083 remains an immutable pre-GPU failure.
R7/005 selected64→e12 state passed eight matched committed-frontier cases,
four-owner park/readback, reset and 63 forced B8 rejections. Actual DFlash
coverage was A195/O265. STOP's asynchronous frontiers differed, so no
cross-ELF STOP state-equality claim is made for that row; R6 full-GDN and
odd/EOS proofs remain separate. R7/010 passed the 349000+16 capacity fixture
without expert streaming. R7/020 passed the two 64K clean prefill/nonregression
gate; it is not another full 28 or live throughput measurement. See
`bench/qwen4_decode/receipts/20261210-micro-selected-cross-elf-r7.json`.

The new full 40-layer architecture is executable and source-pinned on research commit
`0ea16f317ceeb8cfe8d5090e4129812cb6d15fd8`: four ordered rank graphs continue
HC→mixer→HC→MoE in cached local consumer planes, with persistent GDN state,
all 10240 experts resident, and canonical QSA/PLE islands. Its T1 and T4 screens
each matched 256 historical target IDs/work; T4 matched A159/O288. It is slower:
warm T4 windows 27.042→37.680ms, warm TG 1570.4→2149.1ms, pooled 73.6627→55.3011t/s.
Boundary import/export costs 27.942 ms per warm request and are inside TG;
removing them still leaves 550.758 ms extra latency. Actual T4 startup GPU3 free
memory was 1772 MiB before capture, not a 350K capacity qualification. Keep the
unchanged 352-phase path parked. Exact evidence:
`bench/qwen4_decode/receipts/20261210-full40-persistent-ownership-screen.json`.

Source `5b98259f9252ad9ccd92d4eb69ff693ca43c0051` changed 340 exchanges from four
kernel nodes to two, removing 680 nodes per rank while preserving payload and
unique phase inboxes. Its four-GPU oracle passed 166 cases and 65868800 words.
The complete same-ELF full 40-layer T4 comparison also matched all 256 target IDs/work
and A159/O288, but warm windows worsened 37.685→44.252ms, warm TG 2149.6→2485.5ms,
and pooled TG 55.11896→48.93902t/s. Boundary cost changed only 27.866→28.116ms.
This falsifies this combined one-CTA transport implementation; it does not
separate fence cost from lower copy parallelism or prove launch cost irrelevant.
Park the unchanged fused path. Late cancellation after the final successful
wait still needs an explicit lifecycle guard/proof before any promotion.
See `bench/qwen4_decode/receipts/20261210-full40-fused-collective-screen.json`.
Negative experimental runtime code remains on research branches; this journal
and receipt update does not import it into main.

R7 closed all 16 jobs: 14 returned 0, one failed 040 historical-control comparison,
and one invalid 006 reservation was rejected before execution. Fresh 007 passed;
041's matched-geometry discriminator is recorded separately and preserves 040.
There were no timeouts, unresolved jobs or cleanup errors. The guarded lease
exited 0; owner and worker were gone. Exact selected64 production recovered
healthy/loaded/idle and passed authenticated smoke plus unauthenticated
rejection. Private closure SHA:
`2c8cd13edf2e45b738438d74b9031a31575512828f411d148577152a45007695`.
`bench/qwen4_decode/receipts/20261210-r7-campaign-closure.json` retains every
terminal job/result hash. This is historical recovery evidence before the
separate fresh HTTP campaign, not an empty-KFD claim while production runs.
The 200 t/s goal remains open; next architecture selection must address dominant
T2/T3 complete-window latency and quantify occupancy, communication and barrier
cost before another full-runtime experiment.


### Min2 pipeline passes actual AgentOps at 117.23 t/s; installation is a separate gate (2026-12-10)

The fresh source e12 / ELF ae46a9d6 original-head HTTP window completed all eight
unchanged live tasks. Both repeats retain identical application trajectories
and final artifacts to selected64, with zero tool-argument errors. Actual
pooled decode is 117.226996 t/s (30504 tokens / 260213.1 ms), versus 104.021808 t/s
(30504 / 293246.2 ms), a 12.6946% gain. Input work remains 175212 fresh tokens.
Total live TTCR falls 512.906315→478.498763 s, ratio 0.9329165.

The 28-request frozen HTTP replay preserves application output and work,
12993 generated / 90331 fresh tokens. It reaches 114.175896 t/s against the
explicit selected64 performance reference 101.843498 t/s, ratio 1.12109165.
The raw harness retains MISMATCH / exit 1: its original target fixture used
different speculation, so offered/accepted counters differ. Independent raw
review confirms that these are the only differences permitted by the existing
frozen comparator. No oracle was edited after observing results. HTTP carries
no native output-ID dump; the separate native full-28 gate supplies that proof.

The window exited its lease with code 0, closed its owned candidate and forward, retained no
task containers/volumes and restored exact selected64 healthy/loaded/idle with
authenticated checks. Source e12 is already an ancestor of published main.
The concrete kernel release plus freshly qualified MTP1207 alternate is
admitted, but installation, installed 28-request replay and final readback remain a
separate operation. The active live drafter here is DFlash2, not MTP1207.
The goal remains >=200 t/s; the next architecture must improve complete windows,
including dominant narrow execution. [HTTP receipt](../../bench/qwen4_decode/receipts/20261210-micro-min2-http.json)
retains exact identities, raw failure status, performance denominators and
private evidence hashes.


### R7 observer component clocks pass; build default now omits instrumentation

Four independent native component jobs030–033 pass on physicalGPUs0–3, each
masked to logicalGPU0. Every card validates four graph replays and8192 exact
synthetic integer outputs, then supplies64 clock brackets (32 before/32 after),
22 phase records and8 sampled bodies with **zero dropped records**. Queried
wall-clock rate is25000kHz on all four cards. Minimum measured round trips are
1921/1915/2148/1988ns; fitted rate intervals and every raw log digest are retained
in the [component/build receipt](../../bench/qwen4_decode/receipts/20261210-micro-observer-component-build-r7.json).
All four job lifetimes overlap for1.222837013s. This establishes concurrent R&D
execution and the synthetic mailbox/clock/log contract, not model compute overlap.

Source `0e56325` adds explicit build opt-in
`STRATA_QWEN4_MICRO_TRACE=ON`; defaultOFF compiles empty device hooks and rejects
runtime tracing requests. Separate coherent OFF/ON full-engine builds pass in
62.16/62.77s. Each retains146 objects, with only native_mmvq changed and145
objects identical to its pinned preceding build. The complete defaultOFF HIP
fatbin (4,635,016bytes) and gfx906 code object are **byte-identical to original
e12**, proving ordinary Q8 and the other kernels in that TU retain their device
code. Opt-in ON preserves every frozen12f device instruction, kernel descriptor
and AMD metadata entry; its compilation-unit identifier and associated symbol
hash tables differ, so the complete ON code object is not labelled identical.
These are build/code-generation checks, not new model qualification.

Corrected qualifier `a2f672a` is prepared on nc-lab only. It passes the retained
041 target-reference admission, four mutated-contract refusals and seven clock
reader tests; independent source review found no concrete blocker. Its future
model packet retains the frozen12f runtime/ELF and explicit cold/hot semantics.
No042 GPU job was submitted: R7 was closed and fresh HTTP release work has
priority. Actual model timeline/overlap and its bounded original/OFF/ON timing
controls remain pending. Affine clock interpolation, uncertainty, conservative
sample interiors and missing/dropped-record refusal remain mandatory; sampled
bodies in flight do not establish continuous instruction issue or occupancy.

### 2026-12-10 — reprice the existing adaptive policy on the micro4 curve

R8 job080 completed the frozen OFF–ON–ON–OFF screen. All eight requests
preserved canonical target IDs, input/work/finish and paired PP read geometry.
The existing cost flag was slower: pooled TG85.4017→83.3157t/s (−2.44%),
with the two warm-index18 latency ratios1.0271 and1.0310, exceeding the
frozen1.01 ceiling. PP ratio0.9962 passed. Each arm generated1024 tokens;
OFF and ON each generated2048 tokens from13930 freshly read input tokens.

Both ON arms had only one usable T4 cost sample before the warm request,
versus the frozen minimum of three; neither warm request visited T4. Thus
`INCONCLUSIVE_UNTRAINED` is the declared scientific decision, alongside the
observed negative TG result. The affine fallback and lack of exploration
leave a specific untested question about a trained T4 price; they do not
justify a speedup claim or relax this result. No full28 canary was queued and
the selected policy remains unchanged. Earlier job050 never executed after
its dependency failed; fresh080 preserved the same plan and thresholds.
The [actual screen receipt](../../bench/qwen4_decode/receipts/20261210-width-cost-micro-screen.json)
records all four arms, retained raw hashes and an independent recomputation.
This is not a campaign closure or a new live/state/capacity qualification.

The preceding frozen preflight used the following causal argument.
The serial-verifier width-cost experiment was neutral on full28 (100.965596
versus100.970853t/s), so its two-prompt gain did not justify promotion. The
new minimum-two-row micro-pipeline changes the measured cost curve materially:
its4195 noninitial full28 windows have T3/T4 means22.409/23.512ms,
T5/T6 means27.532/28.864ms and T7/T8 means32.909/34.369ms. The extra row costs
only1.103,1.332 and1.460ms at these steps. These are native run+commit/output
measurements, excluding the next drafter call; pooled TG remains the outcome.

Exact source `e12e899` already admits `STRATA_DFLASH2_COST_BY_WIDTH=1` with
MICRO4, adaptive DFlash2, spec8 and PW0. No new runtime or estimator is needed.
The existing flag uses recent per-width medians after three post-first-visit
samples, with affine fallback for unmeasured widths; it also observes the
completed cost before the next width choice. This full existing behavior is
the treatment, not an isolated median-estimator ablation. There is no forced
exploration. Acceptance and measured drafter cost still determine whether the
cheap even-width step is worthwhile; aggregate means do not establish a
counterfactual speedup.

Frozen plan `955d957476176d610df03d4596d336a7b671d97ab98ed99a293d1a57bd84ed37`
uses the same e12 ELF, MICRO4 profile and original target weights, with only
the existing cost flag added. Four fresh native processes run OFF–ON–ON–OFF;
each executes actual AgentOps indices2 then18 at cap512. Exact canonical
output IDs, input/work/finish and paired PP read geometry are required.
Accepted/offered and chosen-width counts may change with the treatment.
Before any GPU execution, advance to a separate paired full28 canary only
for pooled TG gain>=2%, each ON warm-index18 TG time<=1.01×the mean OFF warm
time, pooled PP time<=1.02×OFF, and at least three measured samples for each
of T2/T3/T4 before the warm request in both ON arms. Insufficient training is
inconclusive. A full28 diagnostic still requires the retained state, capacity,
live task and installed replay gates before selection.

At preflight the local packet was frozen but not uploaded or queued. Sixteen CPU checks
cover actual retained-log parsing, explicit profile admission, target/work and
PP-boundary rejection, allowed draft-trajectory changes, and synthetic
advance-gate failures. An independent source review found no concrete
causal or lifetime blocker; no GPU or performance claim follows. Future
actual-T1 state-reference derivation removes MICROPIPE only along with the
drafter, keeping the pinned e12 ELF/weights and clean candidate unchanged.
The current frozen HTTP/promotion packet is unaffected.
[Preflight receipt](../../bench/qwen4_decode/receipts/20261210-width-cost-micro-preflight.json)
records the source, artifact and evidence hashes.

### R8 bounded T4 exploration after the changed micro4 cost curve

The new default-off source `8595119` adds a causal, bounded intervention to the
existing width estimator. It allows16 ordinary eligible choices first, spaces
forced T4 choices by at least16 further eligible decisions, and stops after
three usable T4 samples, four forced choices or150ms observed forced-window
cost. It uses only available proposals/current margins and completed timing.
The150ms limit stops future choices; it is not preemption of an executing call.
Its coherent e12-derived build retains145 of146 objects, changing only generate.

Job110 passed every frozen screen gate. Fresh same-ELF OFF–ON–ON–OFF runs of
indices2 then18 generated2048 tokens per condition with exact target/work/finish
and PP geometry, also matching the retained selected-e12 control. Pooled TG
rose86.0367→89.8577t/s (+4.44%); warm latency ratios were0.94712/0.94786 and PP
ratio1.00492. Each ON process used two interventions costing47.147/47.131ms;
T4 was trained before the warm request and no additional intervention occurred
there. Independent raw reviews reconstructed all13 files, eight rows and gates.
The unchanged080 result remains negative and undertrained.

The admitted same-ELF full28 continuation120 preserved all12993 generated and
90331 fresh tokens, finish/work and PP read geometry. Its gain was smaller:
112.7526→113.9844t/s (+1.0925%), saving1245.3ms of pooled decode time.
PP59646.8→59688.9ms (+0.071%). The ON process used its four lifetime choices,
120.734ms total, without abandoned choices or budget reset. All56 requests across both arms
remained fully resident. This is a diagnostic result; new state,
capacity and live AgentOps qualification are absent and production remains e12.
The native arithmetic implementation is the primary next track.
[Evidence](../../bench/qwen4_decode/receipts/20261210-bounded-width-exploration.json)
retains both stages, build/plan/raw hashes and independent reviews, without
promoting the two-prompt gain to a full-corpus or live claim.

### R8 numerical discriminator — resident W8A8 expert replacement

A new isolated component probe converted the decoded original expert weights
into native Q8_0 while retaining the actual native Q8_1 activations, routing,
SwiGLU and ordered top8/shared combine. All48 route entries from the three
retained T2 frames (layers0,10,32;39 distinct banks) were used. This is separate
from the earlier12-route CPU proxy. Source `0bedbed` links the exact e12 native
libraries; it does not change ordinary runtime dispatch or production weights.

Job094 passed original-capture bit equality, independent Q8 arithmetic stage
oracles, each arm's eager/captured byte checks, input/bank readback and canaries.
The largest independent stage NRMSE was8.43e-8; the CPU ordered combine was
exact. Full local output NRMSE against the original weights was0.23684%,
0.79040% and0.87123% (cosine>=0.999962). These are local numerical screens;
the down oracle consumes actual native SwiGLU-quantized activations and does
not establish whole-model quality, state/STOP or350K capacity.

The frozen advancement rule did not pass. Full-pipeline ABBA time summed
0.367356→0.344194ms across the three frames (−6.305%), with7.721µs mean
saving per layer, below the required15% and15µs. Savings were0.956,5.039 and
17.166µs. Explanatory GU/SwiGLU timings regressed11.741 and6.316µs on the
IQ4_XS/Q4_K frames, while Q5_K improved1.855µs; Q8 down saved11.222–15.191µs.
The full pipeline includes activation quantization, resident planning and
combine; these isolated phase savings are not added into a verifier claim.

Full W8A8 replacement is parked, with no runtime advancement. Its header-derived
expert-bank replacement alone adds2.87–3.83GB per owner before unchanged
state/dense/PLE/drafter/graph memory. The distinct next numerical discriminator
is lossless Q4_K affine metadata and dual signed-nibble activation planes on
actual Q4_K GU inputs, preserving original codes rather than extending this
result to IQ/Q5/Q6. The
[actual W8A8 receipt](../../bench/qwen4_decode/receipts/20261210-moe-w8a8-actual-component.json)
retains all three ABBA pairs, byte budgets, fixed limits and independent raw
review. The installed e12 MICRO4/original-head release remains unchanged;
>=200 real AgentOps tokens/s remains open.

### Next ownership decision: permanent TP2 pairs versus persistent compute (CPU model)

The next materially different candidate is two permanent20-layer TP2 pairs,
not EP helpers on four serial owners. The source-bound
[pair ownership budget](../QWEN4_PAIR_OWNERSHIP_BUDGET.md) preserves full K,
paired HK8/HV16 state, canonical PP4 prefill/QSA/PLE ownership and a complete
pending `R+BO+inject` handoff after layer19. At T4, logical aggregate peer
payload falls21,645,312→7,542,912 bytes, but the serial phase chain is352→353.
Exact byte inversion of the four observed foreign MoE banks gives additional
half-bank bytes `[2432696320,2365587456,2843738112,2432696320]`; heterogeneous
quantization is preserved and owner originals remain borrowed. These are
allocation/transport calculations, not a TP2 runtime or350K capacity PASS.

The independent CPU validator matched all16 plans and32,836,752 single-writer
words against frozen communication probe `dd0cf04`, all40 full-shape Q8 policy
cases, observed TP4 bank extents, paired state and whole-Q8 bijections. The
actual Radeon Pro VII hardware record has60 CUs; use compiled resource limits
and actual device properties for any resident-grid launch. No GPU work was
performed for this model. See
`bench/qwen4_decode/receipts/20261210-pair-ownership-cpu-model.json`.

Predeclare the discriminator before a large rewrite: the stable T3 zero-compute
pair schedule should fit3.795ms, the remaining15ms allowance in an explicitly
optimistic model that halves every measured22.409ms baseline cost. This is a
planning screen, not an additive or mathematical compute bound. A slower
schedule requires a measured phase/barrier reduction before repeating it in
the full model. A genuinely persistent alternative can keep all40 HC/MoE and
30GDN layers in12 compute segments around QSA/PLE islands, but a straightforward
HC implementation alone needs400 grid-ordering points. It therefore needs
resident-grid progress and complete barrier-cost evidence, not another claim
based on fewer launches. Actual transport measurements and runtime selection
remain pending; the next hardware lease must use the final selected identity
after the separate production rollout.

### R8 complete transport floor: unchanged TP2 phase schedule parked

The first e12-bound hardware campaign tests complete transport schedules
before another full-model rewrite. Frozen `dd0cf04`/ELF`bc4f8525` passes all
nine T2/T3/T4 graph arms and611,578,560 exact source/payload/canary/epoch words.
TP4→TP2 pair→TP4 controls remain within0.86% max/min. T3 pair time5.507507ms
versus mean TP4 control6.861412ms saves1.353905ms, but exceeds the predeclared
3.795383ms planning allowance by1.712124ms. T2/T4 pair times are5.213721 and
5.644641ms. This is a zero-compute host launch+drain envelope, not an additive
engine breakdown or model/TG/state/capacity qualification.

Park the unchanged353-phase TP2 runtime rewrite. A new complete-window
cooperative transport candidate keeps16 parallel copy CTAs and makes actual
resident-grid admission mandatory; it must pass precise future-epoch and
late-cancel signatures,18 reset cases and the predeclared absolute T3 budget.
Its frozen method and limits are in
[the transport decision](../QWEN4_TRANSPORT_WINDOW_DECISION.md).
The [hardware receipt](../../bench/qwen4_decode/receipts/20261210-transport-window-floor.json)
retains exact raw/build identities and an independent17-file review. R8
recovery remains bound to installede12; this measurement does not close the
lease or modify selected production.

### R8 cooperative full-window transport: correct but slower

Frozen `36bd433`/ELF`48d36e15` preserves16 parallel copy CTAs and passes all
18 full-schedule arms,18 strict pre-cancel/future-epoch/late-cancel reset cases
and1,534,505,040 exact words. Actual four-device admission is60CUs,
7blocks/CU,31registers/thread, zero static LDS/local bytes; no unsafe grid
fallback runs. The exact T3 TP2 graph/cooperative comparison is5.434740→
6.872401ms (+1.437661ms,+26.45% latency). TP4 is6.904314→8.449299ms
(+1.544985ms,+22.38%). All six width/plan comparisons regress with stable
controls. Fewer launches alone do not satisfy the absolute budget.

Park this unchanged cooperative barrier mechanism. This isolates a complete
zero-compute transport execution choice; it does not isolate grid-barrier,
fence or copy latency, nor qualify any model, state,350K capacity or TG.
A new distributed engine requires a material phase/dataflow reduction.
See the [negative receipt](../../bench/qwen4_decode/receipts/20261210-persistent-transport-window-negative.json)
and [method/decision](../QWEN4_TRANSPORT_WINDOW_DECISION.md). R8 remains open
for independent corrected observer and frozen width-cost policy experiments;
its operational recovery target remains installede12.

### R8 micro-pipeline compute observer: bounded overlap evidence

The corrected observer job070 passes with source12f7daf / diagnosticELF f2faee8b,
compared against the exact e12 originalELF ae46a9d6 and diagnosticOFF. The
qualifier a2850ae consumes actual ordered native response frames to collect
width diagnostics; an offline replay of five retained real rows/logs and13
negative mutations closes the missing-field error in retained failed job042.
That failure and job040's different historical cache0 target mismatch remain
unchanged. This run uses the separately pinned job041 actual-T1 target with the
same3751-token checkpoint1 prefill geometry, not a relabelled historical oracle.
[Receipt and exact hashes](../../bench/qwen4_decode/receipts/20261210-r8-micro-compute-observer.json).

All three arms emit the same128 target IDs, work, finish, prefill boundaries,
four canonical owner-bank hashes and all30 GDN states. Their cold speculation
counters are86/294. The second request is explicitly a hot repeat, without
RESET:3747 tokens reused, four read,128 generated and78/350 counters. It is
compared against the paired actual original arm. Selected64's older observer
does not provide an all30 cross-ELF witness.

The whole cold recorded request takes1675.0ms original,1680.1ms diagnosticOFF
and1683.4ms diagnosticON. Cold ON/OFF is1.001964; it bounds only this complete
cold/graph-mixed request, not the isolated focus window. Hot diagnosticOFF /
original is1.003771 (1863.1/1856.1ms); hot ON/OFF is1.002093, with focused
recording already disarmed. These are single matched diagnostic controls, not
new clean throughput results. The production binary remains unchanged; ordinary
builds omit the observer unless explicitly compiled in.

The retained focus is fixedT8 window3 of request23, position3754. All four cards
have32 pre and32 post clock brackets, zero dropped samples and feasible affine
constant-frequency mappings. Maximum endpoint uncertainty is2.352us. Replaying
the exact rational reader locally reproduces the retained timeline byte values.
Conservative interiors of sampled Q8 dot/reduce/write bodies prove at least
two-card overlap for0.986589ms and three-card overlap for0.063272ms. No
four-card overlap is proved by these sparse samples. This does not prove that
four-card overlap never occurs; LDS preload, other kernel families and continuous
instruction issue/occupancy are outside the claim.

The phase markers expose the remaining fixedT8 budget without interpreting
stage envelopes as continuous useful compute. Four two-row groups spend
16.957/17.279/16.275/17.844ms inside the respective GPU0/1/2/3 compute envelopes.
Each group costs roughly4.00–4.54ms. Initial consumer waits are3.898,8.049 and
12.061ms on GPUs1/2/3. GPU2 adds0.929ms waiting between later groups. GPU3's
post-group tail is2.500ms and its complete measured stage is32.544ms. Payload
plus publication totals stay below0.191ms on each card. These measures support
prioritizing local compute plus pipeline fill/drain over merely reducing
boundary-copy nodes. They do not assign the remaining envelope to HC, MoE or
QSA individually. The representative adaptive distribution remains dominated
byT2/T3, so fixedT8 evidence is not substituted for the full28 corpus.

Next: test a materially different local arithmetic path with an explicit target
identity. The opt-in HC W16A16/DOT2 prototype must measure actual frames, preserve
F32 norms/recurrent/residual operations, and qualify its own prefill/T1/spec and
SAVE/cache boundaries. No new arithmetic profile or diagnostic binary is
promoted by this observer receipt. The>=200t/s goal remains open.

### R8 native arithmetic discriminator: actual gfx906 instruction rates

Frozen `8e7c4a1` / ELF `48797f36` passes all44 final-output oracles across
four independently scheduled physical cards:307,758,336 compared words and
880 retained timing samples. The four jobs overlap9.5305s; their sample/case
envelopes are not synchronized, so their rates are not added into a four-GPU
throughput claim. Independent review rehashes166 retained files and replays
all44 driver/analyzer cases. No clock/submission criterion is flagged; all44
cases lack power readback, so no energy claim is made.

Per-card A16 medians span37.462–37.874TOP/s for SDOT4,76.941–76.976TOP/s for
SDOT8,76.936–76.977TOP/s for UDOT8,18.811–19.038TFLOP/s for FDOT2 and
9.392–9.516TFLOP/s for HPA. The logical read+write HBM-copy arm spans
752.0–762.4GB/s. Actual sampled SCLK across A16 cases is1.316–1.348GHz;
these are empirical kernel observations, not marketing or architectural peaks.
A1 single-wave medians are approximately4.838ns/vector-instruction for SDOT4,
5.581ns for DOT8 and4.466ns for FDOT2/HPA, including loop/launch/writeback.
They do not isolate instruction latency or exact cycle counts.

The observed arithmetic ratios justify bounded real-frame HC DOT2 and MoE
conversion discriminators, not an engine-speed prediction. Mixed-format
weights, activation conversion, reduction/state quality and full runtime costs
remain decisive. The paired EP2 replicated-body experiment separately targets
a material decrease in exchanges; it must retain coherent prefill/T1/spec
math and real state/capacity gates. The>=200t/s goal remains open.
Evidence: [native arithmetic receipt](../../bench/qwen4_decode/receipts/20261210-vega-native-arithmetic-roof.json).


## Owner direction — quality-constrained arithmetic frontier (2026-12-10)

Owner explicitly authorizes numerical/precision changes, quantization changes
and reordered arithmetic when they improve real task completion time without
quality regression. This supersedes the earlier absolute preservation of
original reduction order, quant bytes and old-target token/state fingerprints
for declared numerical candidates. Keep the existing exact path as a useful
reference, not as the only admissible optimization. Do not silently relax the
meaning of existing exact receipts. A new numerical target gets its own
reference and an honest specification of its arithmetic; preserve coherent
prefill/decode/commit semantics and compare actual task outcomes and TTCR,
not the old target's token count as an artificial quality gate.

Current e12 actual native28:12993 tokens/115218.7ms,4195 noninitial windows.
Count-weighted verifier+commit sums about99949ms (23.826ms/window), including
47766ms at T2/T3. With the observed residual overhead and fixed emitted work,
200t/s needs about11.846ms/window or 50254ms total decode savings. Actual live
117.227t/s needs41.39% shorter decode at unchanged work. These are budget
calculations, not measured speedups. Earlier source64 warm T4 diagnostic
kernel budgets: routed7.515ms, Q8 dense/shared/head5.863ms, HC4.690ms out of
31.117ms. Refresh stage/operator/ISA/counter attribution on the min2 pipeline;
do not add serial component savings to overlapped critical path. The Q8 T5
actual shared-down PMC experiment has virtually identical HBM bytes
(1118784 vs1119680) yet LDS-wait counts489816 vs19926 and diagnostic kernel
56.72 vs11.52us. It disproves a blanket bandwidth-only explanation, not a
model-wide arithmetic-only proof.

Prioritize substantive arithmetic/dataflow hypotheses in parallel:

A. Native DOT2 HC and other BF16/F32 linear projections. Current HC dot8u
expands BF16 and executes eight scalar FP32 FMAs. Historical HC_Q8 weight-only
dot8q still performs eight scalar FP32 FMAs; its old negative result does not
test W8A8 DP4A. Try packed FP16 operands with v_dot2_f32_f16 and FP32 accumulation,
and true W8A8 HC down/up with fused activation quantization. Relax artificial
per-lane reduction trees and FMA/reassociation constraints in declared variants.
Keep sensitive recurrent state, norm/softmax accumulation and residual ranges
in FP32 initially; selectively lower other precision where measured useful.
Do not globally enable the previously failed blanket prefill FP16 path.

B. Simpler integer-dot expert formats. K-quant native Q4/Q5 code unpacks
nibbles/high bits and scale/min fields at runtime, performs both weight dot
and repeated all-ones activation dot, and combines separate FP32 correction
sums. Compare resident symmetric W8A8 Q8_0/packed planar, precomputed affine
block parameters/activation integer sums, fewer scales with calibrated larger
groups, and direct packed W4A4 via gfx906 v_dot8_i32_i4 where quality permits.
Native signed int4 requires correct centered/affine representation; IQ4_XS
and Q5/Q6 require a separate representation decision. Measure actual gfx906
DOT8 and DOT2 throughput/ISA, not hypothetical headline TOPS. Include outlier
handling and mixed layers/roles when beneficial; no blanket lower-bit mandate.

Owner CPU recon sampled the first captured T2 frame at layers0/10/32, first
two routed experts of each token (12 route rows,10 distinct experts across
layers,20013056 raw native weight bytes). Dequantized original weights with
approximate Q8_1 activation rounding and FP32 GU/SwiGLU/down proxy; candidate
weights re-encoded using installed gguf quantizers. Q8_0 weight NRMSE was
0.329/0.546/0.544%, expert-output NRMSE0.589/1.114/1.021%; Q5_0 output
4.925/5.993/6.423%, Q4_0 output10.149/12.014/11.960%. This is a small
CPU hypothesis discriminator, not native kernel parity, speed or model quality.
Pinned original target and capture hashes remain in the private recon note.
Whole routed bank replacement by Q8_0 needs 8556380160 bytes per owner,
increments3825205248/3690987520/3690987520/2868903936 over original raw banks
(13.109375GiB aggregate). Replacing banks may fit actual device budgets; retaining
both complete representations does not fit the aggregate budget. Test partial
placement and conversion lifetime, prefill and real 350K capacity. The added
HBM traffic must be outweighed by cheaper execution.

C. Reprice TP/EP under numerical freedom. Local rank sums before cross-rank
return, native reassociated split-K reductions, FP16/quantized exchange and
larger fused consumer chains no longer need to reconstruct every historical
top8 slot/lane tree. Price complete windows including collective bytes,
barriers, critical-path overlap and register/occupancy effects. This is a new
mechanism, not repetition of the exact full40/EP/TP losers. Combine only
measured useful changes with min2 micro-pipeline. Also explore cheap full-vocab
head candidate generation with bounded higher-precision rerank if actual
head cost justifies it; do not sacrifice multilingual/code capability.

Acceptance for numerical research: screen actual activations/weights and
instruction/resource counters, then judge new arithmetic by independent
actual AgentOps task completion, semantic quality, live TTCR and decode rate,
not bitwise equality to old target. Include held-out diverse real tasks,
sampled/code/tool behavior and long-context/state stability; retain all task
failures. A same-target speculative verifier should reproduce the new
reference, rather than accidentally accepting an inconsistent target across
widths/rollback. Do not use longer output, lower task budget, or failed work
as a TG gain. Preserve the existing quality/capacity functionality and qualify
the faster candidate as a new explicit precision profile. No global
fast-math blanket; pursue the best measured local or combined mechanism.
The >=200t/s single-stream actual AgentOps objective remains; 150 is a waypoint.
Continue the current qualified e12 promotion and independent weight work.


## Owner direction — Vega20-native arithmetic first (2026-12-10)

Choose the most profitable arithmetic first, then make that arithmetic
deterministic. Do not spend the frontier budget preserving historical MMQ
arithmetic. The owner explicitly extends this direction to BOTH prefill
and decode. Previous prefill production remains the comparison baseline,
not an immutable arithmetic restriction. Small measured numerical divergence
(e.g. ~0.5% under a declared relevant metric) is acceptable for substantial
speedup when task capability and actual quality do not regress. Do not
confuse tensor NRMSE, token divergence, perplexity and task success.

Native gfx906 ISA confirmed against AMD Vega7nm ISA (2019), LLVM gfx906
assembler docs and the installed amude LLVM23 llvm-mc:
v_dot8_i32_i4 / v_dot8_u32_u4, v_dot4_i32_i8, v_dot2_f32_f16 all assemble.
No native DOT8 use was found in the current runtime source. Extend the
existing hardware roof probe to measure DOT8 signed/unsigned and FDOT2
against SDOT4, ordered HPA and HBM on actual cards. Instruction packing alone
does not establish 2x throughput. Measure independent-accumulator issue
rates, dependent chains, register/LDS costs, concurrent four-card clocks and
real complete operator latency. Use disjoint GPU workers for component tests.

The first native arithmetic candidate is NOT blanket W4A4. Preserve Q4_K
integer codes in a new contiguous signed-nibble plane, w = a*c+b with
c=q-8, a=d*s, b=8*a-dmin*m. For the existing A8 signed integer x, let
h=x>>4 (arithmetic floor), l=(x&15)-8; x=16*h+l+8. Each full group dot is
16*SDOT8(c,h)+SDOT8(c,l)+8*sum(c), with SDOT8 summed across its 8-value
chunks. Group result is d_x*(a*dot(c,x)+b*sum(x)). Precompute weight sums
and affordable affine metadata offline; quantize/pack activation planes
and integer group sums once, reused by all routed experts. Compare against
a newly defined direct DP4A W4A8 variant too. Both avoid reconstructing the
historical per-lane floating corrections. Two DOT8 planes have the same
nominal main-dot instruction count as DOT4 on A8, so the win must come
from reduced weight unpack/correction/scale overhead and reuse, not a
fictional 2x operation count. Keep the FP32 group epilogue deterministic,
measure metadata bandwidth, and design separate narrow/bulk tiles with
one numerical specification. Q4_K GU exists in24 of40 layers (8..31);
IQ4_XS, Q5_K and Q6_K are distinct native formats and need explicit
codebook/bitplane or requantization decisions. Do not reinterpret them
as signed INT4.

Owner CPU evidence on actual original T2 routes at layers10/20/23:
12 routed entries,9 unique expert banks,17104896 raw bytes. Exhaustive
4096 signed i4*i8 scalar decompositions PASS;786432 actual GU group integer
dots exact;25165824 reconstructed weight elements NRMSE0; grouped affine
split-dot vs FP32 dequantized matvec NRMSE0.00007614%. This is a CPU
numerical proxy, not native device equivalence or measured performance.
A4 group32 activation-only gives10.833% full expert-output NRMSE vs W/A8
proxy; group16 gives9.233%; preserving top1/top2 magnitude in each group
gives8.791/7.637%; two residual A4 planes1.162%. Down stays original W/A8.
Uncalibrated A4 is NOT a near-lossless candidate on this sample.

For more aggressive one-plane W4A4, use actual held-out activation
calibration, group-size/scale optimization, SmoothQuant-style channel
scaling, or foldable local rotations where Qwen4 geometry permits.
Consider A4 plus a selective residual plane, W4A8 affine, W8A8 packed
and FP16 DOT2 as competing precision/performance points. Full-model
rotations cannot be copied blindly across HC, GDN recurrence, PLE or
SwiGLU. Use original higher-precision weights if requantizing to a new
low-bit format; distinguish a lossless code repack from double quantization.
Evaluate end-to-end live task quality, TTCR, prefill and decode, including
350K state/capacity. Preserve one stable new arithmetic across widths,
prefill chunks, speculative reject/commit and restore; exactness to old
MMQ is diagnostic, not admission. Give the highest-throughput qualified
numerical profile its own reproducible target identity and oracle.

References: AMD Vega 7nm ISA, LLVM gfx906 VOP3P; QServe (arXiv:2405.04532)
for format/kernel co-design, SmoothQuant (2211.10438), QuaRot (2404.00456)
and SpinQuant (2405.16406) for outlier mitigation. These papers are
mechanism donors, not Qwen4 or Vega20 performance evidence. Use actual
hardware to rank the candidates. The existing200t/s goal remains open.

Owner prepared a standalone extension of the existing roof probe, including
signed/unsigned DOT8 and FDOT2, updated analyzer work-unit accounting and
integer/FP32 output oracles. CPU hipcc compile/link on amude succeeded with
gfx906 offload bundle; GPU execution is pending the current campaign owner.
The private RECON directory `vega20-native-roof-recon` contains
`native-roof.patch`, the complete sources and `receipt.private.json` with
CPU sample hashes. Reuse this rather than starting the roof harness again.
The patch is a research input, not a production dispatch change.


## R8 HC W16A16/DOT2: numerical closure, complete-chain rejection (2026-12-10)

The opt-in main40 HC prototype `688cf5a6ce8caf6d4964a23819bc54fa22808358`
converts 240 HC matrices into FP16 in the existing weight arena, assigns distinct
runtime kind 6 and versioned math identity, and keeps residual/RMS/recurrent
arithmetic FP32. Its coherent build covers all typed prefill/T1/spec consumers;
the full runtime was not executed. The failed initial 314 build remains retained.

Owner-queued 100–103 executed four disjoint native gfx906 component shards.
All exact BF16 capture, canonical FP32 R/RMS, independent FP64, new-target
prefix/materialized-prefill/Q8-image, guards and changed-input graph A/B/A
oracles passed. Maximum change from the original mixed output is NRMSE
0.000144259178216; minimum cosine is 0.999999989596. These are operator results,
not language quality or 350K qualification. Widths 1–7 are prefixes of two actual
T8 windows at layers 0/3/20/39, both HC halves. PP4 disk SAVE/RESTORE remains
unsupported; only its negative admission is required in a future model gate.

The frozen speed discriminator failed at every width. For eight complete HC
reads, T2 increased 332.960→1018.560 microseconds (0.326893x) and T3 increased
383.919→1060.240 microseconds (0.362106x). Neither meets the required 10% saving.
The unchanged prototype is parked; no full-model or live experiment is justified.

Actual linked code-object inspection corrects the resource interpretation:
norm/down logical metadata reports 37 VGPR (Window) / 42 VGPR (Batch), while both
kernel descriptors encode 132 allocated VGPR/thread. The same code object is
present byte-for-byte in the measured probe and unexecuted runtime. LDS 32912 B
alone limits this entry to one 256-thread CTA per 64 KiB CU. These are static
resource limits, not measured occupancy. The prior 37 VGPR report must not be
read as physical allocation. Phase attribution is still unmeasured.

Source inspection identifies a materially different next discriminator:
pack normalized FP16 operands once per row, then consume small K tiles. The
rejected entry repeats full RMS/packing in 65 CTAs and holds the full operand
tile; the original narrow BF16 baseline already overlaps norm/down/up in one
persistent grid. Any successor must retain explicit math identity, phase
controls, old/new complete-chain timing, and early 64K prefill/state/quality
gates. DOT2 instruction throughput alone is not evidence of model benefit.

Receipt: `bench/qwen4_decode/receipts/20261210-r8-hc-dot2-component-negative.json`.


## R8 orderly closure and native-arithmetic handoff — 2026-12-10

R8 closes all 20 immutable submissions: 18 processes return zero, the original
042 observer qualifier fails on its missing `diagnostics` field before the
diagnostic ELF runs, and dependent 050 is skipped before launch. Both failures
remain retained; corrected 070 and independent 080 have separate receipts.
No job times out, no cleanup error remains, and the worker reports no pending
or unresolved jobs. A zero return code does not convert the retained transport,
HC or W8A8 performance negatives into advancement.

After the final full28 width-policy experiment, an explicit finish closes the
worker with 385.788 seconds of its original deadline remaining. The unchanged
guard exits zero and restores selected source e12, ELF ae46a9d6 and config
860168c0. All 17 installed selection pins, loaded/idle health, actual engine
identity, frozen installed CPU authentication probe and unauthenticated
rejection pass. Old owner/worker processes are gone. Production holds GPUs
after restoration; this is not a current empty-KFD claim.

The full28 policy result is retained as native evidence; state, 350K, 64K and
fresh live qualification are deferred, and production selection is unchanged.
The next primary implementation is native arithmetic for decode and prefill,
using qualified e12/MICRO4 as the old-arithmetic control. The unfinished paired
EP2 body remains supporting source, with no new unchanged-exact hardware
campaign. [R8 closure](../../bench/qwen4_decode/receipts/20261210-r8-campaign-closure.json)
binds all 20 job/result identities and the 84-file private recovery capture.


## R9 — HC pack-once numeric closure; narrow complete chain still slower

The default-off `1bf889f` dataflow packs normalized FP16 operands once per
row/head and uses an 8 KiB tiled down projection. It retains the up/mix entry.
R9 jobs 010–013 failed the independent packed-image check before timing. The
linked ISA exposed a reference error: `v_fma_mixlo_f16` rounds the last product
directly into FP16 and adds positive zero, whereas the host check introduced an
extra FP32 rounding and preserved a negative-zero sign. Host-only correction
`9db5148` passed 253,952 boundary checks and 65,536 actual first-row operands;
nine old-reference differences were independently reproduced. Failed runs
remain retained. All GPU kernel bytes and the unexecuted runtime ELF are unchanged.

Fresh jobs 020–023 ran as four disjoint physical-GPU components. The corrected
packed bytes, canonical F32 R/RMS, retained-profile outputs, inactive scratch,
canaries and 24 width/mode graph A/B/A cases passed. Inputs remain 16 actual T8
frames at layers 0/3/20/39, both halves; T1–7 are their prefixes. Raw nine-event
samples were retained and independently recomputed.

Complete eight-HC T2 cost was 333.040us original BF16 versus 560.800us pack-once
(+68.39% slower); T3 was 384.640 versus 556.879us (+44.78%). Against the rejected
retained FP16 implementation, pack-once saved 44.85% at T2 and 47.35% at T3.
The frozen at-least-10% saving versus original BF16 at both T2/T3 therefore
fails: park this unchanged path and do not spend a full-runtime gate on it.
T7/T8 component costs improve, but they do not rescue the dominant narrow gate.

Prepared phase diagnostics isolate a useful next question, not an additive
model budget. At T2, retained norm/down 640.962us became norm/pack 46.880 plus
tiled down 146.720us; unchanged up remained 406.880us for eight HC halves. At T3,
new phases were 47.360/147.200/386.240us. Up alone exceeds the old complete chain.
Inspect actual up-kernel loads, reductions and grid work before another
prototype. This is a joint dataflow/resource change, not isolated proof of a
register or occupancy cause. No model speed, wide-prefill, 350K or task-quality
claim follows; two-row batch reuse still requires an early 64K prefill gate.
Old-target tensor differences remain diagnostic under the owner's native
arithmetic direction. Receipt:
`bench/qwen4_decode/receipts/20261210-r9-hc-pack-once-negative.json`.

Root independently rehashed all 26 retained files (583478 bytes), recomputed 1152 whole-chain event samples plus 360 prepared-phase samples from 988 JSON rows, and confirmed the T2/T3 regressions and 24 logged graph cases. Review receipt SHA256 `6e26f33edbc1a18c9f973122e07fba68664706293b70d5bab0d60733360f51be`; this is retained-data verification, not a second GPU execution or fresh task-quality result.


### R9 HC up_rows8: complete-chain component advancement (2026-12-10)

The serial up-projection diagnosis now has a positive hardware discriminator.
Source `e876ebde` changes the projection dataflow to eight lanes per output,
preloads four weight chunks plus epilogue state, and removes the serial output-row
loop. Source `28e9d675` closes the probe's default-stream initialization handoff
before nonblocking consumers, outside every event. The measured probe is
`747f0050`; runtime dispatch and production remain unchanged. Actual linked entry
descriptors are 44 allocated VGPR/thread, 1280 B LDS, zero private memory for window
up; the mandatory separate Q8_1 image node uses 16 VGPR and zero LDS/private memory.
All eight retained DOT2 kernel bodies/resources and the original BF16 control
object remain exact. These are static resource/dataflow facts, not an occupancy
or hardware stall measurement.

Owned jobs 060–063 ran on four disjoint physical cards. Their 26 retained files
contain 1284 native JSON rows, 2304 whole-chain event samples and 864 separately
prepared phase samples. Independent recomputation of each nine-event median and
the four-arm ABBA aggregation passes. The source windows are the two original T8
captures at layers 0/3/20/39, both halves: T1–7 are prefix truncations, not new
narrow model trajectories. All 24 width/layout A–B–A graph cases, canonical R/RMS,
new-target outputs, corrected packed images, inactive rows and canaries pass.
The new target remains the explicitly specified W16A16/DOT2 arithmetic; errors
against original BF16 are recorded separately and are not a task-quality gate.

For eight HC halves, complete output-chain latency is 333.359495→267.440006µs at T2
(19.774% saved) and 384.959504→324.400008µs at T3 (15.731%). With the mandatory Q8_1
image included on both sides, it is 353.040993→291.921005µs at T2 (17.312%) and
404.559985→347.919509µs at T3 (14.001%). Thus both narrow widths pass the frozen 10%
complete-chain advancement gate in both measured modes. The same candidate also
beats the retained pack-once/serial-up control; the prior pack-once negative and
the corrected single-rounding oracle history remain unchanged.

Prepared up-only cost falls 407.199→109.760µs at T2 and 387.203→150.881µs at T3 per
eight halves. Including the image node, these phase comparisons are 417.440→134.720
and396.319→174.400µs. Separate phase timings are cache-sensitive and are not
additive full-window budgets. The measured full-chain saving relative to BF16 is
only 57–66µs per eight halves; multiplying by ten suggests 0.57–0.66ms across 80
halves only if they behave similarly and the saving is on the critical path.
There is no full-model speed claim from that conditional estimate. T2 ran on GPU0
and T3 on GPU1; cross-width differences are not within-GPU causal evidence.

Proceed to an isolated opt-in runtime path with all typed HC consumers and
scratch lifetimes covered, same-new-target T1/spec/state qualification, and an
early 64K prefill performance gate. The materialized contiguous-layout component
oracle does not establish wide-prefill reuse or latency. Global 350K capacity,
complete native AgentOps and live task acceptance/quality plus TTCR remain
required before promotion. Old-target token/float equality is diagnostic under
the owner's native-arithmetic direction. No production selection, live quality,
350K or continuous useful four-GPU overlap claim is made here.

Sanitized evidence:
`bench/qwen4_decode/receipts/20261210-r9-hc-uprows-component-pass.json`.
Raw evidence SHA-256 `3380f7d569713390971035c3e64dbc0ee50da58b9ba1504b060bcc70e9faa5e3`;
independent recomputation `d7ab640c8e2da1cb5eed36bb362c247b55e8577ce3cd37ddceef79e2ade69d14`.
The 4.839716 s common process interval documents concurrent disjoint execution,
not continuous useful-compute overlap. Numerical error arrays themselves were
not retained; independent review can recompute event statistics and reported
maxima, but cannot independently recompute every float from this bundle alone.

### 2026-12-10 R9: native Q4 affine GU, first concurrent four-GPU component

The first implemented native arithmetic point is `qwen4-q4k-affine-w4a8-v1`: signed-nibble Q4_K GU with affine metadata and either direct DOT4 or dual-plane DOT8. Only original Q4_K GU layers 8–31 are eligible; Q5 down remains byte-identical. The replacement resident blob adds 524,288 bytes per expert, 3 GiB across all 6,144 eligible experts (256/1,280/1,280/256 MiB by owner). This replaces GU inside the existing resident slot; it does not duplicate the original GU bank. Source CPU packing and finite-half/code coverage passed, but these bytes alone do not prove 350K runtime capacity.

R9/040 ran four concurrent component children, with widths [1,2], [3,4], [8,64], and [768,4096] on separate GPU masks. Source `0d7c5b7`, probe `cb00ae9b…`, matched runtime kernels `937b96d`. Completed widths 1,2,3,4,8,64,768 passed the independent original-code scalar GU oracle, DOT4/DOT8 comparison, same-HQ original-bank down control, layout checks and applicable graph/inactive/guard checks. Other widths repeat one actual layer-10 T2 frame; they are not independent captured narrow or wide prefill trajectories. The four process intervals overlapped by 0.615 seconds; this is process evidence, not a measured compute-overlap claim.

Paired complete-operator times favored DOT4 on completed cases: T2 0.120304 → 0.107224 ms, T3 0.160621 → 0.140461 ms, T4 0.201197 → 0.170429 ms, and T8 0.366253 → 0.301933 ms. Initial DOT8 was slower (0.197197/0.274176/0.349880/0.651056 ms respectively). T768 was 24.347757 → 16.979251 ms with DOT4 and 52.233116 ms with DOT8, against the native grouped control, not the production MMQ prefill path. These are isolated complete-operator measurements under concurrent component load; no full-model speedup is inferred. All completed cases happened to match the old output, but old-target tensor error was not an admission gate.

The job as a whole remains **FAIL**: GPU3 stopped at T4096 with Q81 import representation byte mismatch 8,390,048, in the scale plane. No T4096 completion or model admission is claimed. Probe source inspection found a missing explicit dependency between default-stream allocation poison and a nonblocking consumer; that is a hypothesis, not a proven attribution. Probe-only `ba33bce` adds the initialization join outside events and an original/synchronized diagnostic, without changing kernels, arithmetic or the strict oracle. The original failed packet and raw evidence remain immutable.

Sanitized evidence is `bench/qwen4_decode/receipts/20261210-native-q4-affine-initial-component.json`; raw collection SHA `51b37f95…`, independent collection SHA `fdb63c99…`. The independent scalar oracle covers GU; down uses the same candidate HQ, and SwiGLU/HQ comparisons share the new kernel. The full model's new-target T1/spec/state, capacity, task-quality and TTCR gates remain ahead. Selected production is still e12 MICRO4 plus its separate supported MTP1207 alternate. The ≥200 t/s goal remains open.


### 2026-12-10 R9: causal initialization discriminator and complete affine component closure

Probe-only `ba33bce` explicitly joins default-stream allocation initialization before a nonblocking consumer. R9/047 froze sixteen original/synchronized/synchronized/original trials at T4096: the original initializer failed 7/8 times and every first mismatching word was the original poison `a7a7a7a7`; the synchronized initializer failed 0/8. This controlled experiment reproduces the missing dependency without changing GPU kernels or relaxing the byte oracle. R9/040 remains a failed historical job; its raw receipt is not relabeled.

Fresh R9/048 then passed all four concurrent shards and every requested width 1,2,3,4,8,64,768,4096 with source `ba33bce`, probe `c6cd018e…`, and unchanged `937b96d` runtime kernels. Independent original-code GU arithmetic, activation import/fused preparation, DOT4/DOT8 parity, same-HQ original-down control, changing-input/empty-plan checks and guards retained their exact scope. The wider fixtures repeat actual layer-10 T2 rows and routes. Bulk controls still use native grouped kernels, so this is not a production MMQ prefill comparison.

Complete-operator DOT4 times were 0.107389/0.140539/0.170232/0.302274 ms at T2/T3/T4/T8 against 0.120069/0.160448/0.201256/0.366573 ms. T4096 was 94.897390 ms against native grouped 135.206665 ms; DOT8 remained slower at 280.299917 ms. These measurements justify a bounded full-model discriminator, not a model-speed claim. The separate preload source `08d2ed9` keeps the math and six other kernels fixed and tests vector activation loads for DOT8; its packet preserves this completed baseline.

Sanitized evidence is `bench/qwen4_decode/receipts/20261210-native-q4-affine-import-ordering-and-component.json`. Raw collection SHA `b5f006cf…`, R9/047 receipt `ee637b5d…`, R9/048 receipt `8a274520…`. Full-model own-target state, 350K capacity, task-quality, TTCR and clean speed gates remain necessary; selected production and the ≥200 t/s objective are unchanged.


### 2026-12-10 R9: vector-loaded DOT8 component closes the load-order hypothesis

R9/064 used source `08d2ed9`, synchronized probe `3dd3ab6e…`, and runtime `cd33149d…`. The only GPU arithmetic entry changed relative to the first affine implementation was DOT8 GU: pure register asm no longer has a volatile scheduling barrier and both four-word activation planes are loaded as vectors. The actual codeobject census retains the other six kernels byte/resource-identical, including DOT4. DOT8 uses 36 allocated VGPRs rather than 32, with no LDS/private spill. The independent all-width numerical/guard/graph checks passed again on four parallel GPU shards; the source-aligned, immutable packet remains distinct from R9/048.

Same-ELF complete DOT8 versus DOT4 costs were T1 0.071589 versus 0.074047 ms, T2 0.103595 versus 0.108005, T3 0.133973 versus 0.140699, T4 0.165355 versus 0.170072, and T8 0.296309 versus 0.297669. The large initial DOT8 cost is gone, but the additional narrow saving over DOT4 is only 1.36–6.73 us for these operators. No model throughput is inferred from this local comparison.

Bulk did not select DOT8: T4096 complete cost was 97.139282 ms versus DOT4 94.874110; native down alone was about 54.8 ms in either arm. T768 was 17.101625 versus 17.032770 ms. Both comparisons still use repeated actual T2 routes and the native grouped control, not the production MMQ prefill baseline. The next material discriminator must expose multiple grouped token rows/activation reuse and measure the complete operator against the actual MMQ path where applicable. Existing GU already reuses each expert's weights in registers across its entry loop, so another proposal must not claim that existing reuse as a new mechanism.

Evidence: `bench/qwen4_decode/receipts/20261210-native-q4-affine-preload-component.json`, raw SHA `c9d54e65…`, actual receipt `c08b8a3e…`, frozen plan `6517a66b…`. All real task-quality, full-context capacity and clean full-model speed gates remain separate. Selected production is unchanged.


### R9 independent evidence and experimental source integration

The main branch now retains the opt-in affine source history (including measured
`937b96d`, probe correction `ba33bce`, and vector-load prototype `08d2ed9`) plus
separate numerical native/HTTP qualification. Default dispatch and selected e12
production are unchanged. The fixed-input native driver is source-pinned at
`1986761`; its frozen observed output caps are a diagnostic, not live task budgets.
Ninety-five relevant merged-tree CPU tests passed across numerical, exact-profile,
HTTP admission and full-GDN qualification. The runtime C++/CMake subtree before
new component work is byte-identical to the coherently built `08d2ed9` source;
this is source binding, not a new selected production build.

Root independently rehashed and recomputed the retained HC 060–063, affine
047–048, preload 064, and short/full-model 050/070 bundles. Reviews are
`bf2b86ee2247be86f653f9754720e9ef48454559960c79116ea8961e33c26c3f`,
`5f0b6eb56aaf9bd2b3efbb22e62ea9ce48ea7adc76ffa043da00c12cc22a9881`,
`8b61b899cb4cdec51fa867aa44c7a0f6b35c797ac0375128eec49844c9320f3e`,
and `2d2532e201377242e7a5c1ca88d2ac352461c40044a5fd90ddce48bade4843b5`.
The last review confirms the short own-target 64-token/four-owner/30-GDN result
and all 56 full28 request records. Affine 937 remains unqualified for live quality
and 350K: its fixed-input prefill regresses 24.93%, while changed output work
(10727 versus 12993 generated tokens) prevents a comparable speed/TTCR claim.
Do not repeat unchanged 937 long gates. Continue the changed HC dataflow and
complete-operator token/activation tiling with the actual production MMQ bucket
control; no single component rate establishes the 200 t/s goal.


## R9 closure — native arithmetic whole-model discriminator (2026-12-10)

The campaign is closed and the selected `e12e899` MICRO4 runtime is restored.
All 25 submitted jobs are terminal: 20 returned zero and five retained failures
are four original HC host-oracle refusals plus the original affine import
initialization race. No job timed out or left a cleanup error. The guard exited
zero; old owner/worker processes are gone. All 17 selected pins, installed
qualification/compose, healthy loaded idle status, authenticated access and
unauthenticated rejection were checked after recovery. No R9 candidate was
promoted. See `bench/qwen4_decode/receipts/20261210-r9-campaign-closure.json`.

Whole-model affine DOT4 source `937b96d` / ELF `853ca460…` passed the short
actual-T1/speculative target gate: all 64 generated IDs, four canonical owner
witnesses and all 30 full GDN-state fingerprints agree between the two new-target
arms. Both affine arms performed full runtime-bank byte readback of
23,370,661,888 bytes: 10,240 resident experts, including 6,144 transformed Q4_K GU
banks and 3,221,225,472 additional resident bytes. This establishes startup and
short target consistency; forced rollback/STOP, long context and task quality
are separate gates. The source, artifacts and scope are pinned in
`bench/qwen4_decode/receipts/20261210-q4-affine-short-own-target.json`.

The clean 28-request discriminator used selected e12 MICRO4 as its control,
with identical 90,331 input tokens and fixed original observed generation
budgets totalling 12,993. Reference decode was 112.92948 t/s with 12,993 generated
tokens; the numerical candidate was 115.57810 t/s with 10,727 generated tokens.
Generated work agrees on 17/28 requests, finish on 19/28, and output IDs on 7/28.
The pooled +2.345% token-rate difference and PP+TG ratio 0.957843 are descriptive;
the 17.44% reduction in generated work prevents a matched-work speed/TTCR claim.
Equal input work independently shows prefill latency increasing from 59,675.7
to 74,552.0 ms (+24.929%). The unchanged `937b96d` implementation is parked as a
performance candidate, and its capacity/live gates were not run. Numerical
differences remain permitted by the declared schema and are not classified as
quality failures. Full raw accounting and all 56 rows are preserved by
`bench/qwen4_decode/receipts/20261210-q4-affine-native-full28.json`; the public
driver is `bench/qwen4_decode/qualify_numerical_full28.py` on research commit
`1986761` and uses the separately pinned numerical tools `13637e2`.

The next native arithmetic work targets activation/token reuse and comparison
against the actual production MMQ prefill path. The changed HC up-row dataflow
has separately passed its T2/T3 complete-chain component threshold (including
the Q8 output image); its runtime, own-target state, prefill and task-quality
qualification remain ahead. The selected production identity and the ≥200 t/s
real-AgentOps objective remain unchanged. No new GPU lease is held while these
CPU implementations and immutable packets are prepared.

Root retained-data reconciliation rehashed all 114 closure files and independently reconciled all 25 job hashes/results (20 zero, five retained nonzero, no timeout or cleanup error). Review SHA256 `1fc30ccae9c27ab8c4469b323842946de09b9a57f4af2c1548f7c279cc953155`; it binds captured selected recovery evidence, without claiming a second fresh HTTP request.

### R10 — four-entry activation tile versus selected MMQ: numerical PASS, advance FAIL

The isolated default-unused `qwen4_affine_gu_grouped_tile4` source `7c2c31c` and complete probe `f274267` were exercised on all four GPUs in disjoint width shards `[1,2]`, `[3,4]`, `[8,64]`, `[768,4096]`. The tile shares four prepared activation rows through 10,240 bytes of LDS across eight output-row logical warps; it preserves the explicit affine W4A8 arithmetic. All four scalar/preload/tile DOT4/DOT8 arms matched, including 41,058,304 independent original-code scalar GU words, same-HQ original-bank down/mapping controls, changed-input graph replay, and 56 capacity/tail checks. This is component numerical evidence, not model state, 350K capacity, task-quality or throughput qualification.

The predeclared performance condition failed for both tile variants. At actual narrow T2, complete DOT4 moved 107.787 → 117.176 µs and preload DOT8 moved 104.216 → 120.877 µs. At T3/T4 both tiles also regress; the DOT4 ratios are 1.04318 and 1.03336. No unchanged-tile model campaign is admitted. On synthetic repeated-T2 bulk, T4096 tile DOT4 improves its GU+SwiGLU/Q81 phase 42.327 → 34.298 ms, but its complete operator is 90.669 ms versus **18.365 ms** for the selected production bucket MMQ path. T768 is 16.803 versus **3.567 ms**. The unchanged native Q5_K down alone costs about 55.75 ms at T4096, exceeding the whole selected MMQ operator; a GU-only improvement cannot establish the required bulk win. The selected control uses a real sealed 256-slot `ExpertCache`, exact selected bucket policy, quantize/scatter, GU, SwiGLU, hidden quantize, down and prefill combine. Phase samples are diagnostic and must not be added.

A separate selected-e12 capture preserved config `860168c`, `--prefill 4096 --prefill-pipe 512`, original index2's 2046 input IDs and cap1. It produced a real **T512** layer10 input with **198 distinct experts**, 4,210,712 bytes. It contains actual FP32 mixed activations and token-slot expert IDs, but no routing weights/shared output. These rows have not yet been measured by the tile screen: its bulk input still repeats one retained T2 frame. The actual capture enables a subsequent operator/dataflow diagnosis with the correct production routing geometry; it does not overturn the frozen negative verdict or authorize a model promotion.

Evidence: [sanitized R10 tile/MMQ receipt](../../bench/qwen4_decode/receipts/20261210-q4-affine-token-tile-mmq-screen.json). Raw bundle SHA `38b6e0731fbde7fcd87ff77e6c74a513162e5c4f2670657285800ca1c4ec734f`; native receipt SHA `16e65e0e77f987cc8981dec78185900c48d4c8269858975800309cf18e9a9dc8`; independent raw reconstruction SHA `c1d4b95660384ea4a10f534d80f56bccc8df526955297462f32138431c258d6e`. Production remains selected e12; the ≥200 t/s live AgentOps goal remains open.


### R10 CPU precision discriminator and affine entry alignment

One retained actual layer10 T2 frame (16 routes, 12 original Q4_K GU/Q5_K down
experts, 22,806,528 raw weight bytes) now has a reproducible CPU activation
precision discriminator. Source `e842a82` varies only GU activation reconstruction;
route weights, already-gated shared output, original GU/down weights and hidden
A8 policy stay fixed. Its A8 reference agrees with the captured combined output
to NRMSE 1.52445e-7, but uses CPU FP32 BLAS reductions and approximate native
quantization semantics, so this is not a GPU arithmetic oracle.

Combined-output NRMSE versus that CPU A8 reference is 0.07801 for symmetric A4
group32, 0.06637 for group16, 0.05505 for group8, 0.07252 for rounded-A8/16,
0.07420 for high-nibble midpoint and 0.06055 for group32 minmax. These are
diagnostic fractions, not quality verdicts or acceptance thresholds. All
numerical fields reproduce exactly in an independent CPU replay. Smaller groups
and offsets add scale/metadata work; halving DOT8 instructions does not establish
a factor-two complete-operator gain. One actual frame is not model coverage,
and GPU speed, native target semantics, task quality, state and capacity remain
unmeasured. No runtime advancement is selected from this CPU result. Evidence:
`bench/qwen4_decode/receipts/20261210-q4-activation-a4-cpu-discriminator.json`.

The legacy affine entry now rejects prepared buffers not aligned to 16 bytes
before launch. Source `b561caa` compiles and retains all seven prior device
kernel bodies/resources and text/data sections. The whole codeobject differs
in its HIP compilation-unit symbol identity; the original failed byte-equality
assertion is retained privately. The new malformed-pointer probe has not been
executed on a GPU. Frozen R9/064 and R10/030 packets remain unchanged. Evidence:
`bench/qwen4_decode/receipts/20261210-q4-affine-alignment-guard-cpu.json`.

Root additionally rehashed 14 files from R10/030 and the separate selected
prefill capture, recomputed all 99 paired timing means and both frozen
advancement decisions, and confirmed the 41,058,304 reported independent GU
words, 5,478,600,704 checked bytes and 56 tail cases. Review SHA256 `12ba579676ac8ed068e12fc72ca0e1e06a64fafd2231c334433d903085a37d2a`.
This retained-data review is not another GPU execution. Both tile variants
remain parked; selected e12 production and the >=200 t/s live goal are unchanged.


### Post-R9 verifier budget and next dataflow (CPU planning, 2026-12-10)

The next independent architecture fork is tree+MICRO with global ancestry and
accepted-state ownership preserved across whole-stage micro groups. The primary
track remains native arithmetic for decode **and prefill**. A new replicated-body
EP2 design is retained as a supporting option; its next discriminator is actual
adaptive e12 T2/T3 phase attribution, not an unchanged helper/transport retry.

The pinned native28 schedule needs **11.846 ms mean verifier/commit work** if its
unassigned decode remainder stays constant to reach 200 t/s at fixed output work.
T2/T3 contribute 2331 of 4195 windows and 47766.443 ms, with means
18.566/22.409 ms. Ideal EP2 with unchanged replicated body would need at least
14.818 ms of current T3 routed work to reach 15 ms even before added overhead;
current-profile routed work is not measured. The old source64 instrumented T4
cost cannot be substituted.

At the old tree's warm yields, the zero-other-cost verifier ceiling for 200 t/s
is 12.959/15.875 ms for B4/B8. This does not predict the new combined engine's
acceptance. Late head-only vocabulary sharding is lower priority: separate
component data gives ideal T2/T3 savings of only 0.575/0.693 ms before transfer
and selection; the measured 2.5 ms GPU3 tail is not a head attribution.

[Shortlist and falsifiers](../QWEN4_NEXT_VERIFIER_DATAFLOW.md),
[reproducible CPU calculator](../../bench/qwen4_decode/verifier_next_budget.py),
and [planning evidence](../../bench/qwen4_decode/receipts/20261210-verifier-next-cpu-budget.json)
record source identities and distinguish measurements from conditional budgets.
No new candidate, GPU measurement, capacity, quality or production claim is made.


### R10 HC native runtime: short own-target state PASS, 64K prefill cost FAIL

The positive narrow HC `up_rows8` component result did not transfer to the
complete selected prefill path. Candidate runtime source `9483c4c`, ELF
`b66be33a`, remains **default OFF and parked** after the early cost gate.
The [source-bound closure receipt](../../bench/qwen4_decode/receipts/20261210-r10-hc-runtime-prefill-park.json)
retains the actual runtime, profile, jobs and private raw-evidence hashes.

Preserve job020 as FAIL: its HC ON process exited before native READY because
the actual selected configuration still enabled `STRATA_Q4_HC_HPA_WEIGHTS=1`,
an explicitly incompatible legacy profile. No HC forward or resident-bank
witness ran in that failed arm. The runtime and numerical math identity stayed
frozen. Tools `edfe1c9` introduce a distinct HC qualification schema v2 whose
only candidate changes are `HC_DOT2=1` and `HC_HPA_WEIGHTS=0`; the selected e12
control retains HPA1. The actual config860 regression now checks this
transition. The successful selected-e12 T1 versus candidate-HC-OFF control
from020 is reused explicitly as retained evidence, not relabeled as an
overall020 success.

Fresh job040 passed HC T1 versus real speculative execution on one actual
2046-token input with cap64. All64 emitted IDs, four-owner committed state and
all30 canonical GDN fingerprints match at frontier L2109. Speculation executed
with A44/O53; the T1 reference had A0/O0. Each HC startup witnessed all240
resident matrices across80 halves and four owners: kind6,676331520 bytes fully
read back against the declared conversion, no extra persistent VRAM buffers.
This bounded state result does not cover forced rejection, STOP, reset,
remount,350K or live task quality. Its timings are audit data, not a clean
speed claim.

Job041 completed both native arms and then failed the frozen **PP <=1.05x
selected** cost decision. After one256-token warmup per fresh process, two
cold full65536-token requests with cap32 took21682.3/21649.5ms of selected PP
and24947.9/24946.5ms of HC PP. Pooled cost is **43331.8 ->49894.4ms**, ratio
**1.1514499744**, or6562.6ms more for the same131072 input tokens. Inputs,
reuse0 and actual PP boundaries match. The old/new emitted IDs also happened
to match on these small outputs; that observation is diagnostic and supplies
no task-quality approval. The native execution returned0; the owner wrapper
returned1 because the cost bound failed. Both jobs ended with empty KFD and
no cleanup error.

The prior component `original_bf16` control was a narrow native fused HC path,
not selected wide HPA prefill. Limited weight reuse in the Rows2 batch adapter
is a source-level hypothesis; these full-profile timings do not isolate that
operator as the cause. Retain the component evidence and this negative
runtime evidence separately. Do not advance the unchanged HC implementation
to full28, broad state,350K or HTTP qualification. The primary architecture
fork proceeds with tree+MICRO and persistent per-layer parent state; no sum of
earlier component or pure-tree gains is claimed.


### R10/050 — actual selected prefill T512 rejects unchanged affine paths (2026-12-10)

Source `421d853`, component ELF `f0e8c055`, source capture from selected
`e12e899`/config `860168c0` with `--prefill 4096 --prefill-pipe 512`. The first
actual layer10 pipe contains512 token rows,4096 routes and198 distinct experts;
198 exact original Q4_K GU/Q5_K down blobs were range-extracted with current
campaign target/stat provenance. The actual activations/routes replace030's
repeated T2 distribution. No full model was copied for this component.

Four concurrent card-local replicas pass the original-code GU oracle for A/B
(8,388,608 words per card), all four same-target GU arms, same-HQ original-bank
down/canonical mapping, graphs/reset and934,019,072 checked bytes per card.
The full selected resident MMQ control takes4.4704–4.4911ms, versus scalar
DOT4 11.5367–11.5553ms, preload DOT8 11.4727–11.4944ms, tile4 DOT4
11.6229–11.6402ms and tile4 DOT8 11.9389–11.9623ms. These are paired
complete-operator timings on each GPU, not combined throughput.

Original native Q5 down alone takes7.051–7.065ms, already more than complete
MMQ; GU/SwiGLU/image takes4.330–4.815ms. The unchanged affine paths remain
parked.030's negative verdict is preserved. The next bounded arithmetic
discriminator must address complete GU plus down, with one explicitly defined
new target across narrow and bulk consumers and the selected MMQ complete
control. A GU-only improvement does not admit a runtime.

The capture lacks routing weights/shared outputs, so every bulk arm uses an
explicit common uniform1/8 and zero-shared scaffold. Tensor NRMSE0.0225207
against MMQ is descriptive. This component does not qualify captured model
output, task quality,350K capacity, state or live TTCR; selected production is
unchanged. Receipt: [actual-prefill screen](../../bench/qwen4_decode/receipts/20261210-q4-affine-actual-prefill-screen.json).


### R10 closure and R11 continuation — 2026-12-10

All 11 R10 jobs are terminal: eight returned zero and three retained failures
are the original HC profile-admission refusal, the corrected HC 64K prefill
cost regression, and adaptive observer ON initialization refusal. No job timed
out or left a cleanup error. The worker reached its configured deadline with
no pending or unresolved work; its original `stopping=true` and
`stop_reason=campaign_deadline` are retained explicitly. The guard exited zero.

Fresh closure checks verified all 17 selected pins, the installed qualification,
compose/config/mount/process binding, authenticated access, healthy loaded idle
status, and absence of the old campaign owner/worker. The guard's authenticated
text-smoke and unauthenticated rejection evidence remains bound to recovery.
Production stays source `e12e899` / ELF `ae46a9d6`; no R10 candidate was promoted.
[Terminal receipt](../../bench/qwen4_decode/receipts/20261210-r10-campaign-closure.json)
retains the job identities and exact evidence scope.

R11 starts from this verified closure with the unchanged selected guard. Its
first native experiment is complete W4A4 GU/SwiGLU/Down, including actual
T512/198-expert prefill against production MMQ. Tree+MICRO grouped-state gates
and a repaired adaptive phase observer are independent implementation tracks.
The owner native-first directive, own-target numerical qualification, 350K
capacity and real AgentOps quality/TTCR requirements remain in force. The
>=200 t/s goal is open.


### R11 measured implementation checkpoint — 2026-12-10

Complete native W4A4 passed all four component shards and the independent
affine GU/down/activation/combine oracles. The complete operator is
120.400→64.464 us at actual T2 and160.504→76.824 us at T3. Actual
T512/198-expert prefill is4.478→4.238 ms against selected MMQ. Hot repeated
routes remain a separate failure: synthetic T4096 is18.404→39.924 ms.
The frozen all-shape cost verdict remains negative; narrow/actual-bulk gains
admit runtime investigation, not production qualification. A four-row LDS
weight-reuse implementation now addresses the hot bulk dataflow.
[Native component receipt](../../bench/qwen4_decode/receipts/native-w4a4-r11-component.json).

The observer initialization failure was the diagnostic's wrong shared-stream
admission assumption. The selected gfx906 runtime actually forks shared work;
the repaired observer follows that fork/join without changing production
scheduling. Explicitly forcing shared work inline slowed this short matched
screen and is parked. Moving the quadratic route census from the GPU marker
to a raw-ID snapshot plus host analysis substantially reduced observer overhead.
The corrected measured routed budgets are4.595/6.390 ms for T2/T3, while
GDN/QSA mixer totals are7.077/8.153 ms. These are instrumented costs: residual
width overhead is10.61%/7.75%, so no exact diagnostic-OFF operator cost is
claimed. Route-count rank imbalance is1.626/1.570 and is not weighted compute
cost. Global EP4 alone cannot account for the full speed gap under its ideal
budget; the next native body implementation targets dense front/output weight
traffic in parallel with complete expert arithmetic.
[Measured route-snapshot budgets](../../bench/qwen4_decode/receipts/20261210-r11-adaptive-phase-route-snapshot.json).

Tree+MICRO grouped GDN and ranged QSA component gates passed including
parent/state ancestry, future poisoning, full Q8_1 images and350K geometry.
The six-arm closed-loop screen retained equal256-token work in every arm.
Tree B4 is5.62% slower than linear B4; tree B8 gains3.08% throughput through
acceptance while its warm verifier+commit cost rises4.85%. It does not show
a convincing operator improvement and is not promoted. Extracting only the
linear MICRO per-layer GDN carry avoids the tree QSA/commit bookkeeping and
is the next bounded runtime experiment.
[Tree/MICRO retained receipt](../../bench/qwen4_decode/receipts/20261210-tree-micro-r11.json).

Source integration preserves both trace families, affine dispatch and the
new tree dataflow. A coherent dependency rebuild at `d112e56` with both trace
options enabled passes; the merged CPU tests reproduce11828 tree plans and
455136 parent reads, plus six phase-reader tests. This is compilation and CPU
integration evidence only; each hardware receipt remains attached to its own
source/ELF. Selected production remains `e12e899` and the >=200 t/s live
AgentOps goal remains open.
[Integration checkpoint](../../bench/qwen4_decode/receipts/20261210-r11-integration-checkpoint.json).


### R11 complete native runtime and closed carry branch — 2026-12-10

The W4A4 runtime at `3f57233` / ELF `89178c2c` passes its own actual-T1,
speculative, full-GDN, forced-reject, STOP/reset and hot-prefix state gates.
All10240 experts remain resident. Actual349000-token input plus16 output
tokens executes in both selected and candidate arms. The native qualifiers
returned zero; outer042/043 wrappers returned one solely because a boolean
assertion was incorrectly applied to the typed observer descriptor. Those
negative wrappers remain immutable. A separate raw-log reparse checks21 state
requests,570 full-GDN layer witnesses, both capacity requests and all19 files;
independent root reexecution produces the identical closure.

The complete64K runtime is6.55% slower than selected prefill and retains its
negative early cost gate. Bulk4 passes the same arithmetic oracles and cuts
actualT512 complete cost to3.762 ms versus4.480 ms MMQ. A separate runtime
uses bulk4 only for prompt slices T>=16 while keeping narrow verifier entries.
Its full model cost remains a separate hardware gate.
[Bulk implementation and limits](../QWEN4_W4A4_BULK.md).

Real AgentOps evaluation has now exposed a quality failure: first live round
passes three of four unchanged tasks, while retry-debug ends in BoundaryError.
Its122.308 t/s is not a qualified performance result. The second round and
own-target replay are separate ongoing evidence; this profile is not eligible
for production on this checkpoint. Continue native arithmetic/calibration or
mixed precision against the unchanged tasks, preserving this actual failure.
[Native admission and first quality failure](../../bench/qwen4_decode/receipts/20261210-w4a4-runtime-admission-r11.json).

The linear MICRO carry follow-up passes its component gate but the full
runtime remains flat: adaptive−0.22%, B4−0.97%, B8+0.07%, equal output work
and drafter counters. No broad qualification or live campaign is warranted.
Its source is published on the closed research branch; main retains the
[negative runtime screen](../../bench/qwen4_decode/receipts/20261210-linear-micro-gdn-carry-r11.json).
The main implementation effort continues with complete expert arithmetic,
native dense GDN/QSA projections and an HC bulk weight-reuse repair.


### R11 HC bulk closed and prospective adaptive replay contract — 2026-12-10

HC bulk8 passes 48 component cases, complete pack/down/up and both native
output images, including 218393600 compared words. Summed bulk latency is
0.820420 times the old DOT2 flow2. Actual complete-model 64K prefill still
regresses: selected HPA43320.9 ms versus DOT2 bulk46645.4 ms across two cold
requests, ratio1.076741. All240 matrices/80 halves pass actual-byte checks;
the strict cost gate fails despite successful native execution and clean
cleanup. The unchanged candidate is closed, with full source retained on its
research branch and no additional state/capacity/live promotion campaign.
[HC component and full-prefill closure](../../bench/qwen4_decode/HC_DOT2_BULK.md).

Future numerical HTTP windows may explicitly declare the adaptive DFlash2
replay contract before execution. Canonical responses, usage, finish reasons
and all committed token counts remain exact. Actual draft offered/accepted
counts must match raw HTTP/history and valid budgets, but timing-trained draft
widths may differ between runs. The strict default still requires identical
draft work. Raw PASS/MISMATCH records remain unchanged and recomputable. This
prospective contract does not retroactively pass R11/044, whose original
supervisor ERROR and real task failures remain disqualifying.

The next HC candidate investigates original BF16/HPA bulk with an explicit
FP16 DOT2 narrow sidecar. Retained capacity measurements and the exact645 MiB
additional payload justify a bounded screen, not a new350K qualification.
Selected production remains e12; the >=200 t/s AgentOps goal is open.


### R11 terminal recovery and R12 continuation — 2026-12-10

All28 R11 jobs are terminal:23 zero exits and5 retained failures, with no
timeouts, unresolved jobs or cleanup errors. After the last dense component,
the worker completed normally (`stopping=false`, `stop_reason=null`) and the
unchanged guard exited zero. The selected e12 service recovered healthy,
loaded and idle; all17 selected pins, the installed qualification, process,
compose/config/mount binding and authenticated/unauthenticated checks passed.
No R11 numerical candidate was promoted. R12 starts from this exact closed
parent with a fresh bounded lease and the same guard, without extending R11.
[Terminal R11 receipt](../../bench/qwen4_decode/receipts/20261210-r11-campaign-closure.json).

W4A4 per32 closes at6/8 unchanged live AgentOps tasks: retry-debug changes
protected task files in both rounds. Its31844 native generated tokens across
259082.1 ms are122.910846 t/s, an unqualified measurement. API output31880
includes frontend-inserted reasoning tokens and is not the decode numerator.
The pinned frontend and its existing accounting tests confirm this distinction.
The CPU-only reparse checks214 raw files, both unique25-request live rounds
and all25 own replay responses. Exact application/usage/committed work and
variable timing-adaptive draft work are documented separately; original strict
ERROR/MISMATCH and real task failures remain immutable and disqualifying.

The separate per32 bulk4 runtime passes its early64K cost bound at+2.954%
latency, improving the prior+6.553% regression. It does not repair task quality
or establish a qualified speed gain.
[Complete per32 runtime outcomes](../../bench/qwen4_decode/QWEN4_W4A4_R11_RUNTIME_OUTCOMES.md).

Per16 W4A4 is a distinct numerical successor, using the same packed resident
weights with finer activation scales. Its complete expert operator is
119.608→67.205 us atT2 and161.347→81.701 us atT3. ActualT512 regresses
4.510→4.723 ms and hotT4096 remains negative. All four original GPU children
passed their own oracles; the outer047 parser incorrectly expected per32
image sizes. The failed original receipt is retained, and independent root
CPU reexecution of the corrected extent formula reproduces the exact closure.
The complete opt-in runtime now selects per16 preparation/GU/SwiGLU/Down in
both prompt and verifier paths, with no per32 substitution. Whole-model state,
actual prefill,350K and live task quality are fresh R12 gates.
[Per16 source and component evidence](../../bench/qwen4_decode/QWEN4_W4A4_G16_R11.md).

The merged source at26ec958 builds coherently with both diagnostic families:
three changed runtime objects and one new G16 kernel. This is integration
compilation evidence only; candidate device receipts keep their own source/ELF.
[Integration build](../../bench/qwen4_decode/receipts/20261210-r12-g16-integration-build.json).
The owner native-first direction is unchanged and the>=200t/s goal stays open.


### R11 dense arithmetic closure and current architecture decision — 2026-12-10

The complete native dense component now has a useful narrow entry. W4A8 with
shared activation reuse and a measured register-allocation floor reduces the
representative full GDN/QSA projection sum by23.39% atT1,22.77% atT2,32.66%
atT3 and26.86% atT8. W4A4 reduces it by32.66%,29.55%,35.21% and55.35%.
Both input preparations are included. The fixtures are retained actual prefill
activations; narrow rows are slices, not new decode captures. These are
component results rather than model-window or task-speed claims. All203 records,
2352 independent CPU output samples,237004800 replay values, tails and captured
A/B/A refresh pass.

The controlled034 comparison preserves every machine instruction across sixteen
kernel pairs and changes allocation only for the problematic A4 T1/T2 cases.
The practical035 shared variant also changes final EXEC bookkeeping, so its
speedup is not described as a metadata-only causal comparison. Original032/033
negative widths remain in the receipts. Bulk DOT8 still regresses atT4096:
W4A8+101.64%, W4A4+8.77%. The next explicit runtime therefore combines W4A8
decode with W4F16 prompt GEMM using the same packed W4 bank; actual bulk timing
must pass before long quality qualification. The component source is integrated
without a new runtime consumer. Root CPU packaging checks103104 groups and
3299328 codes on the merged tree.
[Dense source and measured decisions](../QWEN4_NATIVE_DENSE.md).

R11/031 has closed the immediate ownership decision. Its instrumented actual
T2/T3 routed envelopes are4.59530/6.39036 ms, while the unchanged body consumes
14.3252/16.3150 ms. Observer overhead and count-only imbalance are explicitly
retained. Unchanged-body Global EP4 is not a standalone path to the target;
prioritize complete native body arithmetic, then reassess a combined placement
change from measured full-model costs. This does not reopen the losing353-phase
TP2 or old TP4 design.
[Global EP4 decision](../QWEN4_GLOBAL_EP4_BODY.md).

R12 G16 has passed its first own-target and state/rollback jobs. Fresh capacity,
actual prefill and unchanged live AgentOps remain separate gates. HC mixed
preserves BF16/HPA prompt execution and uses an explicit FP16 DOT2 decode
sidecar; independent ownership review and all15 transitive WeightRef rebuilds
pass before its bounded hardware screen. Selected e12 production and the
>=200 t/s real-task objective remain unchanged.


### R12 successful G16 tasks and explicit phase successor — 2026-12-10

Complete G16 passed its own state/rollback and actual349000+16 capacity gates,
with all10240 experts resident. Its unchanged live AgentOps tasks passed8/8,
including both retry-debug runs. The pooled16114 native generated tokens across
121886.4ms give132.205070t/s; complete successful TTCR is354.236661s versus
selected478.498760s. This is a real task-window gain, with changed output work;
the admission task separately regressed by about2x and is not hidden by the
aggregate. The independently rerun CPU closure reproduces all237 raw files and
the exact digest, including56 live requests and28 own replay responses.

The replay contract was declared before execution: canonical responses, usage,
finish and committed work are exact; valid adaptive draft offered/accepted
counts may differ. The original raw MISMATCH remains retained. Complete G16
still fails the separate prefill bound: two actual64K prompts take47034.1ms
versus43509.7ms, +8.10%. It is not promoted.
[Complete G16 live result and limits](../../bench/qwen4_decode/QWEN4_W4A4_G16_R12_LIVE.md).

The explicit phase target uses G16 activation groups for decode and G32 for
prefill over the same W4 expert bank. It passes the2046-input/64-output own-T1
and speculative gate with all30 GDN states, plus the actual64K cost gate:
44590.0ms versus43300.4ms, +2.98%, inside the frozen1.05 bound. This remains
a small prefill regression against production. The phase profile requires
its own full state,350K and live task qualification; the earlier G16 quality
result cannot substitute for those gates.
[Phase source and early gates](../../bench/qwen4_decode/QWEN4_W4A4_PHASE_R12.md).

The dense prompt path now preserves its chosen W4-to-FP16 arithmetic while
expanding eight values per thread with aligned stores. Complete GDN/QSA
projection costs pass the predeclared bulk gate atT512 andT4096, with weighted
ratios0.989809 and0.995441. All expanded weights match the independent host
oracle and retained scalar same-ELF control. The unchanged scalar negative
is retained; neither component result qualifies full runtime or task quality.
[Native dense evidence](../QWEN4_NATIVE_DENSE.md).

A new ownership design keeps GDN/QSA heads local through their mixer and whole
experts local through GU/Down, with two output reductions per layer. Its82
logical exchanges replace the old intermediate collectives but carry more
payload, so no communication speedup is assumed. The source-grounded inventory
identifies GDN modulo-head permutation, QSA G4/paired-KV requirements, local
bulk geometry and all40-layer session ownership as implementation work. Its
next discriminator includes complete layers, real producers, both exchanges
and state commit before a full-model screen.
[Head-sharded mixer and whole-expert EP4 design](../QWEN4_HEAD_SHARDED_EP4.md).

Selected production remains e12. New qualified profiles will be installed
sequentially; the>=200t/s real AgentOps objective remains open.


### R12 closure, integrated native paths and R13 — 2026-12-10

R12 completed17 jobs:16 zero exits and the preserved initial dense admission
failure. No timeout, unresolved job or cleanup error remains. Normal finish
has stopping=false and stop_reason=null. The unchanged guard recovered e12
healthy, loaded and idle;17 selected pins, installed qualification, process,
mounts and authenticated/unauthenticated checks passed. R13 uses a fresh5400s
worker under the same5700s guard, bound to the exact closed parent. Existing
phase045/046 prerequisites stay immutable rather than being measured again.
[Campaign closure](../../bench/qwen4_decode/receipts/20261210-r12-campaign-closure.json).

The corrected dense runtime passes actualT1/spec64 with all30 GDN states and
full130-bank readback. Actual64K prefill is43224.8ms versus43242.3ms across two
requests, effectively equal in this screen. Its original032 refusal remains
negative and the prepared033 was never queued. HC mixed preserves prefill
cost, and its clean28 screen reports116.066 versus112.758t/s with13.32% fewer
output tokens; this is not a fixed-work or live-quality claim. The FP32 router
complete component reducesT2/T3 costs37.929→22.153us and39.834→24.114us,
including projection and resident planning, on prefixes of actualT8 captures.
Its own oracle, batch/row equality, route planning and graph refresh pass.
[Dense runtime](../QWEN4_NATIVE_DENSE.md), [HC mixed](../../bench/qwen4_decode/HC_DOT2_MIXED.md),
and [router scope](../QWEN4_ROUTER_F32.md) retain distinct qualification limits.

The integrated source dc4efda builds coherently with both trace families.
All15 transitive WeightRef consumers were recompiled, verified from actual
Ninja dependencies and21 compile records; nine existing object hashes changed
and three objects were added. Original measured source commits are reachable
from main, including phase96d, HC524, denseed317 and router21e. This build is
source/ABI evidence, not a new hardware performance result.
[Integration closure](../../bench/qwen4_decode/receipts/20261210-r12-native-integration-build.json).

The immediate release path is full own-state, actual350K and unchanged AgentOps
qualification of the phase expert profile. In parallel, an explicitly named
composition will combine the native expert, HC, dense and router paths with
fresh quality/capacity gates. The head-sharded mixer/whole-expert placement
continues as an independent complete-layer implementation. No component gain
or one profile's task result qualifies another profile. Selected production
remains e12; the>=200t/s single-stream AgentOps goal is open.


## R13: phase W4A4 qualifies for incremental installation

The frozen source 96d59d2632657e5e281116c37a8bf837dcfd568c,
ELF 53630831c0956da2bd10ab4e78a7d90582b2782001199be71ccb6a9f3e7b7707,
passed all eight unchanged live AgentOps tasks under its own phase numerical
identity. Native pooled decode is **127.6613629 t/s** (22,174 generated tokens /
173.6939 s), versus selected e12 **117.2269959 t/s** (30,504 / 260.2131 s).
Total successful task TTCR is **381.0991277 s**, versus **478.4987634 s**.
Output work and trajectories changed; this is actual live-task improvement, not
a fixed-output-work kernel speedup. The admission scenario regressed
104.213 s versus 83.869 s, retained in the per-task evidence.

All five release-candidate prerequisites passed: own short state, actual matched
64K prefill, full own-state/forced-reject/rollback, actual 349,000+16 capacity
with all 10,240 experts resident, and live quality plus own replay. The 26-request
own replay preserved application responses, usage, finish and committed token
work. Its original raw MISMATCH remains unchanged: 22 rows have different,
internally valid adaptive draft counters under the prospectively frozen
contract. Actual 64K prefill is **+2.9783% latency**, within the predeclared 1.05
bound; no prefill speedup is claimed.

Independent root reexecution reproduced both raw closures exactly:
state/capacity 1d01485f6c7d9326f08f4ac0ceaf99db2ea1f0dec73ed15006b0cb025085851f
and live HTTP 5de8fc030b683429e35a609477dfeeca745642280b517ddca8206a389d939dca.
The public receipt is
[w4a4-phase-r13-qualification.json](../../bench/qwen4_decode/receipts/w4a4-phase-r13-qualification.json);
details are in
[QWEN4_W4A4_PHASE_R13.md](../../bench/qwen4_decode/QWEN4_W4A4_PHASE_R13.md).

Production selection remains e12 while the fresh R13 guard owns the GPUs.
A distinct numerical release admission and own-target installed replay are being
prepared; the existing MTP1207 alternate must retain its original ELF/config
pair in a separately selectable descriptor. The combined native body profile
and complete-layer GDN4/QSA2 plus EP4 continue in parallel. The >=200 t/s goal
remains open.


## R13: deterministic EP4 reduction primitives

The original-slot local top8 accumulation and masked four-rank FP32 pair tree
passed ten hardware cases and thirty captured A/B/A replays on one gfx906.
Full-word independent CPU and serial GPU oracles, empty owners with poisoned
unowned slots, QSA mask6, zero mask, canaries and invalid extent/alias guards
passed. Original source1e3079a and the exact probe ELF are retained in the
[component receipt](../../bench/qwen4_decode/receipts/ep4-reduce-r13-component.json).
This qualifies the bounded arithmetic primitives. Peer transport, complete-layer
cost, QSA integration, full40-layer state/capacity and real AgentOps quality
remain separate gates; no model-throughput gain is attributed to this result.
The main-merge CPU fixture repeats all ten cases and its reduction-order/FMA
discriminators without additional GPU work. The >=200t/s objective remains open.


## R13 closes; composition fails quality; phase installation retry

R13 completed twelve jobs with zero worker exits, no timeout, no unresolved
job and no cleanup error. Normal finish restored exact selected e12 healthy,
loaded and idle, with its original MTP alternate. The
[campaign closure](../../bench/qwen4_decode/receipts/20261210-r13-campaign-closure.json)
keeps operational completion separate from numerical quality.

The joint native-body composition passed own-state, actual350K and the frozen
64K cost bound, but failed all eight unchanged AgentOps tasks. Six failures
followed prohibited backup-file creation; two exhausted the4096-token response
limit before implementation. Both task rounds repeated the same trajectories
and artifacts. Its own20-request replay was exact for committed responses/work
under the original adaptive contract, which does not rescue task quality.
The measured132.460t/s is diagnostic failed work, not a deployable gain.
[Complete negative result](../receipts/20261210-r13-native-body-composition-agentops-negative.json)
retains the raw failures and a separately identified original-dense Q8 ablation.

The first phase production attempt loaded the qualified96d runtime and passed
process/renderer/healthy-idle checks, then failed in the installation adapter:
it called an API absent from the pinned original numerical-policy helper.
The unchanged rollback restored e12; installed replay had not started.
[Failure and exact recovery](../../bench/qwen4_decode/receipts/20261210-w4a4-phase-production-v1-recovered.json)
are retained. Source7862fc0 uses the already strict frozen bank parser directly;
CPU checks on the exact packaged helper and actual installed startup log prove
all40 bank witnesses and reject malformed payloads. This changes the adapter,
not the measured runtime or prior qualification. A freshv2 rollout is prepared
with separate destinations and a new installed replay. The>=200t/s goal remains open.


## R13: complete GDN4/EP4 layer and QSA2 producer hardware gates

The complete layer0 GDN4/whole-expert EP4 component passed on all four GPUs
under the R13 owner. It includes both hyper-connection reads, complete mixer
projections and recurrence, routing, shared expert, GU/SwiGLU/Down, two rank
exchanges and final residual write. All replicas, sequential own-T1 narrow
frontiers, every narrow accepted prefix, causal two-slot reuse, cancellation
and injected producer failure before any canonical commit passed. Original
actual token embeddings and layer0 IQ4_XS/Q5_K banks were used; its prefix
state is reconstructed by its own producer, not the original model prestate.
The [complete-layer receipt](../../bench/qwen4_decode/receipts/head-ep4-r13-complete-layer.json)
retains the original source, ELF, raw records, exclusive ownership and clean exit.

The independent QSA2 producer passed 52 numerical cases and 16,941,056 checked
output words, including all narrow keep frontiers, keep0, stale and foreign
tickets, authoritative state lineage across replacement scratch, A/B/A graph
replay and RESET. It uses Q8/KV1 on each of ranks1/2 and replicates the full
indexer. Twenty original weight witnesses are retained. Its actual rounded-F16
input surrogate and reconstructed prefix are explicitly scoped in the
[QSA2 receipt](../../bench/qwen4_decode/receipts/ep4-qsa2-r13-component.json);
this is not a full-model state or quality qualification.

Both source components remain additive, with no product dispatch activation.
The main integration repeats the independent state-axis/layout and two-slot
dependency checks; these CPU checks do not establish device memory visibility.
A later matched-control CPU audit found dormant MICRO trace instrumentation
in the first complete-layer build's Q8 dependency. The hardware correctness
receipts remain unchanged; their absolute times are not a claimed gain. A
clean successor must compare the complete layer against the actual selected
reference kernels, including bulk host grouping and production bucket dispatch.
Full40 runtime, measured 350K capacity and real AgentOps gates remain open.


## Phase v2: installed text replay passes, vision fails, e12 restored

The separately frozen v2 adapter passed the full resident bank readback and
26-request installed own-target text replay: 11,087 committed/generated tokens
in 86.8785 seconds, **127.6150 t/s**. Application responses, usage, finish and
committed work matched its qualified numerical target. The unchanged raw
harness MISMATCH remains: 24 rows differ only in valid adaptive draft work
under the prospectively frozen contract.

The following fixed red224 vision request failed the original color predicate.
The encoder loaded, image readiness passed, and the request generated 32 tokens
with `finish=length` and no cancellation or expert streaming. The predicate
already accepts `length`; the cap alone therefore does not identify the failure.
The original probe checks color before writing its result, and no raw answer
was logged, so the actual answer and numerical cause remain unknown.

The owner exited 1 and restored exact e12 healthy, loaded and idle, preserving
the MTP alternate. This phase candidate is **not production-qualified**. The
[immutable negative receipt](../../bench/qwen4_decode/receipts/20261210-w4a4-phase-production-v2-vision-negative.json)
binds the installed replay, failed vision window and recovery. The next bounded
diagnostic will compare e12 and phase under one fresh campaign with the same
32-token request and unchanged predicate, retaining raw SSE and parsed response
before semantic checks. This is a new measurement, not a production retry or
a replacement for the failed v2 receipt. The >=200 t/s goal remains open.


## R14: complete forty-layer EP4 functional gate

The isolated default-off runtime at source `a35dcd4` passed its first four-GPU
functional gate with all 10,240 whole experts resident and no duplicate original
PP4 expert banks. All 18 narrow accepted-prefix cases matched its own sequential
T1 full original-head logits and canonical GDN/QSA/PLE state. Distinct A/B/A,
keep0, an in-flight cancellation, and a rejected rank2/layer35 verdict before
any canonical commit also passed. T512 RESET/replay was deterministic. The
worker completed in 114.67 seconds with no timeout or cleanup error.

All 165 weight allocations were read back; 19 memory checkpoints per rank
retained at least 3,179,282,432 free bytes. Actual allocations support the
350000-capacity layout, but this probe did not fill a 350000-token context.
The [functional hardware receipt](../../bench/qwen4_decode/receipts/20261210-head-ep4-full40-r14-functional.json)
binds the original source, ELF, raw records and independent source reviews.

Functional body averages were 20.30/26.01/30.42/48.01 ms for T1/T2/T3/T8;
T512 took about 1.698 s. These fields exclude the separate canonical commit;
first-width host times include graph construction. They establish no
end-to-end gain. Complete-layer paired phase budgets will choose the next
operator or distribution change before broad quality/capacity qualification.
Native/HTTP integration continues separately. Production selection remains
e12 under the R14 guarded campaign; no phase or EP4 quality is inherited.
The >=200 t/s real AgentOps objective remains open.


## R14: fixed32 vision regression isolated and retained

The fresh-process paired diagnostic uses the original red224 fixture, identical
request bytes and unchanged32-token predicate. It reproduces e12 PASS and phase
FAIL without any preceding replay requests. Both arms consumed91 fresh tokens
and emitted32; both produced a visible analysis-style preamble despite the
one-word/disabled-thinking request. The e12 output already names red, whereas
the phase output has not reached a color within its cap. This establishes the
short-response trajectory regression, not failure of later color recognition.

Raw SSE, parsed responses, transport bytes and native accounting were retained
before semantic admission. Independent reparse over113 frozen inputs/raw files
reproduces the exact closure. Both owned processes cleaned up; the worker
completed in131.587s without timeout. The original failed installed-v2 record
remains unchanged, and phase remains unqualified for production.

A separately identified successor will investigate original expert arithmetic
for entire image-bearing sessions while retaining phase arithmetic for text.
It must resolve modality before prefill, prevent cross-arithmetic state reuse,
persist its policy in sessions and pass the unchanged vision gate. This is
a research direction, with no successor speed or quality claim.

Evidence: [paired fixed32 receipt](../../bench/qwen4_decode/receipts/20261210-r14-fixed32-phase-vision-paired.json).
Selected production remains e12; the >=200 t/s AgentOps goal remains open.


## R14: complete layer cost rejects the unchanged EP4 implementation

The paired layer0 discriminator compares the full original IQ4_XS/Q5_K
operator against the actual e12 dispatch, using identical2046 input IDs,
own narrow prefix2040 and reset bulk512. Eight ABBA cycles produce128 clean
samples. Own arithmetic/state gates pass, but EP4 is slower at every width:
T1 478.880 versus348.640us, T2 565.439 versus425.759us, T3 644.000 versus
521.440us, and T512 29.564 versus19.369ms. These are complete GPU body
medians; host/commit measurements are retained separately.

The earlier061 run completed only its T1 ABBA before diagnostic event readback
failed. It remains a failed original execution. Successor062 materializes
external timestamp nodes and preflights captured and uncaptured event reads
on all four GPUs. Independent raw reparse is byte-exact over27 pinned files
and all128 samples. Neither execution changes selected production.

Separate instrumented intervals identify a bounded next bulk experiment:
each of two exchanges costs about4.0-4.4ms per rank. Narrow GDN4 also
underperforms the selected full GDN producer. Instrumented rank intervals
must not be summed or subtracted directly from clean timing, and a layer0
result must not be multiplied into a full-model speed claim. The next
implementation replaces only bulk publication with captured D2D transfers;
narrow GDN dispatch/fusion is investigated independently.

Evidence: [complete paired cost receipt](../../bench/qwen4_decode/receipts/20261210-r14-head-ep4-paired-cost.json).
The functional full40 path remains experimental; the >=200 t/s goal is open.


## R14: native EP4 adapter reaches a reviewed CPU checkpoint

The separate default-off native adapter now exposes greedy text generation,
DFlash2 accepted-tap handoff, current-prefix reuse and an all-owner SessionFile
v1 path for the experimental full40 runtime. STOP is excluded from the bounded
canonical commit/token-publication section; cancelled pending work is aborted
without advancing the accepted frontier. Session restore validates the entire
identity/layout/value image before device writes and treats partial transfer
as fatal. Existing product dispatch is unchanged.

The frozen32b4f3a source builds coherently, passes1516 greedy/parser cases
and a20-owner session roundtrip with10 invalid cases rejected. Independent
reviews cover the native loop and session ownership separately. This remains
a CPU/build/source checkpoint: native HTTP/STOP/SAVE/RESTORE hardware gates,
actual350K fill and real AgentOps quality/speed are not established. Historical
parking and vision are unsupported by this experimental adapter. Broad
qualification waits for the measured GDN/transport bottlenecks to improve.

Evidence: [native adapter CPU receipt](../../bench/qwen4_decode/receipts/20261210-head-ep4-native-cpu.json).

## R14/063 — captured DMA publication rejected by complete cost

The experimental explicit bulk-DMA option remains disabled by default. Its
complete layer gate passed all required own-state, accepted-prefix, A/B/A,
causal two-slot, cancellation and producer-fault checks. Actual graphs showed
0 memcpy nodes per rank at narrow widths,8 for one bulk body and16 for two.

The same-ELF T512 comparison increased GPU body time from29.544 to32.649ms
(+10.51%) and complete host time from31.634 to34.755ms (+9.87%). Selected e12
versus DMA was19.346 versus32.471ms body and19.380 versus34.604ms complete
host. Keep shader publication in full40; no production adoption is justified.
Root independently rehashed32 evidence files and recomputed all128 selected
paired samples and32 same-ELF samples; every public decision matched exactly.
Raw closure `a3dabbb68af943106e68f2cc4ce21fe354ecd9fdb9f45f2e609abd1e7d1357db`;
root review `cd0507871094849b9f69ad54cff48c46aee31c15643456658787ad98721bed45`.

See [the scoped DMA result](../QWEN4_HEAD_EP4_BULK_DMA.md) and
[the complete receipt](../../bench/qwen4_decode/receipts/20261210-r14-head-ep4-bulk-dma.json).
Original R14/061 failed diagnostics and R14/062 negative complete costs remain
immutable. Selected production remains e12; the200t/s goal stays open.

## R14/071–072 — measured narrow GDN4 projection and commit improvement

Two disjoint GPU jobs completed the four-profile own-arithmetic discriminator:
physicalGPU0/logicalrank0 and physicalGPU1/logicalrank3. Each native child
returned0 and emitted1126 records, including16 numerical cases covering72
accepted prefixes and1056 clean ABBA samples. Both original worker results
remain1: the frozen C++ reporter chose the upper middle of22 samples while
its Python reader averaged the middle pair. No raw artifact or original
result was rewritten, and no extra GPU run was needed.

An explicit CPU successor reproduces that original failure, verifies every
native upper-median witness with unchanged tolerances, repeats all inventory,
state, timing and cleanup checks, and separately computes conventional
medians. Root independently reproduced both complete receipts byte-for-byte.
Combined R2 projections plus bounded commit reduced clean producer+commit
T2 from187.680 to88.320us onrank0 and187.280 to87.920us onrank3. T3 fell from
198.080 to97.760us and197.040 to97.760us. R2 accounts for most of the gain;
commit-only saves about5–8us. This isolated GDN4 operator uses actual layer0
weights and HC-produced inputs with its own16-token prefix, not an old
captured prestate. It is not a full-layer or end-to-end speed qualification.

Root raw/public review:
`a170d527d4e7c2b3152ba0cb97a19dd9e3b44038002ed1eff85d4193815a75e4`.
See [the GDN scope and measurement](../QWEN4_HEAD_EP4_GDN_NARROW.md) and
[the complete receipt](../../bench/qwen4_decode/receipts/20261210-head-ep4-gdn-narrow-r14.json).
The next distinct numerical profile must establish clean complete-layer and
full40 gains, then task/state/capacity qualification. Existing bulk dispatch
and the selected e12 production profile are unchanged;200t/s remains open.


## R14 closure and original-dense native qualification

R14 closed normally with all 12 jobs resolved: nine zero exits and three
retained nonzero exits, no timeout or unresolved job. The guard exited zero;
the exact selected e12 production release, configuration and all 17 selection
pins were restored. Health, loaded/idle state, authenticated smoke and
unauthenticated rejection, and the independent installed process/renderer
probe passed. Closure SHA256:
`9a38cc1ebec870c32f72a9dcf81f3c8c5d957aad380791d243f774513a9fe949`.
The 061 diagnostic capture failure and 071/072 post-execution median-reader
failures remain unchanged; the latter raw hardware results were independently
recomputed without rerunning the GPU measurements.

The default-off original-dense Q8 ablation (`42db832887df2c319b1251da96d419ded4d5f582`,
`qwen4-native-body-original-dense-v1`) passed R14/030–033 against the actual
e12 baseline. Its joint full readback covers 25,679,888,384 bytes, including
130 original Q8 dense matrices, all 10,240 resident experts and both HC
primary/sidecar payloads. Complete own-target state and rollback cover 21
requests and 570 GDN layer witnesses; STOP compares the common generated
frontier and exact subsequent reset state. Both capacity arms actually
prefilled 349,000 fresh tokens and generated 16 with no expert streaming.

Two cold64K rows per arm total 44,593.8 ms candidate versus 43,250.4 ms e12
(ratio 1.0310609844, below the prospective 1.05 limit). This is an early
prefill gate, with no real-task or production qualification claim. All 235
raw files were rehashed and an independent reader execution reproduced the
closure byte for byte. Public receipt:
`bench/qwen4_decode/receipts/20261210-r14-original-dense-native.json`.

The original-dense source and explicit restored-e12 comparison declaration
are now integrated without changing production defaults. R15 executes the
unchanged eight-task AgentOps workload plus the candidate's own committed
replay under fresh ownership. R15 also admits complete-layer/full40 GDN
measurements and GPU count-bucket expert work separately. Neither an
isolated kernel gain nor a failed task's token rate satisfies the open
200 native generated t/s objective.


## R15: original-dense live failure and count-bucket cost closure

The original-dense ablation completed the unchanged eight-task live window
with seven passes (3/4 then 4/4). The first cache-audit trajectory wrote outside
the task root and retained its original BoundaryError. The 24-request own
replay reproduced canonical responses and committed work exactly; 18 adaptive
draft-counter rows changed within the contract fixed before execution. The
raw replay MISMATCH is retained separately from that committed-work verdict.
There is no aggregate TTCR for eight successful candidate tasks. The observed
26,044 native tokens / 193,774.8 ms (134.40344 t/s) are diagnostic only. Do not
deploy this unchanged numerical profile or attribute its failure to an isolated
HC/router component. The independent 246-file raw reexecution is byte-exact.
See `bench/qwen4_decode/receipts/20261211-r15-original-dense-http-negative.json`.

Count-bucket source `e84fbf6b72e2bce8877be8644c4f39ea966f3928` passed complete
own-state, causal/rejection/cancel, GPU-plan and serial-expert operator gates.
Same-ELF T512 body improved 29.57678 to 28.97694 ms and complete host improved
31.74218 to 31.13778 ms. The independent selected/candidate comparison still
loses: body 19.33326 versus 28.96734 ms, complete host 19.37342 versus
31.08034 ms. The unchanged narrow paths remain negative. Preserve the small
internal gain and reject full40/production adoption from this evidence.
Root and peer independently reproduced the raw closure byte for byte.
Only docs, receipts and a CPU reader are integrated; the experimental runtime
remains on its separate research source branch and cannot overwrite phase banks.
See `bench/qwen4_decode/receipts/20261210-r15-head-ep4-count-buckets.json`.

The annotation-only PP4 commit64 port is also closed without another GPU run:
selected e12 already declares its actual 128-thread bound and has zero VGPR
spills/private bytes. A 64-thread retile would require a different hypothesis.
R15 continues with the measured GDN complete-layer improvement, fresh exact-e12
environment full40 gates, and the image/phase bank-transition own-target gate.
Selected production remains e12; no new production speed or quality claim is
made here, and the 200 t/s goal remains open.


## R15: GDN narrow improvement reaches complete layer and own full40 state

The default-off `rows2-commit64` successor is retained with its explicit GDN
numerical identity. Fresh073 uses the exact selected e12 environment and
original layer0 experts. Every narrow arm rebuilds prefix32, and T512 starts
at zero; this differs from the earlier prefix2040 paired cost. Same-ELF T2
body improves 551.039 to 461.439 us and complete host 883.054 to 781.246 us;
T3 improves 636.800 to 547.679 us and 980.172 to 869.805 us. The independent
selected pair remains faster than this layer successor. These are bounded
complete-layer measurements, not real-task or long-context speed claims.

Fresh071 passes all18 own full40 accepted-prefix cases, complete original-head
logits and all40 canonical state, captured A/B/A, cancellation, late rank2
layer35 failure before any canonical commit, and bulk RESET replay. All10240
experts remain resident;165 allocations,160 banks and four owners are read
back. Context350000 is allocated, not filled. Minimum observed free memory is
3,179,282,432 bytes on rank2 across19 observations per rank. Functional timing
includes first-use work and is excluded from clean verifier claims.

The earlier queued070 failed initial HC/control admission before model
execution and remains retained. The corrected073/071 tuple includes the full
selected environment; no qualification is inherited from the old subset.
The standalone adapter still needs immutable environment admission and prompt
partition/session identity before deployment. Clean full40 cost, actual task
quality and filled350K remain separate gates. Public evidence is in
`bench/qwen4_decode/receipts/head-ep4-gdn-layer-r15.json` and
`bench/qwen4_decode/receipts/head-ep4-gdn-state-r15.json`.


## R15 complete40 GDN cost closure

R15/072 completed the same-ELF allocation-block ABBA comparison at prefix32,
context allocation 350000 and exact selected e12 environment. All four sequential
allocation blocks closed 165 allocation readbacks, 160 expert banks and 4 owners;
16 own replays passed complete state, picks, original-head last row and accepted
frontier/tap extent. Accepted tap values were not compared in this cost probe.

The rows2/commit64 successor reduced complete verifier-plus-commit host upper
medians from 21.122891 to 18.176241 ms at T1, 24.726927 to 21.744784 ms at T2,
28.796689 to 25.646149 ms at T3 and 49.345506 to 47.872046 ms at T8. T2/T3 reductions
are 12.06%/10.94%; body GPU intervals were 23.651516→20.822556 and
27.557756→24.586077 ms. Both upper-middle and conventional medians of all 10
samples per profile/width are retained in
[`head-ep4-gdn-cost-r15.json`](../../bench/qwen4_decode/receipts/head-ep4-gdn-cost-r15.json).

Every supplied row was accepted and no drafter ran in these intervals. This
establishes a gain over legacy EP4, not selected PP4 full-model or live AgentOps
speed. The separate selected layer comparison remains negative. Filled 350K,
long-context, prefill and task quality remain separate gates; strict native
adapter environment/prompt-partition session identity remains pending. Selected
production stays e12 and the ≥200 native generated t/s goal remains open.

Raw recomputation SHA256:
`441100b8bd18a5b602cdc7721850ff331010dbb32cf8bb97b5870060a44e0696`.


## R15 modality functional closure and selected recovery

The opt-in modality profile from c574 now has native hardware evidence for 26
requests across actual-T1 and speculative arms. Five bank generations per arm,
720 GDN witnesses, all 30 GDN states, all four owners, full payload readbacks,
image embedding identity, prefix reuse, parked restore, STOP and cold return to
Phase passed. The frozen-source result and its limits are retained in
[`20261211-r15-modality-native-functional.json`](../../bench/qwen4_decode/receipts/20261211-r15-modality-native-functional.json)
and [the modality documentation](../QWEN4_PHASE_MODALITY.md).

Every transition remains charged to request prefill and wall time. The serial
implementation takes 36.63–37.45 seconds to Original and 63.93–64.34 seconds back
to Phase. This is functional evidence, not deployment or prefill performance
qualification. A CPU-owned immutable image and parallel owner refill successor
is being prepared with full byte verification retained.

R15 finished normally with nine terminal jobs: eight worker exits zero and the
preserved v2 GDN environment-admission exit one. Worker success does not override
the original-dense 7/8 task failure or the count-bucket performance rejection.
The unchanged selected e12 release was restored with all 17 selected pins,
healthy/loaded/idle service, authenticated smoke, unauthorized rejection and an
independent installed-process probe. Old campaign owner processes are gone.
[Campaign closure](../../bench/qwen4_decode/receipts/20261211-r15-campaign-closure.json)
retains the job/result identities. The ≥200 t/s goal is still open.


## R15 fixed32 semantics and coherent main build

R15/032 passed the unchanged fresh-process image request and color predicate
for both e12 and the c574 modality profile. Both read 91 fresh tokens and emitted
32 tokens with identical visible text. This does not establish one-word
instruction adherence or token-ID equality. The full 37.903418-second transition
is inside the candidate's 38.7885-second prefill and 40.486589-second HTTP wall;
e12 measured 0.9235-second prefill and 3.533929-second wall. The serial rebind is
not suitable for deployment. [The exact fixed32 receipt](../../bench/qwen4_decode/receipts/20261211-r15-modality-fixed32.json)
retains the earlier phase failure, all costs and qualification limits. Independent
raw recomputation was byte-identical after rehashing 356 retained input files.

Source 7681 was then built coherently with original-dense, modality and GDN
runtime changes. All eight targets link; the four GDN native/state/layer-cost/
full40-cost ELF hashes exactly match the hardware-tested source649 products.
The combined strata ELF is a new, unqualified executable. The
[build receipt](../../bench/qwen4_decode/receipts/20261211-main-coherent-build-v5.json)
keeps these identities separate. Subsequent runtime qualification uses a new
frozen immutable-host-image rebind source with strict host/cgroup memory admission.
Selected production remains the recovered e12 release.

## R16: immutable bank identity and actual switch cost

Only the two expected host translation units changed in the matched rebuild;
77 gfx906 objects and all 24,981,960 bytes of the linked offload image match.
This comparison does not equate the recovered build to the original R16 ELF.
[Static witness](../../bench/qwen4_decode/receipts/20261211-r16-modality-build-witness.json).

[Clean native cost](../../bench/qwen4_decode/receipts/20261211-r16-immutable-clean-switch.json):
four MI50s, all 10,240 resident, unchanged cold requests. Two Phase→Original
switches took 11.826/10.090 s, Original→Phase 12.383/11.106 s. The previous
serial implementation took ~37/~64 s. The new host arena costs 32.266 GiB;
READY 118.750 s, observed peak RSS 67,113 MiB. No fixed-output model speedup or
HTTP/task qualification follows. Keep default-off. Avoid another whole-bank
host-copy iteration: check direct resident views only if per-owner 350K
capacity and immutable original/Phase references can be retained. The ≥200 t/s
single-stream AgentOps goal remains open.

### R16/031–032: fixed32 compatibility restored, latency still unacceptable for selection

[R16 native and fixed32 evidence](../../bench/qwen4_decode/receipts/20261211-r16-immutable-modality.json).
Actual T1 and spec8 passed the 13 modality cases each (720 full GDN witnesses
in total), including state invalidation, parked restore and STOP. The same
fresh red224 HTTP request, capped at 32, passed the unchanged predicate on both
e12 and `ec76ae28`. CPU reparse validated raw SSE, native work, owner joins and
byte readbacks. HTTP wall: **3.969 vs 16.668 s**, startup to healthy: **32.210
vs 120.191 s**. The candidate's 13.596 s bank switch is included in its
14.571 s request prefill. This corrects the earlier compatibility failure but
is not an acceptable low-cost vision path or evidence of live text throughput.
Do not promote whole-bank host refill on this screen. The text-qualified R13
rate (127.661 t/s) is not inherited; neither is its task TTCR, including the
admission slowdown. No changes to the supported MTP1207 alternate.

**R16/033–035, text-only native.** The immutable candidate passes real
349000 fresh tokens + 16 generated on each arm with all experts resident.
Prefill took 146.598 s vs e12 144.121 s. Two cold 65536-token requests took
44.383 s pooled vs 43.196 s (+2.75%, within the +5% limit). Own T1, spec8,
forced rejection, STOP, reset, park/remount and all 570 GDN witnesses passed.
[Raw-reparsed closure](../../bench/qwen4_decode/receipts/20261211-r16-immutable-text-native.json)
rebuilds 29 requests from logs; this is not live AgentOps qualification or a
prefill speedup. The fixed32 wall-cost rejection above still stands.

## Phase FP32-router ablation: CPU-prepared

[H-qwen4-phase-router-f32](ledger.md#h-qwen4-phase-router-f32--isolate-routing-off-qualified-phase)
selects one operator from measured complete router costs, not from either
multi-operator profile's task failures. The
[pinned native gate](../../bench/qwen4_decode/QWEN4_PHASE_ROUTER_ABLATION.md)
compares the unchanged qualified Phase config against that config plus FP32
routing on the same new ELF. Only CPU admission has been exercised; no HIP
build, GPU, live task, vision or production verdict. This is separate from
`ec76ae28` and its pending modality qualification.

**R16/041:** on the unchanged fresh red224 request with a 32-token cap,
Phase + FP32 router and e12 both pass. [Paired receipt](../../bench/qwen4_decode/receipts/20261211-r16-phase-router-fixed32.json).
Wall 2.871 s (2 generated, stop) vs 3.252 s (32 generated, length). This
is not an equal-output visual speedup or general recognition claim. Both
router consumers executed with Phase resident and no image-specific weights.
Advance this ELF to native and task qualification, not deployment yet.

**R16/048, matched live reference.** Both four-task e12 rounds passed in the
newly CPU-qualified sandbox: [117.208 native generated t/s, 428.018 s total
TTCR](../../bench/qwen4_decode/receipts/20261211-r16-fresh-agentops-reference.json).
All 54 actual task turns and 27 own replay requests were checked against raw
responses. Adaptive draft counters differed on 26 replay rows; the committed
messages, usage, finish and work matched. Compare future candidates to this
window, not to the 478.499 s historical TTCR from the different sandbox.

**R16/041–045, Phase + FP32 router.** [Combined native receipt](../../bench/qwen4_decode/receipts/20261211-r16-phase-router-native.json): 21 state requests, 570 GDN witnesses and actual 349000 fresh tokens + 16 generated on each arm. Cold 64K prefill took 44.367 s versus 44.378 s for same-ELF Phase, 2.71% slower than the separate e12 control. On 28 decode requests the router produced 11744 tokens at 118.755 t/s versus 11083 at 117.087 t/s. Restricting to the 18 requests with equal output length gives 120.555 versus 118.893 t/s; only five requests matched output IDs. This is a native screen, not AgentOps quality or a production rate.

**R16/055, Phase + FP32 router rejected.** [The two complete task rounds](../../bench/qwen4_decode/receipts/20261211-r16-phase-router-live-negative.json) achieved 4/8 against the matched e12's 8/8. `cache-audit` missed twice (turn budget, then timeout); `retry-debug` ended in `BoundaryError` twice. Pooled successful `stream-usage` TTCR fell from 60.419 to 35.562 s, but `admission` rose from 70.921 to 76.295 s. There is no comparable total candidate time-to-correct-result. The 125.096 generated t/s includes failed attempts; it is not qualified AgentOps throughput. Do not install this target. Return to isolated changes on the original-router Phase path; the single-op ablation rules out this particular composition, not every FP32 router.

R16 closed with lease exit 0: 13/14 jobs returned zero, none unresolved. Both 055 task rounds had terminal outcomes before the worker received signal 15; no successful own replay is claimed. Selected e12 was restored and passed authenticated text inference (anonymous request rejected). Closure SHA `73fe9eaca79e1f51327bdfb7ae7b84ef2c7caff1bd9adcaea4aa9ac202e7ccf1`.


### R17 QSA output source integration — 2026-12-11

The default-off Phase + ten QSA output projection implementation from
`b7f7b435` is integrated beside the new Coeff16 runtime. Conflict resolution
preserves the prior Phase/router qualification and its separate full28 scope.
QSA requires ordinary Phase and original HC/router; Coeff16, modality rebinding
and full native-body combinations remain rejected until explicitly implemented
and independently qualified. The candidate's ready source/ELF, cold packets
and ongoing R17 receipts are unchanged; this import does not rebuild them.

All 79 relevant Python policy/qualification tests pass, as do the C++ dense
profile inventory and independent pack oracle (496,320 groups and 15,882,240
values). Independent source review found no material merge issue. This is CPU
integration evidence; it does not inherit a new main build, model quality or
production eligibility. The frozen QSA hardware and separate warm-cache gates
continue against their exact candidate.
[Source integration receipt](../../bench/qwen4_decode/receipts/20261211-qsa-output-main-integration.json).

### R17 Front32 source integration — 2026-12-11

The useful actual L0 T2/T3 screens now have a complete, default-off runtime
profile, `g16-g32pp-front32`, with its own numerical identity. It extends
ordinary FP32-coefficient Phase to IQ4_XS layers 0–7 while retaining original
coda 32–39. Both decode and all prefill widths use the declared G16/G32
arithmetic through existing kernel entries. Typed loader/cache extents,
finite preflight, full-bank receipts and state fingerprints cover the complete
8,192-expert transformed range. Coeff16 and selective QSA stay independent.

[The CPU receipt](../../bench/qwen4_decode/receipts/20261211-front32-runtime-cpu.json)
contains 19 passing host process cases and 91 passing qualification regressions.
The calculated owner 0 growth is 1 GiB over ordinary Phase; actual memory fit,
own recurrent state/capacity and task quality are not established by component
screens or CPU mocks. No ready ELF was rebuilt. The
[next qualification plan](../../bench/qwen4_decode/QWEN4_FRONT32_RUNTIME.md#next-qualification-of-the-independent-profiles)
includes the full actual Coeff16 finite-RNE inventory and separate cache-enabled
state, 350K continuation and unchanged AgentOps evidence for each new profile.

The subsequent explicit `g16-g32pp-front32-coeff16` target combines the two
pack stages under a third enum, math identity and typed bank inventory.
It preserves the independent controls for same-ELF screens. Calculated growth
is 640 MiB over original expert weights, saving 3 GiB versus FP32 Front32;
no additive speed or task-quality claim follows. Both pack stages complete
before GPU publication, and exact ordinary-Phase admission rejects accidental
QSA/router composition. [Combined CPU receipt](../../bench/qwen4_decode/receipts/20261211-front32-coeff16-runtime-cpu.json)
records 22 passing host cases and 91 qualification regressions. The next
full target gate requires actual all-8,192-expert finite packing, its own warm
state/350K continuation and unchanged AgentOps quality. No new ELF has yet
been built; one coherent source build replaces separate interim builds.


### Phase text-first cache6 native qualification — 2026-12-11

The ready source `96d59d26` / ELF `53630831` now passes its own
production-cache native gates with config `4277441e`: six prompt checkpoints,
period 16,384, root default 2,048 and no host conversation parking. No ELF was
rebuilt and neither the old cache4 R13 state result nor QSA's R17 state result
was substituted for these executions.

[The actual native receipt](../../bench/qwen4_decode/receipts/20261211-phase-cache6-native.json)
retains closed stock jobs 101/102 and raw artifact hashes. State qualification
completed 41 requests across T1, real DFlash, fresh-process replay and forced
rejection. There are 38 complete 30-layer GDN inventories and 41 successful
completed-result comparisons covering own output IDs, committed target state
and full GDN state. Real DFlash accepted 317/442 proposals; forced B8 rollback
completed 63 rejected windows on both the cold seed and its own warm append.

The edited-history input has token LCP 41,462 and correctly resumes from the
compatible 16,384 periodic checkpoint, reading 27,126 tokens. The branch is
inferred from RESUME and the known prefix; no direct checkpoint-decision
observer is claimed. Its own append reuses 43,573 and reads one token. Decode
STOP ends at nine tokens for T1 and eight for DFlash; those stopped snapshots
are not equal-state evidence. Both recovery paths reproduce their own target
result/state. Prefill STOP intentionally has incomplete prompt accounting;
recovery reuses 32,768 and reads 10,742. DFlash resets and reconstructs available
taps at these boundaries; raw hot drafter-state restoration is not claimed.

Filled-capacity first/replay both process 349,000 fresh tokens and generate 16,
then reuse 349,015/read one on the 349,016-token own append. Cold PP is
148,036.2/147,822.1 ms; warm PP is 1.8/1.5 ms. Own outputs are exact, native
processes exit zero, and no experts stream or host conversations park. The
short 16-token suffix is a boundary check, not AgentOps throughput; full state
hash equality at 350K is not claimed. Stock window 01 closed with lease exit
zero and restored the selected e12 cache6 service.

The separately retained installed 43.5K–61.6K OpenCode tool loop passed its
28-check external oracle and all 12 warm-prefix boundaries. Fresh matched
AgentOps reference is running; Phase follows through the same owned HTTP
transport. These native gates alone do not declare production eligibility,
matched TTCR improvement or the 200 t/s goal complete.

### Selective GDN QKV successor integration — 2026-12-11

Source `7614312a`, integrated as `f35834a9`, adds the explicit default-off
`gdn-qkv` dense profile alongside ordinary Phase. Exactly 30 GDN QKV matrices
use native W4A8 narrow execution and expansion of the same W4 bank for prefill.
The original gate, GDN output, QSA, router and HC remain selected. A separate
18,432-byte maximum-T8 verifier A8 scratch preserves the gate's Q8_1 input;
the scalar path explicitly prepares Q8_1 again before the original gate.
Other expert profiles and implicit numerical compositions are refused.

Host profile census, the full 2048×8192 pack oracle (32,659,456 checked values),
208 conversation checks and 25 policy tests pass; root source review and 13
integration policy tests also pass. Calculated bank payload is 330 MiB across
owners 8/7/8/7; the selected matrices use 22 rather than 34 bytes per group.
These are layout calculations, not hardware gains. Existing probes are being
extended narrowly to measure actual QKV plus original-gate costs, including
activation preparation; own runtime quality and clean warm TTCR remain pending.
