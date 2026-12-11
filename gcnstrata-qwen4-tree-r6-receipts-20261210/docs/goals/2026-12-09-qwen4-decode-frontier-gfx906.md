# Qwen4 gfx906 decode frontier — 200+ tokens/s

Status: active implementation and hardware research. Started 2026-12-09.

## Goal and acceptance

Reach **at least 200 pooled generated tokens/s, single stream, on actual
AgentOps tasks** with the current Qwen4-35B-A3B UD-Q4_K_M abliterated target on
four gfx906 cards with 16 GiB each. Parallel-request aggregate throughput and
selected synthetic prompts do not satisfy this goal. Measure live task TTCR,
frozen exact request replay and prefill, retaining explicit task failures.

The outcome must include the working binary, actual production deployment,
implementation and reproducible evidence in `main`, and maintained correctness,
capacity, residency, tokenizer/quantization and other significant properties of
the qualified production profile. The previous prefill goal is closed; its
results and negative findings are context, not a reopened objective.

## Execution contract

The user explicitly authorizes production downtime, architecture changes and
direct integration of qualified improvements into `main` and production.
Operate autonomously in long cycles:

**Profile → hypothesis → executable prototype/benchmark → measure → analyze →
implement → E2E → commit/push main → production → profile again.**

Start with hardware profiling and the Qwen4 DFlash2 port while independently
probing a stronger verifier architecture. The plan is a navigation aid and may
change with measurements. Research includes code and execution, not only reports.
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
this target. A change of arithmetic order needs explicit correctness qualification.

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

Prioritize EP2×PP2, EP4 and selective TP according to measured cost. Preserve
whole expert quant bytes and original top-k contribution slots; canonical FP32
reduction cannot be replaced by rank-grouped summation. The retained CPU ordered
gather passed4194304 comparisons, while naive regrouping changed908879 words.
Offline T4 weight reuse speedups1.767/2.873/2.943 and PCIe payload estimates are
proxies, to be replaced by actual decode captures and GPU chains.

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


### R5: tree QSA parent-state and canonical commit hardware closure (2026-12-10)

- Isolated runtime prototype `6e20b3916231534e0fb57c71cf37461c8fd1d4ed` completes the missing QSA ancestor path: native rounded indexer keys, unchanged block scores/top-k and INT8 attention, per-node quantized KV, 24 spare pages per QSA pool and branch page-table metadata. The 350K canonical prefix is shared and immutable until the selected path is committed. GDN/PLE and retained residual/tap planes are canonicalized in ancestor order before the native linear commit replay.
- `bench/qwen4_decode/receipts/20261210-tree-qsa-r5.json`: all four gfx906 cards PASS the native parent-path oracle for widths 1–8, bases 0/1/2/3/2045/2048/349992 and 350000-cell capacity. Coverage is 168 same-address A-B-A graph frames plus 56 eager frames, 1008 total node oracles, exact codes/scales/attention and every selected ancestor path. Independent four-card shards ran concurrently; matched serial runs used the identical binary/cases/cards and produced identical native log hashes. Measured worker elapsed time improved 3.4758×. This is R&D scheduling speed, not inference throughput.
- Review found a real initial-T1 hazard: a shared captured commit graph could publish unstaged tree KV. The prototype now copies an explicit active epoch flag into that graph and checks it before reading any tree-only input. The updated four-card oracle PASS includes inactive poisoned keep=99/path=-1 → active selected path → reset inactive. Commit error status is copied after the commit graph and synchronized before acceptance.
- Host discriminator PASS: 5914 tree topologies, 46233 ancestor/conv/PLE paths and 362879 canonical-acceptance cases; candidate-only selector tie/finite checks and strict diagnostic proposal-file admission. Separate `STRATA_QWEN4_TREE_RECORD/REPLAY` records only candidate parents/IDs keyed by position/anchor/width; the target oracle remains live, allowing forced rejected and non-adjacent partial paths without mislabelling the linear replay gate.
- Fresh coherent CMake build PASS: 156 build tasks, 146 fresh objects, including all 11 observed consumers of changed `QsaState` layout and all 4 consumers of changed `Verifier` layout. Candidate ELF `0399d7284db6115973553b480c506975b11e0219506ce689dbdf94583b94424e`. HIP compiler/LLVM and gfx906 options are pinned; C/CXX Clang23 and portable AVX2 GGML differ from production GCC15/native, so runtime claims require same-ELF OFF/ON plus historical target IDs. No old ABI objects were reused.
- Scope remains a component-qualified runtime prototype. Full model state/STOP/hot-cache/350K capacity, AgentOps quality and live throughput have not yet passed. No production promotion or >=200 t/s claim follows from these component receipts. Tree8's existing row18 CPU proxy improves mean accepted inputs only 12.44%; target verifier latency and concurrent multi-GPU dataflow remain the main limit.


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
