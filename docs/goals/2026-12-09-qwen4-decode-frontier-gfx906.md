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
