# Next verifier dataflow after R9

This is a falsifiable implementation shortlist, not a measured candidate or a
production change. The primary track remains native numerical execution for
both decode and prefill. The unchanged e12/MICRO4 production is the old-math
control; it is stronger than the old serial fixed-T4 controls. New numerical
profiles may change reductions, precision and target tokens, but must have
coherent prompt, T1, speculative and accepted-state semantics. Actual AgentOps
quality and completion time decide usefulness.

## The budget that must change

The qualified e12 native28 run generated 12993 tokens in 115218.7 ms with 4195
noninitial windows. Its native width counters give 99948.812 ms of verifier,
commit and output work, leaving 15269.888 ms of unassigned decode cost. The
remainder is arithmetic subtraction, not an operator attribution. T2/T3 account
for 2331 windows and 47766.443 ms; their mean window costs are 18.566172/22.409234 ms.
The MICRO policy deliberately uses one group at these widths. At the fixed
recorded work and schedule, 200 t/s needs 50253.7 ms less total decode and a mean
verifier budget of 11.846272 ms if the remainder stays unchanged. Changed target
outputs or a different adaptive trajectory invalidate that fixed-work forecast.
See [native28 evidence](../bench/qwen4_decode/receipts/20261210-micro-min2-native-r6.json).

The low-perturbation T8 observer measures the cost of filling the four-stage
pipeline: first consumer waits of about 3.898/8.049/12.061 ms, versus under 0.191 ms
of payload/publication per card. The four local compute envelopes total about
16.96/17.28/16.27/17.84 ms per card over four two-row groups. These are envelopes,
not continuous compute utilization or a decomposition into HC and MoE. Its
GPU3 tail of 2.500 ms has not been attributed entirely to the head. See the
[clock-bounded observer](../bench/qwen4_decode/receipts/20261210-r8-micro-compute-observer.json).

The executable [budget calculator](../bench/qwen4_decode/verifier_next_budget.py)
recomputes these quantities and the conditional estimates below directly from
pinned public receipts. Its output is a CPU planning result; it runs no model.

## 1. Permanent paired EP2 with a replicated body and a new reduction

The materially different candidate uses pairs 0/1 and 2/3, twenty layers per
pair. Each rank keeps the complete dense, HC, router, shared-expert and GDN
body for its layers. Fixed expert parity assigns whole routed experts; complete
native output rows and K dimensions remain local. The next local body consumes
the merged MoE output. This avoids the quarter-row kernels, GU allgathers and
operator-by-operator owner returns of the measured negative full-TP4 path.

The retained [planning source at 3bbd7bd](https://github.com/0FL01/GCNStrata/blob/3bbd7bd8ec867611a645bd95b804509856aaba00/docs/QWEN4_PAIRED_EP2_BODY.md)
counts 53 logical exchanges: 40 MoE, ten canonical QSA output returns, seed, PLE
and the complete pair handoff. Both replicas already have the QSA input, so it
does not need another broadcast. The handoff after layer 19 includes 8192
residual floats, 2048 pending MoE output floats and four inject coefficients;
sending only residual state loses the pending FFN write.

The useful numerical form reduces owned top8 slots locally, then adds parity 0
and parity 1 partials, followed by shared output. First local multiplication,
ascending local FMA order, empty-group positive zero and final rounded sums are
explicit. The same function must be used by canonical prefill, T1 and spec.
The exact-slot exchange is an optional control that reconstructs the original
eight slots. It sends four times the partial form's aggregate MoE payload, not
eight times. Partial EP2 total payload is 884768 B per token, including all
53-phase boundary payloads; exact-slot total is 2850848 B per token. These byte
counts assume no link speed and do not establish latency.

Original-format extra whole-expert plus body weights are approximately
2.899/2.868/3.310/2.935 GB on ranks 0..3, before scratch, alignment and graphs.
Canonical prefill weights and QSA pools remain allocated. New native formats
must replace this original-format budget with actual packed extents; no old
free-memory observation can qualify 350K capacity. The original owner state is
borrowed and foreign full GDN states are cloned. Foreign import is 65863680 B
per request. Zero export is valid only after direct per-layer peer-clone versus
canonical equality is proved after accepted/rejected paths, EOS, STOP, reset,
restore and the next window. Canonical-only state fingerprints cannot see stale
foreign clones. Import and drain stay inside request time.

### Necessary savings, not a promised speedup

Replication leaves body cost C unchanged. Even ideal balanced routed cost E/2
gives `new = C + E/2 + H`, where H includes all additional uncovered transport,
dispatch, imbalance and amortized request-boundary work. With unchanged local
dispatch, reaching 15 ms at T3 therefore requires current routed cost of at
least 14.818 ms when H=0, or 16.818 ms when H=1 ms. At T2 the corresponding thresholds
are 7.132/9.132 ms. Current e12 T2/T3 routed cost has not been isolated. The older
source64 instrumented T4 routed 7.515 ms must not be substituted into that test.

This makes EP2 a supporting mechanism for a faster native body, not a standalone
assurance of 10–15 ms. Do not recover nominal concurrency by splitting T2 into
two one-row groups without measuring its kernel-width cost: the selected
single-group T1/T2 window ratio is about 0.801, already above the ideal two-stage
two-group crossover of 2/3 for uniformly scaling layers. This is a conditional
warning, not proof about different EP2 kernels.

The first executable discriminator should be a complete 20-layer pair chain
with the actual body, native expert arithmetic and state ownership, immediately
extended to the two-pair 40-layer path with its full 53-phase contract. Keep whole-model
window timing, boundary cost and actual allocated/free memory in that packet.
Use the current e12 MICRO4 control and a same-ELF OFF/T1 source control. For a
declared partial target compare its T1/spec state to itself, then actual task
quality. A transport-only benchmark or isolated MoE speedup cannot admit it.
An observed T3 above 15 ms falsifies the standalone latency target; a useful
matched whole-model gain can still advance as an intermediate contribution.
Stop an unchanged implementation that loses complete window/request time.
First isolate routed cost on actual adaptive e12 T2/T3 windows with sparse
markers that leave the baseline fast paths intact and quantify their own cost.
This measurement decides whether the ownership rewrite has enough absolute
budget; it is not another helper speedup campaign.

## 2. Speculative tree with ancestry preserved through MICRO groups

The earlier DFS/GDN and batched-QSA implementation correctly shortened some
fixed-budget trajectories but did not solve adaptive throughput. At warm T8 it
reduced noninitial windows 47→40 for 127 emitted tokens after the initial T1,
while raising per-window cost 47.092→48.637 ms. Warm request TG improved 288 ms;
the first cold request regressed 109.7 ms. At T4 it reduced 51→49 windows, added
0.912 ms per window and saved only 9.2 ms warm; pooled performance was negative.
Those measurements preceded the selected MICRO path. They do not measure a
tree+MICRO combination or a new numerical target. See the
[batched-QSA tree receipt](../bench/qwen4_decode/receipts/20261210-tree-qsa-batch-r6.json).

The new mechanism must preserve global node IDs, parent state and ancestor
visibility across whole-stage micro groups. A group boundary cannot reset GDN
fork state, reuse a parent's retained scratch early, or turn QSA masks into a
linear prefix. Each stage keeps per-layer parent checkpoints until all child
consumers finish. QSA uses only committed history plus that node's ancestors;
group 0 snapshots each layer's index tail and later groups preserve it. Full-T
target head, accepted-path canonicalization, all-owner commits and DFlash taps
must observe the same global node map. Rejected branches remain scratch.

The first discriminator is a complete tree+MICRO engine with fixed B4/B8 on
the same actual inputs, not an offline reranking of old window starts. Compare
against current adaptive e12 as well as a same-ELF linear control. Record node
budget, actual accepted-path yield, total windows, cold capture, noninitial
latency and actual request TG. The state oracle must cover parents on either
side of every group boundary, all accepted-prefix lengths, EOS and reset, plus
all 30 canonical GDN states. For a new numerical profile use its own actual T1.

At the old warm yields 127/49 and 127/40, 200 t/s permits at most 12.959/15.875 ms per
verifier window even with zero drafter/other cost. Current e12 mean T4/T8 costs
are 23.512/34.369 ms. This is a necessary budget under those fixed yields, not
an acceptance forecast; the old modest branching gain cannot simply be added
to the historical MICRO gain. A useful prototype must improve the actual
closed-loop yield-to-total-cost ratio substantially, especially on trajectories
currently dominated by T2/T3. Changed arithmetic is allowed to change proposal
acceptance, but quality and actual work must remain explicit.

## 3. Head-only vocabulary sharding as a bounded secondary contribution

Qwen4's target head is Q8_0 `[248320,2048]`: 540344320 B total, 135086080 B per
quarter. The selected owner can retain its original full head for canonical
prefill while GPUs 0–2 each allocate a new quarter copy. A complete immutable head
identity, row offsets and full readback bind every copy; 768 MiB reserve and 350K
capacity remain hardware gates.

This has partial precedent. The losing selective-TP runtime already sharded
this head together with all-layer projections and returned full logits; its
result does not isolate a late head-only path. Older Qwen3.8 Q6 head splitting
was deployed with small whole-model gains, but showed a concrete failure when
waiting peer graphs were launched before the peers became idle. The current
candidate must start only after final input publication and after the earlier
stage graphs have finished. It must not recreate those queue cycles. See
[Qwen3.8 head-split history](goals/2026-11-20-head-two-card-gfx906.md) and
[Qwen4 cached selective-TP result](../bench/qwen4_decode/receipts/20261210-dense-cached-q8-screen.json).

For a greedy first scope, broadcast the canonical Q8_1 hidden row and return
only each shard's exact argmax value/global ID/nonfinite flags. This needs 6912 B
of remote input per token and 36 B of peer result records rather than three
quarters of all FP32 logits. Tie order, NaN handling and global IDs must match
the native picker. Full sampling, penalties and top-p need their own exact
distributed-selection contract; a top1 result alone does not support them.
The retained Q8 full-matrix shape policy must be explicit in partial-row
dispatch rather than accidentally falling back to the older R1 kernel.

The actual source64 T4 head kernel measured 1.025 ms in an instrumented run.
Separate actual-weight/tiled-input component medians are 0.766875/0.924405 ms at
T2/T3. Ideal four-way scaling saves only 0.575/0.693 ms before communication,
selection and launch costs. Projecting the component medians onto the retained
e12 width counts gives a conditional 3.610 s ideal saving over 115.219 s total TG;
this cross-experiment projection is not a measured bound on current e12. No
in-situ e12 T2/T3 head-only timing has yet been obtained, and the 2.5 ms GPU3 tail
must not be treated as head cost.

The first discriminator should isolate late head-only execution in the full
MICRO engine, retain the original cached local output path as control, and
measure end-to-end head/pick completion plus actual whole-window delta. Stop
the unchanged design if complete head/pick saves less than 0.3 ms at T2/T3 or if
cold launch cost removes its real request gain. This is a small compatible
contribution, not the primary path to 200 t/s.

## Execution priority

Finish coherent native HC/MoE decode and prefill gates first. Use actual
operator and task measurements to decide whether the replicated-body EP2
condition is plausible; otherwise invest in body arithmetic and acceptance
before a large ownership rewrite. Tree+MICRO is selected as the independent architecture fork; ancestry must
remain explicit. A current-profile routed-phase observer is the immediate EP2
decision point. Head-only
sharding is bounded and lower priority. None of these candidates reopens the
unchanged 352/353-phase full-TP, single-CTA fused transport or cooperative
transport losers.
