# Explicit GDN R2/commit64 runtime successor

R14 isolated complete-GDN measurements support replacing the three local Q8
projections with their existing R2 implementation and bounding the commit
recurrence to its actual 64-thread CTA. The retained 4c340639 device arithmetic
and component ablations are the source of this successor. The source change
does not itself establish a full-layer or full-model speedup.

`Qwen4HeadEp4Options::gdn_profile` is immutable after construction. It defaults
to `Legacy`. The only new value, `Rows2Commit64`, selects the measured combined
entry points for widths 1 through 8. This includes a final narrow prompt chunk;
widths above 8 keep the original MMQ producer and original bulk commit. The
runtime's expert phase distinction remains verifier G16 and prompt G32.

The numerical target is
`qwen4-head-ep4-gdn4-r2-commit64-qsa2-phase-experts-original-dense-head-v1`.
Owner witnesses, native INFO/DONE and the session configuration fingerprint use
that identity. Legacy retains its exact previous identity. Session layout and
file format are unchanged, but a session from one numerical target is refused
by the other's configuration check before device mutation.

The standalone native adapter accepts:

```text
--gdn-profile legacy
--gdn-profile rows2-commit64
```

There is no process environment selector or live profile mutation. The ordinary
production executable does not dispatch this standalone runtime. Original dense
weights, original head, experts, canonical state layout, per-layer retained
pending arenas, accepted taps, cancellation, abort and all-layer commit admission
retain their existing implementation. The profile adds no device allocations.
The rejected experimental bulk DMA path is explicitly disabled by every new
cost-harness layer and is not selected by the runtime.

## Bounded hardware discriminators

The existing full40 functional probe adds `--check-r2` and `--plan-r2`; old
`--check` and `--plan` retain Legacy. Its full original-head T1/verifier test,
all 18 accepted-prefix cases, A/B/A keep0, submitted-graph cancellation,
late rank2/layer35 rejected producer, abort and bulk RESET replay remain intact.
The new profile must pass these checks before its runtime cost result is admitted.

`qwen4_head_ep4_gdn_layer_cost_probe` constructs Legacy EP4, the R2 successor and
the selected e12 whole-layer control in one executable. Inputs are actual
layer0 token embeddings and original layer0 weights. Each arm reconstructs its
own declared prefix; no cross-profile token/tensor equality is required. Every
narrow keep, full output/route/state, graph A/B/A and immutable-weight guard is
checked. The unchanged width512 EP4 path additionally requires exact Legacy
versus successor output, routes and state.

Two independent clean ABBA comparisons measure the successor against Legacy
EP4 and against the selected implementation. Body GPU time, body-plus-commit
GPU span and complete host time remain separate. No diagnostic event nodes
enter either pair. Route counts expose the actual skew for every arm. The
selected bulk implementation includes its real mapped route readback, CPU
grouping, shared overlap and production buckets. This is a layer0 comparison,
not an inference from an unrelated layer or GU-only kernel.

```text
qwen4_head_ep4_gdn_layer_cost_probe PACK GGUF_CSV IDS_TEXT PREFIX WIDTHS_CSV ABBA_CYCLES
```

`qwen4_head_ep4_runtime_cost_probe` measures complete40 verifier GPU time and
the verifier-plus-accepted-commit host envelope for T1/T2/T3/T8. Full40 weight
sets cannot coexist within the supported reserve, so the experiment uses four
sequential, independently loaded blocks: Legacy, successor, successor, Legacy.
Only one runtime allocation set is live at a time. Model loading, capture,
warmups and prefix RESET/reconstruction are outside the timed samples. Each
sample commits all supplied rows; own picks, the last full original-head row,
all40 state and the accepted frontier must replay exactly. The accepted-tap
pointer and row extent are checked; this probe does not compare tap values.

```text
qwen4_head_ep4_runtime_cost_probe PACK PLE CONTEXT BULK IDS_TEXT SAMPLES_PER_BLOCK GGUF...
```

Both probes label the retained C++ upper-middle median explicitly. Raw samples
remain the primary evidence, and readers must also report conventional medians
without changing that native witness. Block ABBA results are distinguished from
the interleaved layer pairs. Neither screen is an AgentOps throughput result.
Fresh own state, live task quality, full prefill cost and filled 350K capacity
remain required before deployment.

## R15 complete-layer result

The corrected R15/073 packet uses the complete selected e12 configuration
environment, with the same explicit tuple in every arm. The older queued
R15/070 packet omitted the HC and Q8 controls. It failed the probe's initial
admission before model execution, produced no measured cases and remains an
immutable failed antecedent. Its results are not used as a control.

The 073 original layer0 discriminator passed its own complete output, routes,
state, all narrow accepted prefixes, captured A/B/A and weight-readback checks.
It retained 509 JSON records, including 440 clean samples from 11 ABBA cycles
per pair and width. Layer0 uses its original expert weights; the phase expert
region in the complete40 runtime requires its separate full-model gate.
Every narrow 073 arm reconstructs exactly 32 prefix tokens; T512 starts at
position zero. This differs from the earlier paired-cost prefix2040. The planned
complete40 clean-cost probe also uses prefix32. These screens do not measure
long-context or live AgentOps speed.

Against Legacy EP4, T2 body time fell from 551.039 to 461.439 us and complete
host time from 883.054 to 781.246 us. T3 body fell from 636.800 to 547.679 us
and host from 980.172 to 869.805 us. These are about 16.3%/14.0% body and
11.5%/11.3% complete-host improvements. T8 changed little and the unchanged
T512 path remained about 29.53 ms. These values use the declared upper-middle
median of 22 samples; the receipt also gives conventional middle-pair medians.

The separate selected-control pair still favors selected e12. At T2, its body
was 425.759 us versus 462.080 us for the successor; complete host was 501.147
versus 781.195 us. At T3, body was 528.800 versus 540.959 us and host 608.762
versus 870.823 us. T512 selected body was 19.338 ms versus 29.537 ms. The useful
gain within EP4 admits a bounded fresh complete40 state and verifier-cost
screen. It establishes no selected-runtime or AgentOps speedup.

The public raw pins and all paired costs are in
[`head-ep4-gdn-layer-r15.json`](../bench/qwen4_decode/receipts/head-ep4-gdn-layer-r15.json).

## R15 complete40 state result

The fresh same-environment R15/071 gate passed all 18 accepted-prefix cases
for widths 1, 2, 3 and 8, including keep0. Full original-head logits and all40
canonical state matched the profile's own sequential execution. Captured
A/B/A, submitted-graph cancellation, the late rank2/layer35 producer fault
before any canonical commit, abort and two T512 RESET replays also passed.
The frozen source and functional ELF were unchanged by the evidence closure.

The gate read back all 165 resident allocations, 160 whole-expert banks and
four complete owners. All 10240 experts were resident, with original dense
weights and original head. Capacity350000 and bulk512 arenas were allocated.
Across 19 observations per rank, the smallest observed free memory was
3,179,282,432 bytes on rank2, above the 805,306,368-byte reserve. This is a
sampled allocation/state result; the gate did not fill a 350K conversation.

[`head-ep4-gdn-state-r15.json`](../bench/qwen4_decode/receipts/head-ep4-gdn-state-r15.json)
retains the exact source, executable, environment, raw pins, accepted-prefix
inventory and observed memory. Functional host intervals include first-use
preparation and are not used as clean verifier measurements. AgentOps quality,
native-adapter/session qualification and full-runtime speed remain separate.

## R15 clean complete40 verifier result

R15/072 then passed the clean complete40 comparison under the same exact
environment and prefix32. Four separately loaded allocation blocks ran in
Legacy, successor, successor, Legacy order. Each block contributed five samples
at T1/T2/T3/T8; only one complete weight/state allocation set was live at a time.
Capture, prefix reconstruction and warmup were outside the measured intervals.
Every sample accepted all supplied input rows. This measures verifier and
commit cost without drafter work or task generation.

The successor reduced complete verifier-plus-commit host time from 21.123 to
18.176 ms at T1, from 24.727 to 21.745 ms at T2, from 28.797 to 25.646 ms at T3
and from 49.346 to 47.872 ms at T8. The corresponding reductions are 13.95%,
12.06%, 10.94% and 2.99%. At T2 the body GPU interval fell from 23.652 to
20.823 ms; at T3 it fell from 27.558 to 24.586 ms. The receipt preserves both
upper-middle and conventional medians of all ten samples per profile and width.

All 16 replay checks passed for the complete canonical state, picks, last full
original-head row, accepted frontier and accepted-tap extent. Tap values were
not compared. Each of the four allocation blocks independently closed its
165 allocation readbacks, 160 expert banks and four owner witnesses.

[`head-ep4-gdn-cost-r15.json`](../bench/qwen4_decode/receipts/head-ep4-gdn-cost-r15.json)
retains all paired costs and raw pins. The improvement survives composition
into the full EP4 runtime. This experiment has no selected full-model arm,
long-context cost, prefill-rate or live AgentOps measurement. The separate073
selected layer result remains negative; it is not replaced by the Legacy EP4
comparison.

## Environment and session scope

The new GDN enum does not remove environment selectors consumed by reused
operators. In frozen649, the standalone adapter fixes only part of that tuple;
the session configuration does not yet fingerprint the remaining selectors.
The adapter's prefill chunk also partitions PromptG32 and is absent from the
session identity. The R15 successor packets sanitize ambient numerical controls
and explicitly bind the full selected configuration plus chunk512. Their own
state evidence applies only to that tuple. Before adapter deployment or broader
SessionFile reuse, a successor must enforce and identify the admitted numerical
environment and prompt partition policy. The frozen measured binary remains
unchanged.
