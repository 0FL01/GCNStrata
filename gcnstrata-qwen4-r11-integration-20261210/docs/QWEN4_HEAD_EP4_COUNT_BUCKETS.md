# Head EP4: GPU count buckets for the complete routed operator

This is an isolated component target. It does not change product dispatch or
claim full-model quality, capacity, or speed. Its numerical identity is
`qwen4-head-ep4-gdn4-qsa2-count-buckets-v1`.

The tested research implementation remains at commit
`e84fbf6b72e2bce8877be8644c4f39ea966f3928`. This publication adds only
evidence and a CPU reader; it does not merge that branch over the current
full40 phase-bank implementation or enable a runtime path.

The [R14 layer0 measurements](../bench/qwen4_decode/receipts/20261210-r14-head-ep4-paired-cost.json)
exposed a complete bulk routed-operator cost of roughly 6.5–6.9 ms per EP4 rank.
The original component divides 64 local experts
into four rectangular 16-expert tables and selects one MMQ width from total
token count T for every table. Actual per-expert counts are much smaller and
uneven. The [experimental DMA publisher](../bench/qwen4_decode/receipts/20261210-r14-head-ep4-bulk-dma.json)
also lost 10.51% in the same-ELF complete bulk operator. That result remains negative; this candidate uses the original
shader exchange for every width.

## Declared arithmetic and dataflow

T1–T8 use the unchanged grouped native operator. T9–T512 keep each complete
original expert bank resident and preserve the original activation quantizers,
SwiGLU, Down scatter, and ascending original-slot local reduction. For each
projection and expert, the candidate selects the first minimum `ceil(count/J)`
among admitted native widths 8,16,24,32,40,48,64. Thus an expert's arithmetic no
longer depends on the largest row count in a rectangular group. Different
outputs from the rectangular target are permitted.

One GPU kernel reads the already computed 64 counts, builds ascending-expert
compact column prefixes in each width bucket, and validates all bounds. Each
bucket then executes the original native MMQ tile body. GU, activation
preparation and Down are all included. There is no host route readback, host
grouping, dynamic allocation or device-side launch in the captured path. A
7,600-byte plan occupies 7,680 aligned bytes per owner. Scratch capacity remains
T×8 rows; inactive GU initialization and activation preparation remain unchanged
to isolate this dataflow change.

Graphs need fixed launch bounds. For each bucket, the submitted columns are at
most the smaller of 64 times its largest possible column count and 8T times the
largest exact columns/count ratio over its eligible counts. Both are integer
bounds on every valid population with at most 64 experts, counts≤T and at most 8T
owned rows. Unused CTAs return before loading weights or entering barriers.
The probe reports actual useful columns and submitted columns independently.

The new MMQ translation unit links only into the component library; the
selected production MMQ object is unchanged. The opt-in bool defaults false.
The count-bucket candidate and rectangular control both disable experimental
DMA publication.

## Required evidence

The CPU test checks all 65,024 width choices, mixed-population launch bounds,
complete row coverage with no overlap, empty owners, hot experts, noncontiguous
expert slots, malformed counts and retained actual R14 layer0 counts. A bounded
knapsack oracle independently exhausts 168 small-width population cases.

The hardware gate compares every GPU bucket-plan byte to its CPU address
oracle. A separate serial per-expert MMQ oracle selects its own J from that
expert's actual count and checks full GU, hidden activations, Down rows and local
reduction. Unowned reference Down slots remain NaN and must never be read.
Actual A/B payloads, eight maximally hot owner0 experts with three empty owners,
balanced noncontiguous experts and an invalid duplicate route are covered.
These checks occur outside timing.

The existing complete-layer own-target gates remain mandatory: all narrow
prefixes, bulk prefix boundaries, canonical read-only verification, causal
two-body A/B/A, two-slot reuse, cancel/poison, and failure before any rank
commits. Clean selected/candidate ABBA timing includes the complete operator;
a separate same-ELF rectangular/count-bucket ABBA isolates the new bulk
dataflow. Diagnostic phase events do not enter headline measurements.

## R15 hardware result

[R15/060](../bench/qwen4_decode/receipts/20261210-r15-head-ep4-count-buckets.json)
passed the complete own-state and operator gates, including full GPU plan
readback, all sixteen serial per-expert cases, empty owners, unowned NaN slots,
malformed routes, all declared rejection prefixes, causal slot reuse, cancel,
and failure before any canonical commit. The two clean comparisons each retain
their own raw samples; diagnostic phase events are separate.

The same-ELF T512 rectangular/count-bucket comparison improved complete body
time from 29.57678 to 28.97694 ms (2.028%) and complete host time from 31.74218
to 31.13778 ms (1.904%). Both profiles replayed their own outputs exactly; the
observed cross-profile full output also matched, although that equality was not
required by the new numerical contract.

The complete layer still loses to the selected e12 path. In the independent
selected/candidate pair, T512 body time was 19.33326 versus 28.96734 ms and
complete host time was 19.37342 versus 31.08034 ms: 49.83% and 60.43% slower.
The unchanged T1/T2/T3 paths also remain slower than selected. This is an
isolated internal gain, not an architecture or deployment qualification.

The separate T512 diagnostic records put the complete routed operator at
5.97–6.19 ms per EP4 rank and 5.33 ms on selected. Their rank maxima must not be
summed into a headline latency. Actual submitted/useful CTA counts across four
owners were 29,504/2,984 for GU and 59,136/6,688 for Down. The unused CTAs exit
before weight loads and barriers, but still belong to the fixed graph launch.
This records remaining work; it does not establish that empty CTAs caused the
measured loss. The full T×8 hidden preparation remains unchanged in this
experiment.

Do not adopt this candidate into full40 or production from these measurements.
In particular, this original-bank-only component predates the full40 phase
expert adapter and must not overwrite its layer8–31 replacement-bank dispatch.
The earlier DMA loss remains preserved and both measured arms keep DMA off.

## Separate PP4 commit-bound check

The [selected PP4 applicability check](../bench/qwen4_decode/receipts/20261210-r15-pp4-commit-bound64-applicability.json)
closed the proposed annotation-only port of the local EP4 commit64 fix. The
actual selected e12 batched commit already declares the same 128-thread bound
as its 32×4 launch. Its selected device code has 138 VGPRs, zero VGPR spills,
and zero private bytes; the per-layer fallback is also bounded and spill-free.
The local EP4 experiment had a different 16×4 launch with an unbounded
declaration. No PP4 source change, build, or hardware rerun was made. A new
64-thread PP4 tiling would require its own hypothesis and measurements.
