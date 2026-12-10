# Head EP4: GPU count buckets for the complete routed operator

This is an isolated component target. It does not change product dispatch or
claim full-model quality, capacity, or speed. Its numerical identity is
`qwen4-head-ep4-gdn4-qsa2-count-buckets-v1`.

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

Hardware execution and performance remain pending until the bound campaign
packet is independently reviewed and run.
