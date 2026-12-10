# GDN4 narrow discriminator

This additive experiment follows the measured R14 complete-layer regression.
The old instrumented per-rank GDN interval is diagnostic evidence, not a clean
operator budget. No production profile selects these research entry points.

Two independent mechanisms are tested on actual layer0 weights and inputs:

- The retained recurrence launches 64 threads but has an implicit maximum
  workgroup size of1024. Exact-ELF gfx906 metadata reports19 VGPR spills and68
  bytes of private memory for its commit. A second symbol declares the actual
  64-thread limit while retaining every explicit arithmetic expression.
- Local Q8 shapes2048→2048,2048→1024 and1024→2048 bypass the full-matrix Qwen4
  shape policy. The existing explicit R2 row variant is tested without LDS;
  its host admission now also accepts K1024. Ordinary policy and bulk dispatch
  are unchanged.

The four explicit profiles are baseline, bounded commit, R2 projections,
and their combination. Baseline calls the retained producer/commit entry points
when no diagnostic callback is supplied. Every profile has its own sequential
T1 oracle and accepted-prefix state; a new trajectory is not a rejection reason.
The bounded duplicate makes its implementation difference directly inspectable.
The CPU predecessor also bounded producer recurrence: it raised61 to75 VGPR
without removing a spill. That unmeasured producer change is omitted. Every
final profile uses the retained producer recurrence; only commit gets the new
launch bound. Its exact-ELF resource count is88 VGPR with no spill/private bytes.

`qwen4_head_ep4_gdn_narrow_probe` requires exactly one visible gfx906 GPU and
accepts a separate logical rank0..3. It owns only local GDN weights and a
replicated HC0 input producer, with no expert or peer allocation. Original token
embedding rows are decoded by the retained device embedding kernel. Layer0's
original broadcast R is passed through HC0 in chunks of at most8. Those actual
mixed vectors are then fixed input rows for every arm; the initial recurrent
prefix is reconstructed independently by each profile's T1 arithmetic. This
does not claim the original captured prestate or a full-model trajectory.

For T1/T2/T3/T8 the probe checks full output and complete recurrent/history state
at every keep0..T, graph A/B/A replay, readonly verification, invalid keep with
no state mutation, inactive output rows, allocation canaries and complete
immutable weight readback. An uninstrumented producer graph and an
uninstrumented producer-plus-commit graph are measured in separate ABBA pairs
against baseline. Reset, input upload, weight loading and validation are outside
the GPU timing interval. Separate graphs contain external timing-event nodes
for all projections, packs, gates, convolution, recurrence, norm and commit.
Those event-instrumented values are not the headline and must not be summed
with unrelated rank maxima.

CLI:

```text
qwen4_head_ep4_gdn_narrow_probe PACK GGUF_CSV IDS_TEXT LOGICAL_RANK PREFIX WIDTHS_CSV ABBA_CYCLES
```

The first bounded packet uses prefix16, widths1,2,3,8, and11 ABBA cycles. A
component gain must still pass a clean complete-layer comparison and full
runtime state/task/capacity qualification. The unchanged bulk path is outside
this experiment's performance claim.

## R14 measurement and reader correction

The unchanged `4c340639` probe ran independently on physical GPU0/logical rank0
and physical GPU1/logical rank3. Both native children returned zero and emitted
all 1,126 records. Each rank passed 16 own numerical cases, covering every
accepted prefix for T1/T2/T3/T8, all four profiles, replay, readonly verification,
invalid keeps, canaries and immutable weights. Each process held 17,498,688
weight bytes, 548,864 state bytes and 262,400 scratch bytes; it held no experts.

The original wrappers returned one after the native children completed. Their
only failure was a statistics-definition mismatch: the retained C++ helper
sorts samples and returns `x[x.size()/2]`, whereas the wrapper used Python's
mean of the middle two values. There are 22 samples per arm. The immutable
worker failures, raw logs and wrapper remain retained. The CPU reader
`bench/qwen4_decode/recompute_head_ep4_gdn_narrow.py` reproduces the original
failure, verifies the exact native upper median with the original tolerances,
repeats every inventory/numeric/timing/cleanup check, and separately reports the
conventional middle-pair median. Seven focused tests include the even-22
discriminator, a false conventional-median witness and altered raw samples.
No GPU repetition was needed.

For the combined R2 plus bounded-commit profile, clean upper-median costs were:

- Logical rank0: T2 producer 170.240 to 77.760 microseconds; producer plus
  commit 187.840 to 88.320 microseconds. T3 producer 176.320 to 85.600;
  producer plus commit 198.240 to 97.760 microseconds.
- Logical rank3: T2 producer 171.040 to 77.600 microseconds; producer plus
  commit 187.520 to 88.000 microseconds. T3 producer 177.920 to 85.920;
  producer plus commit 197.120 to 97.760 microseconds.

The conventional medians give the same decision: complete T2 costs are
187.680 to 88.320 and 187.280 to 87.920 microseconds; complete T3 costs are
198.080 to 97.760 and 197.040 to 97.760 microseconds. R2 projections provide
most of the reduction. Bounded commit alone saves about 5–8 microseconds in
these pairs. The separate diagnostic graphs locate the projection reductions
in QKV and output; they remain unsuitable as clean whole-operator timings.

The public receipt is
`bench/qwen4_decode/receipts/20261210-head-ep4-gdn-narrow-r14.json`.
This supports a coherent complete-layer/full-runtime successor with an explicit
numerical identity. It does not qualify task quality, cross-rank transport,
full-layer speed, full40 latency, bulk cost or filled 350K capacity.
