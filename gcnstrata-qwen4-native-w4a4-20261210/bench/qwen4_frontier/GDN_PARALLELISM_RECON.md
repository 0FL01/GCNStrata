# Current R2 phase capture and exact GDN column partition

Status: source reconnaissance and the method for the completed diagnostic
acquisition. Actual R2 phase measurements are retained separately in
[the current profile receipt](receipts/r2-current-phase-profile.json). The
GDN column-partition candidates below remain unmeasured; serving arithmetic,
dispatch and allocations are unchanged by this work.

## Why measure phases again

The qualified R2 executable is
`64aa6dddcf11132beb965f6a5a9f67aab1e29f0f68fc705c7c1d5dd7cba77710`.
Its original qualification source is
`5c23dd4cd0268a639a48a4f81e25bed8bd0d91da`; the public rebuild at
`b0af266c2c57eb0e437160dfd5ec2ea390767917` produced the identical executable.
Source references below use the latter revision.

The retained R12 ALL trace contains owner/chunk timelines, routed MoE dispatch
and QSA wide dispatch, but **zero `strata prefill timing:` records**. Therefore
it cannot quantify current GDN input, convolution, recurrence and output
projection separately. R09b's phase records describe R1 before the R2 changes;
their proportions must not be used as current R2 bottleneck measurements.

R12 ALL's shared host timeline closes at 13,267.287 ms for 32K and 23,475.174 ms
for 64K. At 64K the owner service intervals are 18,236.774, 18,414.215,
17,584.046 and 18,541.582 ms. They overlap. On the last owner, 3,085.424 ms of
initial fill, 18,541.582 ms of service, 1,672.021 ms of callbacks, 0.254 ms
of other time inside chunk tails, 175.631 ms between chunks and 0.262 ms
after the last chunk close the same 23,475.174 ms wall. These are diagnostic
host intervals, not clean PP or GPU active time.

## Bounded acquisition on the unchanged executable

Use two fresh processes, each receiving the same retained 32K then 64K token
IDs, greedy sampling, cap32, no request pipe override. Both keep the qualified
R2 controls, physical devices 0–3, split10/20/30, startup pipe512, full 10,240
expert residency, INT8 KV and context capacity350000. Both use the existing
cache4 all-owner state observer policy. This policy change from production
cache0 is explicit and is identical on both arms.

The first process enables `STRATA_PREFILL_PIPE_TRACE=1`. The second adds only
`STRATA_PREFILL_TIMING=1`. Reuse the existing native harness, exact committed
owner-state comparison and raw MTP range comparator. The paired fresh process
history is required: a retained earlier run with an extra preceding request
is not the raw-state control for this acquisition. No live API, production
configuration selection or new model allocation policy is involved.

The root-owned hardware packet binds the actual R2 recovery lease, selected
executable, pinned container image, source/ELF bridge, model mounts, config and
input IDs. It admits the run only under both existing exclusive GPU locks.
The private retained inputs and operational bindings are not public artifacts.
There are four requests and two model startups; no optional clean benchmark
is attached to this diagnostic. The existing qualified clean R2 measurements
remain a separate receipt.

`prefill_phase_report.py` checks actual native request-summary framing, all
four ordered owner chunk maps, positive nested host timestamps, all 40 routed
layers and their 24/8/8 quant-pair inventory. Every timed token must have a
phase record: owner0 has one complete-run record; the other owners have one
record per chunk. A missing record is an error, not an implicit zero. The
unlabelled companion host-timer lines are syntax-checked and counted inside
each completed request but not attributed to an owner. Timers must follow
their completed owner chunks and precede the root completion record. Printed
durations have 1 ms resolution and percentages 0.1%; the
rounding bound is retained in each owner report.

### What the events mean

`src/prefill/prefill.cpp:2648–2695` records consecutive events on the existing
compute stream and folds them at existing MoE synchronizations. The gap is
charged to the preceding phase, including a gap in which the GPU waits for
host grouping or queued dependencies. The report is a stream interval
breakdown; it is not a busy-cycle breakdown. Owner0's `embed+steps` can include
inter-chunk pipeline backpressure. `host staging` is a runtime statistics
counter and is not summed as an interval.

At the GDN callsite, the `gdn` phase covers the input/gate/alpha-beta
projections; `gdn conv+gates` covers gates and convolution/L2; `gdn recurrence`
covers **both recurrence and output normalization**; `gdn out proj` covers
the output projection. The corresponding marks are in
`src/prefill/prefill.cpp:3550–3675`. The final printing scope is at
`src/prefill/prefill.cpp:5502`.

All per-owner stream measurements stay separate from the shared host wall.
Adding four owners' events cannot reconstruct elapsed request time. Phase
speedup must later be tested on the actual pipeline; reducing noncritical
overlapped work need not reduce wall time by the same amount.

## Actual GDN geometry and the narrow hypothesis

`include/strata/core/geometry.hpp:74–89` fixes q4_lite at S128, HK16, HV32,
value width4096 and convolution width8192. Comments referring to 48 heads or
48 blocks describe another geometry. With HEAD1, PP2, NOY1, no alternate
REC_HEADS/CHUNKED control, T≥165 and the existing gfx906/wave64/LDS admission,
`src/prefill/kernels.cu:1810–1823,1858–1879` selects
`gdn_rec_quad2c_kernel<256,16>` followed by
`gdn_out_norm_loop_kernel<false>`.

The first launch is 32 CTA of256 threads, four physical wave64 per CTA. Its
declared shared arrays total53,504 bytes. On the observed60-CU hardware, at
most32 CUs can own these32 blocks, and a64KiB LDS limit admits one such block
per CU. This is a potential placement limitation, **not an occupancy or
efficiency measurement**. Actual VGPR/SGPR/spills and symbol execution still
need the selected ELF and a launch witness.

The existing PP2 fallback (`STRATA_GFX906_GDN_256X16=0`) has64 CTA of128
threads with tile4 and11,328 bytes declared LDS. A bench-only128×8 variant
would keep64 CTA and use22,656 bytes. Both have two physical wave64 per CTA.
All three variants launch the same128 physical waves in total. Doubling the
block count does not double the total wave-level work or prove a speedup.
The128×16 shape would use45,312 bytes and allow only one CTA per CU, exposing
a possible second long scheduling wave for the remaining four blocks. It is
not the first candidate.

`gdn_column_geometry.py` exhaustively verifies the source mapping for these
shapes: all16,384 `(head,column,row-group)` owners and4,096 output columns are
covered exactly once, logical32-lane shuffle groups remain local, and every
Q/K float4 staging slot is initialized once. It verifies addressing and
declared shared-size arithmetic, not floating-point equivalence.

The numerical opportunity is an **independent value-column partition**.
`src/prefill/kernels.cu:838–955` assigns each state column to four ordered
row groups. Each group performs its32 FMAs in ascending row order; the four
partials are summed in the same explicit order. State updates, the output
dot product and token-to-token recurrence retain their original order.
Splitting columns can preserve those expressions. Splitting token time or
changing the row reduction is a different numerical contract and is outside
this experiment. The normalization that follows reads the entire head, so
fusing it into independent column blocks would require another reduction
design and is not part of the proposal.

## Falsifier and next device criterion

First obtain the fresh phase capture. If recurrence-plus-normalization is a
small current critical-path exposure, prioritize the larger measured phase;
do not implement a GDN variant because the32-CTA launch looks sparse.

If recurrence remains material, the smallest existing-binary discriminator
is a matched diagnostic pair with wide256×16 enabled and disabled, retaining
all other controls. A bench128×8 body is justified only if the measured
recurrence cost and resources support it. Its actual-input oracle must
compare every FP32 state/output word and every BF16 output word, after
poisoning output storage, with input immutability, guard and nonfinite gates.
Use actual post-convolution `h`, gate/beta, starting state, z/gamma and epsilon
from a bounded capture, with full T2560/4096 and tails2047/4095. State resets
must precede each arm. Both recurrence alone and recurrence-plus-normalization
must be timed; no observer runs inside clean timed repetitions.

Acceptance requires complete exact output/state parity, a reproducible
component improvement and then matched clean E2E gain on the pipeline. An
arithmetic mismatch, a slower complete chain, or no pipeline benefit rejects
that candidate. No runtime admission changes follow from CPU ownership proof.

## Launch and resource evidence is a separate scope

The existing phase and route timers do not identify GDN or BLAS launch symbols.
No verified retained HIP launch interceptor was found in the bounded current
source/harness search. The first acquisition therefore reports this limit
explicitly instead of treating a flag or a static symbol as execution proof.

A separate, bench-only witness may later record the successful launch's
symbol, device, stream, grid, block size and dynamic shared bytes against the
same pinned ELF/image and input history. Registration/symbol resolution and
error forwarding must be checked; unknown symbols cannot be guessed. Compare
its state/trajectory with the non-witness control. It must not inject events,
synchronize, tune libraries or contribute clean timing samples.

The existing resource auditor can inspect the exact ELF with a name filter
`gdn_rec_quad2c_kernel|gdn_out_norm_loop_kernel`. Preserve code-object target,
VGPR/SGPR/LDS/private segment and ISA. Static metadata establishes compiled
resources, while only the separately qualified launch witness establishes
execution. Until then the fresh event capture is still useful at phase scope.
