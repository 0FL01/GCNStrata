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
