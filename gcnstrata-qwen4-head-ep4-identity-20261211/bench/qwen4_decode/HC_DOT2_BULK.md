# HC DOT2 bulk weight reuse

The original negative full-bulk experiment remains on the [closed research branch](https://github.com/0FL01/GCNStrata/tree/rd/qwen4-hc-dot2-bulk-r11-closed), source `662f0f3`. Its implementation is now retained in main as the basis for the explicit mixed HC successor. The unchanged all-DOT2 bulk profile remains unqualified and is not selected in production.

This candidate addresses the wide-prefill cost of the existing
`qwen4-hc-w16a16-dot2-f32-v1` runtime. The earlier narrow runtime saved HC work
at T2/T3, but its complete 64K prefill took 15.14% longer than the selected HPA
profile. Repeating the narrow two-row dataflow at a large batch did not establish
an acceptable complete-model profile.

## Runtime change

`qwen4_hc_dot2_read_packed_batch` selects an eight-row instantiation when the
actual batch has at least eight rows. Smaller batches and the existing verifier
`read_packed_multi` entry point retain flow2. The eight-row down kernel reuses
each loaded weight across eight normalized inputs. The up kernel reuses each
weight chunk across the same eight bottleneck rows and emits both native output
images in its epilogue.

The change preserves this HC profile's FP16 input and weight representation,
FP32 accumulation, per-lane K traversal and reduction ordering. It changes no
resident matrix format, arena size, persistent payload, graph pointer or default
HPA dispatch. It does not claim equality with the old HPA numerical target.

The down kernel reserves 32 KiB of LDS for eight packed input rows. The up
kernel reserves 4 KiB for eight bottleneck rows plus 1 KiB for injection gates.
Each block derives its active row count from the remaining batch; guarded loads,
reductions and stores use that count. Both reuse barriers are uniform across the
block. The existing native two-row implementation remains a separately callable
control in the component probe.

## Hardware discriminator

`hc_dot2_bulk_probe.cpp` reads the retained actual T8 captures from the two HC
halves in layers 0, 3, 20 and 39. It checks the complete pack/down/up chain,
including normalized FP16 input, bottleneck, RMS/injection, mixed output and both
BF16 and FP16 images. A scalar FP64 reference separately checks the explicit HC
profile. Eager execution, graph replay, interleaved A/B/A inputs, immutable
residuals and guarded tails are part of the component gate.

The captured row used for destination row `r` is `(r + r / 8) % 8`. This rotates
the second tile instead of repeating `r % 8`, so a wrong block base cannot pass
merely because every eight-row tile has identical data. Repeated actual inputs
remain a component fixture, not a measured full-model bulk workload. The width
set is 1 through 9, then 64, 511 and 512: it covers all row tails, the first second
tile, a wide batch and the last wide tail without duplicating equivalent cases.

Timing uses four ABBA rounds of nine graph replays per flow after warmup. The
measured chain includes input packing and both native output images. Resets and
validation execute outside the timed events. Component speed is compared with
retained flow2; it is not compared with selected HPA and cannot establish a model
speedup on its own.

## Full-model decision

Advancement requires numerical component PASS and measured bulk improvement.
The first full-model screen then compares fresh selected HPA and candidate DOT2
processes, each with a 256-token warmup followed by two cold 65,536-token prefill
requests. Both execute the same full inputs with no prefix reuse. The strict
cost gate requires the candidate's summed prefill latency to be no higher than
the selected profile's. All 240 resident HC matrices across 80 halves must pass
the existing actual-byte startup witness.

Only a successful full-prefill result can justify further own-target
state/rollback, native decode, 350K capacity and live AgentOps qualification.
The component fixture alone does not establish task quality, acceptance, TTCR or
production qualification.

## R11 measured result

Source `cd8d173ae590973c672249609a95a04d89796e4a` completed the component gate
on one gfx906 GPU. All 48 width/layer-pair cases passed, including 48 independent
FP64 checks and 218,393,600 compared words. Recalculation from 3,456 event samples
reproduced the four-round medians. Across T64, T511 and T512 the summed candidate
chain time was 0.820420 times flow2; every bulk case was faster. At T512 the four
layer-pair ratios were 0.820498, 0.813589, 0.824128 and 0.818090.

The subsequent full-model gate completed native execution and all resident-byte
checks, but **failed the strict prefill cost gate**. Fresh selected HPA took
21,666.7 and 21,654.2 ms for the two cold 64K requests. The candidate took 23,298.4
and 23,347.0 ms. Summed candidate/reference latency was **1.076741**, a 7.67%
regression. Both arms fully read 65,536 tokens per request with zero reuse and
generated the requested 32 tokens. Changed generation trajectories were allowed
and were not the reason for rejection.

The worker's nonzero exit therefore records a completed negative performance
decision, not an admission failure or runtime crash. Cleanup completed with empty
KFD ownership. No additional own-target state, 350K capacity, live AgentOps or
production qualification was run for this unchanged candidate. A subsequent
attempt needs a concrete new bulk dataflow or an explicitly qualified mixed
arithmetic policy; repeating this exact variant is not justified.

The sanitized timings and evidence hashes are retained in
[`receipts/20261210-hc-dot2-bulk-r11.json`](receipts/20261210-hc-dot2-bulk-r11.json).
