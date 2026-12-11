# Independent eight-lane HC up rows

This component-only successor addresses the measured up projection in
`9db5148`; runtime dispatch remains unchanged. R9 pack-once T2/T3 complete
eight-HC costs were 560.800/556.879 us against 333.040/384.640 us for the
original BF16 read. The new pack/down phases were much cheaper than the first
FP16 implementation, but retained up still took 406.880/386.240 us in separate
prepared-phase graphs. Those measurements have different cache order and
boundaries, so their sums are not an additive model budget.

## The mechanism being tested

The linked retained Window up body contains one weight-vector load at 0x3d34,
a zero-outstanding-memory wait at 0x3d60, four DOT2 instructions, five dependent
cross-lane permutations, then state loads and a lane-zero sigmoid/residual
epilogue. Its next output's weight load follows both token epilogues. Each
logical 32-lane warp executes sixteen such outputs serially. The allocated
resources are 40 VGPRs and 2,304 LDS bytes, with only 64 CTAs for T1/T2 on the
60-CU board. This is a source/ISA dependency diagnosis, not a measured stall or
occupancy attribution.

The new up kernel assigns one independent output to each eight-lane group.
It loads four weight vectors and state operands before consuming the low-rank
activation. There is no loop over outputs, and the grid has 256 CTAs per pair
of rows. The first two XOR32 stages become local sums of the old four partials;
only XOR4/2/1 remain cross-lane. The chosen mapping is useful for independent
work and memory overlap. Preserving the explicit finite-input arithmetic tree
does not impose a task-quality ceiling on future native arithmetic.

Norm/pack and tiled down are unchanged. Caller-owned scratch, original row
indices, canonical FP32 residual/RMS, and stream-ordered lifetimes are retained.
Eight-column CTAs cannot own a whole Q8_1 output group. Therefore requested
Q8 output uses a separate ordinary stream-ordered image kernel, counted inside
the full read and the up phase. No inter-CTA last-writer counter is introduced.
Contiguous prefill's BF16/FP16 images are produced by each output owner.

## Frozen discriminator

The same ELF contains original BF16, pack-once with old up, and the new up.
All eight retained FP16 entry bodies and their actual descriptor fields must
remain byte-identical. The linked new resource census must report allocation
fields rather than infer physical VGPRs from logical metadata. CPU checks cover
the folded reduction, unique output ownership, ragged token groups and Q8 image
ownership. Actual ISA must show independent preloads and removal of the serial
output loop before hardware admission.

Use the existing two distinct actual T8 frame sets, layers 0/3/20/39 and both
halves. T1–7 are their prefixes. Exact retained-profile outputs, corrected
single-round packed operands, canonical R/RMS, immutable inputs, inactive
scratch, canaries and graph A/B/A must pass for window, contiguous prefill-image
and Q8-image modes. The independent FP64 arithmetic check and differences from
original BF16 remain separately reported. No actual narrow trajectory or wide
prefill performance follows from those fixtures.

Time both plain and Q8-image complete reads. Each mode has a four-round ABBA
pair against original BF16 and another against pack-once with old up. For the
Q8 mode, original BF16 explicitly includes its native image producer and the
candidate includes its additional image node. Retain all nine event samples
per arm/round. Prepared phase graphs are diagnostic only. Advancement requires
at least 10% lower complete-chain cost than the matched original BF16 control
at both T2 and T3 in both timed modes, alongside every numerical/state guard.

Relative to the last plain complete chain, the candidate must save at least
261.064 us per eight HC halves at T2 and 210.703 us at T3 to meet that threshold.
An up cost around 15–20 us per HC is a planning target, not a latency prediction
from adding prepared phases. A winner still needs the full-model native
arithmetic, prefill, state, capacity, quality and TTCR gates. There is no model
speed, 350K or production claim from this component.
