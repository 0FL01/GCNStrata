# Qwen4 narrow HC: occupancy experiment

This component experiment changes down-projection row/block and activation-tile
geometry. It retains the production FP32 norm, every ordered BF16 dot8/FMA,
the lane's global K traversal, XOR32 reduction, SiLU and the original up
epilogue. Ordinary dispatch changes only with the separately gated runtime
flag described below. `fused_gr_qwen4_narrow` is an
explicit BF16-only gfx906/Qwen4 T1–8 API; unadmitted inputs return false.

The existing T8 staged down projection has 33 blocks and 64 KiB dynamic LDS.
Variant 1 uses four logical rows per 128-thread block, two 512-float activation
tiles per token, 65 blocks and 32 KiB LDS at T8. Variant 2 uses two rows per
64-thread block, two 256-float tiles, 130 blocks and 16 KiB LDS. Both keep the
complete K dot on one logical warp. This is distinct from splitting a window
into multiple T4 HC reads; it does not split or regroup the FP32 reduction.
Additional staging barriers and activation traffic can outweigh occupancy.
Only full-chain measurements decide the result.

Capture the ordinary engine's actual R, pending write/injection and output
using `HC_CAPTURE.md`. The baseline and candidate then read exact BF16 native
pack tensors; F32 pack records are admitted only when every value is already
BF16 exact. There is no re-quantization or approximate clone.

Build target: `qwen4_decode_hc_narrow_probe`.

```
qwen4_decode_hc_narrow_probe PACK FIRST_LIST SECOND_LIST DEVICE REPEATS
```

An optional final comma-separated variant selection overrides the original
`1,2` default. The next experiment uses `3,4,5,6`, so rejected candidates are
not timed again. Variants3/4 retain the original1024-wide activation tile,
eight K iterations and64 KiB LDS at T8, with four/two logical rows per block.
Variant5 removes LDS staging and barriers, reading normalized activations
directly with the original dot8 helper and four rows per block. Variant6
uses the same direct path but partitions independent tokens into pairs;
nearby CTAs share weight rows and own disjoint token outputs. It retains
each individual token's complete K traversal and reduction. The additional
weight reads and direct activation traffic are measured costs, not assumed
to be free. The normalized scratch and original up stage remain unchanged.

Static resource inspection of sourceea27452 found that direct variant5 at T8
used256 VGPR and300 bytes of private scratch, while variant6 used137 VGPR
with no scratch. Variants7/8 therefore retain the respective direct mappings
but keep only one weight chunk and its successor in flight. Their32 chunk
additions remain in the same order; there are no activation-staging barriers
to multiply. This is a register-live-range hypothesis, separate from the
initial LDS-capacity hypothesis, and requires a new actual-chain device gate.

The paired lists normally contain both HC halves from layers 0, 3, 20 and 39,
from two distinct actual T8 windows. All outputs are compared with the
recorded engine values. T1–7 tests use prefixes of those real T8 inputs;
they are not actual trajectories captured at narrower verifier widths.

The probe runs the checked current full HC path and both full-chain candidates
eagerly and as retained graphs. It uploads A, then changed actual B, then A
again without replacing graphs or buffers. It checks original/update R,
low-rank activation, inverse RMS, injection and mixed output bit for bit,
compares normalized scratch against the independent baseline, verifies inactive
tails/canaries/immutable inputs/weights, and shares the same HC sync words
across every read and graph epoch. Sync words are zeroed once at construction.

Timed graphs rotate through the distinct selected HC matrices. Restoration of
in-place R and output poisoning are ordered before the starting event, outside
the measured interval. Four ABBA rounds report the complete norm/down/up
chain and per-read latency, plus absolute saved microseconds. This is a
component chain with captured inputs, not an end-to-end model TG measurement.
Both the eager and A→B→A exactness gates must pass before timing is reported.

The actual capture engine uses a separate pinned source snapshot. Adding its
capture member changes `sizeof(Verifier)`, so every translation unit depending
on `verify_moe_capture.hpp` must be rebuilt. The retained frozen406 Ninja
dependency closure contains `verify.cpp`, `generate.cpp`, and
`qwen4_ep_helper.cu`. Replacing only `verify.cpp.o` is insufficient.

## First actual device gate: smaller tiles rejected

The source7695ce8 component completed254,201,856 exact full-word comparisons
on gfx906 device0, including actual recorded output, in-place updates, guards,
immutable tensors, and changed A→B→A payloads in the same graphs. Both variants
were slower at every tested prefix width. At T8 the baseline eight-HC chain
took908.519 microseconds, variant1 took1075.919 (0.8444×), and variant2
took1441.079 (0.6303×, matched baseline908.280). The full result and source,
ELF, capture and private-evidence hashes are in
[the component receipt](receipts/hc-narrow-component.json).

Neither candidate is admitted to production. Remaining-device repetition of
the same performance hypothesis was cancelled. The source establishes that
the initial change kept approximately the same total physical wave count
(132 versus130), while doubling or quadrupling the number of staging barriers
and block-replicated activation copies. Registers and per-block LDS fell,
but that alone did not reduce full-chain latency. These observations do not
establish an HBM bandwidth limit; no counter attribution has been made.
For T1–4, the checked reference also uses its existing one-kernel fused path,
whereas these explicit candidates have separate norm/down/up launches.

The next experiment separates the mechanisms: preserve the original1024-wide
K tile while changing rows per block, then compare direct activation loads
without staging and independent token groups. All use the same canonical
dot8, increasing per-lane K order and XOR32 reduction. They must pass the
same full-chain oracle before their timings can be interpreted.

## Staging discriminator: limited direct token-pair gain

Source ea27452 passed 482,955,264 full-word comparisons for variants 3–6.
Keeping the original K tile with fewer rows per CTA was slower at every
width. Direct full-T reads also lost at T8. Direct token pairs (variant 6)
improved the actual T8 eight-read chain from 910.399 to 850.200 microseconds,
a gain of 1.0708× or 7.525 microseconds per HC read. Prefix T5 and T7 gained
1.1193× and 1.1296×; T6 improved only 0.46%, and T1–4 were slower.
See [the source-bound staging receipt](receipts/hc-staging-component.json).

The component gain does not yet justify an engine dispatch change. The next
bounded-register candidates are built to address the observed compiler
resource pressure; actual device timing remains their acceptance gate.

## Register lifetime gate: wide-window candidate

Source 3be80fb passed 254,201,856 full-word comparisons. At T8, token-pair
variant 8 reduced the eight-HC chain from 910.399 to 802.080 microseconds
(1.1350×), saving 13.540 microseconds per HC read. It also improved prefix
T6 by 1.0888×. The previous four-chunk variant 6 remains faster at prefixes
T5 and T7. Full-T variant 7 no longer spills but does not improve T8,
showing that register count alone does not predict latency.
See [the register-lifetime receipt](receipts/hc-register-component.json).

The candidate map preserves stock T1–4, chooses variant 6 for T5/T7 and
variant 8 for T6/T8. It still needs the other three GPUs, native dataflow and
matched engine measurement. A linear extrapolation of the T8 component
saving to 80 HC reads is about 1.08 milliseconds per window; it is not an
observed verifier or decode gain. The original up stage remains unchanged.

## Native integration candidate (default off)

`STRATA_Q4_HC_DIRECT=1` enables the measured map only inside the existing
staged BF16 layer-read down projection. Its default is off. The existing
norm/up kernels, stage timestamps, scratch ownership, in-place R epilogue
and fused T1–4 path stay in place. The final mixer, quantized HC weights,
fused-Q8 output and explicit alternate read/tiling controls retain their
stock paths. Admission checks gfx906 wave64 and the compiled Qwen4 geometry.

Probe selection `9` uses the same pure width map with the explicit component
API, including stock T1–4. It is the remaining-device qualification arm.
The component probe rejects an active runtime flag so its reference cannot
silently become the candidate. Native graph/state/STOP and matched AgentOps
timing remain required before enabling this flag in production.

The combined map then passed on physical GPUs 1, 2 and 3 with another
419,475,456 full-word comparisons. Its T8 whole-chain gain was 1.1307–1.1339×,
saving 105.2–107.7 microseconds per eight reads; T5/T6/T7 gains were
1.1169–1.1203×, 1.0904–1.0920× and 1.1248–1.1256×. Stock T1–4 remained
within timing variation. This complements the earlier device0 selected
component gates. The [three-device receipt](receipts/hc-policy-three-gpu.json)
pins source 8bae9b9, its ELF and the exact capture/measurement receipts.
It establishes component portability across the four GPUs, while native
integration and production qualification remain open.

## Up-projection row parallelism experiment

Component variant 10 combines the measured wide down map with a new up
projection that assigns one row to each eight-lane group. The original up
body handles two rows serially per group. Keeping 256 threads while reducing
the output-column tile from 16 to 8 doubles the grid from 128 to 256 blocks,
without duplicating weight rows or splitting tokens. Each row retains the
four dot8 terms, `(p0+p2)+(p1+p3)`, XOR8 reduction, in-place write arithmetic,
and the canonical sum of four HC streams. Only staging of the small low-rank
activation is replicated across the additional blocks. The runtime flag
continues to select the previously gated down-only policy; this new up is
component-only. T1–4 still use the checked fused path in the probe.

The first actual device0 gate passed 254,201,856 full-word comparisons. At T8,
the combined candidate reduced the eight-HC chain from 911.280 to 739.439
microseconds (1.2324×). The matched down-only control took 803.319 microseconds;
the new up therefore saved another 63.880 microseconds per eight reads.
Combined T5/T6/T7 gains were 1.2201×, 1.1901× and 1.2257×; T1–4 stayed on
the stock fused path. The compiler's up allocation fell from 106 to 68 VGPR,
with no scratch in either version. This supports the row-parallelism
experiment without establishing a cache or HBM explanation.

[The up-row component receipt](receipts/hc-up-row-component.json) retains
the source/ELF/capture/resource pins, exactness closure and all 16 measured
control/candidate rows. Remaining-device replication and a separately pinned
combined native integration are next; this component result is not a
production throughput claim.

## Combined down/up replication on all four GPUs

The same probe ELF subsequently passed on physical GPUs 1, 2 and 3. Together
with device0, the retained gates checked 1,016,807,424 full words, including
actual captured outputs, in-place updates, canaries, immutable weights and
changed A-to-B-to-A inputs on the same graphs. All 64 ABBA summaries were
independently recomputed from the pinned raw logs.

Across all four devices, the full eight-read T8 HC chain fell from
907.240–911.280 to 738.120–739.439 microseconds, a 1.2285–1.2343× gain.
The new up kernel contributed another 63.360–66.162 microseconds relative to
the matched down-only control. Prefix T5/T6/T7 combined gains were
1.2163–1.2217×, 1.1873–1.1933× and 1.2231–1.2283×. T1–4 retain the
existing fused implementation. These prefixes come from actual T8 windows;
they do not replace actual narrow-width verifier trajectories.

The [all-device combined receipt](receipts/hc-up-all-four-gpu.json) retains
the measurement and exactness closure. Coherent native source `f584c70`
combines the down map and up kernel under the existing default-off
`STRATA_Q4_HC_DIRECT` flag only for complete T5–8 layer reads. It introduces
no new buffers or state. Native fixed-T8 off/on, actual AgentOps, target-state,
STOP, prefill, capacity and HTTP qualification remain separate gates; the
component saving is not an observed production throughput or TTCR gain.

## Narrow two-launch resource split (component variant11)

The next explicit candidate targets T1–4. It launches the retained
`gr_one_kernel<T, false, T>` norm/down specialization, followed by the
already checked row-parallel up kernel. The reference remains the ordinary
single fused norm/down/up launch. This tests whether removing the up branch
from the first kernel and sharing its weights across tokens in the second
kernel offsets the added launch. It does not repeat the rejected three-launch
norm/down/up staging variants.

No arithmetic body or production dispatch changes. The new explicit API
requires the caller's existing zero-initialized sync words; the original API
and symbol remain available. The probe retains the same allocation and sync
words across eager execution, graph capture, changed A-to-B-to-A inputs and
ABBA timing. It checks all sync words return to zero, exact outputs,
in-place R updates and canaries. T5–8 select the reference in this variant.
T1–4 are prefixes of actual T8 captures, not actual narrow trajectories.

The device0 gate passed 139,825,152 exact word comparisons but slowed every
narrow width. Full eight-read chains changed from 277.960 to 318.760 us at
T1, 333.080 to 360.240 us at T2, 384.440 to 411.560 us at T3, and 468.760
to 482.600 us at T4. The first kernel uses 68–70 VGPR versus 73 for the
retained fused UPT1 kernel; neither uses scratch. This small static reduction
does not establish improved occupancy. The added launch and loss of overlap
remain possible costs, not independently measured explanations.

The [exact negative receipt](receipts/hc-narrow-two-launch.json) retains all
ABBA rows and resource/ELF/capture pins. Variant11 is parked; no additional
device replication or native integration is planned for this hypothesis.
