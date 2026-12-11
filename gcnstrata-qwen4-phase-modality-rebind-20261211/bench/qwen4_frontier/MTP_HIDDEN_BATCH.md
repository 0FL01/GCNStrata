# Qwen4 prompt hidden batch

`STRATA_QWEN4_MTP_HIDDEN_BATCH=1` is an opt-in runtime candidate. It replaces
four independent Q8_1-quantize + Q8_0-NC8 pairs in the MTP T8 prompt graph with
one quantize32 and one interleaved four-group NC8 kernel. The hidden matrix,
per-lane K sequence, SDOT4 arithmetic and XOR64 FP32 reduction remain unchanged.
There is no NC32 accumulator and no change to model precision.

## Measured reason to implement

The standalone `qwen4_mtp_hidden_probe` at source
`a2889428dabfa1086d85d595821954b8a598d6e6`, ELF SHA256
`8ab0d56f9a878bb70eccf4afb3bb4cbd2ceef8eba4bdebfd8e3c47adc25f91e8`,
compared the original four NC8 calls with independent grouped/interleaved launches
on actual captured normalized hidden inputs and native Q8_0 weights. Both the
NC1 and NC8 original paths matched the captured runtime output word for word.

For the early 32K sample, the full quantization-plus-projection chain fell from
0.175402477 to 0.120804980 ms; for the late 64K sample, from 0.176025018 to
0.120829999 ms. These are 31.13% and 31.36% reductions in this component's GPU
time, from nine alternating-order samples with 64 serial graph replays each.
All compared F32 output words and Q8_1 bytes matched, including poisoned replay
and output guards. The winning chain has two nodes instead of eight.

This is **component evidence for the precursor**, not runtime or E2E
qualification of the new source. No whole-prefill gain follows directly from
these ratios; MTP remains only part of the prefill critical path.

## Admission and fallback

The new flag defaults to off and accepts only the exact strings `0` and `1`.
It requires the existing `STRATA_QWEN4_MTP_PREFILL8=1` admission, which checks
Qwen4-35B geometry, gfx906 wave64, max_t4 and exact native MMVQ layout. The new
candidate also requires chain_rows4, unshared native projections, no projection
or head Q4 conversion, standard wave dispatch, no wave LDS path and no Q8 packed
override. Its `fc_hidden.weight` must be a unique, aligned, complete native
Q8_0 2048×2048 tensor within the loaded dense allocation.

`record_forward` explicitly passes whether it is recording a prompt-only graph.
The candidate requires that bit, T8, row0, HC4, N2048 and Q8_0 at the call site.
Decode's direct `record_front` call retains a false default, including any
future width change. Prompt tails T1–T4 retain the original loop. The existing
prefill-group/window skip planner is unchanged.

Before either launch, the wrapper rejects null, unaligned, wrapping,
overlapping or short-scratch spans. A false return enqueues nothing; the admitted
runtime treats such a preflight failure as an error. Launch failures throw and
are never retried through the fallback after work has been enqueued.

## Buffer and graph ownership

The candidate appends a private **73,728-byte** Q8_1 buffer to the existing MTP
arena only when enabled. All original arena offsets and the common `xq_` extent
remain unchanged. This costs 72 KiB beyond the prior allocation, rather than
expanding its 36 KiB common buffer in place. The small additional reservation
avoids reusing scratch whose bytes other graph stages expect.

The hidden buffer covers 32×2048/32 native 36-byte Q8_1 blocks. It lives as long
as the arena, after the captured graphs are destroyed, and is used on the same
owning MTP stream as quantization, projection and the following broadcast-add.
No allocation, copy, synchronization, environment lookup or host logging occurs
inside the two-launch wrapper or at graph replay. The record-time stderr line
is a graph-construction receipt; it is not an execution counter or GPU timer.

The candidate changes neither the MTP token/window policy nor the decode graph.
The new arena extent still requires the normal runtime memory and lifecycle
qualification; a CPU offset audit is not a hardware proof.

## Numerical provenance

`src/kernels/cuda/native_mmvq.cu` remains byte-identical to the precursor pin
`51e1ec894ad97e1f82776d9d496d87be9114acdff5fc6ad4c235685b3c10a579`.
The new `qwen4_mtp_hidden.cu` contains the checked probe's arithmetic with only
its private namespace and explanatory header changed. The source test regenerates
that precursor and compares the entire arithmetic region byte for byte.
The inherited generator additionally reverses the group/row address transform
and checks it against the original wave kernel body. Quantization's arithmetic
body is unchanged.

The winning launch is fixed to `SmallTraits<Q80Block,8>`, NCOLS8, R1, 256 threads,
grid `(4,512)`, interleaved mapping. Quantization is 256 blocks of 256 threads;
all 32-value reductions stay inside their original columns. The two modes do
not reorder arithmetic across columns or token/HC groups.

## Host evidence and remaining device gates

The host gate exercises the actual scope/span predicates: 26,000 checks,
exactly one admitted scope in the tested Cartesian product, explicit future-T8
decode rejection, all span alias orientations, adjacent ranges, alignment,
null, wrap and scratch-boundary cases. Seven Python source/probe tests cover
the byte-preserved arithmetic, all 65,536 output destinations, original K
sequence, two-launch wrapper, explicit prompt route and arena/graph lifetime.

The receipt in `receipts/mtp_hidden_runtime_cpu.json` records exact source and
host executable identities. Build with the normal gfx906 q4_lite configuration
and qualify the **new runtime ELF** before accepting this change:

- Verify compiler resources/ISA and actual constructed T8 batch graph.
- Compare raw captured hn/h2, output IDs, counters, owner state and raw MTP
  state against the qualified runtime and same-ELF flag-off controls.
- Run clean matched cold, append, short/medium/long contexts and the sustained
  decode guard, followed by STOP/reset/park/restore and capacity gates.
- Include live AgentOps tasks and exact request replay before promotion under
  the current operational contract.

The current implementation remains default-off until those gates establish a
repeatable E2E improvement and preserve the configured limits.
