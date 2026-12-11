# Q4 affine GU: grouped activation tile discriminator

## Actual selected prefill input

The optional `DEVICE ITERATIONS actual ORIGINAL_BANK RAW_PREFILL LAYER` probe
mode consumes the unchanged selected runtime's `STRATA_DUMP_MOE_INPUT` format.
It uses the observed T, original token-major FP32 mixed input, and original
token-slot expert IDs. It accepts all 256 possible experts and reconstructs the
selected full-group row sort with the same production host helper, including
the unchanged partial-group tail. It does not repeat a narrow input to synthesize
the prefill distribution.

The raw hook does not capture routing weights, shared output, or a reference
model output. This mode explicitly uses uniform `1/8` routing weights and a
zero shared output in every arm. The actual prefill combine is included in the
complete event interval with that common scaffold. The scalar original-code GU
oracle covers every actual token/expert/output row, then the changed-input
variant; eight bounded CPU workers run this arithmetic outside GPU event timing.
The same-HQ original-bank down/mapping control and each MMQ graph's own eager
reference remain mandatory. No comparison to an invented captured output occurs.

This is a distribution and complete-operator diagnostic. The failed synthetic
tile advancement gate remains failed; an actual-input timing result does not
admit a model campaign, replace the earlier receipt, or establish task quality.

## Component dataflow

This component-only entry, `qwen4_affine_gu_grouped_tile4`, changes activation
movement while preserving the explicit `qwen4-q4k-affine-w4a8-v1` arithmetic.
No runtime dispatch calls it. The retained scalar entry remains available for
same-binary comparison.

One CTA owns eight complete output rows of one expert. As in the retained
implementation, each row's two sets of 32 weight groups stay in registers
through the expert's entire entry loop. The new path cooperatively loads four
activation entries at a time into 10 KiB of LDS: 8 KiB of codes, 1 KiB of scales,
and 1 KiB of integer sums. Each input group has one producer for each word.
Word-major storage makes the 32 logical lanes' reads contiguous. A CTA barrier
precedes consumption and another precedes reuse of that tile's storage.

The tile is bounded by the actual group end; partial final tiles do not read
the following group. Invalid token indices follow the existing caller-owned
invalid-plan contract and leave that entry unwritten. The caller must reject
such a plan before state or output commit. All threads make the same group and
entry admission decisions, so every live CTA reaches both barriers.

Both DOT4 and DOT8 variants retain the same exact integer dot, group affine
rounding, pairing of groups `i` and `i+32`, and XOR reduction order. The API
requires a **16-byte-aligned prepared activation buffer** and rejects other
pointers before launch. The established token and group strides preserve this
alignment for the cooperative `uint4` loads. Output stride and group-plan
contracts are unchanged.

The expected tradeoff is less duplicated global activation traffic for eight
output rows, in exchange for LDS reads, two barriers per tile, and a different
register/occupancy balance. No latency gain follows from that tradeoff without
measurement. The retained bulk diagnostic also spends about 55 ms in native
Q5 down at 4,096 repeated tokens, so a GU-only improvement cannot remove that
cost. The next component must report full operator timing and a baseline using
the selected resident MMQ prefill path. Repeated captured narrow rows are a
synthetic bulk workload, not a capture of an actual prefill trajectory.

Admission requires the independent scalar GU oracle, same-math DOT4/DOT8
equality, full downstream output checks, changed-input graph replay, tail and
inactive-capacity coverage, and unchanged canaries. Historical intermediate
equality is not the numerical target of this affine format. Task quality,
state, 350K capacity, and live AgentOps remain separate runtime gates.

## Component comparator

`qwen4_decode_q4_affine_tile_probe` reuses the retained Q4 fixture reader and
scalar original-code oracle. It compares retained DOT4, preload DOT8, and both
tiled variants in the same binary. A forward/reverse order times complete
operators and separately measures the retained diagnostic phases. The full
phase includes activation preparation, device route-plan refresh for narrow
rows, GU, SwiGLU/Q8_1, original Q5 down, and ordered combination. CPU route
construction and weight conversion are outside all timed graphs.

For `T >= 32`, the control calls the actual selected `try_qwen4_bucket` entry
with the retained `MMQ_KQ`, `QWEN4_RESIDENT`, `QWEN4_BUCKET` and
`QWEN4_GROUP_SORT` settings. It includes scatter quantization, bucketed GU,
SwiGLU, hidden quantization, bucketed down and the actual prefill combine. The
current twelve-expert fixture is a partial group, so production keeps ascending
expert-ID order. Larger expert sets are rejected rather than silently testing
a different sorting policy.

The bucket request uses a real sealed `ExpertCache` with 256 distinct fixed
slots. The twelve selected slots contain captured model bytes; every other
slot is explicit poison and must have zero routes. This permits the unchanged
whole-cache address checks without claiming that all model weights were loaded.
All 256 payloads are read back outside timing. The input fixture's shared output
was already gated, so the real prefill combine uses a finite neutral logit of
100 to preserve that supplied value. Shared-expert projections are outside this
expert-only comparison in every arm.

The additional layout oracle covers `T=1..7` with activation capacity eight,
partial group tiles, an untouched output suffix, and rejected unaligned input.
Changed-input captured graphs are checked at actual T2 and repeated T64; the
MMQ graph is compared with its own eager result. MMQ arithmetic differences are
reported, not used as a legacy-tensor equality requirement. Bulk fixtures still
repeat captured narrow inputs and do not establish a real prefill trajectory.
The original-bank native down kernel also receives the candidate's actual HQ
image: its canonical token-slot output is compared with the candidate's grouped
identity destination through the independently constructed route map. Finite
complete outputs are required for both original and changed inputs.
