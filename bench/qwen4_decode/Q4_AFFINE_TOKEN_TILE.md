# Q4 affine GU: grouped activation tile discriminator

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
