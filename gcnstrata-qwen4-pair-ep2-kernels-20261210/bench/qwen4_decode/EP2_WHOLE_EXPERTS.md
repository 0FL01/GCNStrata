# Permanent EP2 whole-expert seam

This seam supplies the kernels for a resident, replicated-body EP2 experiment.
It does not select a runtime mode, load weights, create peer streams or alter
the retained per-layer EP helpers. Each rank owns complete experts selected by
`expert_id & 1`; dense/HC/state ownership and the persistent graph driver have
their own integration and qualification.

## Native expert control

`qwen4_ep2_plan` filters device router IDs before the native group prefix scan.
The first occurrence of each owned expert determines its group position; its
entries retain ascending original token/top-8 slots. `dst` remains `t*8+slot`,
so `native_expert_grouped` writes complete original output rows. The pointer
table addresses unchanged full native blobs, including their original mixed
quantization formats. No partial dot product, weight conversion or reordered K
reduction is introduced.

The plan uses the existing verifier allocation layout, supports widths1..8,
and leaves its PCIe group empty. Static argument rejection launches nothing.
An invalid router ID, including an invalid foreign ID, or a missing owned
pointer empties the entire device plan and sets sticky error bits. The caller
must reject that window before any target or state commit. Downstream partial
reduction does not itself consume the error word. Caller-owned graph ordering,
error visibility, STOP and reset remain integration obligations.

Scratch is the native capacity allocation and is initialized once. Native
separate SwiGLU may visit inactive scratch capacity, but only active grouped
rows feed the down projection. Inactive scratch is opaque; inactive sparse
output rows must never be read. The component oracle tests empty groups and
leaves every unowned output row poisoned.

The exact control transfers each owned raw route row to its original slot and
calls unchanged `native_moe_combine_multi`. The selected all-resident path has
**no ZADD**; the nonresident hit-combine contract is outside this seam.

## Partial reduction v1 is a different numerical target

For every output feature, each rank multiplies its first owned raw part by its
router weight, rounded to FP32, then applies explicit FMA over ascending local
top-8 slots. An empty local set emits positive zero. The finish operation adds
parity0 to parity1 with one rounding, then adds the already gated shared expert
with one rounding. It does not sum in arrival order or fold shared gating into
the reduction. These APIs support token counts1..65535 so the same numerical
identity can be applied to prefill and decode.

This parenthesization differs from the native global top-8 order. A small
captured-frame error is not quality evidence and does not permit comparison
against the old target as if it were bit exact. A runtime using v1 must bind a
new numerical identity and compare speculative execution to an actual-T1
reference using that same identity, in addition to independent quality gates.

## Component oracle and scope

Build the optional HIP target `qwen4_decode_ep2_whole_probe`. Its arguments are
device, a new output directory, then one or more bounded native bank / actual
capture pairs. Bank format `Q4W8PK01` and capture format `Q4MOCAP1` are the same
retained actual slices used by the W8 representation discriminator; this probe
uses only their original native bytes.

The oracle independently reconstructs complete sparse plan bytes with host
containers, including all widths, logical-warp crossings, duplicates, empty
ownership, missing pointers, invalid IDs, sticky errors and explicit reset.
The numerical oracle uses explicit CPU FP32 multiplication, `std::fma` and
rounded addition. It exercises empty parity, signed zero, cancellation,
signaling-NaN poison in unowned rows and prefill-shaped768-token reduction.

Actual-frame tests compare original full-native output to the retained capture,
every owned full output row to the same-ELF native expert control, and partial
v1 to its independent CPU target. The same captured graph observes A/B/A route
changes, empty-rank cases and a return to A; a missing-pointer plan is followed
by explicit reset. Exact bank/input readback and allocation guards are checked
outside computation. The exact-parts control uses a host gather in this probe,
so it establishes arithmetic only and makes no peer-transport claim.

The probe reports component checks and numerical differences. It is not a
runtime throughput test, a four-GPU protocol test, a state qualification or a
350K capacity/quality gate. Those remain required in the persistent driver.
