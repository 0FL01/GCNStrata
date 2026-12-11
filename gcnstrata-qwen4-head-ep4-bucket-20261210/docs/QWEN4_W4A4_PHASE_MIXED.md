# Explicit W4A4 arithmetic by consumer phase

`STRATA_Q4_W4A4=g16-g32pp` selects
`qwen4-expert-affine-w4a4-g16-decode-g32-prefill-v3`. Target T1 and every
speculative verifier row use per16 activation quantization. Every prompt
API row uses per32 quantization; its slices of at least16 tokens use the
measured per32 bulk4 dataflow, and smaller prompt slices use the equivalent
per32 narrow dataflow. A final prompt token handled through target T1 uses
the decode mode. Selection is explicit consumer semantics, not an implicit
token-width switch between numerical targets.

Both phases consume the same immutable affine W4 GU and midpoint W4 Down
bank, including original Q4 GU codes. Both projections retain native DOT8.
There is no original-MMQ fallback, copied original expert bank or new device
kernel. The profile keeps the admitted G16 maximum input/hidden scratch
extents, which also contain the smaller per32 images. Each consumer's
preparation, GU, SwiGLU and Down entries are selected together.

The new identity participates in native session and resident bank witnesses.
Process control is frozen before capture; RESET or later environment changes
cannot switch a live session to another arithmetic. Existing OFF, per32 and
full-G16 controls keep their original behavior and identities.

The motivation is the R12 full-G16 result: own state and actual350K capacity
pass, but complete64K prefill is8.10% slower than the selected runtime.
The previously measured per32 bulk runtime cost increase was2.95%; it did
not qualify that runtime's task quality. Neither historical result qualifies
this new mixed target. The current source requires fresh own T1/speculation,
all30GDN state/rollback/STOP/reset, actual64K cost,350K capacity and unchanged
live AgentOps tasks with own replay before any production selection.

## Early R12 hardware evidence

The own-target short gate045 passed exact64-token T1/spec results and all30 GDN final states. Full64K prefill ratio was1.0297826348 versus selected e12, within the frozen1.05 bound. Full state/rollback,350K and real task quality remain open for this distinct target. See [the hardware receipt and scope](../bench/qwen4_decode/QWEN4_W4A4_PHASE_R12.md).
