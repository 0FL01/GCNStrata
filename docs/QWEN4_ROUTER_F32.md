# Qwen4 FP32 routing numerical target

`STRATA_Q4_ROUTER_F32=1` selects `qwen4-router-f32-softmax-top8-v1`.
The default remains the selected existing arithmetic. This candidate uses the
existing native 256-expert/top-8 kernel for prompt, scalar T1 and speculative
verification. The BF16 logit projection, original weights, expert placement,
resident-plan construction and target head are unchanged. No weight sidecar
or per-request allocation is added.

The selected decode wrapper otherwise uses the generic routing arithmetic,
including FP64 exponential/sum work. Prompt routing already has a separate
FP32 kernel, but its final division is not the native kernel's rounded
reciprocal followed by multiplication. The new profile therefore explicitly
routes both phases through the same native function rather than claiming their
old final bits agree. Its identity is part of native SAVE compatibility.

## Declared arithmetic

For finite logits, each logical lane loads eight values at lane+32*i. It finds
the all-256 maximum, computes FP32 exponentials and accumulates its eight terms
in ascending i order. XOR reductions16,8,4,2,1 form the FP32 softmax denominator.
Probabilities are FP32 products with its rounded reciprocal. Eight stable
maximum selections order by probability descending and expert ID ascending.
Each winning expert's original lane accumulates the selected probabilities
in selection order; the same XOR tree sums those lane partials. The result is
clamped below at2^-14, inverted and multiplied into each selected probability.
Original FP64 routing is a measured baseline, not the numerical oracle.

The process control is frozen before capture and invalid values are rejected.
Initial admission is limited to native single-stream Qwen4 on canonical PP4,
with the existing2..8-capacity verifier providing actual T1. The default graph
and unrelated router geometries remain selected as before.

## Evidence required

Measure complete narrow BF16 projection, selection and resident planning on
retained actual FFN post-HC inputs and original router matrices, with selection
alone reported only as a subcomponent. T1..T7 prefixes of actual T8 captures
must remain labelled as prefixes. An independent serial GPU oracle checks the
declared FP32 target exactly; repeated and per-row launches, plan grouping,
source immutability, canaries and captured A/B/A refresh close component state.
Actual prompt routing and whole-model64K timing remain separate gates.

Coherent own-target T1/speculation, all30 GDN states, rollback/STOP/reset,
unchanged AgentOps tasks and TTCR, native generated tokens/s and350K capacity
are required before promotion. No GPU result is claimed by this source commit.


## R12 complete component result

The retained [050 receipt](../bench/qwen4_decode/receipts/20261210-r12-router-f32-component.json)
passes the predeclared early cost gate and all own-target checks. Across four
actual layers, complete BF16 projection, selection and resident planning average
37.9294→22.1531us atT2 and39.8337→24.1138us atT3. T1..8 all improve. Selection
alone is a diagnostic; the admission numbers include the complete operator.

The input rows are prefixes of retained actualT8 activations, not fresh narrow
model trajectories. No full-model throughput or task-quality claim follows from
these numbers. The256-expert shape uses the selected existing native FP32
kernel; its exact object is bound in both the probe and coherent runtime build.
The historical FP64 path is the timing baseline, not the numerical oracle.

Independent serial lane-order arithmetic checks208704 output words. Resident
planning checks2304 entries; A/B/A captured refresh checks78336 words. Stress
covers widths1,2,3,4,8,17,511,512,4096, ties, near ties and underflow, with row and
batch equality, guards and immutable inputs. All captured fixture top8 IDs agree
with the baseline; the largest weight difference is2.98023224e-8. That agreement
is descriptive and is not a release condition.

The original worker exits0 with no timeout or cleanup error and the assigned
GPU empty. A separate CPU reparse exactly reconstructs the immutable decision.
Actual own-target state/rollback, complete prefill,350K and unchanged AgentOps
quality remain required before enabling this profile in production.
