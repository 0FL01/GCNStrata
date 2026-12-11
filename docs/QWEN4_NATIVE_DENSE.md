# Qwen4 native W4 dense projections

This component branch follows the R11/031 adaptive phase measurements: full
mixers consume about 7.08/8.15 ms at T2/T3, while the measured GDN recurrence
subsets are only 0.47/0.60 ms. It investigates the complete dense front/output
projection sets of representative GDN and QSA layers. HC, BF16 router/indexer
work, recurrence/attention and the original target head remain outside this
component. The later runtime profiles below explicitly select their own
tensor families; the original component measurements do not qualify them.

## GDN QKV selective runtime, 2026-12-11

`STRATA_Q4_W4A4=g16-g32pp STRATA_Q4_DENSE_W4=gdn-qkv` is a new, default-off
target with math identity `qwen4-phase-dense-gdn-qkv-w4a8-w4f16-v1`. It selects
only the thirty `blk.<L>.attn_qkv.weight` matrices at `L % 4 != 3`, each
K2048 by M8192. Gate, GDN output, all QSA projections, BF16 alpha/beta,
original HC and original router keep their existing paths. Coeff16,
Front32, combined expert profiles, modality rebinding and other arithmetic
compositions are refused for this identity.

The motivation is the actual R11 adaptive-window receipt
`bench/qwen4_decode/receipts/20261210-r11-adaptive-phase-route-snapshot.json`:
GDN consumed 3.469/4.239 ms at T2/T3, within 7.077/8.153 ms for the complete
mixer, versus 4.595/6.390 ms for routed experts. These are instrumented
whole-family costs, not a measured QKV-only speedup. QKV accounts for half
the GDN dense weight elements. Its per32 weight payload becomes 22 bytes
instead of 34, a calculated 35.29% reduction for those matrices.

The existing deterministic W4 packer, W4A8 tile6 narrow kernel and same-bank
W4-to-FP16 prefill expansion are reused. All original Q8 banks remain resident.
The additional packed payload is 346,030,080 bytes (330 MiB), split as
8/7/8/7 banks, or 88/77/88/77 MiB across PP4 owners. These are layout counts,
before allocator overhead, and do not establish a measured capacity result.
Loader admission requires exact Q8_0 source shapes, all thirty banks, finite
FP16 expansion and full byte-equal upload/readback before publishing views.

The verifier allocates a separate native A8 image for QKV: 18,432 bytes per
owner at T8. Its original Q8_1 input and interleaved view remain available
to the original gate, including the HC fused-input path. Scalar continuation
re-prepares original Q8_1 for the gate after QKV used the shared scratch;
it cannot reuse native A8 as Q8_1. The changed math identity enters the
conversation fingerprint, so state from Phase, QSA output-only or full-dense
profiles cannot be silently restored.

Existing CPU profile/pack tests cover the exact 2048-by-8192 bank, all owner
counts, malformed families, source immutability, independent rounded codes,
scales/sums, canaries and rejected nonfinite inputs. The existing warm
state/capacity and AgentOps policy accepts this explicitly declared profile
and requires its complete own bank and consumer census. No new harness or
owner is introduced. GPU timing, own state/rollback, filled capacity,
matched warm AgentOps task quality and TTCR remain pending; this source
does not inherit qualification from Phase or other dense profiles.

The numerical targets are `qwen4-dense-sym-w4a8-v1` and
`qwen4-dense-sym-w4a4-v1`. The current Q8_0 dense banks are a performance and
quality baseline, not a mandatory numerical oracle. Neither target is admitted
for production from tensor error or a component timing alone.

## Weight and activation definitions

Each original Q8_0 block has 32 signed codes and an FP16 scale. The W4 importer
computes the maximum absolute code, rounds `7 * q / maximum` to nearest even
using integer division and remainders, and stores signed codes in `[-7,7]`.
Its FP32 scale is the separately rounded product of the original FP16 scale
and the FP32 quotient `maximum / 7`. All original scales are checked for
finiteness before any destination write. Zero blocks, negative original scales
and the original signed byte value -128 are defined.

The bank has three arrays: sixteen bytes of codes, four bytes of scale and two
bytes of signed code sum per group. It uses 22 bytes per original 34-byte group.
Keeping both complete banks would add 838.75 MiB across the forty model layers,
about 208-212 MiB per PP4 owner, before allocator overhead. This is a source
inventory, not an observed 350K-capacity qualification.

Activation preparation reads original FP32 values or expands original FP16
values directly. It clamps finite magnitudes to 65504 and finds a maximum per
32 values. A4 uses scale `maximum / 7`, nearest-even codes in `[-7,7]`, and
stores the FP32 scale. A8 uses `maximum / 127`, round-away codes in `[-127,127]`,
and stores the half-rounded scale expanded to FP32. These rules are the target
definition; no inherited Q8_1 image is silently substituted.

For A8, `q = 16 * high + low + 8`, where both `high` and `low` fit signed
nibbles. Two native DOT8 products and `8 * weight_code_sum` reconstruct the
exact integer product of W4 and A8 codes. A4 needs one DOT8 plane. A block
contributes `RN(RN(weight_scale * activation_scale) * integer_dot)`.

Each logical 32-lane output row accumulates group indices `lane, lane+32, ...`
with separately rounded additions, then uses XOR reductions 16,8,4,2,1. The
narrow and bulk entries have the same order. Their agreement is checked as an
own-target invariant, independently of numerical agreement with the Q8 bank.

## Dataflow and evidence required

The narrow entry reuses loaded weight groups over T1-T8. The bulk entry tiles
16 input rows by eight output rows, staging 32 activation groups at a time in
LDS. All threads, including partial output rows, execute both barriers. The
LDS allocation is 10 KiB for A4 and 18 KiB for A8. The tile gives each weight
group sixteen uses without sixteen global reloads; performance and occupancy
still require hardware measurements.

`qwen4_native_dense_pack_test` checks independent nearest-even codes, scales,
sums, original-input immutability, canaries and rejected malformed inputs.
`qwen4_native_dense_probe` accepts retained actual Q8_0 weight files and the
sixteen-bit activations captured at T4096 for layers 0 and 3. Narrow inputs
are explicitly slices of that prefill capture, not new decode captures.

The probe checks independent CPU preparation/oracle samples, all-output
deterministic replay, all-output narrow/bulk equivalence at small widths,
sampled token rows against independent T1 calls at bulk widths, partial M/T
tiles, padding/canaries and immutable source images. NRMSE is a diagnostic.
Every allocation group explicitly hands off default-stream initialization to
the nonblocking compute stream before use. A bounded T2 captured-graph A/B/A
test flips both input signs, checks all refreshed outputs and restores the
original input/output bytes before timing.
It times the complete GDN three-matrix and QSA four-matrix projection sets,
including both shared front and output preparations. Captured front and output
inputs are retained separately; the component does not compute intervening
recurrence or attention.

The narrow baseline is selected Q8 shape policy plus Q8_1 input preparation.
The bulk baseline is the selected dense prefill path: native Q8_0 dequantization
to FP16 on every call followed by FP16-input, FP32-output hipBLAS. Original
weight expansion is inside the baseline timing. Both arms use the same actual
fixtures, output work and ABBA graph event measurements.

A winning component still needs coherent runtime integration, deterministic
own-target T1/speculation and all thirty GDN states, actual AgentOps task
quality and TTCR, prefill/decode measurements, resident-expert census and
350K capacity. These gates have not been completed by this component source.

## R11/032 hardware result

The first component passed its 2,352 sampled independent CPU output checks,
237,004,800 full-output replay values, exact narrow/bulk own reduction,
captured T2 A/B/A refresh, input immutability and allocation/tail checks.
Job 032 exited zero without timeout or cleanup error and left its GPU empty.
The receipt is `docs/receipts/20261210-r11-native-dense-component.json`.

Complete representative projection sums, weighted as thirty copies of layer
0 GDN plus ten copies of layer 3 QSA, are component estimates rather than
actual model windows. Relative to the selected Q8 baseline, A8 changes latency
by -15.67% at T1, +17.31% at T2, +14.27% at T3, -1.31% at T8, +74.38% at
T512 and +100.75% at T4096. A4 changes it by +117.32%, +102.33%, -8.20%,
-31.00%, -4.29% and +9.02% respectively. Both input preparations and all
front/output matrices are included.

These results do not justify a full runtime profile. The A4 T1/T2 slowdown
needs a bounded dataflow investigation; its cause has not been established by
an ISA count. The next component may stage prepared activations once per CTA
and specialize the admitted K values, while retaining this measured entry and
its own arithmetic as an independent comparison. No tensor-error threshold
was used to reject either numerical profile.

## Narrow activation-reuse successor

The optional `tile=4` entry stages the complete prepared activation image once
per CTA, then reuses it across the eight logical output rows. K2048 and K4096
are separate compile-time instantiations and the two/four group iterations are
unrolled. Every CTA thread reaches the single staging barrier; inactive output
rows return only afterwards. The maximum A8 LDS allocation is 36 KiB at
T8/K4096, and the maximum A4 allocation is 20 KiB. No new runtime consumer is
added. The target codes, scales, lane group ownership, rounded additions and
XOR reduction are unchanged.

The successor probe compares every narrow output with both the retained
original narrow entry and the original bulk entry, including M1/7/9 tails.
Separate ABBA records measure the previous and shared narrow entries in the
same ELF, with both activation preparations included. This is a combined
staging/specialization intervention; a win alone would not isolate their
individual causal contributions.

## R11/033 activation-reuse result

The shared entry passed the same complete component closure and every narrow
output matched both retained entries. Job 033 exited zero with no timeout or
cleanup error and an empty assigned GPU. The receipt is
`docs/receipts/20261210-r11-native-dense-shared.json`.

Shared A8 complete projection sums changed selected-baseline latency by
+71.05% at T1, +87.55% at T2, -32.78% at T3 and -26.92% at T8. Shared A4
changed it by +40.63%, +18.88%, +41.69% and -55.39% respectively. The same-ELF
previous entry closely reproduced job 032. Bulk code was unchanged and again
regressed at T4096. This is not a full-profile runtime win.

The fast and slow widths are not ordered by arithmetic count: original A4
T1/T2, shared A8 T1/T2 and shared A4 T3 exhibit substantial repeatable costs,
while shared A8 T3 is faster. This motivates a bounded compiled-resource
experiment. Neither an occupancy problem nor a cache problem has yet been
established. The receipts preserve all negative cases.

## Controlled register-floor component

The optional `tile=5` entry is the retained original narrow dataflow with a
physical `v31` clobber in an empty volatile assembly statement. It emits no
instruction or memory operation and leaves the target arithmetic unchanged.
The actual codeobject must show at least 32 allocated VGPRs. The diagnostic
hypothesis is that the severe small-width cliffs correlate with allocations
of 24-28 VGPRs, while several fast instances allocate at least 32. This is a
single intervention rather than a register-count sweep; causal interpretation
still requires actual hardware and emitted-code inspection.

The probe compares every active narrow result with original, shared and bulk
entries. Full projection-set ABBA timers include the two shared preparations.
Additional per-projection ABBA timers include that projection's own input
preparation; these individual timings must not be summed as a model window or
a full projection set because the front preparation is shared in the latter.
No runtime dispatch or numerical-profile fallback is introduced.

## R11/034 controlled resource result

All sixteen original/floor kernel pairs have identical emitted instruction
words through `s_endpgm`. Their actual kernel descriptors change VGPR
allocation only for A4 T1 (24 to 32) and T2 (28 to 32). Other paired resource
allocations are unchanged. Job 034 passed the complete own-target closure,
exited zero and drained its assigned GPU; the receipt is
`docs/receipts/20261210-r11-native-dense-register-floor.json`.

The GDN projection set fell from 152.070 to 62.685 us at A4 T1 and from
157.275 to 72.995 us at T2. QSA fell from 105.055 to 58.020 us and from
113.025 to 68.160 us. The unchanged-allocation paired controls varied by
about 0.36% or less. Individual timers, each including its own preparation,
locate the gain in the large K2048 fronts: GDN QKV T2 fell from 75.185 to
29.060 us and gate from 60.515 to 17.850 us. K4096 outputs and small QSA K/V
were nearly unchanged. This supports a resource-allocation cause for these
specific cliffs; achieved occupancy and the underlying cache mechanism were
not measured, and code placement remains a difference between the paired
functions.

Against selected Q8, complete A4 projection sums now change latency by
-3.63% at T1, +0.11% at T2, -7.99% at T3 and -30.70% at T8. Bulk T4096
still regresses 8.95%. No runtime profile is admitted from this component.
The exact same floor intervention is therefore worth testing on the shared
entry's remaining small-width cliffs without changing its arithmetic.

## Shared register-floor follow-up

The optional `tile=6` entry applies the same empty `v31` clobber to the shared
narrow entry. Its original `tile=4` control, original narrow and bulk remain
available in the same ELF. The same full-output, partial-tail and CPU-oracle
checks apply. Full-set and per-projection ABBA resource timers now compare
shared original (`tile=4`) against shared floor (`tile=6`), while the primary
complete-set timer retains the selected Q8 baseline. The emitted machine words
and actual resource descriptors must be inspected for all thirty-two K/T/bit
pairs before hardware admission.

## R11/035 useful narrow result and consolidated decision

Job 035 passed all 203 records, 2,352 sampled CPU output checks, 237,004,800
full replay values, all-entry narrow equivalence, partial tails and captured
T2 A/B/A refresh. It exited zero without timeout/cleanup error and left the
assigned GPU empty. The complete receipt is
`docs/receipts/20261210-r11-native-dense-shared-floor.json`; it links the
retained negative 032/033 cases and controlled 034 evidence.

The practical shared-floor entry reduces selected-Q8 complete projection-set
latency for A8 by 23.39% at T1, 22.77% at T2, 32.66% at T3 and 26.86% at T8.
The representative T2 sum is 2.870450 to 2.216950 ms and T3 is 3.418400 to
2.301800 ms. A4 reductions are 32.66%, 29.55%, 35.21% and 55.35% respectively.
Both preparations and all front/output matrices are included. These weighted
sums remain component estimates from prefill slices, not measured decode
windows or real-task speed.

For this shared entry, moving the empty clobber to the function end preserves
the computation and load schedule but adds final EXEC save/restore and scalar
output-address register changes. Consequently 035 is a practical equivalent
variant, not a metadata-only causal comparison. The exact sixteen-pair
instruction identity in 034 remains the isolated resource evidence. All
thirty-two shared pairs and sixty-four actual descriptors are retained in the
035 receipt. Two A8 T8/K2048 descriptors allocate 68 VGPRs despite a compiler
metadata count of 62 in both arms; the actual allocation conservatively
covers the metadata count and is explicitly recorded.

The unchanged DOT8 bulk is still unsuitable as a complete runtime: A8 T4096
regresses 101.64%, A4 T4096 8.77%. The next candidate therefore explicitly
combines W4A8 narrow decode with W4F16 prompt GEMM over the same W4 bank.
This requires a distinct numerical identity that names both modes, original
FP16 prompt inputs, defined W4-to-FP16 expansion, owner-local bank lifetime,
session compatibility and full memory accounting. It must not silently route
prompt work to the original Q8 bank under a W4 identity. Actual bulk timing
comes before long task qualification; coherent own-target T1/speculation,
all thirty GDN states, task quality/TTCR and 350K capacity remain required.

## Explicit prompt arithmetic: W4F16 bulk gate

The next candidate identity is `qwen4-dense-w4a8-decode-w4f16-prefill-v1`.
It consumes the same immutable signed W4 bank in both modes. Scalar target
decode and verifier rows use the measured W4A8 arithmetic above. The prompt
API expands each W4 value as `RN16(RN32(scale * signed_code))` into the
existing FP16 GEMM scratch and runs the selected FP16-input, FP32-output
hipBLAS GEMM. Expansion is executed and measured on every projection call;
there is no extra resident FP16 weight bank and no original-Q8 fallback.
The source weights must have finite FP16 expansions. Prompt versus decode
is an explicit consumer mode, not a token-count heuristic. A final prompt
row evaluated through the target T1 API uses the decode mode.

This is a new, declared mixed numerical profile. Vendor GEMM implementation
and library identity are part of its qualification; prompt results need not
match the native A8 reduction or the historical Q8 arithmetic. A runtime
consumer and persistent bank ownership have not yet been implemented.

`qwen4_native_dense_w4f16_probe` is the bounded early actual-bulk gate. It
uses the retained T4096 FP16 inputs from the selected 64K prompt, at T512 and
T4096, and all seven front/output projection matrices in representative GDN
layer 0 and QSA layer 3. These are independently retained projection inputs;
recurrence and attention are not recomputed between the front and output
projections. The selected Q8 baseline uses the same input types, leading
dimensions and hipBLAS handle. Both arms include weight expansion every call.

The probe checks every GPU-expanded FP16 weight against a separate host
expansion and all outputs against GEMM on the independently host-expanded
weight image. That is an independent weight-construction oracle, not an
independent CPU GEMM-reduction oracle. Full output replay, captured graph
input A/B/A refresh, inactive output rows, allocation canaries, immutable
inputs/banks, six partial weight shapes and invalid/overlapping argument
rejections are also checked. Same-stream ordering owns scratch reuse;
explicit default-stream handoffs precede nonblocking consumers after each
allocation group. Original-Q8 output errors are diagnostic and do not gate
the new profile's task quality. Component timings and their 30/10 weighted
sums are not actual full-model latency, AgentOps throughput or quality.

The early bulk result must be available before a long runtime qualification.
The R11/035 narrow result remains the basis for decode; this probe does not
repeat it or silently select the slower old A8 bulk entry.

### R12/030: correct arithmetic, scalar converter cost fails

Source `7d411ba`, ELF `04470ffa…`, completed with exit0 and clean worker
closure. All60,817,408 expanded FP16 weight values matched the host;
117,964,800 output values passed the independent host-weight GEMM oracle
and full replay, and13,107,200 values passed refreshed captured input.
The six partial shapes and bounds/canaries passed.

Complete representative projection sets cost7.10% more at T512 and0.61%
more at T4096. The precommitted per-width weighted limit was3%, so this
receipt does not admit a long runtime qualification. The isolated W4
converter took248–249 microseconds versus66 for the selected Q8 converter
on8192×2048 matrices,126.6 versus35.5 on the half-size matrices, and19.7
versus8.1 on the K/V matrices.

The selected Q8 converter already uses eight values per thread and packed
16-byte stores; the initial W4 converter used one value per thread and
16-bit stores. A bounded equivalent vectorized converter is the next
dataflow experiment. This source difference and measured timing do not
alone establish a particular occupancy or cache mechanism.

The vectorized successor retains the scalar converter in the same ELF. Four
threads decode each per32 group; each thread reads one packed32-bit word and
writes eight FP16 results with an aligned16-byte store. Every expanded weight
must match both the host oracle and scalar control before timing. Isolated
scalar/vector ABBA timing and complete projection costs remain separate; the
profile arithmetic and per-call expansion contract are unchanged.

### R12/031: vector converter and full bulk cost pass

Source `671af6c`, ELF `725ecc2b…`, passed all030 arithmetic checks plus
full scalar/vector expansion equality. Same-ELF scalar costs reproduced:
248.52→59.70 microseconds for the largest matrix,126.52→31.70 for a
half-size matrix and19.68→7.56 for a K/V matrix. The vector converter also
ran6–11% faster than the selected original Q8 converter.

The complete projection sets, including expansion every call, cost1.02%
less at T512 and0.46% less at T4096 in the30GDN/10QSA weighted component
sums. Both precommitted bulk cost limits pass. This admits an early actual
runtime screen with the035 W4A8 decode arithmetic and this same-bank W4F16
prompt arithmetic. No resident FP16 bank is needed by this candidate.
The full model, real task quality and350K capacity remain separate gates.

## Opt-in owner runtime candidate

`STRATA_Q4_DENSE_W4=1` declares the mixed profile above. It transforms all130
main-layer GDN/QSA projection matrices once at load and attaches immutable W4
sidecars to the same `NativeDense` owners as their original Q8 matrices. The
original banks remain resident in this first implementation. Both planning
and actual load account for the extra879,493,120 payload bytes, including
per-allocation granule estimates. All sidecar bytes are independently copied
back and compared before publication. Each owner must contain exactly its
ten main layers and32 or33 banks; startup emits all130 bank witnesses and
four owner summaries. Shared experts, small gates/indexers and the original
head remain their explicitly unchanged suboperators.

Scalar target and verifier projection consumers read direct F32 activations
into the declared A8 image; inherited historical Q8_1 images cannot be used.
The image fits the existing owner scratch by an explicit capacity check.
Verifier MICRO groups share prepared front inputs, and the existing shared
expert fork/join remains active. Alternate dense branches, tree execution,
dense peers and other numerical profiles are refused in this standalone
candidate. A required projection with an absent or malformed W4 bank fails
admission instead of falling back to Q8.

Prompt consumers use the measured vectorized W4 expansion on every call and
the explicit FP16-input/FP32-output GEMM in the same prefill stream. The
existing scratch must hold the whole matrix. There is no resident FP16 bank
or alternate MMQ/F16-output dispatch. Each bank's scales are checked to
produce finite FP16 weights before upload.

Math and layout identities enter the conversation/session fingerprint. The
profile config is process-immutable across RESET, STOP, speculative rollback
and reused conversations. Startup requires the fixed PP4 split, original
resident experts, verifier capacity2..8 and owned prefill buffers. The actual
T1 target uses that verifier. This implementation is a candidate: own-target
state, rollback,350K capacity, full runtime costs and real task quality still
require separate hardware receipts before production qualification.

## R12 whole-runtime screen and next composition

The vector expansion successor031 passes the early actual-input bulk screen; its
full host-expansion, own-output and scalar/vector equality evidence is retained in
[the vector receipt](receipts/20261210-r12-native-dense-w4f16-vec8.json). This is a
component result, not model task quality.

Runtime032 retained a real admission failure: `--native` resolves the preserved
BF16 SSM/router/indexer and PLE/shared scalar-gate controls true, while the new
dense guard had incorrectly excluded either. The fixed source `ed31795` removes
only those exclusions. All130 selected large matrices still require their original
Q8_0 source, exact shape and full derived W4 readback. Only `generate.cpp.o` changes
from the coherent parent; the other153 objects, including every kernel, remain
exact. The prepared033 cost job was never queued.

Fresh034 passes same-target actualT1/spec64 output IDs, committed state and all30
GDN state hashes, with50/56 draft tokens accepted and all130 banks read back on
four owners. Fresh035 passes two clean64K requests per process against selected
e12: pooled prefill43224.8ms versus43242.3ms, ratio0.9995953. This is effectively
equal in the bounded screen, not a prefill speedup claim.

[The whole-runtime receipt](receipts/20261210-r12-native-dense-runtime.json) keeps
the failed032 and successful034/035 identities separate. Full rollback/STOP,
actual349K capacity, clean decode speed and live AgentOps task quality remain
unqualified. The next full qualification target is an explicit composition with
phase W4A4, HC mixed and the FP32 router; individual results do not qualify that
new target.
