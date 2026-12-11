# Mixed HC: original prefill and DOT2 target decode

`STRATA_Q4_HC_DOT2=2` selects the new numerical profile
`qwen4-hc-bf16-prefill-dot2-decode-v1`. It is an opt-in R12 candidate, not a
qualified production profile. Mode 0 remains OFF; mode 1 retains the separate
all-DOT2 profile `qwen4-hc-w16a16-dot2-f32-v1`.

The R11 eight-row bulk DOT2 implementation passed its component gate but still
took 7.67% longer than a fresh selected HPA control for complete 64K prefill.
See [the measured closure](HC_DOT2_BULK.md). This mixed candidate retains the
original BF16/HPA prefill implementation and the measured narrow DOT2 decode
dataflow, with an explicit identity for their combination.

## Arithmetic by consumer

The owned ordinary `Prefill` HC path consumes the original BF16 weight images
and follows the existing normalization, projection, injection and mixed-output
dispatch. `STRATA_Q4_HC_HPA_WEIGHTS=1` remains required. Its metadata preparation
and shape eligibility remain unchanged.

Core scalar T1 and verifier groups of one through eight rows consume their FP16
weight copies and use the existing packed flow2 DOT2 operator. This includes a
final prompt row when the serving caller executes it through the target T1
path. The policy is defined by the consumer API, not by guessing that every
small prompt is decode. The same candidate's T1 execution is the oracle for its
speculative state qualification.

No HC kernel arithmetic changes are made for this profile. FP16 weight and
activation rounding, FP32 accumulation and the retained narrow reduction order
remain those of the established DOT2 profile. The original HPA target is a
performance/quality reference; equality with its complete numerical trajectory
is not required. The session fingerprint separates all three modes.

## Resident ownership

The main40 down/up/injection matrices retain their original `Bf16InF32` primary
images, offsets and metadata. One immutable FP16 copy of each kept matrix is
appended to the same owner's existing weight arena. Its typed decode view
requires a resident original BF16 matrix, a nonoverlapping aligned copy with the
complete extent, and no alternate Q8 representation. There is no independent
allocation, temporary arena loan, first-use conversion or per-window upload.

The arena planner and loader honor the same PP4 skip set. Ten layers per owner
give 60 FP16 matrix copies and 169,082,880 additional bytes per GPU: 161.25 MiB.
Across all four owners the total is 240 copies and 676,331,520 bytes: 645 MiB.
Original pack files remain unchanged.

During loading, the original BF16 image is uploaded and read back before its
host staging bytes are converted. The FP16 copy is then uploaded and read back
independently. Both payloads have contiguous coverage and per-matrix hashes.
The existing final device synchronization completes all loading before any
consumer can capture a graph. Both images expire with their single owner arena.

## Measured basis and next gates

Prior whole-model HC measurements provide a limited reason for this candidate:
the instrumented R10 T1 discriminator took 946.9 ms for 64 generated tokens
versus 961.9 ms in the retained same-source OFF arm. Two clean 32-token decode
tails after 64K in R11 took 958.6 ms total versus 1,089.0 ms for HPA, with changed
acceptance. These short observations are not a full AgentOps speed claim and do
not isolate kernel speed from acceptance.

The existing selected-profile 349K capacity run completed 349,000 input tokens
and 16 generated tokens with all 10,240 experts resident. The lowest observed
post-capture free memory was 5,623 MiB on GPU3. Subtracting the planned 161.25 MiB
per-owner copy and a full 2,048 MiB conversation cache leaves 3,413.75 MiB, above
the 2,560 MiB production floor. This is a conservative planning calculation;
the mixed profile still requires its own actual 350K qualification.

R12 must first bind the coherent runtime, both resident banks and the unchanged
narrow device code to the component evidence. A bounded own-target T1/spec
state discriminator, a clean native decode screen and fresh selected/candidate
64K prefill decide whether to advance. Full state/rollback, STOP/remount, 350K
capacity and live AgentOps quality/TTCR follow only after measured progress.
