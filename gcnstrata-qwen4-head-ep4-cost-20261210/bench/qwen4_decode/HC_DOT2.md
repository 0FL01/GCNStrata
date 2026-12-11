# Explicit HC W16A16/DOT2 arithmetic profile

`STRATA_Q4_HC_DOT2=1` is an isolated research profile for the Qwen4 main40
target on gfx906. The default remains the existing BF16-weight / FP32-activation
HC arithmetic. This switch changes the numerical target; source or component
success does not qualify language quality, context capacity or production.

## Representation, lifetime and identity

The loader converts only the240 main40 HC down/up/injection matrices from their
original canonical BF16 words to FP16. It rejects nonfinite inputs or FP16
overflow, records changed words and retains underflow as an explicit numerical
difference. Conversion occurs in the bounded existing host staging buffer,
before upload into the same two-byte-per-value arena extents. There is no
permanent extra device weight bank, no changed pack file, and no new conversion
inside graph capture. Norm weights and final output-HC weights retain their
original formats. Recurrent, residual and RMS operations remain FP32.

`WeightKind::Qwen4HcF16=6` is a distinct runtime-only type. An index file cannot
claim this type; old source format IDs are not reused. Typed consumers cover
prefill, canonical T1 and the full speculative verifier. Unsupported HC or
distributed paths, alternate captures, MTP and borrowed prefill are refused.
The initial supported runtime shape is owned, trimmed PP4 split10/20/30 with
target capacity2..8. Micro-pipeline groups retain original row order and
per-owner stream dependencies.

The process resolves this arithmetic choice once, before loading weights.
Process-local cache/checkpoint images therefore cannot change arithmetic kind
within an engine lifetime. Native SAVE/RESTORE additionally appends the
versioned switch `qwen4-hc-w16a16-dot2-f32-v1` to its configuration fingerprint
when enabled. The existing session reader checks that fingerprint before payload
import in modes that support disk sessions. This profile currently requires PP4,
where native SAVE/RESTORE is refused before any import. That refusal remains a
required negative admission; it is not a successful cross-profile SAVE proof.
OFF adds no switch and preserves the old fingerprint. The CPU test verifies
fingerprint separation independently of the unsupported PP4 disk-file path.

## Kernel dataflow

Each HC read uses two kernels. Norm/down handles up to two original token rows
per CTA group, preserves the existing256-thread FP32 RMS reduction, then packs
the normalized projection operands into FP16 shared memory. Four wave64 output
rows per CTA produce64 down CTAs plus the four injection rows. Every group of
eight FP16 products uses four `v_dot2_f32_f16` instructions with FP32
accumulation. Down uses a wave64 reduction; that order is part of the new
numerical profile.

Up/mix packs the low-rank activation into FP16, reuses weights across two rows,
computes the FP32 gate and applies the pending residual write in FP32. It emits
the same native Q8_1 image when requested. A contiguous prefill adapter calls
the same two kernels and optionally emits BF16/FP16 consumer images. It does
not switch the remaining prefill operators to FP16. The repeated normalization
inside down CTAs is a measurable cost; fewer scalar FMAs are not a speed claim.

The first exact-SDK ISA inspection contains DOT2 in all four window/batch
kernel instantiations and zero private scratch. Window norm/down uses37 VGPRs,
36 SGPRs and32912B fixed LDS; window up/mix uses38 VGPRs,28 SGPRs and2304B LDS.
These are compiler metadata, not measured occupancy or latency. Runtime and
component ELFs must come from a coherent dependency build of the frozen source.

## Actual-frame component discriminator

`qwen4_decode_hc_dot2_probe` reuses the established Q4HCCAP1 parser and unchanged
BF16 baseline. Two distinct retained actualT8 windows cover both halves of
each selected layer. The baseline must reproduce every captured output and
canonical residual/RMS word before the new profile is evaluated.

An independent host reference decodes the FP16 operands and performs full
scalar FP64 down/injection/up dot reductions. It shares no GPU lane mapping or
DOT2/reduction implementation. FP32 canonical residual and RMS values are
separately required to match the original frame exactly. The reference checks
the complete HC transform, including rounding the low-rank input to FP16 before
up. Its fixed arithmetic tolerances are NRMSE<=0.001 and maximum absolute
error/reference RMS<=0.01. Differences from the original BF16 transform are
reported separately, without treating that tolerance as model quality.

Before device measurements, the component advancement screen is fixed as:
all exact/independent/integrity checks pass; every captured mixed-output change
has NRMSE<=0.01 and cosine>=0.9999; paired T2 andT3 complete-chain ABBA medians
both save at least10% and neither width regresses. This permits a bounded model
discriminator only. The reported old-target errors are preserved even when the
screen fails. The script does not silently clip or repair numerical outliers.

The canonical newT8 output freezes prefix expectations for widths1..8. Window,
materialized prefill and fused-Q8 access modes must agree on every active new
output. All three execute graph A/B/A with changed actual input rows, unchanged
allocations and graph arguments. Device guards, inactive rows, original inputs
and both weight banks are checked. Prefill images are compared with the checked
bit converters; fused Q8 images are compared with the native quantizer.

ABBA event timing compares the complete norm/down/up/mix chain on the selected
actual matrices; reset and readback remain outside events. T2/T3 are prefixes
of retainedT8 states, not newly generated actual narrow-width trajectories.
Per-HC latency and a scaled80-half budget may motivate a model experiment;
neither is a full-verifier, adaptive-corpus or live-AgentOps speed claim. Split
the width list over four owner-queued GPU component jobs if resources permit.

## Frozen model follow-up contract

1. Establish same-ELF OFF against the installed e12 original head and retained
   exact IDs/state. Changes in code generation or host branches are not assumed
   harmless merely because the new profile is disabled.
2. Freeze actual ON T1 outputs on the unchanged original head with identical
   request geometry and explicit new arithmetic identity. Compare and retain
   differences from the old target; do not overwrite old target oracles.
3. ON speculative/micro execution must match that ON T1 target. Exercise partial
   acceptance, rejection, odd widths, pending EOS, STOP/reset/remount, sampled
   and penalty paths, all30 GDN states and QSA/PLE/four owner banks. Check prompt
   boundary and batching consistency within the admitted geometry.
4. Preserve explicit native SAVE/RESTORE rejection under the required PP4 mode,
   without state mutation; hot checkpoint/cache reuse must retain the new
   target. If a future admitted mode supports disk sessions, require cross-kind
   rejection before import and same-kind round trips before admitting it.
   Actual350K capacity and64K performance remain separate gates, even though
   the permanent weight extent is unchanged.
5. Advance to full28 and held-out live AgentOps only with a real whole-window
   gain and preserved new-target correctness. Compare task/semantic quality to
   the original model independently. No component tolerance grants a promotion
   waiver, and the active production/MTP/DFlash deliverables remain immutable.
