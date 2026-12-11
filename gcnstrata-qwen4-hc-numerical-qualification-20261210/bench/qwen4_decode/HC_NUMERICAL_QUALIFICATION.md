# Explicit HC DOT2 native qualification

The HC numerical target uses schema
`qwen4.decode.hc-dot2-numerical-qualification.v2`, declared kind
`qwen4-hc-w16a16-dot2-f32-v1`, and exactly two declared environment changes:
`STRATA_Q4_HC_DOT2=1` and `STRATA_Q4_HC_HPA_WEIGHTS=0`. The selected original
reference must retain `STRATA_Q4_HC_HPA_WEIGHTS=1`. The candidate explicitly
disables the incompatible legacy BF16 HPA preparation; it does not change the
HC numerical math identity or reuse the AFFINE GU target identity. The selected original e12 DFlash/micro4 config,
weights, sampling, context, placement and scheduling remain pinned. Config or
target changes beyond this declared HC delta are rejected.

R10 job020 preserved a real v1 admission failure: the exact selected config
retained HPA=1, and runtime948 correctly refused the incompatible combination
before loading HC weights or executing a request. Its selected T1 and same-ELF
HC-OFF T1 controls passed. Schema v2 closes this profile mismatch without
changing that runtime, its GPU codeobject, the state comparator or the failed
receipt. `Prefill::prepare_qwen4_hpa_weights` returns immediately for exact
HPA=0 before device queries, reads or allocations. Typed FP16 HC dispatch bypasses
the old BF16 HPA consumer. The R9 component's original-BF16 control remains a
narrow fused HC operator control; it did not reproduce selected wide-prefill
HPA dispatch. Fresh selected-runtime versus HC complete prefill cost is required.

`qualify_spec.py` remains the single state/capacity/performance workflow. It
selects the HC reader explicitly by schema; the unchanged same-target state
comparator and shared fixed-input accounting remain in force. Actual T1,
speculative and forced-reject state arms all run the new HC target. Original
selected BF16 remains the reference for descriptive performance/capacity work;
its token equality is diagnostic. These native gates do not establish live
task quality, TTCR or promotion.

Before any request, the HC reader requires all 240 typed matrices across 80
halves and four ten-layer owners. Every matrix must have its canonical name,
kind 6, exact dimensions and complete resident payload readback. The four owner
footers may arrive in any order and must match all per-matrix bytes and rounded
word counts. The total is 676331520 verified bytes with zero extra persistent
VRAM. One footer, an environment variable or an old BF16 bank hash is not this
witness. Startup evidence binds the actual loaded arithmetic; it does not claim
that the new target preserves old numerical outputs or task quality.

The HC module currently admits native execution only. Existing AFFINE HTTP
admission remains restricted to AFFINE v1; HC needs a separately declared HTTP
transition if it advances through early 64K prefill performance, own-target
state/rollback, 350K capacity and complete native AgentOps. Actual live task
acceptance/quality and TTCR remain required before production. PP4 disk
SAVE/RESTORE is still unsupported; the native workflow checks its refusal and
the supported hot/reset/park/remount boundaries instead.

The new unit tests use explicitly synthetic logs for protocol discrimination.
They are not model execution or full-byte hardware evidence. The first actual
native HC run must supply the complete loader witness to close that boundary.
