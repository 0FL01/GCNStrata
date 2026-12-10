# Native body profile with original dense Q8

This default-off profile is a controlled follow-up to the R13 full composition
quality failure. It retains phase W4A4 experts, mixed HC (DOT2 verify/HPA prompt)
and the FP32 router, while explicitly retaining the original Q8 dense
projections. It does not attribute the prior task failures to dense quantization.

## Explicit arithmetic identity

Set all controls exactly:

```text
STRATA_Q4_NATIVE_COMPOSITION=dense-q8
STRATA_Q4_W4A4=g16-g32pp
STRATA_Q4_HC_DOT2=2
STRATA_Q4_DENSE_W4=0
STRATA_Q4_ROUTER_F32=1
STRATA_Q4_HC_HPA_WEIGHTS=1
```

Math identity is `qwen4-native-body-original-dense-v1`; layout identity is
`qwen4-native-body-original-dense-pp4-resident-v1`. Both identities enter
session fingerprints. Missing `DENSE_W4`, a nonzero dense setting, partial
component tuples and unrecognized master values fail admission. The original
master value `1` still requires its exact four-component W4 dense tuple.
The default and standalone component rules are unchanged.

The numerical profile explicitly uses original dense Q8 kernels and their
existing prompt/verifier shape policy. It never advertises W4 dense semantics
for a Q8 dispatch. The original target head is preserved. No compute kernel,
WeightRef ABI, persistent allocation, or scratch/join ownership changes here.

## Original dense provenance

The planner and loader require the 130 existing GDN/QSA front/output matrices
to have the declared Q8_0 type, dimensions, layer and PP4 owner. At startup,
each actual original device allocation is copied back and compared byte for
byte with its mapped GGUF payload before any new WeightRef is published.
A bounded host buffer is destroyed after each matrix. Every owner must
contain exactly its expected names; no dense W4 sidecar is allocated.

`DENSE_Q8_ORIGINAL_BANK` records the type, shape, full source/readback bytes
and payload FNV. Four `DENSE_Q8_ORIGINAL_OWNER_COMPLETE` footers report
source equality and zero extra dense payload. The original Q8 readback covers
1359216640 bytes: 343146496, 336461824, 343146496 and 336461824 by owner.
Combined with all expert and HC primary/sidecar readbacks, the joint full
readback is 25679888384 bytes. Both prompt and decode FP32 router consumers
must still execute and be witnessed.

Cumulative extra resident payload relative to original e12 banks is
3494903808 bytes: 403963904, 1343488000, 1343488000 and 403963904 by owner.
Relative to the qualified phase-only profile, the additional resident payload
is the 676331520-byte HC sidecar total; actual 350K capacity still requires
a hardware gate. The original dense Q8 bytes are resident baseline payload,
not extra memory.

## Qualification scope

CPU policy and coherent build do not qualify this profile. R14 must bind
the newly selected phase source/ELF/configuration, run a fresh own-T1 versus
spec short window and actual bulk prefill first, and then preserve the
unchanged full state, 350K and live AgentOps criteria. Historical task failures
and the qualified phase trajectory remain independent evidence.
