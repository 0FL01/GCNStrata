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

The initial phase-reference plan was not executed. Phase installation rolled
back after its unchanged fixed32 vision gate, so R14 explicitly used the
actual restored e12 source, ELF and configuration. The separate declaration
adds `qwen4-restored-e12-reference-v1` and all five environment deltas; the
historical phase-reference contract remains distinct and unchanged.

R14/030–033 passed own-target T1/spec, complete state and rollback, actual
cold64K and actual349K+16 capacity gates. The independent raw reader rehashed
235 files and reproduced 21 state requests / 570 full-GDN layer witnesses,
two capacity requests and six prefill requests. Matching frontiers preserve
exact committed state and token output; asynchronous STOP compares the common
generated prefix, followed by exact reset-state checks. Existing PP4 disk
SAVE/RESTORE refusal remains the supported boundary.

The two cold64K rows per arm total 44593.8 ms for the candidate versus
43250.4 ms for selected e12: ratio 1.0310609844, within the prospective 1.05
early-cost gate. The capacity gate read 349000 fresh tokens and generated16
in both arms without expert streaming. These bounded measurements qualify
neither real task quality nor deployment. The next live eight-task window
must use fresh campaign ownership and its own replay, with no quality
inherited from the failed full composition or the phase profile.

Evidence: `bench/qwen4_decode/receipts/20261210-r14-original-dense-native.json`.

## R15 live qualification: quality gate failed

The exact `42db832` runtime / `803ec47f` ELF, using the explicit restored-e12
reference context, completed the unchanged two-round AgentOps window with
**7/8 tasks passing**: 3/4 in round zero and 4/4 in round one. The round-zero
cache-audit task issued a shell call that changed to `/work` and wrote
`analysis.json`; the harness rejected the resulting archive because it contained
data outside the task root. The raw tool call and original BoundaryError are
retained. The succeeding round does not erase this failure.

The frozen 24-request own replay preserved canonical responses, usage, finish
reasons and committed work exactly. Eighteen requests had different adaptive
draft counters; their raw accounting was valid under the replay contract pinned
before execution. The original raw harness status remains `MISMATCH`; the
prospective result/work contract and task-quality decision remain separate.

All 57 live requests, the 24 replay requests, complete joint bank readbacks,
both router consumers and owned cleanup were independently reparsed. The worker
finished with exit zero and no timeout/cleanup error; the live supervisor exited
one because qualification failed. The R14 own-state, actual349K+16 and actual64K
prerequisites remain passing and unchanged.

Diagnostic live generation was 26044 native tokens in 193774.8 ms, or
134.40344 t/s. The candidate and reference performed different output work, and
there is no valid aggregate TTCR for eight successful candidate tasks. This
profile is **not qualified for deployment**. The evidence does not isolate the
remaining HC or router arithmetic as the cause of the task failure.

The sanitized [R15 negative receipt](../bench/qwen4_decode/receipts/20261211-r15-original-dense-http-negative.json)
binds the exact runtime, raw closure, independent reexecution, and unchanged
prerequisites. `recompute_original_dense_http.py` is the CPU-only raw reader;
it neither reruns a task nor relaxes its predicate.
