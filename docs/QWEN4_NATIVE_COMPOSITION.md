# Qwen4 native body composition v1

This default-off target combines four explicit arithmetic profiles on the
selected single-stream PP4 owners 0..3, split 10/20/30, with the original target
head, all 10240 resident experts, INT8 KV and 350K context. Individual component
results do not qualify the composition.

The control `STRATA_Q4_NATIVE_COMPOSITION=1` requires every member of this closed
tuple: `STRATA_Q4_W4A4=g16-g32pp`, `STRATA_Q4_HC_DOT2=2`,
`STRATA_Q4_DENSE_W4=1`, `STRATA_Q4_ROUTER_F32=1`, and the selected
`STRATA_Q4_HC_HPA_WEIGHTS=1`. Partial or undeclared combinations are rejected.
The combined math identity is `qwen4-native-body-composition-v1`; its owner
layout is `qwen4-native-body-pp4-resident-v1`. Both enter session fingerprints
in addition to every component identity.

## Arithmetic and ownership

Expert layers 8..31 use their existing W4 replacement banks: per16 activation
quantization for target decode, per32 for every prompt consumer. The remaining
expert layers retain their original format. No duplicate original expert bank
is introduced.

All 130 selected large GDN/QSA projections retain their original Q8_0 source and
receive an owned W4 per32 bank. Decode prepares A8 directly from FP32 and uses
the measured shared narrow DOT8 kernel; prompt calls expand that same W4 bank
to FP16 in the existing GEMM scratch and retain FP32 GEMM outputs.

HC retains the original BF16 primary matrices for HPA prefill and appends FP16
decode copies inside each owner's existing arena. Core T1 and verifier rows 1..8
use the measured DOT2 arithmetic. The disjoint `WeightRef` HC and dense pointers
retain the coherent integration's layout and lifetime.

The router reads the original BF16 matrix with FP32 activations and accumulation,
then normalizes the selected top8 logits. Both prompt and decode must report
their actual consumer witness. It adds no weight bank.

The new selector changes admission and session identity. Kernel arithmetic,
allocators, scratch extents, PP placement and shared-stream joins are inherited
from the reviewed integrated source. Dense admission permits HC and expert
arithmetic only under the exact composition selector; all existing shape,
full-residency, stream and alternate-path guards remain active.

## Memory and qualification

The additional resident payload relative to the original e12 banks is
4,374,396,928 bytes: 2,818,572,288 expert bytes, 879,493,120 dense bytes and
676,331,520 HC bytes. Owner 0 needs 625,999,872 additional bytes; owner 1
1,561,198,592; owner 2 1,565,523,968; owner 3 621,674,496. These are format
counts, not a measured capacity result. Existing allocations and reserves also
remain live; actual 349K capacity remains a separate gate.

Admission must bind the new declaration, all 40 expert-bank witnesses, all 130
dense banks, 240 HC decode sidecars and their 240 BF16 primary matrices, four
owners, exact byte totals, and both router consumers. The next hardware sequence
is own-target actual T1/spec state followed by clean actual 64K prefill; extended
rollback/STOP, capacity and live AgentOps TTCR follow only after those gates.
No standalone task-quality or performance result is inherited.
