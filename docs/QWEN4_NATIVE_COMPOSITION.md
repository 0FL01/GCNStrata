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

## R13 hardware screen

Frozen runtime `475a0428` / ELF `3164faed` was built from coherent `dc4efdad`:
only the selector/identity host object changed and all 56 kernel objects stayed
byte-exact. Bench helpers `2edec40f` require the new target's complete joint bank
proof; `d7176625` also closes both ordinary HTTP helper-source inventories.
The public screen receipt is
`docs/receipts/20261210-r13-native-body-composition-screen.json`.

R13/030 completed all three fresh-process arms in 225.695 seconds: same-ELF
OFF/T1 and composition ON/T1 / ON/spec on one actual cap64 request. The two ON
arms produced exact output IDs, committed state and all 30 GDN state hashes.
The short speculative request accepted/offered 54/54; it makes no rejection or
real-task coverage claim. Each ON process fully read back 25,200,164,864 bytes
across the expert, dense and both HC inventories, observed both router paths,
and reported the derived per-owner extra bytes above. Startup was approximately
92 seconds per ON process versus 16.89 seconds OFF. This is a startup observation,
not steady-state decode performance.

R13/031 then measured two cold 65,536-token requests per fresh process after a
256-token warmup, generation cap32, with the full model and clean timing.
Selected e12 pooled prefill was 43,237.6 ms; composition was 44,542.1 ms, ratio
1.03017050. It passes the prospectively frozen 1.05 early-cost limit and shows a
3.017% prefill regression, not a prefill speedup. Both jobs ended exit0, without
timeout or cleanup error, with KFD empty. Their raw receipts remain immutable.

These results admit extended own-state/rollback/STOP and actual 349K capacity
work. They do not qualify task quality, decode throughput or production. Those
must be measured on this exact composition, including its live AgentOps TTCR
and own replay, before a release decision.

## Full native raw closure

R13/032 and /033 completed without timeout or cleanup error. The independently
re-executed raw reader binds 228 files and reproduces the same closure SHA256.
The state gate contains 21 requests, 570 typed GDN layer witnesses, real
210/243 draft acceptance and 63 forced B8 rejection windows. Equality applies
to matching committed frontiers; asynchronous STOP frontiers are not asserted
equal, and reset/continuation is tested separately. Both capacity arms actually
read 349000 fresh prompt tokens and generate 16 tokens. The earlier actual
64K prefill ratio remains 1.0301704997502177 against selected e12.

Every candidate arm reparses all expert, dense and HC payload readbacks and
both FP32 router consumers. The own-state, capacity and prefill closure does
not establish task quality or deployment eligibility. See
`receipts/20261210-r13-native-body-composition-native.json` for the public
closure and private evidence digests.

## Real AgentOps rejection

R13/034 completed its full two-round window, own replay and cleanup. All eight
real tasks failed: six boundary failures followed explicit extra backup-file
commands (`app.py.orig` or `analysis.json.bak`), and two `admission` responses
reached the 4096-token completion limit before implementing the initial stub.
The corresponding task trajectories and final artifacts repeat across rounds.
These are task-quality failures, with no HTTP timeout, tool-argument failure or
GPU cleanup failure. The original receipts remain unchanged.

The 20 own replay requests reproduce canonical responses, usage, finish and
committed work exactly under the contract declared before execution. Seventeen
rows have different measured adaptive draft work, which that contract allows.
Full joint bank readbacks and both router consumers are independently reparsed
from startup and post-live logs. Independent CPU execution reproduces the same
closure byte for byte.

Measured live native work is 52210 tokens / 394.1579 seconds, or 132.4596 t/s,
but successful-task TTCR is undefined and no useful performance improvement
is claimed. This full composition cannot be deployed. The next controlled
profile explicitly retains the original dense Q8 weights while keeping phase
experts, mixed HC and FP32 router. This is a discriminating hypothesis, not
a demonstrated attribution of the failure to dense quantization. See
`receipts/20261210-r13-native-body-composition-agentops-negative.json`.
