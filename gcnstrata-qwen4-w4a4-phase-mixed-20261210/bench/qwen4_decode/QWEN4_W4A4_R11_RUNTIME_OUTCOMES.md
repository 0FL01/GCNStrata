# W4A4 per32 runtime outcomes — R11

The complete per32 expert profile remains **unqualified**. It passed its own
native state and capacity checks but completed only 6 of 8 real AgentOps tasks.
Both live rounds failed `retry-debug` with `BoundaryError: protected task files
changed`. No task or evaluator was modified. Numerical divergence from the old
MMQ target was not the reason for rejection.

## Real tasks: R11/044

Candidate source `3f572333ea2bd9280e69f961b564ad3bf5fea66c`, ELF SHA-256
`89178c2c447babd66426b549e1adad50c77d1ae9da7c8f83545f69312916bb50`,
profile `qwen4-expert-affine-w4a4-midpoint-v1`; adaptive DFlash2, MICRO4,
Q8 shape policy, PP4 split 10/20/30, INT8 KV, context 350000 and 10240 experts.
The two live rounds ran 25 requests each. Pooled native generation is 31,844
in 259,082.1 ms: **122.910846 tokens/s**. API output accounting is 31,880 tokens.
Fresh prefill 187,210 tokens took 121,122.8 ms, or 1545.621468 tokens/s.
Draft work is 30,194 offered and 22,049 accepted. These rates include failed
tasks and establish no improvement in time to correct results. Complete
successful-suite TTCR is unavailable because the suite failed.

The original frozen 25 own replay has application and usage exact on every
response. 22 rows have different draft counters. Adaptive DFlash2 learns
measured verifier/commit and drafter times, so its work can differ while
committed responses remain exact. The original strict replay contract still
failed: raw `MISMATCH`, window `ERROR`. It was not retroactively replaced.
A separate CPU closure rechecks 214 immutable raw files, all 50 live requests,
all 25 own replay responses and owned cleanup. It explains exact canonical
responses, usage, finish and native/visible committed counts separately from
actual valid adaptive draft work. The 6/8 quality failure remains unconditional.

Pinned frontend code independently distinguishes native DONE generation from
API output. Inserted reasoning wrap-up or forced-call prefix tokens increment
API output and `timings.predicted_n`; decode rate uses the sum of native DONE
`generated` counts. EOS is counted before parser stop handling. Therefore
visible output and native work need separate exact fields, and output cannot
be assumed smaller than native work. This changes neither the raw observations
nor the native-generated numerator of the measured rate.

The inherited candidate worker closed normally, removed its owned candidate
resources, and drained KFD. It performed no independent production selection;
the outer campaign retains recovery ownership.

## Bulk dataflow: R11/045–046

Source `079a1148cbb9b7b0168e29db29734ec32646a79b`, ELF SHA-256
`00311d0863f8c28193b663d2fa7636a00f5bd5644d9d1c07d87647e12d0c9c0c`
uses the same per32 arithmetic with bulk4 only for prefill slices T>=16.
The new short gate passes actual 2046-token prompt, 64 generated tokens,
new-target T1 versus speculative output, committed state and all 30 GDN
layers, with full resident-bank witnesses. This short gate makes no complete
state/rollback/capacity or live quality claim.

Two cold 65536-token requests per arm, after a 256-token warmup, measured:

- Selected prefill 21639.1 and 21659.9 ms, pooled 43299.0 ms.
- Bulk candidate prefill 22241.7 and 22336.5 ms, pooled 44578.2 ms.
- Candidate/selected ratio 1.0295434075, **+2.954% latency**: the declared
  early-cost ceiling 1.05 passes. The earlier narrow-only v1 ratio was 1.065528
  in its own separate paired series; these are not a common-clock ABBA claim.

Both native measurements and cleanup completed. Bulk dataflow reduces the
observed prefill regression but cannot override the per32 task-quality failure.
No capacity or state qualification is automatically transferred to another
ELF. The next profile uses per16 activation scales throughout its affected
runtime and must earn its own state, 350K, actual prefill and task-quality gates.

The [machine-readable outcome](receipts/w4a4-r11-runtime-outcomes.json)
contains original failure hashes, separate recomputed closure, real-task totals,
actual cold-prefill rows and the exact implementation identities. Access notes
and raw prompts/responses remain outside Git.
