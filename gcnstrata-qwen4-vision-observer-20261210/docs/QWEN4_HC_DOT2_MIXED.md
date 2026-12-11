# HC mixed BF16 prefill / DOT2 decode — R12 screen

## Result and qualification boundary

The explicit mixed profile preserved selected HPA prefill cost and passed a
short own-target T1/spec state comparison. Its clean frozen28 screen measured
116.0655 t/s against selected112.7583 t/s, a pooled ratio 1.02933046. It generated
11262 rather than12993 tokens, however, with different counts in 10 requests.
This is a positive screen with unequal output work, not a fixed-work speedup,
live task-quality result, TTCR gain or production qualification.

The [public receipt](../bench/qwen4_decode/receipts/20261210-hc-dot2-mixed-r12.json)
contains the exact identities, metrics, retained limits and 47 raw-file pins.
All three R12 jobs exited 0, with no timeout or cleanup error and empty KFD
afterward. No deployment was performed.

## What changed

Runtime source is `5247692b3d34dd62c2f88db19a1f99b2ff8c6b54`, executable SHA-256
`b09f8ab9ce293c7ae1796a68b4d700444908fe61c8adf8d89a30040efd20a9ce`.
The new numerical identity is `qwen4-hc-bf16-prefill-dot2-decode-v1` and the
explicit control is `STRATA_Q4_HC_DOT2=2`, with `STRATA_Q4_HC_HPA_WEIGHTS=1`.
Default mode 0 and the previous all-DOT2 mode 1 retain their dispatch.

Mode2 keeps the original BF16 HC banks as the primary ordinary-prefill view.
It appends a typed packed FP16 sidecar used by core T1 and the narrow verifier's
DOT2 flow2. This selection is by consumer, not merely row count: a final
prompt token routed through core T1 follows the decode arithmetic. A distinct
session identity records the numerical contract.

The sidecar consumes 676331520 bytes total,161.25 MiB on each of four owners.
The loader verifies all 240 primary BF16 matrices and all 240 decode FP16
matrices by complete readback, with 169082880 verified bytes of each view per
owner. Primary offsets remain valid in the owner arena; there is no per-call
allocation or repacking. The coherent build recompiled all 15 transitive
`WeightRef` consumers after adding the sidecar fields. Independent and root
source/ABI reviews found no blocker; their hashes are retained in the receipt.

This addresses the concrete limitation of the preceding all-DOT2 bulk path.
Its eight-row weight-reuse component was faster, but the actual 64K profile
still cost 7.67% more than HPA and was not promoted. The mixed profile keeps HPA
for that bulk consumer instead of treating the component gain as a full-model
win. See the predecessor's
[R11 receipt](../bench/qwen4_decode/receipts/20261210-hc-dot2-bulk-r11.json).

## Hardware evidence

R12/070 ran one actual frozen input at corpus index2, generating 64 tokens in
fresh T1 and adaptive DFlash2/MICRO arms of the same mixed numerical target.
Output IDs, committed state and all 30 GDN states matched. The spec arm observed
42 accepted of 51 offered draft tokens. Instrumented TG was 948.0/782.9 ms;
these timings are diagnostics, not a clean gain claim. This short test does
not establish the complete state/rejection/STOP/reuse suite.

R12/071 compared two fresh-process cold 65536-token requests per arm after a
256-token warmup, generation cap 32. Selected HPA consumed43251.9 ms total PP;
mixed consumed43250.3 ms. Candidate/reference was 0.9999630074 against the
prospective strict threshold ≤1.0, so the gate passed. The 1.6 ms difference over
43.25s is essentially unchanged prefill cost, not evidence of an acceleration.
The selected control remained sourcee12e899/ELFae46a9d6; bank readback and
full prompt work were checked for the mixed candidate.

R12/072 retained all 28 request inputs, order and original frozen limits;
each arm read 90331 prompt tokens, and the sum of generation caps was 12993.
It used clean native timing, without phase/state instrumentation.

- Selected: 12993 generated,115228.8 ms TG,112.7582688 t/s;
 8815 accepted of 11937 offered drafts;59755.2 ms PP.
- Mixed: 11262 generated,97031.4 ms TG,116.0655211 t/s;
 7698 accepted of 10406 offered drafts;59786.6 ms PP.

Generated work decreased by 1731 tokens, or about 13.32%;10 requests changed
their generated count. Acceptance rates were approximately73.85% and 73.98%.
The mixed target is allowed to choose a different trajectory and EOS, but
this screen cannot determine whether the shorter replies complete the real
agent tasks. Native28 PP differed by+0.0525%; this is separate from the strict
actual 64K gate and does not turn its nearly identical PP cost into a gain.

The complete 072 job took 380.54s for both arms. Its initially overbroad immutable 1950s job ceiling
was deliberately left unchanged after publication; the retained one-arm wall
time was 194.96s. The original R12 deadline and guard were unchanged. This
operational detail does not alter the timing comparison.

## Recompute and next gate

The local raw closure recomputed both native28 summaries from request rows,
validated all 28 input/cap/complete-prompt records, reran the explicit mixed
bank parser, and checked every output-work diagnostic against the retained
wrapper receipt. The only representation normalization was JSON's conversion
of integer rank keys to strings; every witness field/value remained exact.
The 47 raw files are pinned by hash and size. No source logs or native receipts
were rewritten.

The useful next qualification is the mixed target's complete own-state,
rejection/STOP/reuse suite, actual 350K capacity and live AgentOps quality/TTCR.
The shorter native28 output makes task completion especially material. The
old selected target remains a performance and quality baseline, while exact
state/token equality belongs to the mixed profile's own admitted numerical
contract. No further long HC hardware job was queued in R12 after 072.
