# Qwen4 speculative architecture gates

`qualify_spec.py` runs only under the owner's current maintenance lease. Its
plan pins two ELF/source/config profiles, the immutable rendered AgentOps
corpus, canonical input fixture, DFlash pack and installed lock paths. Both
inherited descriptors 8 and 9 must hold their installed exclusive flocks.
The command never selects or restores production. Each arm owns one private
container with read-only host binds and exits before the next arm starts.

The supported clean transition is explicit: selected MTP spec4/PW0/cache0 to
Qwen4 DFlash2 mixed precision, adaptive T=0, spec8/PW0/cache0. All other config
fields, target weights, tokenizer, context350000, INT8 KV, PP4 split and expert
placement stay identical. `agentops_spec_policy.py` rejects undeclared changes.

Under the current lease, run these three bounded gates with fresh output paths:

```sh
python3 bench/qwen4_decode/qualify_spec.py --plan /absolute/plan.private.json --plan-sha256 PLAN_SHA --mode state --out /absolute/state
python3 bench/qwen4_decode/qualify_spec.py --plan /absolute/plan.private.json --plan-sha256 PLAN_SHA --mode performance --out /absolute/performance
python3 bench/qwen4_decode/qualify_spec.py --plan /absolute/plan.private.json --plan-sha256 PLAN_SHA --mode capacity --out /absolute/capacity
```

Add `--check-only` for CPU admission without Docker/GPU execution. It validates
all file pins and the policy transition, but does not claim live lock ownership.
The runtime invocations require `QWEN4_LAB_NAME` and inherited descriptors 8/9.
Use the exact same chosen candidate ELF in clean AgentOps replay and HTTP gates.
Changing the ELF requires fresh measurements on that ELF.

## Scope and acceptance

State mode compares all four owners' committed target fields against actual T1
with both drafters absent. Native serve requires `--spec 2` verifier capacity;
the generator still executes one row per window without a drafter, and every
reference request must report zero accepted/offered draft tokens. The gate
distinguishes INFO capacity2 from actual T1. It exercises an actual AgentOps base request, live append, a second
task that parks the first conversation, restored append, unsupported disk-state
refusal, decode STOP, prefill STOP and fresh reset after each cancellation.
The hot profile temporarily enables the existing bounded conversation cache.
Park restore must report successful readback for each physical owner.

The candidate must observe real accepted and rejected proposals. A third fresh
container then replays deliberately wrong B8 proposals for one actual request:
zero acceptance, exactly seven offers per noninitial window, identical emitted
IDs and committed target state. This uses the existing `STRATA_DFLASH2_REPLAY`
diagnostic, explicitly bypasses drafter `ask`, and does not establish drafter
arithmetic. Replay records are 52 bytes (`<3q7i`), one per noninitial window.
The replay file is consumed once by a fresh process. This arm retains positive
diagnostic prompt-cache capacity because the native state observer requires it.
Its only request uses ckpt=1, matching the reference's turn-boundary prefill
split, and must report zero reused tokens. A fresh process establishes cold
execution. Both arms must report identical prefill progress boundaries before
committed-state comparison; equal prompt IDs alone do not pin FP32 prefill
chunk geometry.

STOP compares common output prefixes; state equality is claimed only at equal
committed frontiers. Reset continuation must remain exact in every arm. Draft
acceptance/offered counts and raw spare/drafter hashes remain recorded, without
requiring their equality across different speculative policies.

DFlash context is reset on each request and rebuilt from the taps available in
the executed suffix. The hot test establishes target checkpoint correctness;
it does not claim that historical drafter taps were restored. Production keeps
cache0 until a separate hot drafter policy is qualified.

Performance mode uses both supplied clean profiles unchanged: a short warmup
and two cold 65536-token prefills, each with cap32. Capacity mode uses the clean
profiles unchanged for 349000 prompt tokens and cap16. Each request must retain
all 10240 resident expert slots with zero expert streaming, context350000,
INT8 KV and four prefill stages. Output, finish and target work remain exact.
These are secondary prefill/capacity gates; they do not replace actual AgentOps
pooled generated-token TG or live task TTCR.

The separate HTTP wrapper uses the unchanged qualified AgentOps implementation.
A policy comparator verifies exact request bytes, CPU-rendered input IDs,
canonical application response, finish, usage and fresh/reused/generated work.
Only draft acceptance/offered counts may differ. The original harness's raw
`MISMATCH` verdict is retained when those counters change.

## Explicit native numerical target

The separate `qwen4.decode.numerical-qualification.v1` schema admits
`numerical_transition.kind=qwen4-q4k-affine-w4a8-v1` and the single environment
delta `STRATA_Q4_AFFINE_GU=dot4|dot8` over the resident e12 MICRO4 comparison
profile. Original model files, drafter, sampling, context and placements remain
pinned. This does not change any historical exact kernel/weight receipt.

In **state** mode, all three arms execute the candidate source, ELF and numerical
target. The reference removes the drafter and micro scheduling and executes
actual T1 at capacity2. Accepted/rejected proposals, forced B8 rejection, all
committed fields, optional full GDN witnesses, hot append/park restore, STOP and
reset retain their exact same-target requirements. The receipt explicitly binds
the candidate as this reference. It makes no equality claim against old MMQ.

In **performance/capacity** modes, the real old baseline and the candidate execute
the same complete prompt and request budget. Output IDs, finish and generated
work differences remain recorded as diagnostics. Invalid accounting, partial
prefill, changed input or non-finite timings are still errors. These modes report
`NUMERICAL_PERFORMANCE_EXECUTED` or `NUMERICAL_CAPACITY_EXECUTED`, with no task
quality or promotion verdict. They do not turn early EOS or longer output into a
quality-adjusted speedup. Promotion additionally requires unchanged-budget live
AgentOps and held-out task outcomes, TTCR, useful prefill/decode, own-target
state stability and 350K functionality. Exact frozen HTTP replay against the old
target remains diagnostic for a declared numerical profile.

## Numerical HTTP task qualification

`agentops-numerical-window-plan` admits only the declared affine Q4_K GU
profile above. Its completed receipt is `agentops-owned-numerical-window`,
separate from historical exact kernel and head windows. All three native state
arms must have executed the new target and witnessed all 10240 resident experts
(including 6144 transformed GU payloads). The HTTP worker independently retains
and parses the actual loader bank log before announcing readiness. Native
source, ELF, config, drafter, input renderer, task definitions, budgets and
sampling remain pinned.

The existing independently accepted live AgentOps tasks determine semantic
success and TTCR. Frozen replay checks exact HTTP requests and rendered input
IDs, complete fresh prefill work, raw response/history counters, finite timings
and fixed output budgets. New messages, completion lengths and finish reasons
are recorded as diagnostics, not compared to the old target as a quality gate.
Raw `MISMATCH` receipts stay unchanged. A replay execution does not establish
semantic quality, a speed gain or held-out coverage. The declared task suite,
its held-out scope, live useful completion time, long-context/capacity results
and clean performance still need explicit review before production selection;
the numerical HTTP receipt itself sets `promotion_qualified=false`.

CPU checks: `bench/qwen4_frontier/test_agentops_numerical_http.py` accepts a
changed answer with coherent accounting and rejects changed inputs, cache work,
raw counters, timing, budget, state identity, incomplete banks and unsupported
environment normalization. Historical exact admission tests remain unchanged.
