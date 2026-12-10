# W4A4 per16 whole runtime — R12 native gates

The complete `qwen4-expert-affine-w4a4-g16-midpoint-v2` runtime passes its
own T1/speculative state, rollback and actual 350K capacity checks. Its
complete 64K prefill cost is **8.10% higher** than the selected runtime and
fails the declared 5% bound. These are separate findings; the candidate is
not qualified for production or real AgentOps quality by these native gates.

The measured runtime is source
`a6b17152897c3f7778c3ccc6b20576e794c22ad4`, ELF SHA-256
`e02a5ecd19b03c3bc894b14449e0c270fbe1475d69a8e68190e403c28e90357d`.
Its explicit control is `STRATA_Q4_W4A4=g16`. The frozen qualification tools
are `bdf29b6f35be712511ab9dac3cf16d51045cfe8f`. The selected reference
remains `e12e899feb9d40353267c149f2876946aa184e56` and ELF
`ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2`.
No service was selected or deployed by these experiments.

## Own arithmetic and complete state

R12/040 executes the actual 2046-token AgentOps input with 64 generated
tokens in same-binary OFF/T1, G16/T1 and G16/speculative arms. The latter two
produce the same tokens under the new target. All resident payloads are
read back. The OFF target is a diagnostic reference; its numerical equality
to G16 is not required.

R12/041 then executes 21 state requests across own T1, speculative and
forced-rejection arms. Coverage includes actual continuation, live prefix
reuse, target park/remount, all four owner snapshot readbacks, decode STOP
and reset, prefill STOP and reset, and forced rejection/rollback. The full
observer covers all 30 GDN layers and all four owners: 65,863,680 bytes of
recurrent and convolution state per complete frontier. The raw logs contain
570 complete layer witnesses; comparisons are only at matching frontiers.
Real accepted and rejected drafts are both observed.

The target checkpoint and continuation checks pass. DFlash hot taps are
not restored by these target snapshots: DFlash resets and rebuilds only
available taps. The receipt preserves that limitation instead of claiming
a stronger drafter-state contract.

The new CPU mode in `recompute_w4a4_runtime.py --profile
qwen4-expert-affine-w4a4-g16-midpoint-v2` reparses the ordered raw native
logs, all tokens, DONE accounting, states, journals and rejection payload.
It requires the original G16 wrappers and terminal jobs to pass. Its default
per32 mode still requires the exact historical R11 wrapper failure and does
not reinterpret those failed receipts. The G16 raw closure is SHA-256
`8f342420859ca37b5d43a30da448df222b8d5a7f406f72fee35ce867bb79f622`.

## Capacity and full prefill cost

R12/042 completes 349,000 fresh prompt tokens plus 16 generated tokens in
both selected and G16 arms under context350000, INT8 KV and PP4 split
10/20/30. All 10,240 experts remain resident; 6,144 use the transformed
payload, adding 2,818,572,288 bytes across the four owners. Full runtime
payload readback covers 22,968,008,704 bytes. No expert streaming occurs.

The selected 349K prefill takes 144,223.9 ms and G16 takes 154,181.7 ms.
Capacity passes; this slower prefill is not a speed or quality qualification.

R12/043 measures two complete cold 65,536-token requests per fresh process
after one 256-token warmup. Each measured request has a generation cap of32.
Selected prefill samples are 21,645.8 and 21,863.9 ms; G16 samples are
23,521.6 and 23,512.5 ms. Pooled cost is 43,509.7 versus 47,034.1 ms,
candidate/reference **1.081002627**, against the prospective **1.05** bound.
The measurement finishes with return code0 and clean ownership cleanup;
its cost decision is `FAIL_EARLY_PREFILL_COST`.

The component's narrow expert wins therefore do not establish a whole-model
prefill win. A successor may choose different explicit prompt arithmetic
over the same W4 bank, or a faster bulk implementation. Either choice needs
its own numerical identity and actual task/cost qualification. Preserving
G16 prompt arithmetic is not an owner requirement.

Real AgentOps quality is a separate R12/044 experiment with unchanged tasks
and evaluators, own application/usage/native-work replay, and the prospectively
declared adaptive DFlash2 counter contract. These native receipts contain no
live task success, clean decode throughput or TTCR claim. The earlier per32
runtime's 6/8 task failure remains unchanged.

The [machine-readable receipt](receipts/w4a4-g16-r12-native.json) binds all
four jobs, source and build identities, independent source reviews, 72 raw
files, state closure and the negative prefill decision. Raw request/model
artifacts and private access details remain outside Git.

## Subsequent live task qualification

R12/044 completed:8/8 task executions passed,132.205t/s and354.237s successful TTCR. Own28-response replay passed its prospectively declared adaptive contract. The64K prefill cost failure above remains a release blocker; see [the complete live evidence](QWEN4_W4A4_G16_R12_LIVE.md).
