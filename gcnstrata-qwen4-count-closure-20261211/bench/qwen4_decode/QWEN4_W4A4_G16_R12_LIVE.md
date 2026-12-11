# Complete W4A4 G16 — R12 live task qualification

The complete `qwen4-expert-affine-w4a4-g16-midpoint-v2` runtime passed all eight task executions and its own committed-result replay. It measured **132.205 t/s** and **354.237 s pooled successful TTCR**, with the original head and unchanged four task definitions/evaluators. The separate full 64K prefill gate failed at **+8.10% latency**, so this result does not qualify the unchanged G16 profile for production.

Runtime source `a6b17152897c3f7778c3ccc6b20576e794c22ad4`, ELF `e02a5ecd19b03c3bc894b14449e0c270fbe1475d69a8e68190e403c28e90357d`, tools `bdf29b6f35be712511ab9dac3cf16d51045cfe8f`. [The machine-readable live receipt](receipts/w4a4-g16-r12-live.json) retains all request/run hashes, task results, own replay contract and measured counters. [Native gates](QWEN4_W4A4_G16_R12.md) retain the separately executed state, capacity and 64K evidence.

## Quality and measured work

Two rounds each executed `stream-usage`, `admission`, `cache-audit` and `retry-debug`. Both rounds passed all four independent task evaluators, including both retry-debug executions that failed under the earlier per32 W4A4 profile. Tasks and protected-file checks were unchanged.

The candidate generated 16114 native tokens in 121886.4 ms of measured decode, versus 30504 in 260213.1 ms for the retained selected e12 baseline: 132.205 versus 117.227 t/s. Pooled successful TTCR was 354.236661 versus 478.498763 seconds. These changed trajectories perform different generated work; the result is measured application throughput and task completion, not a fixed-token kernel comparison.

Per-task TTCR must be read with the aggregate. Admission took 85.399/83.351 seconds versus 41.801/42.067 baseline; cache-audit took 27.282/26.715 versus 84.105/83.612; retry-debug 36.479/36.707 versus 79.710/79.534; stream-usage 29.336/28.966 versus 34.362/33.307. All eight remained successful.

Live prefill processed 177002 fresh tokens in 118176.2 ms: 1497.780 t/s, versus 1523.401 t/s baseline. Candidate draft acceptance was 11737/15104 = 77.708%; baseline 21177/28392 = 74.588%. Acceptance and offered work remain measured facts rather than equality requirements under the timing-adaptive DFlash2 policy.

## Own replay and accounting

The immutable window plan prospectively declared `numerical-own-replay-adaptive-dflash2-v1`. All 28 frozen requests reproduced their own canonical application responses, usage, finish reason and committed native work exactly. Twenty rows changed their internally consistent draft counters. The original strict raw harness result remains `MISMATCH`; the separate admitted proof is `OWN_NUMERICAL_HTTP_RESULT_EXACT_ADAPTIVE_WORK_VALID`.

The [CPU reparse helper](recompute_w4a4_g16_http.py) rehashed 237 local raw files and the seven worker-evidence files, reread all 56 live requests and 28 replay responses, checked pinned frontend accounting and the unchanged task/harness bindings, and recomputed all pooled work, TTCR and comparisons. Native `engine_generated` remains the throughput numerator. This window happened to emit the same 16114 API output tokens; the general frontend distinction remains enforced.

The inherited worker closed its candidate with exit 0, owned cleanup complete, KFD empty and the local forward closed. AgentOps sandboxes/volumes were empty before and after. The outer campaign retains production recovery ownership.

## Release decision and successor

The own-target all 30 GDN state/rollback gate and actual 349000-token prompt within 350000 context passed. The separately executed two fresh 65536-token prompts measured 47034.1 ms candidate versus 43509.7 ms selected, ratio 1.081002627 above the frozen 1.05 limit. That negative receipt remains unchanged and blocks production promotion of this runtime despite successful real tasks.

The bounded successor gives G16 decode and per32 prompt arithmetic a new explicit identity. It keeps the same resident W4 weight bank and measured native kernels, but its prompt state, task trajectories, actual64K cost and 350K capacity need new qualification. No G16 state or quality result is transferred to that new profile. The 200 t/s objective remains unmet.
