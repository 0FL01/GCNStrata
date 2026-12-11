# gfx906: exact QSA scorer through 384K prefill

Native qualification and separate PP4 stage profiles passed (2026-11-29/30).
Manual deployment status is recorded in the linked control-plane runbook.

## Change

`STRATA_GFX906_SCORES_LONG=1` extends the existing exact thread scorer to
4,097–98,305 **live** blocks on gfx906, for 256-query calls only. The former
ceiling is 16,385 blocks. Reserved context capacity alone does not select it.
`STRATA_SCORES_THREAD=0` still disables the path. Unset, the new flag leaves the
previous dispatch intact. It does not enable the numerically different SIMT
scorer, change attention, top-k, score arithmetic, batch/scratch sizes, decode,
penalties, placement or V7's short-read/bulk boundary.

Enable it manually in the native config's `env` mapping; model/config/binary
selection and rollback are not automatic. Leave it unset to retain the previous
dispatch, or restore the explicitly recorded prior binary and config.

## Matched qualification

Four 16 GiB gfx906 cards, Xeon E5-2698B v3, pinned ROCm image
`bccb7ee7…1f2c646`, B3 Abliterated Q4_0 with INT8 KV, current production context
393216 / YaRN1.5. Actual V7 R1 ELF `29c7b518…7be1c` is the control. The candidate
uses the final `qsa_select.cu`, original libraries and unchanged V7 generator;
SHA-256 `4836252684cba813665bc51029bdbeec21136e6afbdde89a1e5f9dedaebb8d98`.

Native `--serve`, fixed retained learned-v3 placement, `--adapt-every 0`, greedy
temperature0, penalty_last_n0, pipe3000, cap8 for cold performance requests.
Each cold request follows an unrelated reset and verifies zero reused input.
Startup/warmup is excluded; this is not an OS-cache flush. Inputs above64K repeat
the retained64K fixture, not organic long AgentOps conversations. Native first ID
is not first visible HTTP payload; the4K control emits EOS immediately.

Clean unprofiled A/B/A: baseline-before one long sample per size, candidate two,
baseline-after one. All26 retained prompts use their original max_new (512 or256)
with fresh actual-baseline references at YaRN1.5, not old unscaled golden tokens.
Complete output IDs, finish, input hash, cap and reuse are compared. Separate
diagnostic profiles reprice the four stages and are not release timing samples.

| Cold input | Baseline prefill s | Candidate prefill s | Change | Baseline/candidate native first ID s |
|---|---:|---:|---:|---:|
|4096|5.473|5.473|+0.004%|5.503 /5.503|
|16384|13.157|13.122|−0.266%|13.184 /13.150|
|65536|36.502|36.491|−0.029%|36.534 /36.527|
|131072|79.049|74.490|−5.767%|79.090 /74.529|
|262144|158.743|137.752|−13.223%|158.806 /137.817|
|393152|256.623|208.350|−18.811%|256.712 /208.430|

128K/384K rows are the means of two samples per arm; other cold controls are one
per arm. Baseline-before→baseline-after drift is−0.066%/ +0.014% on128K/384K.
All cold outputs, finish, reuse0, cap and input hashes match exactly. The26
retained prompts also match every emitted ID/finish/reuse/hash (6293 output IDs);
their aggregate decode time is57.888→57.936s (+0.084%, not a decode speedup).

`baseline-before.jsonl`, `candidate.jsonl`, `baseline-after.jsonl` and
`summary.json` retain the complete native measurements. `release-build.json`
and `device-comparison.json` pin the build and embedded device code.

## PP4 after the change

Separate six-field diagnostic ELF, same393152-token request, fixed placement;
`profile-summary.json`, `stages.jsonl` and `profiles.jsonl`. Output/hash/finish/reuse
also match the clean baseline. These compute-stream phase windows include
host/copy waits. **Do not add the stages or interpret them as unprofiled TTFT or
pure kernel busy time.** The primary's `embed+steps` includes pipeline waiting.

| GPU /layers | Select before/after s | Attention after s | Gate/up after s | All phase windows before/after s |
|---|---:|---:|---:|---:|
|0 /0–9|38.973 /15.635|13.190|20.723|228.890 /186.985|
|1 /10–22|58.378 /23.420|19.883|28.544|212.543 /177.621|
|2 /23–35|77.795 /31.323|26.655|27.566|238.966 /192.558|
|3 /36–47|58.937 /23.458|19.886|25.177|202.888 /167.514|

The cut remains0/10/23/36/48, with2/3/4/3 QSA layers. GPU2 retains the longest
phase-window sum: selection, attention and gate/up now have comparable costs.
No layer split or expert placement change is bundled with this scorer flag.

## Numerical and device-code evidence

Actual-indexer activation replays compare every valid score and selected ID with
the stock scorer; attention replay also compares captured live outputs. The
existing exact thread scorer is unchanged. Embedded selection device `.text`
is byte-identical to the baseline: SHA-256
`796699692195f22fb9fbb1bb4882874adc62c67007b72a6fe1557bfb6bc41f6c`.
The clean ELF contains no observer/control/planner or asynchronous-flow hooks.

The V8 lab also tested shared-LDS, CTA-order-only, three probability-major
attention iterations, CPU AVX2 membership planning, CPU-assisted sparse score
refinement and separate selection/attention streams. Those are diagnostic
hypotheses, not part of this change. P2 reduces measured external traffic but is
still11–13% slower than stock; P3 packed-V LDS is slower again. Exact CPU band
refinement is numerically feasible on these witnesses but loses including
selection, transfer, ID reconstruction and publication (384K:5.441ms with16 CPU
threads vs exact GPU5.168ms for128 rows). Lower traffic or isolated refinement
time did not predict a full-path win.

Reproducible scripts, raw measurements, negative results and deployment status:
[V8 control-plane evidence](https://github.com/0FL01/llama-mi50-lain/tree/master/artifacts/qwen38-qsa-prefill-v8-20261129)
and [runbook](https://github.com/0FL01/llama-mi50-lain/blob/master/docs/RUNBOOK.md).
