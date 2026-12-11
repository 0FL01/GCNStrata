# Qwen4 decode diagnostics

`profile_native.py` runs explicit cold or warm static-placement PP4/PW0 diagnostics
on already-rendered AgentOps token IDs. The default remains an explicitly cold
benchmark; it is not a production serving profile. It reuses `qualify.py`'s native protocol
reader, actual `DONE` accounting, INFO admission and owned-container cleanup.
It does not render requests, acquire a GPU lease, select production, measure
TTCR or replace the live AgentOps and exact HTTP replay promotion gates.

## Warm complete-window reprofile after the first text release

Use `--cache-semantics warm` for an own captured, ordered tool conversation. The
first request starts cold in each fresh process; every later request must show
its captured nonzero prefix reuse. The profile requires cache6/every16384,
native root2048 (omitted or explicit), parking0, static PP4/PW0, adaptive
DFlash2 and MICRO4. It sends `ckpt=1`, preserves the original **resolved native
request cap**, and forbids `--screen-cap` and row selection. Reducing a seed's
output cap would alter the state seen by the next tool turn.

The corpus is a frozen JSON object with:

- `schema: "qwen4-warm-decode-profile-corpus-v1"`, `initial_cache_state: "empty"`,
  and `capture_sha256`, identifying the retained actual capture.
- Exact `source_commit`, `elf_sha256` and `config_sha256` for that own baseline;
  the supported fixed sampler is unchanged.
- At least two ordered rows. Each has `ids`, `cap`, `request_sha256`, mandatory
  little-endian `token_ids_sha256`, and `expected_observation` containing
  `engine_generated`, `finish`, `reused_tokens` and `fresh_tokens`. Include
  `output_ids_sha256` only when the capture contains that native output hash;
  canonical HTTP response text cannot reconstruct native output token IDs.

The corpus describes one uninterrupted recorded sequence. It does not grant
permission to access hardware, replace the selected baseline or claim that a
synthetic corpus is an actual workload. Original request-wire/token provenance
comes from the retained capture and HTTP prefix qualification; this driver
sends the frozen IDs directly and does not render or send HTTP.

The default warm arms are **clean → timing → clean**, each in a fresh process
with the same whole sequence. After the first release, freeze a real long
40–80K tool history under that release's own source/ELF/config and pass the same
pinned arguments as below, adding `--cache-semantics warm` and omitting any
screen cap. This is the first, low-perturbation request budget measurement.

For the subsequent phase diagnostic, use the same ELF and complete corpus with:

```sh
--cache-semantics warm --mode clean --mode phase --mode clean
```

That arm requires compiled `STRATA_QWEN4_PHASE_TRACE` support, including the
success-only GU/HQ seams in source 1bd96f75 or a reviewed descendant. It does not
rebuild an ELF. Only the phase child receives `STRATA_Q4_PHASE_TRACE=1`; clean,
state and task-quality runs must leave that variable absent. Compile support
has no explicit observer allocation/event/launch while runtime-OFF; binary
code-object size, load footprint and measured overhead still belong to the
new ELF's qualification.

### Measurements and limits

Every request preserves actual `DONE`/`RESUME` counters, emitted IDs, original
budget, cold or warm PP time, decode and native request wall time. Captured
generated count, finish and exact fresh/reused counts must match; a supplied
native output hash must also match. The first clean arm supplies the measured
own token-ID reference for both subsequent arms. The summary records its raw
request-file hash and distinguishes rows with supplied output hashes from rows
whose only output-ID reference is that first native run. No HTTP output IDs are
invented or obtained by retokenizing text. The previous
committed token LCP is recorded, but the driver does not classify the selected
checkpoint as live/periodic/turn from `RESUME` alone. State/checkpoint/tap/STOP
correctness remains the separate own-state qualification.

DFlash's unconditional eight-width census is cross-checked with native generated,
accepted/offered and actual window counts. Its per-width means cover **verifier
plus commit/emit**, from native `tw0` to `tw2`; they exclude the initial window
and drafter. The request-wide timing observer separately reports verifier,
commit/emit and drafter host intervals with rounding bounds and an unattributed
remainder. It cannot invent per-width drafter GPU cost from an aggregate.
`decode_ms` stops before the final `wait_commit`; native request wall time
includes that drain. Neither is HTTP TTCR.

Split counters are cumulative process averages. The driver differences their
rounded cumulative totals, preserving ±0.0005 ms per printed mean times each
population. These deltas cover all verifier activity between request boundaries,
including any prefill verifier work; they are not exclusive GPU decode costs.
Cold seed and warm continuation aggregates remain separate.

Matched arms require identical own output, finish and prefix accounting.
Adaptive speculative work may differ with measured latency; raw accept/offer,
window-width, ask and context-row differences are retained. The two clean arms
provide an empirical drift/rounding range for the observed timing ratio, not a
confidence interval or a pure instrumentation-overhead bound.

The phase reader retains every sampled window and checks all 40 layers, four
owners, route IDs/census, native width counts, ordering and clock uncertainty.
Warm aggregates exclude cold seed samples and require at least 16 actual warm
windows of **each** T2 and T3. The observer samples only the first 48 windows per
width per process; seed windows consume that budget. Insufficient warm coverage
is a refusal, not permission to relabel cold results or truncate the real seed.

Phase costs identify HC, mixer/recurrence/attention, routed GU/HQ/Down, router,
shared and head intervals for those complete sampled windows. They include
marker overhead. Nested/shared intervals are not added to parent/main-stream
budgets. StageDone excludes commit, and neither phase sums nor the old body
ratios establish unobserved clean costs or task performance.

`VERIFY_PROFILE` is refused with MICRO: it disables fast paths and native MICRO
admission rejects it. The process-static cross-device `STRATA_COMMIT_TIMING`
event pair is also excluded. No production dispatch is changed to make an
observer run. The retained arithmetic selector
`STRATA_DFLASH2_QWEN_PROFILE=mixed` is exempted from the legacy observer-name
filter only with the exact current pinned Q4_0 artifact path; it remains in the
child environment. Ambient diagnostic controls, other selector values and
forced record/replay controls still fail admission.

### CPU evidence

The profiler tests include the actual three-process orchestration through a
NativeSpy with an inputs-only HTTP capture, unchanged child environments, full
original caps/ckpt1, rejection of changed timing or final-clean token IDs, exact
output and prefix accounting, stream ordering, eight-width census, cumulative rounding
and clean bracketing. Phase-reader tests retain the historical cold fixture and
add variable-length warm sequences, seed exclusion, minimum warm coverage and
refusal of missing transformed-layer GU/HQ seams. A separate CPU preflight uses
the complete actual selected cache6 config (SHA 126a3c6e…), with subprocess and
socket creation blocked; its original classifier failure is retained, child
environment preservation passes, and 22 observer/record/replay variants fail.
These are CPU admission/parser results, not new model or performance evidence.

## Cold input contract and shared ownership

Prepare an immutable JSON object with `rows`, each containing `ids`, `cap` and
`request_sha256`. `token_ids_sha256` or `input_sha256`, when supplied, must equal
the SHA-256 of little-endian int32 token IDs. The actual AgentOps renderer corpus
also carries `expected_observation.engine_generated`: this becomes the frozen
native output cap, while `cap` remains the original HTTP request budget.
Without that observation, `cap` is the explicit native cap. `--screen-cap 128`
applies `min(frozen generated cap, 128)`. Natural native stop can produce fewer
tokens; all rates use emitted tokens and measured `DONE` durations.

Bind ELF, source commit, config, corpus and runtime image explicitly. The corpus
config hash, when present, must match. The supported sampler is greedy, top-k 1,
top-p 1, seed 1234, min-p 0 and no penalties. The driver preserves native CLI
arguments and requires explicit prompt-cache 0, adapt-every 0 and
pipeline-windows 0. Request `ckpt=0`; prefill-pipe inherits the config. INFO must
resolve context 350000, INT8 KV, 10240 expert slots and four prefill stages;
every request must report no reused prompt and no streamed experts.

The **current admitted production lease** owns the GPU lock, selected identity,
maintenance stop and recovery. Run this driver as its child, in the prepared
packet working directory whose `pins.sha256` the lease accepts. It uses that
lease's `QWEN4_LAB_NAME` and existing owned-container labels. Merely exporting
that name does not acquire authorization or a lock. All host binds are read-only;
logs are written by the host reader into a fresh private output directory.

Example arguments, after resolving and pinning the actual paths and identities:

```sh
"$LEASE" python3 "$SOURCE/bench/qwen4_decode/profile_native.py" \
  --binary "$ELF" --elf-sha256 "$ELF_SHA256" --source-commit "$SOURCE_COMMIT" \
  --config "$CONFIG" --config-sha256 "$CONFIG_SHA256" \
  --corpus "$CORPUS" --corpus-sha256 "$CORPUS_SHA256" \
  --mount "$MODEL_DIRECTORY" --out "$FRESH_OUTPUT_DIRECTORY" \
  --screen-cap 128
```

Repeat `--mount` for distinct model directories. The default pinned GPU image is
the existing qualification reader's image; `--image sha256:...` can explicitly
bind another qualified runtime. Omit `--screen-cap` to run frozen actual caps.
`--index` selects zero-based corpus rows and records that restricted scope.

## Measurement and parser semantics

Default arms are separate clean, timing and verifier-profile processes. To bound
an initial screen use `--mode timing --mode verify`; it has no clean control.
The timing arm enables DECODE_TIMING, SPLIT_TIMING and SPEC_DEPTH. The verifier
arm additionally enables VERIFY_PROFILE. Matched arms require identical output
IDs, finish, input accounting and speculation counters. This is trajectory
equality, not a committed-state comparison.

`requests.private.jsonl` retains every request, raw diagnostics, actual window
count, average verifier width, draft/verify/commit costs, conditional accepted
depth and per-GPU GDN/QSA operator intervals. `summary.private.json` pools actual
generated tokens over total decode time, fresh tokens over prefill time and
window-weighted timing components. It records errors without deleting evidence.
Native durations are rounded by the binary; the raw lines remain available.

Two stream details matter:

- The inherited reader assembles complete lines independently on stdout and
  stderr before merging them. DONE and stderr summary can arrive in either order.
- SPLIT_TIMING and SPEC_DEPTH come **after** the request summary on stderr. The
  driver drains through SPEC_DEPTH before sending the next request, even if the
  summary or depth arrived before stdout DONE. Split timings are cumulative
  process averages; they are retained as such, never labeled per-request deltas.

## Independent review findings

`STRATA_VERIFY_PROFILE` changes execution in `src/core/verify.cpp`: it disables
several fused/overlapped fast paths (branch, GDN conv/AB, shared fork, wait/copy
and resident combine). Its operator intervals identify costs in that diagnostic
path. Compare the matched clean and timing arms before attributing those costs
to the production critical path. Device totals can overlap host work; neither
their sum nor sampled utilization alone is request wall time.

`STRATA_COMMIT_TIMING` is deliberately excluded. `Verifier::commit` uses a
function-static CUDA event pair shared across physical devices. It needs a
per-instance/device ownership fix before its numbers can establish PP4 commit
cost. The host commit/emit interval and split cumulative counters remain useful.

Accepted/tested by depth is conditional survival: a deeper draft is tested only
after the preceding prefix accepts. It is not an independent acceptance
probability. The standard SPEC_DEPTH line prints only five depths; DFlash2's
additional seven-depth report is retained in raw diagnostics. Use the actual
DECODE_TIMING window count instead of inferring windows from generated minus
accepted: terminal boundaries and speculative accounting can differ.

The Qwen4 DFlash2 donor's block-input taps are the **mixed tensor after HC group
0 read** at blocks 20, 24, 28, 32 and 36, including the stream normalization/mix
already done there. Neither residual-stream averaging nor an additional
normalization is equivalent. Requested checkpoint IDs 19/23/27/31/35 map to
those block inputs once; metadata conversion must not shift them a second time.
The CPU tap-plan test establishes mapping, not device tensor parity.

Cold replay has no reused prefix. A drafter sink that resets all tap tags each
request can lack restored context on hot sessions, so cold acceptance does not
qualify cache reuse. DFlash2 quantization, abliterated-target compatibility,
window policy and tap transfer costs require direct Qwen4 device measurements.

An independent early architectural screen is the existing explicit MTP PW2
path on actual Qwen4 inputs. Historical Qwen3.8 PW2 gains and serial-DFlash2
losses describe mechanisms, not Qwen4 speed. This driver intentionally admits
PW0 only: PW2 needs parity-owner profiling and its promotion/rollback accounting
before window stages can be interpreted as a serial verifier budget.

## CPU validation

```sh
python3 -m unittest discover -s bench/qwen4_decode -p 'test_profile_native.py' -v
python3 -m unittest discover -s bench/qwen4_frontier -p 'test_native_streams.py' -v
```

These tests cover delayed stderr depth, summary/depth before DONE, missing
barriers, post-DONE errors, actual token caps, natural stop, corpus hashes and GPU
operator parsing. They do not execute or qualify a GPU workload.
