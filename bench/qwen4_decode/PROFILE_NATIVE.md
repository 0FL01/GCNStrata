# Native Qwen4 benchmark

`profile_native.py` is the maintained full-model native diagnostic entry point.
It consumes actual rendered token IDs and reports native request accounting;
[the permanent AgentOps harness](../../tools/agentops/README.md) measures live
task correctness and TTCR separately. The profiler does not deploy, build,
render requests or acquire hardware ownership.

## Invocation

After obtaining exclusive use through the installed operational mechanism,
resolve the actual immutable inputs and run:

```sh
python3 bench/qwen4_decode/profile_native.py \
  --binary "$ELF" --elf-sha256 "$ELF_SHA256" --source-commit "$SOURCE_COMMIT" \
  --config "$CONFIG" --config-sha256 "$CONFIG_SHA256" \
  --corpus "$CORPUS" --corpus-sha256 "$CORPUS_SHA256" \
  --image "$GPU_IMAGE_DIGEST" \
  --mount "$DERIVED_MODEL_DIRECTORY" --mount "$ORIGINAL_MODEL_DIRECTORY" \
  --mount "$DFLASH_DIRECTORY" \
  --cache-semantics warm --out "$FRESH_OUTPUT_DIRECTORY"
```

Config paths are used unchanged. Each `--mount` binds the same absolute host
path read-only inside the container; include every directory needed by the
pack, trunk, original PLE GGUF and mixed DFlash weight siblings. The checked
amude e12 and Phase configurations use absolute host paths, so they need no
path rewriting. The caller owns stop/recovery and the existing shared GPU lock. The profiler
creates a unique container name; an installed wrapper may set `QWEN4_LAB_NAME`
to choose its own name. That optional name is not a lease. Container cleanup
checks an independent owner token; all
model/executable binds are read-only. Source commit, ELF, config, corpus and
image identity are recorded with every output. Inputs and native logs are
private; publish only reviewed summaries.

The preserved e12 and Phase configs include `--vision` for their historical
executables. Keep those exact pairs for their existing references. A new text-only executable
from cleanup main needs a separate config without the retired option and a
matching own-runtime corpus; do not edit the deployed reference in place.

## Warm input contract

Warm is the default. It requires the actual cache policy:
`--prompt-cache 6 --prompt-cache-every 16384 --conversation-cache-mib 0`,
root2048 (omitted or explicit), static PP4/PW0, adaptive DFlash2 and MICRO4.
INFO must resolve 350000 context, INT8 KV, 10240 resident experts and four
prefill stages. No output cap or row-selection shortcut is allowed for warm
sequences because it changes the state seen by later turns.

The frozen corpus is a JSON object with:

- `schema: "qwen4-warm-decode-profile-corpus-v1"`,
  `initial_cache_state: "empty"`, and `capture_sha256`.
- Exact `source_commit`, `elf_sha256` and `config_sha256` for that own capture;
  greedy sampling, top_k1, top_p1, seed1234, min_p0 and no penalties.
- At least two ordered rows containing `ids`, `cap`, `request_sha256`,
  little-endian `token_ids_sha256`, and `expected_observation` with
  `engine_generated`, `finish`, `reused_tokens` and `fresh_tokens`.

Add `output_ids_sha256` only when the capture actually contains native output
IDs. Retokenizing HTTP response text does not reconstruct those IDs. The first
clean arm supplies the measured own-runtime output reference when a native
output hash was not captured.

The default arms are **clean, timing, clean**, each with the complete sequence
in a fresh process. The first request is cold; later requests must reproduce
actual nonzero prefix reuse. Cold seed and warm continuation aggregates remain
separate. A changed arithmetic profile requires its own live capture; old
MMQ output identity is not a quality requirement.

## Diagnostics and limits

`--mode clean --mode phase --mode clean` enables the existing phase observer
only in the middle process, when the executable includes that support. It
records HC, mixer, routed expert, router, shared and head intervals for complete
sampled windows. The instrumented build requires `STRATA_QWEN4_PHASE_TRACE=ON`.
The phase arm sets `STRATA_Q4_PHASE_TRACE_WARM_ONLY=1`: actual request boundaries
keep prompt work outside the decode census. Cold decode remains counted.

Research observer V7 retains the first 20 eligible parents each at T2, T3,
T4, T6 and T8 (65,536 records per PP owner). T1/5/7 are census only. It
checks actual per-request coverage up to the cap, reports absent widths only
in the census and marks sparse populations `below_minimum` rather than
requiring 16 T3 samples. V4–6 retain their T2/T3 coverage gates.
`T` and `pos` describe the parent. `row` is the zero-based start within it;
`n` is the local width (2 for wide groups). Group-entry marker 6 carries
`row` in its layer field. Head and stage boundaries are parent-wide. Each
owner/group covers ten layers, with 8*n route IDs per layer. Phase sums
across groups or owners are work envelopes, **not** elapsed critical time.

`links` uses calibrated host-clock bounds. Critical gap is consumer wait-end
minus max(consumer group entry, upstream publish-end); the raw publish gap
also includes a busy consumer. Both are signed: the flag may precede the
producer's trailing marker. Layer envelope intersections are pairwise, not
additive or proof of simultaneous computation. Pick-to-next-entry gaps are
reported only for contiguous sampled parents of the same request. The
observer can change timing and adaptive choices; do not infer model gains.

Observer V6 partitions each QSA mixer into input quantization, key/value
projection and normalization, state append, query projection and norm/RoPE,
indexer query projection and norm/RoPE, score/top-k selection, KV resolution,
attention, output gating, output quantization and output projection. These
intervals sum to the existing mixer envelope and are not extra work to add to
the layer total. This detail uses the admitted single-stream batched native
norm/RoPE path; a phase run rejects a per-row fallback rather than assigning
its interleaved operations to misleading boundaries. Normal runs retain their
existing dispatch. The reader also accepts complete V4/V5 traces at their
original detail level. All operator intervals include diagnostic marker cost;
the clean brackets remain the throughput evidence.

Native `DONE` durations and emitted token counts determine pooled throughput.
With `STRATA_DFLASH2_TAP_CACHE=1`, the request-wide decode timer includes the
final accepted-row commit drain before live tap ownership is published. With
the flag absent or `0`, that drain remains after `decode_ms`. Native request
wall time includes it in both cases; `decode_timer_scope` records the effective
config's boundary. The width census covers verifier plus commit/emit,
excluding the initial window and drafter. Process-cumulative split counters
are differenced with their printed rounding uncertainty. Neither phase sums
nor native timings establish HTTP TTCR.

Only the diagnostic process receives observer variables. `VERIFY_PROFILE` is
incompatible with MICRO and is refused; the cross-device commit timer is also
excluded. The two clean arms retain drift evidence. Matched profiling arms
check their own outputs, finish and prefix accounting without imposing a
historical kernel reduction order on future arithmetic.

## GPU runtime timeline

`--mode clean --mode hc-capture --mode clean --hc-capture-width 2` collects the existing bounded HC
frames for layers 0/3/20/39 in the middle process, after four observed windows
at the selected width. Repeat separately with width 3. Capturing all widths is
invalid with split MICRO windows. It verifies the frame format and selected actual-width coverage, hashes the
private captures, and retains the same output/prefix checks. These are actual
verifier widths, not prefixes of a wider fixture. Copies and exports perturb
timing; this arm supplies inputs for component experiments, not speed claims.

Experimental `--mode clean --mode rocprof --mode clean` requests the available ROCProfiler v3
dispatch and memory-copy timeline in the middle process. The pinned
image must provide `/opt/rocm/bin/rocprofv3`; the profiler makes no installation
or driver changes. Only that arm receives a writable private trace directory.
It requires actual kernel records and hashes the raw CSV files. The same full
warm sequence, output/prefix checks and clean bracketing apply. Tracing overhead
and changed adaptive widths make these timelines diagnostic; do not report
their intervals as clean throughput or claim uncollected hardware counters.
Both runtime-trace and kernel/memory-only trials on the current four-GPU PP4
baseline timed out in handoff. No complete decode timeline was obtained; this
mode is not a supported observer for that runtime.

## Explicit cold diagnostics

`--cache-semantics cold` requires explicit cache0, adapt-every0 and PW0 and
sends ckpt0. This is a separate diagnostic condition and is never an acceptable
ordinary serving configuration. The corpus contains rows with `ids`, `cap` and
`request_sha256`; supplied input hashes are verified. A captured
`expected_observation.engine_generated` sets the frozen native cap.
`--screen-cap` and `--index` are available only for this explicit cold scope.

## Host verification

The retained tests exercise actual orchestration through host process doubles,
stdout/stderr framing, failure after DONE, STOP, all-owner state accounting,
full original caps, preserved child controls, warm-prefix counters, actual-width
census, cumulative rounding and clean bracketing. The extracted
`native_protocol.py` is the same tested process/protocol implementation, without
the old campaign and qualification CLI. These tests are CPU evidence; completed
hardware gates for an unchanged runtime need not be repeated for documentation
or tooling cleanup.

### Private V7 matched-width measurement

The trace build alone accepts `STRATA_Q4_WIDTH_DIAGNOSTIC=record` or `match`.
Use only with the offline pinned greedy corpus. Record the **actual** clean
schedule first; histogram counts from an older run cannot reconstruct it.
Each request writes up to 8192 private records under `/q4-width-out` after
decode. Match mounts the clean directory read-only at `/q4-width-in`. These
files contain pending token IDs; do not print, publish or commit them.

Match still asks the real drafter, computes margins and calls the adaptive
selector. Only its prefix length is replaced, after checking the next position,
pending anchor, available B and returned step count. The actual verifier input
is checked again. Missing, extra or malformed records fail the measurement.
No proposal or output is supplied by the schedule. Require identical ordered
records, output IDs, finish, fresh/reuse, acceptance, ask and depth counters
across record-clean, matched-phase and matched-clean. Phase overhead still
perturbs execution; the matched arms do not measure free adaptive selection.

### R8 exact banks and compact target (V8)

This research emitter is specific to R8 with both exact banks and compact
TP4 enabled, comparator disabled. The reader also accepts earlier versions.
For every sampled group it requires marker 80 (Down5, layers 0–31) or 81
(Tail56, layers 32–39) from the selected launcher. `exact_gu_hq` is fused;
the legacy hidden-quantize interval is just the adjacent marker gap. Exact
bank and GU/HQ fields are subsets, not additions to the partition.

For T2/4/6/8 GPU3 marks publication, local dot and local pick. Each helper
on GPUs 0–2 marks input, dot and pick after its PP stage. `compact_target`
relates these GPU intervals to host publication observation, owner sync,
helper drain and mapped-pick merge on CLOCK_MONOTONIC_RAW. The final pick
and subsequent gap use **host merge completion**, not GPU3 StageDone.
`head_input_to_host_merge_critical` starts at quantized input ready; it
includes overlapping local/helper work, host launch, waits and reduction.
Do not sum it with the shard spans. T3 retains the full local head. V8 still
requires the clean matched controls; it cannot measure uninstrumented cost.

For R9, call `require_qsa_rows` on **each** native log before accepting an
arm, including both clean controls. Require one post-launch G8 INT8 nq=2
report per GPU 0–3 with valid capacity and 64-cell chunk geometry. The flag
alone is not evidence of dispatch. Reports are emitted once per device and
cannot establish replay counts or assert row dispatch for other local widths.
All V8 schedule, exact-bank and compact-gather checks still apply.

R10 retains V8. Check `require_qsa_rows` and `require_r10` against every
arm, then call `analyze(..., warm=True, qsa_front=True)` for the phase arm.
The latter requires paired QKV and index markers **before** KV norm and state
append in every sampled even-width QSA group. The trace build admits the
same fused front as clean, including gate plus Q8; T3 uses the old partition.
Tile32 already writes the two-row input images: `qsa_input_ready_subset` and
the legacy routed input interval are seams, not standalone quantizer costs.
The log checks require four checkpoint banks and matching post-graph reserve
checks per request, four HC5 parity passes, full attention and FFN Tile32
reads and paired front captures on every owner at each used even width.
This verifies admission and dispatch, not independent checkpoint correctness.

### Swift23 cyclic V8 (private fixed-width diagnostic)

`swift23_bound.py` is installed as `bound.py` (acquire both leases) or
`bound-fd.py` (verify inherited leases 9 and 8) in the private lab. `--check`
is CPU-only. `OUT four22` requires R20 fixed01 for all three arms. It keeps
real greedy asks and validates output IDs and the entire ordered schedule;
there is no natural-width fallback. Compare clean arms to the matching R22
controls in `arms[*].delta_vs_r22`. PP times are request totals, not isolated
rolling checkpoint or PLE kernel timings. No claim about multi-chunk coverage
follows from the decode markers.

Read `service-delta.json` by physical `(layer,T,row,n)` and
`widths[T].groups` by `(visit,row)`. Visits run in pass-major, group-minor
order on each owner. `gpu=visit%4`, `slot` indexes the ten local layers,
`storage_row=10*gpu+slot` is **not** the physical layer ID. The checked
`include/strata/core/swift_cycle.hpp` cuts and owner masks determine the
mapping. Each sampled group must include all five ordered input taps at
20/24/28/32/36; first-pair early publishes are checked separately for
T4/6/8. This proves dispatch order, not a byte comparison of tap contents.

Timing bounds are milliseconds from one device's calibrated tick deltas.
Never align devices, infer link latency by subtracting timestamps, or add
owner durations to estimate wall time. `receive_envelope` spans the fused
RX kernel. `entry_to_first_cta`, `wait_to_first_acquire` and `payload_tail`
partition it at the earliest CTA entry and earliest completed acquire fence.
Other CTAs may still be spinning during the payload tail. `acquire_spread_subset`
and `longest_cta_wait_subset` overlap that envelope; these are not occupancy
or pure idle time. `publish` is sender-local. Visit 0 has no incoming edge,
visit 15 no outgoing edge. The first local gap includes setup. `predrain`
counts the early completions before join; cyclic `ready` includes drained
results. Use the clean bracket to assess perturbation: the phase arm adds
markers even outside the retained sample budget and timestamps each RX CTA.
