# Qwen4 decode diagnostics

`profile_native.py` runs the current cold, static-placement PP4/PW0 profile on
already-rendered AgentOps token IDs. It reuses `qualify.py`'s native protocol
reader, actual `DONE` accounting, INFO admission and owned-container cleanup.
It does not render requests, acquire a GPU lease, select production, measure
TTCR or replace the live AgentOps and exact HTTP replay promotion gates.

## Input and ownership contract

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
