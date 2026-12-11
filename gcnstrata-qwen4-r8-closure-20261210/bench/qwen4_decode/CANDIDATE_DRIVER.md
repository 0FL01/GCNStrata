# Candidate native driver

`candidate_driver.py` extends the existing native diagnostic reader without
changing the initial `profile_native.py` packet. It supports explicit verifier
capacity 1..8, PW0/PW2, MTP/DFlash2/no drafter, and bounded actual MoE captures.
Context350000, INT8 KV, 10240 resident expert slots and PP4 remain INFO gates.
Prompt-cache0 and adapt-every0 remain required; state and STOP qualification are
separate work. This program never acquires the GPU lease or changes production.

## Distinct identities

`--config`/`--config-sha256` pin the actual candidate runtime profile. The frozen
AgentOps corpus keeps its original `config_sha256` from rendering, checked
against `--render-config-sha256`. These hashes may differ. The driver never
edits or relabels the corpus to match a candidate. Its source, corpus, ELF,
runtime image, reader and resolved command/environment are retained privately.

The caller also supplies `--expected-spec`, `--expected-pipeline-windows` and
`--expected-drafter {mtp,dflash2,none}`. These must match the runtime args/env;
resolved INFO must match spec. PW2 additionally requires the native startup
message confirming two verifiers on each of four stages before the first GEN.
DFlash2 requires no MTP and PW0. `STRATA_DFLASH2_QWEN_PROFILE=native|mixed` in the
immutable runtime config is admitted as a precision selection, not an observer.

Each invocation runs one process/arm: `--mode clean`, `timing`, `verify` or
`capture`. Clean has no added observer. Timing uses DECODE_TIMING/SPLIT_TIMING/
SPEC_DEPTH and the ordered post-summary depth barrier. Verify adds the known
fast-path perturbation; it is rejected for PW2 because the existing stage
report does not include both parity owners. PW2 timing keeps the cumulative
primary-parity scope explicit. All rates use actual emitted tokens and DONE
durations, never requested caps or requested verifier widths.

Inside the admitted lease, a DFlash2 first screen has this shape:

```sh
python3 "$SOURCE/bench/qwen4_decode/candidate_driver.py" \
  --binary "$ELF" --elf-sha256 "$ELF_SHA256" --source-commit "$SOURCE_COMMIT" \
  --config "$CANDIDATE_CONFIG" --config-sha256 "$CANDIDATE_CONFIG_SHA256" \
  --corpus "$CORPUS" --corpus-sha256 "$CORPUS_SHA256" \
  --render-config-sha256 "$ORIGINAL_RENDER_CONFIG_SHA256" \
  --expected-spec 8 --expected-pipeline-windows 0 --expected-drafter dflash2 \
  --mode timing --screen-cap 128 \
  --mount "$TARGET_MODEL_DIRECTORY" --mount "$DRAFTER_DIRECTORY" --out "$FRESH_OUT"
```

## Actual MoE capture

Use the candidate built with the capture hook and instance discriminator. Change
the mode to `capture` and pass bounded controls such as:

```sh
--mode capture \
--env STRATA_Q4_VERIFY_CAPTURE_T=4 \
--env STRATA_Q4_VERIFY_CAPTURE_LAYERS=0,3,20,23,32,39 \
--env STRATA_Q4_VERIFY_CAPTURE_SKIP=0 \
--env STRATA_Q4_VERIFY_CAPTURE_WINDOWS=16
```

Only those capture controls plus `STRATA_Q4_VERIFY_CAPTURE_EVERY` are accepted
through `--env`. Capacity and capture width are separate: actual T is read from
each binary frame and must equal the filter when nonzero. A request for T8 that
only executes T1 produces no accepted capture result. Every requested layer
must appear. `--index` uses zero-based corpus rows; omitting it keeps all rows.
`--screen-cap` truncates the frozen actual-generated cap, not the HTTP4096
budget. The original rendered corpus is retained unchanged.

The driver creates exactly one writable host evidence bind, a fresh private
`capture/` directory. The capture destination is fixed inside the container.
After all requests have drained, it verifies the live container's owner labels,
image, executable mount and sole writable bind. The bounded exporter transfers
only matching regular singly-linked capture files to the host uid/gid, after
checking the entire set; it rejects symlinks, extra entries and oversized files.
No recursive ownership change is used. The existing owned-container close and
outer production recovery remain responsible for lifecycle cleanup.

`capture-index.private.json` binds each validated frame to its ordered native
request marker, request SHA and corpus index. It records actual T, placement
models and frame SHA-256. Captured speculative rows include rejected proposals;
the owner window/instance is not a committed-token counter. Capture and verifier
profiling are diagnostic measurements, never clean decode results.

For a minimal packet retain these files with their repository-relative paths:

- `bench/qwen4_decode/candidate_driver.py`, `profile_native.py`,
  `capture_export.py`, and `capture.py` for capture mode.
- `bench/results/2026-12-08-qwen4-prefill-frontier/qualify.py`.

The driver records all reader/exporter hashes. CPU admission/export tests run
with `python3 -m unittest discover -s bench/qwen4_decode -p 'test_candidate_driver.py' -v`.
They do not start a GPU process. Output equality, committed owner state, STOP,
hot cache behavior, live TTCR and exact HTTP replay remain separate gates.

## DFlash2 block-input tap fixture

Use `--mode taps --index N --screen-cap 128` with a Qwen4 candidate containing
the block-input tap port and bounded strided dump fix. This mode accepts one
cold request, at most8192 prompt tokens, cap16..128 and PW0. It can use the
MTP, DFlash2 or no-drafter target path. Its measured times include synchronous
feature dumps and are diagnostic only.

The only writable bind is the fresh evidence `capture/` directory. The fixed
file is `dflash2-taps.bin`, bounded at384MiB by export admission. Container
ownership, exact image/ELF mount and the one fixed dump environment binding
are verified before the writer transfers the file to the host uid/gid.
The existing output records retain every emitted token ID.

After the native request completes, `dflash2_tap_fixture.py` pairs the frozen
prompt IDs with the exact emitted IDs. It validates width2048, five tap slots,
finite values and complete per-position coverage. Missing owners or interior
gaps fail; features are never filled with zeros. The final emitted anchor may
have no target features yet, so only a short entirely uncaptured tail is
trimmed. Identical repeated records are counted, differing repeats fail.

The resulting `fixture/agentops.ids.bin`, `.taps.f32` and `.start` are consumed
by `dflash2_qwen_bench` and `tools/dflash2_qwen_reference.py`. The fixture receipt
binds the dump, IDs, features and prompt boundary with SHA256. Add
`dflash2_tap_fixture.py` to a minimal runtime packet; conversion requires NumPy.
Generate the CPU oracle in a separate serialized job after GPU capture, so its
matrix and disk work cannot contaminate clean decode timing.
