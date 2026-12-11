# Qwen4 native diagnostics and arithmetic fixtures

Start with the [active goal](../../docs/goals/2026-12-09-qwen4-decode-frontier-gfx906.md).
This directory supports the gfx906 PP4 text runtime. Historical campaigns,
receipts and abandoned experiment drivers are in Git and the
[evidence catalog](../../docs/EVIDENCE.md).

## Maintained execution routes

- **Native benchmark:** [profile_native.py](profile_native.py), documented in
  [PROFILE_NATIVE.md](PROFILE_NATIVE.md). Warm cache6 is the default; source,
  executable, configuration and real rendered inputs are explicit.
- **Live task qualification and own replay:**
  [tools/agentops/harness.py](../../tools/agentops/harness.py). Use the unchanged
  tasks and oracles with matching task limits and sampling. Native timing does
  not establish task quality or TTCR.
- **Deployment:** the installed `~/strata/stratactl` on amude, with the selected
  `~/strata/compose.yaml`; see [operations](../../docs/OPERATIONS.md).
- **Prefix-cache regression:**
  [tools/qualification/prefix_cache.py](../../tools/qualification/prefix_cache.py)
  checks an actual serving process and frozen HTTP tool turns. It is not a
  second task harness.

There is no candidate-specific campaign or promotion controller in this tree.
The caller owns exclusive hardware use and restores production after a native
run. An environment variable or an idle GPU sample does not acquire a lock.

## Reusable fixtures

`native_protocol.py` contains the existing PP4 process reader, request
accounting, STOP/state checks and owned-container cleanup extracted from the
old prefill qualifier. It has no execution or deployment CLI.

`capture.py` reads actual MoE verifier frames, `hc_capture.py` reads
[HC frames](HC_CAPTURE.md), and `export_prefill_fixture.py` exports model-backed
inputs. Diagnostic copies and file writes perturb timing. Do not report their
wall time as clean decode performance. Private inputs stay outside Git.

Phase/Front32/Coeff16 pack and cache tests validate storage extents, finite
conversion, independent scalar oracles and transactional publication. See
[Coeff16](QWEN4_COEFF16_RUNTIME.md) and [Front32](QWEN4_FRONT32_RUNTIME.md).
EP4/GDN/QSA component sources remain reusable architecture work; they have not
proved an advantage over the selected PP4 runtime.

Run the retained Python host regressions with:

```sh
python3 -m unittest discover -s bench/qwen4_decode -p 'test_*.py'
```

C++ arithmetic and layout checks are registered in the root CMake build.
Host tests do not claim hardware qualification.

## Optional DFlash warm context cache

`STRATA_DFLASH2_TAP_CACHE=1` preserves the complete committed suffix of the
Qwen4 drafter's five target features with the existing prefix checkpoints and
live continuation. It is off by default and requires native DFlash2 single-stream
serve, a nonzero prompt cache and `--conversation-cache-mib 0`. The target still
uses exact proposal acceptance. This changes neither checkpoint matching nor
committed target state.

Each immutable snapshot holds at most 2048 rows (80 MiB at Qwen4 width 2048).
Cache6 plus the live tail holds at most 560 MiB of feature payload, with one
additional 80 MiB snapshot during replacement. Eviction releases its ownership;
the checkpoint payload pool does not retain these features. Session files store
only target state and load with the ordinary fresh-suffix fallback.

Snapshots are taken only after quiescent turn/root checkpoints and completed
decode commits. A periodic PP4 checkpoint assembled while earlier stages are
still running gets no feature snapshot; cancellation during prefill likewise
keeps any valid target continuation without copying an active tap ring. Missing
or incomplete features fall back to the original contiguous fresh suffix. The
unprocessed output token and speculative/edited suffix are never restored.

The existing DFlash request log adds `tap_cache` with source, actual resume,
restored rows, initial complete context, initial encoding time, snapshot/restore
CPU time and retained feature bytes. Live-tail snapshot work is included in
native decode time. More context can improve proposal acceptance but adds
encoding/copy cost: qualify on matched warm native requests and live AgentOps
TTCR before enabling it in production. No hardware gain is claimed by the host
`dflash_tap_cache_test`, which checks committed-prefix ownership, edits, STOP,
missing taps, modulo-ring wrap, bounds and eviction lifetime.
