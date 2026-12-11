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

## Optional DFlash live context carry

`STRATA_DFLASH2_TAP_CACHE=1` carries the complete committed suffix of the
Qwen4 drafter's five target features in the existing pinned ring. It is off by
default and requires native DFlash2 single-stream serve, a nonzero prompt cache
and `--conversation-cache-mib 0`. Target acceptance and prefix matching are
unchanged. No tap snapshots, additional feature buffers or checkpoint payloads
are allocated.

The runtime publishes a processed-end stamp only after every owner's accepted
row copies and tags have completed. A subsequent exact live-prefix continuation
may retain at most 2048 complete rows, clipped to that request's needed context.
Every other tag is invalidated, including rejected proposals, the last emitted
but unprocessed output and stale modulo-ring slots. A checkpoint mount, edited
branch, LOAD, nonfinite result or cancelled prefill takes the ordinary fresh
suffix fallback. A decode STOP may retain only its actual committed boundary.

The existing DFlash request log adds `tap_cache` with source, actual resume,
carried rows, initial complete context, initial encoding time, tag-update time
and the published live end. The final owner drain remains inside native decode
time when carry is enabled. More context can improve proposal acceptance but
adds encoding and per-ask work: qualify matched warm native requests and live
AgentOps TTCR before enabling it in production. The host
`dflash_tap_cache_test` checks the actual ownership/tag helpers against append,
edits, checkpoint fallback, STOP, missing taps, wrap and the 2048-row bound; it
does not establish hardware quality or performance.

## Exact short QSA selection (gfx906)

`STRATA_Q4_TOPK_SHORT=1` opts in for uncounted windows of up to eight
queries above the normal register capacity. The original, counted and FIT17
selectors keep their precedence. Inside the captured graph each live row of
2052–4096 cells uses one key per lane, up to 16384 uses four; smaller dense
rows emit all IDs and longer rows use the ordinary wide path. No host length
estimate is baked into the graph. The radix scan can stop when a bucket fits
exactly or weighs at most four cells: only the last block can be partial.
Tests `qsa_topk_gfx906_short_graph` and `qsa_topk_gfx906_short_rows` cover
capture/restore, boundaries and stable ties against the reference selector.
The latter reports operator timings, not application throughput.

## Optional four-owner DFlash2 vocabulary head

`STRATA_DFLASH2_QWEN_HEAD_TP4=1` in the engine config's `env` enables the
synchronous Qwen4 packed FAST1 Q8 draft head only. Unset or `0` is OFF.
Requires native MICRO4, spec8, resident 10/10/10/10 layers in GPU order
0..3, GPU3 drafter, PW0, single stream, owned prefill scratch and no replay.
The ordinary verifier, target head, selector, taps and checkpoints are unchanged.
The one-window fanout and gather run outside graph capture. The existing
synchronous ask returns only after all four private streams finish. A failed
submission poisons this split, drains all streams and exits via the existing
ask error path; no partial proposal or silent retry on a different head.

Before READY look for `DFlash2 HEAD4 active` on stderr. Slabs are admitted
**after** cache, verifier and prompt-path allocation. Each helper needs
135,972,280 bytes in addition to the required free floor on every owner:
max(configured reserve, 768 MiB) + 512 MiB for lazy allocations. GPU3 retains
its full packed head. The floor is a safeguard, not evidence of peak usage.
Use [the native benchmark](PROFILE_NATIVE.md) with separate private config
copies varying only this switch, matching captures and the same executable.
Keep cache6/16384/0 and check resident count, prefill cap, observed peaks,
actual warm reuse and correct task completion. Roll back by removing the flag
and restarting with the known-good config/ELF pair.

## PP4 narrow projections (gfx906)

- `STRATA_Q4_INDEX512=1` specializes contiguous BF16 2048→512 columns at T1–4. The final reduction joins the eight live logical-warp sums per output without materializing the other 24 zeros. The original FMAs and XOR order are retained.
- `STRATA_IQ4_DIRECT512=1`, `STRATA_Q4_DIRECT512=1`, `STRATA_Q5_DIRECT512=1` independently select the 0–7, 8–31 and 32–39 original expert layouts. Fully resident, local PW0 only, no batch or EP. Do not mix with `STRATA_Q4_KQUANT_REUSE=1`. Each 32-neuron tile publishes hidden Q8 directly, followed by output-parallel Down in original route slots. Check four `direct512` startup masks before interpreting a timing. Test `qwen4_head_ep4_cost_probe --direct512 GGUF CAPTURE_CSV 32` on actual mixed inputs; require hidden, per-entry Down and combined parity. Use a matched native arm to price the whole runtime.

### R6 PP4 W5A8 Down screen (research only)

Use the same candidate ELF with an isolated R6 config per arm; change only
`STRATA_Q5_DOWN_W5=1` in the engine environment (control: unset or `0`).
Use original native 10/20/30 PP4, all three DIRECT512 flags set to `1`,
MICRO4 spec8, draft HEAD_TP4, explicit `--pipeline-windows 0`, no loans,
adaptation or batch. No GU sidecar. Retain the original prefill bank and
cache6 policy. Check each arm's own T1/prefix, rollback/STOP, warm reuse,
350K, task quality, yield and timing; do not share prefixes across arms.
Disk session identity includes `q5k-down-w5a8-g32-half2-qsum16-v1` only
when enabled.

Require four exact DIRECT512 masks (`0x3ffULL << (10*device)`), four
`DOWN5_READY` lines and `DOWN5_ACTIVE`. After draft placement, each owner
packs directly from resident Q5_K slots. Banks cost 1920/1920/1920/384 MiB
plus one pointer per expert and a status word. CUDA free memory must cover
this and `max(configured reserve,768 MiB)+512 MiB` at startup. Check actual
free-after and first-capture reserve; no fallback. Host slot permutations
are checked before graph replay and device GU pointers against pack sources
on each route. Only verifier routed Down layers 0–31 including T1 change.
Each G32 has 20 B signed codes plus half2 `(a,b)`; 16 lanes reduce one row
using `d*(a*dot(code-16,q)+b*sum(q))`, with the actual quantized Q8 sum.
