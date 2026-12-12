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

### PP4 exact sidecar admission (research only)

`STRATA_Q5_DOWN_EXACT` and `STRATA_TAIL56_EXACT` are independent 0/1 switches, default off. Run matched off/off, Down-only, tail-only and both arms; do not infer combined speed from component measurements. Keep the **T1 oracle on unmodified R7 native**, not a sidecar or forced trajectory. Keep exact prefill and cache6 unchanged, with separate cache identities per arm.

For live draft use HEAD_TP4. The only exception is forced replay in native serve: disable HEAD_TP4, COST_BY_WIDTH and R6_PRIOR, unset RECORD and set `STRATA_DFLASH2_REPLAY` to a readable, nonempty file of complete 52-byte records. Match the recorded width (prefer fixed 2–8); T1 cannot consume a proposal. Keys must match at each ask. This is not a live profiler arm. All four original owner masks, GPU3 draft, geometry, dispatch and immutable residency checks still apply.

Check `EXACT_PP4_ACTIVE down=1 tail=1 mode=head4` (or `mode=forced-replay`) and both sets of markers below. On GPU3, combined startup leaves max(configured later reserve, 2048 MiB) + 512 MiB after **both** packs. Post-capture reserve failures (`EXACT_RESERVE_REJECT`) require restart even if that width is now cached.

### Exact Q5_K Down sidecars (PP4 research)

Use the same candidate ELF and matched native settings, toggling only `STRATA_Q5_DOWN_EXACT=0` (original R6/R7 DIRECT512 control, default) vs `1`. Require native single-stream serve, original 10/20/30 split, `STRATA_Q4_MICROPIPE=4`, spec8, draft mode as above, explicit `--pipeline-windows 0` and all three DIRECT512 flags above. No loans, adaptation, batch or unrelated sidecars. Keep cache6 and separate prefixes (enabled identity `q5k-down-exact-direct512-v1`). Compare T1, accepted prefixes, rollback/STOP, warm continuation, 350K, task quality, yield and native timings before promotion.

Require four original direct512 masks (`0x3ff << (10*device)` in 64 bits), four `DOWN5_EXACT_READY` lines and `DOWN5_EXACT_ACTIVE`. Down alone preserves original GU, prefill and L32–39. Each L0–31 owner expands resident codes to raw bytes after draft placement, retaining one half2 per block and one scale/min word per group pair. Two logical R6 lanes per physical lane keep local Q8 slice sums and both FP accumulators, then add locally for XOR16 before XOR8/4/2/1. This includes T1. Sidecars require 2760/2760/2760/552 MiB plus pointers and status. Startup floor is max(configured reserve,768 MiB)+512 MiB; post-capture floor excludes the 512 MiB. `DOWN5_EXACT_REJECT` reports insufficient preallocation capacity. Never reduce reserves to force admission.

On amude from `~/strata-rd/pp8-sidecars`, build `qwen4_head_ep4_cost_probe` with tests and HEAD_EP4_COMPONENTS enabled. Run only the zero-cycle check outside an exclusive GPU reservation:

```bash
export PROBE=probe/qwen4_head_ep4_cost_probe
ROCR_VISIBLE_DEVICES='' bash source/bench/qwen4_decode/downexact_fixtures.sh 0 {0..31} >cpu-all.jsonl
ROCR_VISIBLE_DEVICES=0 bash source/bench/qwen4_decode/downexact_fixtures.sh 2 0 8 31 >smoke.jsonl
ROCR_VISIBLE_DEVICES=0 bash source/bench/qwen4_decode/downexact_fixtures.sh 32 {0..31} >timing.jsonl
```

Zero cycles verifies host code and metadata roundtrip and parses captures only. With cycles, require 32 `downexact_pack` GPU-vs-host byte matches and 256 `downexact` rows with `exact` and `slot_guards` true. Tests include invalid pack slots, invalid route IDs, out-of-range and in-range wrong slots, untouched poisoned output and recovery. Each frame compares the actual guarded runtime candidate to original DIRECT512 on hidden Q8, route output and captured combine. `r6_full_us` and `exact_full_us` time quantize through combine in ABBA after three warm cycles, not packing or capture. T8 monolithic is a component stress test, not the MICRO4 schedule.

### R7 tail56 candidate (gfx906, off by default)

`STRATA_TAIL56_EXACT=1` requires all three original DIRECT512 controls, explicit
`--pipeline-windows 0`, the draft mode above and the immutable MICRO4 spec8 serve path.
Only owner 3 layers 32–39 at local T1–4 change. Keep prefill and the original
bank. Require `TAIL56_EXACT_READY` and `TAIL56_EXACT_ACTIVE`. Tail alone uses
the larger of 2048 MiB and the configured reserve, plus 256 MiB at startup.

From `~/strata-rd/pp8-sidecars/source` on amude, with the component target built:

```bash
PROBE=../probe/qwen4_head_ep4_cost_probe bash bench/qwen4_decode/tailexact_fixtures.sh 0 {32..39}
```

Zero cycles reads the real GGUF and captures on CPU only. After separate GPU
admission, expose a single lab card as logical device 0 and replace `0` with
`32` to test device packing, graph replay against DIRECT512 (hidden Q8, parts,
combine and capture), guards, invalid IDs, out-of-range and permuted slots,
and recovery. `r7_full_us` and `exact_full_us` time quantize through combine
in ABBA order after three warm cycles, not routing or the entire PP stage.
Compare paired local T2 first, then T1/3/4. These checks do not replace native
model replay, warm AgentOps or post-capture memory measurements.

### Swift14 original Q4_K GU slice reuse (research)

Build `qwen4_head_ep4_cost_probe` with `STRATA_QWEN4_HEAD_EP4_COMPONENTS=ON`.
`qwen4_head_ep4_cost_probe --gu-slice TRUNK.gguf frame1.bin,frame2.bin CYCLES MODE`
requires captured T2 frames for one Q4_K GU/Q5_K Down layer (L8–31).
Zero cycles checks the host Down5 oracle and frame metadata only. Positive
cycles (1–100) require an exclusive gfx906 lab. Require successful exit,
`gpu_exact` pack and `exact` + `slot_guards` for every `gu_slice` record.
The checks compare hidden Q8 bytes, expert partials and final combine, then
poison invalid routes (IDs, slot range and permutation) and verify recovery.

Use `r12_full_us` vs `trial_full_us` as primary: matched captured ABBA from
quantization through combine with identical packed Down5. `r12_gu_us` vs
`trial_gu_us` isolates GU/HQ; `native_full_us` vs `trial_vs_native_full_us`
is a separate ABBA with original Q5_K Down as reference. None measures PP4.

`STRATA_Q4_GU_SLICE=0` or unset keeps DIRECT512. Modes 1/2 use two passes
of two gate/up pairs per logical warp; 3/4 use one pass of four. Even modes
prefetch the next K fragment. All use 256 threads, grid (16,16) at local T2,
original GGUF weights, unchanged Down5 sidecar and no extra resident storage.
Check `GU_SLICE=N dev=D layer=L T2 Q4_K down5=1 extra_bytes=0` across L8–31.
Non-T2 groups, IQ4_XS and the Q5_K tail stay on the original path. Compare
clean native 0/B/B/0 on the same ELF with Swift13 router and HC flags held
fixed; check the actual ordered width schedule and output IDs before timing.

### Swift14 GU extension: L0–7 IQ4_XS and L32–39 Q5_K

`--gu-slice` now selects the format of the captured layer, including the two
edges. Use the original capture trunk for strict stored-output equality first.
`--gu-slice-native` takes the same arguments but runs DIRECT512 on the supplied
weights as the output oracle. This is for the Swift trunk with the older frame
inputs, route IDs, combine weights and shared result held fixed; **not** a
Swift trajectory or a claim that the old output matches. The `reference` field
is `capture` or `native`. Both paths compare exact HQ, parts and combine,
validate uploaded sidecars, poison rejected writes and check recovery. Zero
cycles checks the host pack, T2 frame metadata and edge integer terms only.

The independent `STRATA_IQ4_GU_SLICE` and `STRATA_Q5_GU_SLICE` controls
apply only to their respective local T2 sidecar paths. Off/unset is stock.
On the edges 1/2 use two passes of two pairs, 3/4 one pass of four. Even
modes use lane-zero DPP **not** prefetch. `STRATA_Q4_GU_SLICE` still uses
the original mode table above. No substitution in Down or HQ quantization.

On the prepared `amude:~/strata-rd/swift14-tail` lab, `sha256sum -c pins.sha256`
checks the binaries and helpers. After exclusive GPU admission only:

```bash
# Arguments: reference, cycles, IQ modes, Q4 modes, Q5 modes. '-' skips a band.
bash bench.bash original 8 4 3 4 > capture40.jsonl
bash bench.bash swift 8 4 3 4 > swift40.jsonl
bash bench.bash swift 20 321 - 321 > other-edges.jsonl
```

Each full pass covers 80 frames, two per layer. Gate `gpu_exact`,
`invalid_slots`, `exact`, `slot_guards` and successful exit before comparing
`r12_full_us` and `trial_full_us` by format. `screen.py NAME ARMS SHA256`
uses comma-separated three-digit arms in IQ/Q4/Q5 order. For example,
`030,430,430,030` prices IQ mode 4 against Q4-only mode 3; `030,034,034,030`
prices Q5 instead. The clean route retains the R13 HC/router flags, separate
output/prefix comparison and adaptive counter report. Confirm ordered widths
independently before attributing a small timing difference to the kernel.
