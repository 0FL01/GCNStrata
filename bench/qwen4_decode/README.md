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

## Head EP4 QSA experiments

Build the existing `STRATA_QWEN4_HEAD_EP4_RUNTIME` targets for `q4_lite` / gfx906.
`qsa_batch_score_probe 5` compares the capacity grid to fixed groups of eight
queries with 64 or 256 CTAs per group. It checks every output/guard word on
captured growth/restoration and at the full synthetic 350K score extent. This
is not an actual-model context or throughput check. In the runtime,
`STRATA_Q4_EP4_QSA_BATCH8=1` opts into the 256-CTA arm for widths above eight;
compare against `0` in a fresh process with identical weights, HC, transport
and fixture. Compare the full40 bulk replay logits and state fingerprints
across scorer arms. The reset/T512 fixture never reaches sparse selection;
use the component probe for score parity and a longer real prefix for actual
sparse-selection qualification.

`qwen4_head_ep4_runtime_probe [--hc-check] [--qsa4] --plan-original-r2 ...`
prints a host-only memory plan. Switch to `--check-original-r2` for the
accepted-prefix, keep0/abort, late-verdict and prompt-replay gates. In QSA4 each
rank owns four contiguous query/gate heads and the corresponding Q8_0 output
columns. Ranks 0/1 each store KV0, ranks 2/3 each store KV1; all ranks run the
same indexer. The existing mixer exchange has four contributors rather than
two, with no extra phase. The new output reduction order means QSA4 is compared
against its own T1/logits/state, not QSA2 fingerprints. QSA4 session save and
restore are explicitly unsupported.

Before full40 QSA4, run `qsa_g4_attn_parity [device_ordinal]` on gfx906.
It compares both local G4 halves with the scalar G8 merge on the same INT8
KV and also checks G8 v2 against that reference. It checks every output word,
finite outputs, outer canaries and per-row scratch padding, from the 64/65-cell
boundary through the 1024-cell merge-block boundary and 2051 selected cells,
including mixed and masked rows at T512. T512 full40 RESET alone only checks
repeatability; it cannot detect a consistently wrong attention merge stride.

For an ownership-only timing pair, pin `STRATA_Q4_EP4_QSA_BATCH8=0`, use the
same HC/transport and input on both arms, then run
`qwen4_head_ep4_runtime_cost_probe --original-one-block [--hc-check] [--qsa4] ...`
in separate matched blocks. That probe times T1/T2/T3/T8 after a 32-token
prefix. It does not measure filled-350K execution, cache reuse, or AgentOps.
