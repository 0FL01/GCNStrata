# Phase + FP32 routing: one-operator ablation

Change only the 256-expert/top-8 router's softmax and weight selection on top of
plain Phase (`STRATA_Q4_W4A4=g16-g32pp`). Add **`STRATA_Q4_ROUTER_F32=1`**.
The candidate is `qwen4-phase-router-f32-ablation-v1`. BF16 router projection,
resident route planning, Phase expert banks, HC/HPA, dense Q8, original head,
PP4 placement, and adaptive DFlash2 are unchanged. The FP32 leaf runs in both
prefill and decode, uses original router weights, and adds no router weight
storage. The runtime keeps a distinct session fingerprint. It does not admit
image-original rebinding, HC DOT2, dense W4 or MTP as part of this combination.

## Why this operator

The [R12/050 receipt](receipts/20261210-r12-router-f32-component.json) measured
complete BF16 projection + selection + planning on four actual layers, not
selection in isolation. Re-reading the private native log reproduced the
receipt's SHA-256 (`665d56cb083685e0db313a0ab0bedb54f14b7581e5e082525bf6c4f2677f5d2e`)
and the mean timings below. The layer inputs are prefixes of actual T8 captures,
not narrow trajectories from Phase.

| Rows | Original router | FP32 router |
| --- | ---: | ---: |
| T1 | 35.964 µs | 20.376 µs |
| T2 | 37.929 µs | 22.153 µs |
| T3 | 39.834 µs | 24.114 µs |
| T8 | 56.122 µs | 39.757 µs |

All recorded widths T1–T8 improved. The component oracle covered 208,704 words,
including routing, with no top-8 ID changes on those inputs and maximum
weight difference `2.98023224e-8`. The old router is a cost control, not a
numerical oracle. These are not whole-engine gains, nor evidence of unchanged
quality on altered trajectories.

The [R13 qualified Phase](QWEN4_W4A4_PHASE_R13.md) passed 8/8 live tasks and
own replay. Its installed vision check later failed. The [R15 original-dense
profile](receipts/20261211-r15-original-dense-http-negative.json) combined Phase,
HC DOT2 and FP32 routing and passed only 7/8 live tasks; it cannot tell which
operator caused the failure. The [R13 dense composition](../../docs/receipts/20261210-r13-native-body-composition-agentops-negative.json)
also failed live quality. The router is the narrower measured change and does not
need another resident copy. The separate `ec76ae28` immutable modality profile
has its own pending admission. Do not mix it into either arm or transfer any
text, vision, numerical or resource verdict between profiles.

## Prepare and preflight a pinned pair

Use the reviewed gfx906 SDK and pinned GGML source in [AMD/HIP](../../docs/AMD_HIP.md).
Build a single new `strata` ELF from the committed, clean ablation source. Use
`STRATA_GEOMETRY=q4_lite`, `STRATA_HIP_GFX906=ON`,
`CMAKE_HIP_ARCHITECTURES=gfx906`, `STRATA_NATIVE_EXPERTS=ON`, and
`STRATA_GFX906_QWEN4_HC=ON`, with the same production-compatible toolchain and
other build options as the reviewed Qwen4 build. Freeze the source, compiler,
GGML SHA, CMake cache/build log, linked libraries, and ELF SHA in the build
receipt. Do not select or install this ELF.

`prepare_phase_router.py` takes the immutable private R13 plan at
`native-w4a4-phase-gates-96d59d2-r13-v1/qualification-phase.private.json`
(relative to the Qwen4 decode evidence root). Its SHA-256 is
`de7c4999181ea9a7425eb0c3e092a8bb1c666397f490a1ebf7bda2b146063a4d`.
The tool rehashes the original qualified Phase ELF and config at the paths in
the seed; it retains the exact config bytes for the control. **Both measured
arms use the same new ELF** to isolate the flag from source drift. The plan
copies the original image, fixtures, raw rendered corpus, DFlash artifacts,
and lock paths. The qualified R13 ELF is provenance only, not a measurement
arm; its qualification is not inherited by the new ELF even with the flag off.
Use a fresh private output directory on the authorized qualification host,
where the seed and readonly artifacts are available at their pinned paths.

```sh
python3 -B bench/qwen4_decode/prepare_phase_router.py \
  --r13-plan "$R13_PLAN" --binary "$NEW_STRATA_ELF" \
  --source-commit "$BUILD_SOURCE_COMMIT" --elf-sha256 "$BUILD_ELF_SHA256" \
  --out "$FRESH_PRIVATE_PACKET"
```

Bind `PLAN` and `PLAN_SHA256` from the command's output and use the exact same
values for every gate. Before submitting any job, perform the CPU-only
preflight below (no Docker or GPU). Repeat with `--mode decode`,
`--mode performance`, and `--mode capacity`, dropping `--gdn-full` for those
modes. Keep the tool tree pinned with the build/worker inputs.

```sh
python3 -B bench/qwen4_decode/qualify_spec.py \
  --plan "$PLAN" --plan-sha256 "$PLAN_SHA256" \
  --mode state --gdn-full --out "$UNUSED_PREFLIGHT_OUT" --check-only
```

## Future gated execution, not performed here

Only an authorized exclusive four-GPU campaign worker may run the same
commands without `--check-only`, with its validated inherited locks and a fresh
output directory per mode. Bind the actual selected release in the installed
lease separately; the experiment's Phase comparator is not an assertion of
what is serving. Keep current selection and recovery identity unchanged.

1. `state --gdn-full`: candidate actual T1 (no drafter) versus the candidate's
   adaptive spec and forced all-reject B8. Require exact own-target state/IDs at
   equal frontiers for all 30 GDN layers on four owners, hot append/remount,
   STOP and reset. The original Phase trajectory is **not** the state oracle.
2. `decode`: same-ELF resident plain Phase versus Phase/router, 28 actual frozen
   inputs and their 12,993-token total observed budget. Retain generated tokens,
   pooled native decode rates, draft and finish differences, and the
   equal-generated-count subset separately; it can still have different IDs
   and acceptance. Repeat clean matched work before interpreting a gain.
3. `performance`: paired, uninstrumented full 65,536-token prefill, two cold
   samples per arm; require pooled candidate/control prefill time ≤ 1.05. Its
   short decode tails do not replace the 28-request screen.
4. `capacity`: fresh 349,000 input + 16 output at configured 350,000, no reuse
   or expert streaming. Retain per-owner memory and headroom separately. The
   native loop does not establish a production memory margin by itself.

The gate requires complete Phase bank readback on every arm and matches all
40 layer payload hashes across the pair. Candidate arms must show both FP32
router consumers executed; the plain Phase control must show neither. Retain
raw logs, timings, state witnesses, terminal cleanup and recovery. No outcome
here qualifies deployment: live AgentOps quality/TTCR with unchanged tasks and
frozen own replay, and the unchanged vision gate, are still required. This
native runner does not admit a Phase/router HTTP profile.

## Local verification

CPU tests cover full plan derivation and the real `--check-only` path on
synthetic pinned files for all four modes. They reject wrong seed/ELF, mixed
operator controls, partial banks and missing consumer witnesses. Host C++ tests
check the two-leaf exception and preserve rejection of other undeclared mixes.
No HIP build, native inference, lab job, or production change is part of this
checkpoint.
