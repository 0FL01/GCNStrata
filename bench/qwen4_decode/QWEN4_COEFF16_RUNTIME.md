# Coeff16 Phase runtime integration

`STRATA_Q4_W4A4=g16-g32pp-coeff16` is a separate, default-off numerical
profile for the existing resident PP4 Qwen4 N2048/FF512 target. Its identity is
`qwen4-expert-affine-w4a4-phase-coeff16-rne-v1`. Existing controls and generic
defaults retain FP32 affine coefficients. This source preparation is CPU-tested;
it is not a built, measured, quality-qualified or selected GPU release.
The [CPU receipt](receipts/20261211-coeff16-runtime-cpu.json) pins the relevant
source files, independent oracle and per-mode test results.

## Arithmetic and storage

The implementation derives from the already prepared Coeff16 component source
`d9d05982` / build source `62e5ed4afa0b674c194310afbaf91ad86133984f`.
That candidate ELF and its R17 packets remain unchanged. The runtime retains
the original Phase signed-nibble code planes and packs each group32's affine
`a,b` as one little-endian word containing two finite IEEE binary16 values.
Conversion uses explicit ties-to-even rounding, including signed zero and
subnormals. Nonfinite inputs and values that round to infinity are rejected;
there is no saturation or fallback to a different arithmetic profile.

Both coefficients are promoted to FP32 before the existing native DOT8
correction and FP32 FMA/reduction. Decode retains G16 A4 activation grouping;
every prefill slice retains G32, including short tails. Narrow and bulk4
entry points exist for both groupings and both GU/Down operators. The caller's
existing width choice therefore cannot read a compact bank as FP32 planes.
Activation preparation, SwiGLU, routing and ordered combine are unchanged.

The transformed layers remain 8 through 31 inclusive, with 256 experts each.
Per expert the compact GU is 1,310,720 bytes, down is 655,360 bytes and total is
1,966,080 bytes. This is 393,216 bytes below FP32 Phase and 65,536 bytes above
the original Q4_K/Q5_K source layout. Across all 6,144 transformed experts,
the calculated reduction is 2,415,919,104 bytes (2.25 GiB); PP4 owners save
192 / 960 / 960 / 192 MiB. These are exact storage extents, not a measured
VRAM admission result.

Cache budgets, per-layer payloads, maximum slot size and runtime down offsets
all derive from the selected immutable profile. Original GGUF offsets and
numeric format IDs remain original. One bounded original-Phase scratch expert
feeds the transactional coefficient packer. A failed conversion copies nothing
to the resident slot and publishes no expert identity or readback receipt.
Successful copies retain the existing complete-payload readback gate.

The selected math identity automatically participates in the existing native
session identity and startup/bank receipts. The profile is immutable for the
process. It does not enable the image-original modality switch or imply that
another numerical composition has been qualified.

## CPU validation

The tests distinguish scalar/storage evidence from hardware arithmetic:

- `w4a4_coeff16_pack_test.cpp` checks every adjacent finite binary16 interval,
  exact midpoints and adjacent FP32 neighbors against independent `_Float16`
  conversion. It covers signs, carries, subnormals, overflow and nonfinite
  rejection, both complete coefficient planes, unchanged source/code bytes,
  all four host rounding modes and atomic failure at the final group. Assertions
  remain enabled in release test builds.
- `w4a4_coeff16_profile_test.cpp` uses distinct CPU dispatch markers for all
  eight GU/Down grouping/width combinations. It checks unchanged activation and
  SwiGLU grouping, all existing profiles, strict opt-in parsing, immutable math
  identity and overflow-safe cache extents.
- `q4_affine_cache_test.cpp` covers all existing cache modes and Coeff16 through
  CPU mock transport. It checks original source offsets, per-owner/whole-model
  budgets, exact compact payload, complete readback, undersized/partial banks
  and finite original weights whose **last** affine group overflows binary16.
  The last case must leave copies, published identities and receipt counts zero.
- The unchanged independent original W4A4 pack oracle verifies the first step
  of the original-GGUF → FP32-Phase → Coeff16 conversion chain.

Host-only CMake invocation, with no toolkit or model loading:

Fifteen CTest cases are registered. The recorded nc-lab validation used direct
g++ builds because `cmake` was unavailable there; the CMake recipe below was
not executed in that receipt. The unchanged original pack oracle also passed
as a separate host test.

```sh
cmake -S . -B /tmp/coeff16-cpu \
  -DSTRATA_HIP_GFX906=OFF -DSTRATA_NATIVE_EXPERTS=OFF \
  -DSTRATA_BUILD_TESTS=OFF -DBUILD_TESTING=ON
cmake --build /tmp/coeff16-cpu --target \
  qwen4_w4a4_coeff16_pack_test qwen4_w4a4_coeff16_profile_test \
  qwen4_w4a4_coeff16_cache_test -j2
ctest --test-dir /tmp/coeff16-cpu -R qwen4_w4a4_coeff16 --output-on-failure
```

## Hardware admission remains separate

The prepared R17/071–072 complete GU/SwiGLU/Down measurements decide whether
to build and advance this runtime profile. A useful component result does not
inherit R13 quality or qualify a new target. The new runtime still needs real
full-bank finite admission, all reachable kernel widths, its own deterministic
target-state/rollback and STOP/reset checks under cache6, actual 349000+16 and
warm continuation, fixed32 vision, two rounds of unchanged AgentOps and own
request replay. Record cold PP, warm PP, decode and TTCR separately.

No HIP build, GPU invocation, model-weight sweep, deployment change or claimed
speedup is part of this CPU integration receipt.

### R17 complete-operator result and shared-source continuation

R17/071–072 subsequently passed their same-ELF FP32-control screens. Median
full GU/SwiGLU/Down ratios were 0.946203 at actual T2, 0.962661 at cyclic-T2
T3, and 0.993549 at actual-T512 routing with synthetic common combine. These
useful component results admit further runtime preparation; they do not
qualify this new runtime or establish task throughput. The source now shares
an eventual build with the independent default-off Front32 profile.

The [runtime qualification plan](QWEN4_FRONT32_RUNTIME.md#next-qualification-of-the-two-independent-profiles)
requires an actual all-6,144-expert finite-RNE inventory before GPU admission,
then Coeff16's own cache-enabled state/capacity and task evidence. The earlier
CPU receipt and ready component source/ELF remain unchanged.
