# Front32 Phase runtime integration

`STRATA_Q4_W4A4=g16-g32pp-front32` is a separate, default-off numerical
profile. Its identity is `qwen4-expert-phase-front32-iq4xs-affine16-v1`.
It expands Phase to original IQ4_XS gate/up experts in layers 0–7, retains
ordinary FP32-coefficient Phase in layers 8–31, and leaves original Q5_K/Q6_K
experts in layers 32–39 unchanged. It does not enable Coeff16, QSA projection
quantization, router changes or modality rebinding. Generic defaults and
existing profile controls remain unchanged.

## Measured basis and arithmetic

The packer and independent oracle derive from the ready component source
`9ab18ab3766b04d4287172facb460d3362b08f06`. The ready ELF
`bbc9ba6ad2fe228fe7656feb2d2ec9b9cec1c2c38d9f7aebbfe01eed305dde4c` and its
R17 packets are unchanged. R17/081 measured median full GU/SwiGLU/Down
ratios 0.641252 at actual layer-0 T2 and 0.602212 at actual layer-0 T3.
R17/082 measured 0.794627 at T512, using actual layer-10 activations/routing
as a layer-0 proxy, with output NRMSE 0.209542. That bulk result does not
represent the actual layer-0 prefill distribution. These are component
screens, not full-model runtime or task-quality results.

Each original IQ4_XS codebook value maps to the nearest of the sixteen levels
`-127 + 16*q`, resolving ties to even. The stored signed nibble is `q-8`.
For the original signed group scale `dl`, the affine coefficients are
`a=16*dl`, `b=dl`. Both remain FP32; “affine16” names the sixteen-value
lattice and does not mean binary16 coefficients. Q5_K down uses the existing
signed midpoint representation. All source scales are checked for finiteness
before any destination byte is written.

The resulting plane layout is the existing ordinary Phase layout, so the
runtime uses the actual existing G16/G32 kernel entry points. G16 activation
grouping applies to decode/verifier rows. Every prefill slice uses G32,
including narrow tails below sixteen rows; bulk4 is selected by the existing
width decision. Activation preparation, SwiGLU, routing, original dense/HC
operators and ordered combine are unchanged. No original-MMQ bit-equality
claim or quality criterion is introduced.

## Layout, memory and state

Every transformed expert occupies 2,359,296 bytes: 1,572,864 GU and 786,432
down. Original layer-0–7 experts occupy 1,835,008 bytes; layer-8–31 experts
occupy 1,900,544. The complete target contains 8,192 transformed experts and
2,048 original coda experts. Original GGUF offsets and format IDs remain
source identities, while resident cache budgets use the transformed extents.

Calculated payload growth over original weights is 3,892,314,112 bytes:
PP4 owners need an additional 1,248 / 1,120 / 1,120 / 224 MiB. The first
owner therefore requires 1 GiB more than ordinary middle-only Phase. This
is a storage calculation; real VRAM admission remains unmeasured. One bounded
2,359,296-byte conversion buffer is reused during loading; no full host-bank
copy is added.

The loader checks exact per-layer original formats, slot capacity and all
payload bytes through the existing readback path before publishing each
identity. A late nonfinite scale performs no device copy and publishes no
identity or byte count. The complete footer declares the selected profile,
8,192 packed experts and full-model byte counts. CPU qualification parsers
check those actual layouts and cannot accept a Coeff16 or ordinary Phase
inventory under a Front32 name.

The immutable math identity participates in the native session fingerprint.
CPU tests distinguish Front32, Coeff16 and ordinary Phase fingerprints and
their deterministic repetition. Hardware state/rollback qualification is
still required; the source fingerprint test does not prove recurrent state.

## CPU evidence

The [CPU receipt](receipts/20261211-front32-runtime-cpu.json) records source
hashes and raw test-log hashes. Direct g++14.2 builds used C++20, `-O2`,
`-DNDEBUG`, `-Wall -Wextra -Werror` and `-ffp-contract=off`. The new checks
remain active in release builds. No HIP build or GPU call was performed.

- The independent component oracle reconstructs the original IQ4_XS codebook
  and searches the full affine lattice instead of using the packer's lookup.
  It checks 2,097,152 GU and 1,048,576 down values, source immutability,
  canaries, overlap, wrong formats/layers and nonfinite transactionality.
- The new cache test has 252 checks using the actual mixed-format geometry:
  source offsets, all forty runtime extents, PP4 budgets, overflow, front/middle
  boundaries, unchanged coda, complete payload copies, late rejection and
  complete versus missing publication inventories. Transport is mocked.
- Seven process-isolated profile modes exercise all G16/G32 narrow/bulk
  dispatch selectors and immutable profile parsing. Eight existing cache
  modes and the independent original pack oracle retain their prior behavior.
- Session-file tests include 205 checks with separate expert-profile
  fingerprints. Qualification tests cover exact controls and typed bank
  witnesses for both new profiles; the HTTP environment normalizer accepts
  each only under its corresponding explicit numerical identity.

The new pack/cache targets are registered in `BUILD_TESTING`; the shared
profile target gains a `g16-g32pp-front32` case. The nc-lab receipt used direct
compiler invocations because CMake was unavailable there.

### Runtime admission review correction

Independent review found that the initial `820353d1` source still inferred
ordinary Phase from its shared G32-prefill flag at the program's composition
admission. That could admit Front32 with QSA output or FP32 routing despite
the stricter external qualification policy. No build or GPU run used that
snapshot. The corrected parser records an explicit numerical-profile enum;
both admission branches use the same exact `ordinary_phase(config)` predicate.
The CPU profile tests now call the actual native `phase_router`, `resolved_ok`
and `qsa_output_admitted` functions for all declared controls and reject an
unknown future enum even when its prefill flag is true. All nineteen host
cases passed again. The [admission correction receipt](receipts/20261211-front32-runtime-admission-cpu.json)
pins the corrected source and fresh logs; the initial receipt is retained.

## Explicit Front32 + Coeff16 target

The additional control `STRATA_Q4_W4A4=g16-g32pp-front32-coeff16` selects a
third target with its own enum and identity:
`qwen4-expert-phase-front32-coeff16-rne-v1`. The independent Front32 and
Coeff16 controls retain their meaning for matched same-ELF screens. The
combined profile does not add QSA quantization, router changes or another
body composition; exact ordinary-Phase admission rejects those combinations.

All 8,192 selected experts first pass through the exact Front32 FP32 pack,
then through the existing finite-RNE binary16 coefficient-pair conversion.
Only a successful complete result is copied, read back and published. The
two bounded host buffers total 4,325,376 bytes. A nonfinite original scale
fails the first stage; a finite original scale whose final affine coefficient
overflows finite binary16 fails the second stage. Both failures leave the
source, committed compact output and publication counters unchanged.

Each selected expert occupies 1,966,080 bytes: 1,310,720 GU and 655,360 Down.
The calculated saving from FP32 Front32 is 3,221,225,472 bytes (3 GiB).
Additional payload over original weights is 671,088,640 bytes (640 MiB):
256 MiB for the front eight layers and 384 MiB for the middle twenty-four.
PP4 owner increments are 288 / 160 / 160 / 32 MiB. Original coda experts
remain 2,301,952 bytes, so they determine the largest single slot in this
profile. These exact storage figures are not additive performance or quality
claims from the two component experiments.

[Combined CPU receipt](receipts/20261211-front32-coeff16-runtime-cpu.json)
records twenty-two host cases and ninety-one qualification tests. The actual
loader pipeline is compared byte-for-byte with an independent `_Float16`
conversion for 393,216 coefficient pairs across front and middle boundary
layers; the unchanged independent IQ4_XS lattice oracle validates the first
stage. The 291 combined-cache checks cover both late-GU and late-Down finite
overflow, unchanged source and destination on failure, complete layouts and
readback publication. The exhaustive standalone Coeff16 rounding oracle also
passes. Separate session fingerprints and native QSA/router rejection are
tested for this third profile.

## Next qualification of the independent profiles

A later single ELF may contain all three profiles, but each needs its own config,
bank census, state evidence and task result. The old Coeff16 source packet
and the ready component ELFs do not need rebuilding to preserve their evidence.

Before GPU admission, the CPU inventory must traverse the **actual pinned
original model** using its GGUF/native-pack offsets, one expert at a time.
For Coeff16 this means all 6,144 layer-8–31 experts through the exact runtime
FP32-Phase → finite-RNE binary16-pair path. Reject any nonfinite coefficient or
finite value that rounds to infinity before publication. Record every
layer/expert identity, source format, source and output extent, finite results
and source/output digests; preserve original bytes. Do not substitute a routed
sample or synthetic scales for the complete inventory. For Front32, apply
the analogous exact finite pack to all 8,192 selected experts and verify the
2,048 unchanged coda identities. The combined profile requires all 8,192
experts through both stages with its own compact-output identity, not a union
of the independent profiles' receipts. This scan is planned, not performed here.

After the agreed build window, short independent same-ELF screens may precede
the combined target's full qualification. Each advanced profile needs its own:

1. Actual full-bank readback and resident PP4 capacity, then real narrow/bulk
   GU/SwiGLU/Down execution including prefill boundary widths and tails.
2. Own deterministic T1/spec8 state and forced rollback under cache6,
   checkpoint interval16384, native root2048 and parking0. Exercise exact
   long tool histories, a compatible edited prefix selecting an actual
   checkpoint, STOP during prefill/decode and recovery. Compare the candidate
   to its own fresh-process replay at the same boundaries. Drafter raw work
   or reset/rebuilt taps must not be mislabeled as equal persistent target
   state.
3. Actual349000+16 followed by a compatible own continuation within350000,
   with recorded reused/read tokens and a fresh-process replay.
4. Two unchanged AgentOps task rounds and own request replay, recording cold
   PP, warm PP, decode and time-to-correct-result separately. A warm prefix
   must match renderer/token IDs, actual checkpoint decisions and HTTP/native
   counters. Component error/latency cannot replace this task gate.

No new full-model speedup, task quality, VRAM fit, vision/MTP compatibility
or production eligibility is claimed by this source/CPU integration.


## Optional complete-window phase observer

The verifier's affine branch now marks the same post-GU and post-hidden-quantization
seams as the original native expert branch. This covers transformed layers 0–31
and the unchanged coda 32–39 without changing the strict full-layer trace reader.
The marker wrapper preserves kernel calls, arguments and short-circuit failure
order, including partial-chain failure. The arithmetic and session identities do
not change.

`STRATA_QWEN4_PHASE_TRACE=ON` compiles only the observer implementation; runtime
activation still requires `STRATA_Q4_PHASE_TRACE=1`. With that environment entry
absent, no observer owner is prepared and no marker kernel, device allocation or
GPU event is created. Teardown checks the empty registry before calling a device
API. This is source-reachability evidence, not a measured zero-overhead claim.
Qualification and clean performance arms must leave runtime tracing disabled.

CPU evidence: `test_affine_phase_seams.py` compiles the actual source chain against
independent launch/marker spies and checks 80 profile/width/activation/failure
cases. Six existing strict phase-reader tests pass. The receipt is
`receipts/20261211-affine-phase-seams-cpu.json`. No HIP build or GPU run is implied;
the first traced warm run must still prove complete records, own output parity,
actual width census, clock bounds and measured observer overhead.
