# Phase dense ablation: QSA output only

**Status: source integrated; default off.** The separately frozen `b7f7b435`
ELF is executing R17 qualification. This integration preserves that candidate's
scientific source/ELF pins and does not rebuild or relabel it. Runtime promotion
still requires its own hardware, warm-cache, vision and AgentOps evidence.
The integration CPU checks and compatibility limits are retained in
[`20261211-qsa-output-main-integration.json`](../bench/qwen4_decode/receipts/20261211-qsa-output-main-integration.json).

## Why this scope

[R11/031's adaptive phase observer](QWEN4_ADAPTIVE_PHASE_OBSERVER.md) measured
GDN mixer **3.46875 / 4.23873 ms** and QSA mixer **3.60837 / 3.91474 ms** at
T2/T3. The recurrence and attention are subsets, and neither mixer subtotal
is an output-matrix budget. In the retained [R11/035 narrow component
receipt](receipts/20261210-r11-native-dense-shared-floor.json), the A8 layer-3
`attn_output` candidate including its own preparation costs **17.840 / 17.445 µs**
at T2/T3; layer-0 `ssm_out` costs **17.750 / 17.570 µs**. These entries are
against the previous W4 resource entry, not isolated original-Q8 savings.
[R12/031 bulk](receipts/20261210-r12-native-dense-w4f16-vec8.json) gives layer-3
QSA output **1221.600 → 1209.559 µs** at T512 and **8117.595 → 8043.715 µs**
at T4096, including expansion every call. GDN output was slightly slower
in both corresponding measurements (1229.599 → 1231.039 and 8044.635 → 8079.714 µs).
Those are single representative projection controls, not chain or runtime gains.

The 130-matrix R12 runtime screen closed short own-target state and nearly
neutral 64K prefill, not live quality. R13's full body composition failed 8/8
real tasks; keeping original dense Q8 while retaining altered HC/router in the
R14/R15 ablation still failed one of eight. Neither isolates a root cause. This
single new profile retains original HC and router and does **not** quantize
GDN input/gate/output projections or QSA Q/K/V/indexer projections. Changed
QSA outputs still feed downstream layers, so downstream state and task
behavior may change. The earlier Phase fixed32 failure remains a negative.

## Runtime contract

```text
STRATA_Q4_W4A4=g16-g32pp
STRATA_Q4_DENSE_W4=qsa-output
```

Unset/`0` retains original dense; `1` continues to mean the existing full dense
profile. The new value requires ordinary Phase (neither modality nor Coeff16), original HC/router,
no native-body composition, gfx906, fixed PP4 `10,20,30`, PW0, owned prefill,
and the complete resident expert profile. It uses the same legacy dense launch
restrictions and fails closed on unsupported paths or storage.

The **whole list** is `blk.{3,7,11,15,19,23,27,31,35,39}.attn_output.weight`,
all K4096 × M2048. Each of the four physical owners keeps its exact original
Q8_0 and owns respectively 2/3/2/3 derived W4 payloads. Extra raw persistent
payload is **57,671,680 bytes (55 MiB)**, with 11/16.5/11/16.5 MiB per owner.
The existing conservative allocation accounting rounds each 5.5 MiB allocation
to 6 MiB (60 MiB total); actual HIP memory is not measured by this estimate.
Admission requires finite FP16 expansion and full byte readback; missing,
malformed, duplicate or wrong-owner matrices cannot fall back to Q8.

The scalar/verified output calls use the existing direct FP32→A8/W4 kernel.
The ordinary QSA front and GDN paths keep their original activation preparation
and kernels. Bulk output expands the selected W4 into the existing FP16 scratch
and calls the explicit FP16-input/FP32-output GEMM; no extra persistent FP16 bank.
The session fingerprint records `qwen4-phase-dense-qsa-output-w4a8-w4f16-v1`
and the existing W4 layout identity; the Phase expert identity remains separate.
Verifier log markers attest graph recording, not replay counts; prefill markers
attest host launch, not completion. Completed own-target requests, state and
bank readback are separate requirements.

## Freeze and qualify (no owner actions in the freezer)

Use a previously pinned Phase numerical plan as the input/workload/mount/lock
template and its exact Phase candidate config. After building **this source**
for gfx906, retain an operator-bound build record with fields `schema` =
`qwen4.qsa-output-gfx906-build.v1`, `architecture` = `gfx906`, `runtime_image`,
`source_commit`, and `binary: {path, sha256}`. The record pins the actual ELF;
it does not itself qualify it. `MODEL_PINS` is a JSON object mapping canonical
absolute paths to SHA-256 for native model/shards and the pack's files. Keep the
compiler/runtime-library evidence with the build receipt. The template retains
the mixed DFlash2 companions, canonical inputs and actual rendered task IDs.

```sh
python3 -B bench/qwen4_decode/qsa_output_recipe.py \
  --template "$PHASE_PLAN" --template-sha256 "$PHASE_PLAN_SHA" \
  --phase-config "$PHASE_CONFIG" --phase-config-sha256 "$PHASE_CONFIG_SHA" \
  --build "$BUILD_RECORD" --build-sha256 "$BUILD_RECORD_SHA" \
  --model-pins "$MODEL_PINS" --model-pins-sha256 "$MODEL_PINS_SHA" --out "$PACKET"
python3 -B bench/qwen4_decode/qualify_spec.py --check-only --mode state --gdn-full \
  --plan "$PACKET/plan.json" --plan-sha256 "$PLAN_SHA" --out "$STATE_OUT"
```

The freezer creates only the immutable candidate config and plan; the two
profiles bind the identical source/ELF and differ only by `qsa-output`. Later,
under an approved campaign, run the bound state, performance and capacity
modes. State compares actual T1, spec8 and forced rejection **within the new
target**, with all 30 GDN states, STOP/reset and park/restore. Performance and
capacity compare Phase against the new target on the same ELF, validating
unchanged Phase expert payloads, selected-bank evidence, real 64K and 349000+16
work, and no streaming. Do not compare tokens between different numerical
targets as a parity gate. Those native gates do not admit HTTP or promotion:
clean matched decode measurements, unchanged fixed32 image quality, live
AgentOps/TTCR and exact own committed replay still require fresh evidence.
