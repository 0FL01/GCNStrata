# Full40 Original: format-aware compact routed plan and grid (R1)

**Status: R1 CPU-built; no R1 GPU execution or speed claim.** Compare against
Original-bank + Rows2Commit64 from `9d5b0cce`, holding HC and transport fixed.

## R0 failure and actual tensor inventory

R0 (`a33c4026`) incorrectly rejected Original banks outside its K-quant
allowlist. The hardware owner's `--hc-check --push8 --compact-routed
--check-original-r2` exited 1 with `EP4 experts: compact grid requires original
K-quant bank`. The retained `evidence/compact-r0-state.stderr` in the
architectural frontier RD directory has SHA256
`619c654d7eaa05c71d25a24cd9c3d8f61b2578f68d2f42289e708a5d0aea53c2`.
The failure rejected the heterogeneous model; it did not measure R0 speed or
numerical parity.

Read-only metadata from the actual `trunk40.gguf` in that run verifies matching
Gate/Up tensors `[2048,512,256]` and Down `[512,2048,256]` on all layers:

| Layers (0-based) | Gate / Up / Down GGUF type | R1 narrow dispatch |
|--|--|--|
| 0–7 | IQ4_XS / IQ4_XS / Q5_K (`23/23/13`) | Retained noncompact plan and grid |
| 8–31 | Q4_K / Q4_K / Q5_K (`12/12/13`) | Compact T2/T3/T8 |
| 32–39 | Q5_K / Q5_K / Q6_K (`13/13/14`) | Compact T2/T3/T8 |

Unknown pairs also take the existing dispatch, subject to the existing native
format/shape admission. The IQ4_XS GU dispatcher can select cap-sized LDS/AMD
kernels; R1 does not change IQ4_XS dispatch to force the K-quant grid. The two
admitted pairs use `native_gu_kernel`/`native_down_kernel`; neither K pair
matches the IQ-only alternate paths. R1 also retains the old plan and grid
when `STRATA_GROUPED_V1` or `STRATA_EXPERT_V2K` enables an alternate dispatcher.

## Routing evidence and choice

The existing calibrated Full40 observer records actual top8 IDs on all 40
layers at prefix32; all four owners' snapshots agree. The R1 Original and R2
Original push8 captures have the same T2/T3 count census. Four repeats at
one prefix × 40 layers × four owners give 640 owner-layer samples per width,
not 640 independent prompts. An owner is `expert % 4`.

| T | Mean distinct / entries per rank | Max distinct / entries | Existing → compact group grid Y | Rank-layer samples needing a second grid pass | GU+Down CTAs/rank/layer, existing → compact |
|--:|--:|--:|--:|--:|--:|
| 2 | 3.2875 / 4 | 9 / 11 | 16 → 8 | 4 / 640 | 6,144 → 3,072 |
| 3 | 4.63125 / 6 | 10 / 15 | 24 → 12 | 0 / 640 | 9,216 → 4,608 |
| 8 | not observed / 16 by construction | not observed | 64 → 24 | not observed | 24,576 → 9,216 |

T8 is a conservative first trial, not fitted to observed routes; the retained
observer does not snapshot T8 IDs. The CTAs are the launch model for the
standard Original K-quant grouped kernels (128 GU + 256 Down row tiles per
group row), not GPU counter measurements or a predicted speedup. These CTA counts apply only to the 32 admitted K-quant layers. Across those
layers, 4/512 T2 rank-layer samples need a second grid pass; none at T3. Actual
expert work is unchanged. The old plan publishes `counts[0]=64` **even on an
empty rank**; each row can repeatedly visit empty groups despite its smaller
initial launch Y at T2/T3. Reducing grid Y *alone* without compacting that plan
would put additional empty-group lookups in each block's loop.

Read `head-full40-original-r1-phase.stderr` or `head-full40-r2-push8-phase.stderr`
under `~/strata-rd/architectural-frontier-20261211/evidence` with
`head_ep4_phase_trace.py` (`widths.*.compact_grid_model`). Raw SHA256s are
`e0d3972607da8dbef21cf55e00ef3847e0c59d32d810128d795357c2d18f5923`
and `f562ac63356c33b47e94054444e2070f5c6d6049c24e2721d23dbccb4215e6a0`.

## Implementation

On eligible Original T2/T3/T8 layers only, one 64-lane Vega wave ballots the on-device IDs to
build one mask per local expert. It emits only nonempty groups in ascending
local expert order, and ascending original top8 slots within each group. It
retains invalid-ID and within-token duplicate verdicts even when the bad
route belongs to a different rank. Only `start[0..groups]`, live group
pointers and live entries are consumed; zero groups publishes `start[0]=0`.
The existing native GU and Down kernels stride through groups above the
launch Y, so there is no route cap or host round-trip and even pathological
all-local, distinct routes are fully processed. Neither the per-expert dot
order nor the rank-local weighted accumulation changes. Each active group has one
writer and is visited by exactly one row (`group % gridDim.y`). The optional
fused hidden pass uses `start[groups]`; the default hidden pass retains its
fixed scratch envelope but Down reads only initialized live entries. Scratch allocation,
input quantization, hidden-pass envelope, banks, inter-rank exchange, T1,
T4–T7 and bulk widths are unchanged. No native serving switch is added.

## CPU build receipt (amude)

`/home/radneon/strata-rd/compact-r1` is an isolated build alongside untouched
`compact-r0`. It contains `source.sha256`, `build.sh`, `build.log`,
`reused.sha256`, `elf.sha256` and the two probes. The script recompiled the
expert/runtime and two probe TUs; it verified and linked six unchanged r2
objects and nine pinned archives in place, read-only.

CPU-only `--plan-original-r2` at 350000/512 reported all 40 types and selected
grid rows when compact was requested. `plan-compact350k.jsonl` and
`plan-compact-push8350k.jsonl` show the 32 compact/8 fallback split, with the
same device memory extents as the matching r2 transport. V1 and V2K overrides
both selected 40 fallbacks, and Phase + compact is still refused. The
standalone mask-vs-reference CPU model (`route-mask-model.log`) passed 1,340
cases from the actual T2/T3 trace and synthetic zero, bit63, all-local,
cross-token / duplicate, and invalid ID routes. Neither check executes the
GPU planner or demonstrates state/timing on device.

| ELF | SHA256 |
|---|---|
| `qwen4_head_ep4_runtime_probe_compact_r1` | `909820646cfe2f46cf3f99126254b5ac0945b12ad8e61debff39387768186462` |
| `qwen4_head_ep4_runtime_cost_probe_compact_r1` | `94bf3c7943c597c0b3127217f11ecfc63e3945ab15d6d9297b656cdf87e9a7a3` |

## Run on a future hardware-owner lease only

First acquire exclusive use through the existing RD procedure. Run the existing
own-state gate before clean ABBA, in an isolated shell with the r2 environment.
With the retained r2 contract, the following Bash commands reconstruct its
pinned environment and inputs without sourcing deployment configuration:

```bash
cd /home/radneon/strata-rd/compact-r1
sha256sum -c elf.sha256
r2=../architectural-frontier-20261211/head-ep4-original-r2/run-contract-r2-hc-check.private.json
mapfile -t r2_env < <(jq -r '.environment | to_entries[] | "\(.key)=\(.value)"' "$r2")
mapfile -t args < <(jq -r '.commands.selected_own_state[3:][]' "$r2")
unset STRATA_Q4_PHASE_TRACE STRATA_Q4_PHASE_TRACE_WARM_ONLY STRATA_HC_SPLIT \
      STRATA_GR_V3 STRATA_GR_SPLIT STRATA_HC_PERSIST STRATA_GROUPED_V1 \
      STRATA_EXPERT_V2K STRATA_MMQ_QWEN4_COMPACT
env "${r2_env[@]}" ./qwen4_head_ep4_runtime_probe_compact_r1 \
  --hc-check --push8 --compact-routed --check-original-r2 "${args[@]}"
env "${r2_env[@]}" ./qwen4_head_ep4_runtime_cost_probe_compact_r1 \
  --hc-check --push8 --compact-routed-pair "${args[@]:0:5}" 3 "${args[@]:5}"
```

Push8 is held fixed to reproduce the failed hardware configuration. For a
separate baseline-transport comparison, omit `--push8` from **both** probes.
Expect `HEAD_EP4_COMPACT_ROUTED compact_layers_T2=32 compact_layers_T3=32
compact_layers_T8=32 total_layers=40` on candidate load. The pair uses
one ELF, runs T1 as unchanged control, and checks bitwise all-row heads,
canonical state digests and picks across arms, plus own replay. Inspect all
four ABBA blocks, `body_ratio` and `complete_host_ratio` at each width; fewer
CTAs without a repeatable body/complete gain is not a win. If useful, repeat
`--observe-original-r2` separately, first without and then with
`--compact-routed`, both with `STRATA_Q4_PHASE_TRACE=1`; do not include those
runs in the clean comparison. T8 has body timing only in that observer.
