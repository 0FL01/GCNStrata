# Full40 Original: compact routed plan and grid (R0)

**Status: CPU-built in isolation; no GPU execution or speed claim.** Compare
against the Original-bank + Rows2Commit64 baseline from `9d5b0cce`, not PP4,
Phase experts, or a different transport/HC arm.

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
group row), not GPU counter measurements or a predicted speedup. Actual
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

On Original T2/T3/T8 only, one 64-lane Vega wave ballots the on-device IDs to
build one mask per local expert. It emits only nonempty groups in ascending
local expert order, and ascending original top8 slots within each group. It
retains invalid-ID and within-token duplicate verdicts even when the bad
route belongs to a different rank. Only `start[0..groups]`, live group
pointers and live entries are consumed; zero groups publishes `start[0]=0`.
The existing native GU and Down kernels stride through groups above the
launch Y, so there is no route cap or host round-trip and even pathological
all-local, distinct routes are fully processed. Neither the per-expert dot
order nor the rank-local weighted accumulation changes. Scratch allocation,
input quantization, hidden-pass envelope, banks, inter-rank exchange, T1,
T4–T7 and bulk widths are unchanged. No native serving switch is added.

## CPU build receipt (amude)

`/home/radneon/strata-rd/compact-r0` contains `source.sha256`, `build.sh`,
`build.log`, `reused.sha256`, `elf.sha256` and the two probes. The script
recompiled the expert/runtime and two probe TUs; it verified and linked six
unchanged r2 objects and nine pinned archives in place, read-only. The expert
object contains a gfx906 offload bundle. CPU-only `--plan-original-r2` at
350000/512 produced the same four admitted extents as r2 baseline with and
without compact. `--compact-routed --plan-r2` correctly refused Phase.
These are capacity planning checks, not 350K execution.

| ELF | SHA256 |
|---|---|
| `qwen4_head_ep4_runtime_probe_compact_r0` | `8e215f49dcdc4629df72f8f023c6d420de39f16aa4fd78911b7b316de9484ea8` |
| `qwen4_head_ep4_runtime_cost_probe_compact_r0` | `0b6e35e3d112f8634b13e726c421e37ab1ce44b9ca14145e0e0711a6f165cd1a` |

## Run on a future hardware-owner lease only

First acquire exclusive use through the existing RD procedure. Run the existing
own-state gate before clean ABBA, in an isolated shell with the r2 environment.
With the retained r2 contract, the following Bash commands reconstruct its
pinned environment and inputs without sourcing deployment configuration:

```bash
cd /home/radneon/strata-rd/compact-r0
sha256sum -c elf.sha256
r2=../architectural-frontier-20261211/head-ep4-original-r2/run-contract-r2-hc-check.private.json
mapfile -t r2_env < <(jq -r '.environment | to_entries[] | "\(.key)=\(.value)"' "$r2")
mapfile -t args < <(jq -r '.commands.selected_own_state[3:][]' "$r2")
unset STRATA_Q4_PHASE_TRACE STRATA_Q4_PHASE_TRACE_WARM_ONLY STRATA_HC_SPLIT \
      STRATA_GR_V3 STRATA_GR_SPLIT STRATA_HC_PERSIST STRATA_GROUPED_V1 \
      STRATA_EXPERT_V2K STRATA_MMQ_QWEN4_COMPACT
env "${r2_env[@]}" ./qwen4_head_ep4_runtime_probe_compact_r0 \
  --hc-check --compact-routed --check-original-r2 "${args[@]}"
env "${r2_env[@]}" ./qwen4_head_ep4_runtime_cost_probe_compact_r0 \
  --hc-check --compact-routed-pair "${args[@]:0:5}" 3 "${args[@]:5}"
```

Keep transport at baseline in both arms. If a separate test selects push8,
pass `--push8` to **both** probes (the cost flag fixes both arms). The pair uses
one ELF, runs T1 as unchanged control, and checks bitwise all-row heads,
canonical state digests and picks across arms, plus own replay. Inspect all
four ABBA blocks, `body_ratio` and `complete_host_ratio` at each width; fewer
CTAs without a repeatable body/complete gain is not a win. If useful, repeat
`--observe-original-r2` separately, first without and then with
`--compact-routed`, both with `STRATA_Q4_PHASE_TRACE=1`; do not include those
runs in the clean comparison. T8 has body timing only in that observer.
