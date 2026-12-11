# Full40 original-bank head EP4 discriminator

This composes the retained all40 head-sharded runtime with **original expert
weights on all layers** and the measured `Rows2Commit64` narrow GDN profile.
It is a new numerical target, not a quality-qualified production replacement.
The original mode copies original native GGUF expert bytes; it never creates
the previously rejected Phase bank on layers8 through31.

The immutable `Qwen4HeadEp4Options::expert_profile` chooses `Original` or the
retained `Phase8To31` control. Both the actual loader and `memory_plan` consume
this same profile. For the current trunk40 tensor census, original banks save
672 MiB on each GPU. The plan includes all canonical/pending/workspace arenas,
the bounded retained exchange arenas, and the declared device reserve.
350K allocation admission is separate from executing a filled 350K context.

Original + Rows2 has identity
`qwen4-head-ep4-gdn4-r2-commit64-qsa2-original-experts-dense-head-v1`.
Session fingerprints include that math identity and the native Q8_1 / bulk
MMQ expert arithmetic switches. The retained Phase identity keeps its former
switches. The host session test writes an original-profile image and requires
the Phase identity to be refused before loading its payload.

## Existing probes and gates

Build the maintained CMake targets with
`STRATA_QWEN4_HEAD_EP4_RUNTIME=ON` and, for the adapter,
`STRATA_QWEN4_HEAD_EP4_NATIVE=ON`, using the pinned gfx906 dependencies.

```sh
qwen4_head_ep4_runtime_probe --plan-original-r2 PACK PLE 350000 512 - GGUF
qwen4_head_ep4_runtime_probe --check-original-r2 PACK PLE 350000 512 IDS_TEXT GGUF
qwen4_head_ep4_runtime_cost_probe --expert-banks PACK PLE 350000 512 IDS_TEXT 3 GGUF
```

The check reuses the full40 own-state gates: T1 versus T1/T2/T3/T8 complete
logits, every accepted-prefix length, all-rank GDN/QSA/PLE state, keep0 A/B/A,
submitted-window cancellation and recovery, a late rank2/layer35 producer
failure that must commit nothing, and prompt RESET replay. Clean cost runs
compare Phase + Rows2 against Original + Rows2 in ABBA allocation blocks.
Each block runs alone; two complete weight sets never coexist. Prefix reset,
graph preparation and numerical readback stay outside the measured interval.
Both body and complete run+commit times are reported. This is a body-cost
screen, not speculative acceptance, AgentOps quality, decode t/s or TTCR.

The native adapter selects this target with
`--gdn-profile rows2-commit64 --expert-bank original`.
All production lifecycle changes and GPU executions belong to the hardware
owner. Existing cache/session policy and task qualification remain required.

## Phase diagnosis

The runtime uses the existing Q4 phase observer, enabled only by
`STRATA_Q4_PHASE_TRACE=1` in a phase-enabled build. `Q4PHASE_OWNER` explicitly
declares that each GPU covers all40 layers, rather than a PP4 stage. Markers
cover HC, local mixer work, mixer exchange, router, shared expert, routed
experts, routed exchange, final body update and head. Here `RoutedBegin` starts
before the expert plan and input quantization, unlike the PP4 expert interval;
the ownership record names this scope. Native GU/HQ seams use
the existing expert scope. Marker kernels are absent from ordinary runs.

```sh
STRATA_Q4_PHASE_TRACE=1 qwen4_head_ep4_runtime_probe \
  --observe-original-r2 PACK PLE 350000 512 IDS_TEXT GGUF
```

This bounded observed run replays T2/T3/T8 at an accepted prefix and checks
keep0 state. The retained observer samples T2/T3; T8 has whole-body diagnostic
timing only. Phase traces include observer overhead and never substitute for
the separate clean cost run. Record parsing must honor all40 ownership, not
apply the PP4 layer-range validator.

The first composition retains the existing four-node exchange and expert
planner (`counts[0]=64`). Compact route planning, group-grid changes and push8
transport are independent subsequent hypotheses. No HC arithmetic is changed
by this discriminator.

## R1 measurement and independent R2 ablations

The December 11 R1 prefix32 gate passed all 18 accepted-prefix cases, full logits,
canonical state, cancellation/fault recovery and bulk512 RESET replay. Clean
ABBA Original + Rows2 measured body/complete-host 20.797/21.742ms at T2,
24.910/25.977ms at T3 and 49.072/50.863ms at T8. The Phase + Rows2 control was
24.785/25.865ms at T3 and 46.420/48.221ms at T8. Restoring original banks is a
memory/quality-debt correction, not a measured speedup by itself.

The all40 calibrated phase reader is `head_ep4_phase_trace.py`; it reuses the
existing observer parser and affine clock constraints. At T3, an active QSA
rank had about 5.74ms HC, 2.51ms GDN, 2.83ms QSA, 5.06ms routed experts and 4.79ms
combined mixer/routed exchange waiting. Router/shared were 1.24/1.60ms. These
are instrumented intervals: body was 26.57ms there, versus 24.91ms clean.
Ranks 0/3's extra mixer waiting already contains the QSA2 dependency; do not add
it again. The reader strictly admits all40 coverage, matching rank windows,
route snapshots and complete calibrated clocks before returning a budget.

R2 keeps two changes independently selectable. `--hc-check` invokes the same
per-device bitwise selector as the regular verifier, once before any capture.
R1 omitted that initialization and therefore used the unchecked plain HC read.
`HEAD_EP4_HC_SELECTION` prints the actual chosen variant on every device. The
selector caches process-global state and cannot be undone. An HC comparison
therefore uses four **fresh processes** in A/B/B/A order:

```sh
# A: one complete Original/Rows2 allocation and all T1/T2/T3/T8 samples.
qwen4_head_ep4_runtime_cost_probe --original-one-block PACK PLE 350000 512 IDS_TEXT 3 GGUF
# B: same command and data, with only HC initialization enabled.
qwen4_head_ep4_runtime_cost_probe --original-one-block --hc-check PACK PLE 350000 512 IDS_TEXT 3 GGUF
qwen4_head_ep4_runtime_probe --hc-check --check-original-r2 PACK PLE 350000 512 IDS_TEXT GGUF
```

Every block emits actual canonical-state, all-logit and pick fingerprints for
cross-process equality checks. One block does not claim an ABBA result itself.
The selected HC keeps the same arithmetic identity only under these bitwise
and complete own-state gates; no HC arithmetic implementation is changed.

The second ablation selects reviewed `ChunkPush8` on narrow exchange arenas;
bulk above 8 retains the baseline protocol. The exact ready-arena census uses
the exchange API's formula: 4128 bytes per narrow arena, 512 for baseline/bulk,
adding 28,928 bytes/rank across the eight possible verifier arenas. An allocation
assert checks every instantiated frame. Its fixed-rank FP32 reduction is
unchanged. With HC initialization held fixed, the existing cost probe compares
baseline/push8 in full40 ABBA blocks and checks cross-transport state, head and
picks directly, in addition to each arm's own replay:

```sh
qwen4_head_ep4_runtime_probe --hc-check --push8 --check-original-r2 PACK PLE 350000 512 IDS_TEXT GGUF
qwen4_head_ep4_runtime_cost_probe --transport --hc-check PACK PLE 350000 512 IDS_TEXT 3 GGUF
```

The flags are also available on the observed probe; the native adapter accepts
`--hc-check --transport push8`. Neither option changes the math/session identity.
R1 ELF/source pins stay immutable. Subsequent viable compositions still need
rendered AgentOps prefixes, task/quality, filled350K and warm-reuse qualification.

## Split32 full40 r0 (research, opt-in)

The actual-weight layer-10 component at `46995064` passed both transports.
For Push8 at T2/T3/T8, Split32's recurrent K1/K16 slopes were
75.71/90.20/182.87 µs vs 85.47/105.93/210.54 µs for Neuron128 and
90.93/111.65/215.79 µs for modulo EP4. The Current transport also favored
Split32 at all three widths. These are isolated MoE results, not full40 speed.

`original-split32` replaces—not duplicates—each eligible resident original
expert bank. Eligibility requires exact original Q4_K GU and Q5_K Down tensors
and shape; the actual `trunk40.gguf` enables layers 8–31 (mask `00ffffff00`).
The other 16 layers retain original modulo EP4 and their native/MMQ dispatch.
Each changed rank/layer owns original neurons `[rank*128,(rank+1)*128)` for all
256 experts, replacing 64 whole experts. GU weights are copied unchanged; the
original Q5_K scale/min factors and symbols are repacked losslessly to aligned
96-byte Down128 rows. There is one upload and one resident bank per layer/rank.

- **Narrow T1–T8:** plan-free Q8 input, fused GU/SiLU/hidden Q8, output-parallel
  Down128, ordered local top8. Invalid IDs cannot index the bank; a retained
  verdict also rejects duplicate IDs before canonical commit.
- **Bulk T9–T512:** device-only expert grouping with ascending original slots,
  GU/Q8 grouped by expert and 32-neuron tile, Down CTA per expert/output stripe
  reusing packed symbols/scales across its entries. Same bank and arithmetic;
  no converted whole-expert bank, host readback, or new exchange protocol.
  This is a same-target bulk fallback, not an MMQ/prefill speed claim. Hot
  expert groups can extend the serial bulk tail; measure T512 separately.
- Workspace aliases the original EP4 arena on the rank's ordered stream. At
  350000/512 the arena is unchanged. The fixed rank-tree exchange, shared
  expert, canonical ownership, commit/abort and HC selector are unchanged. SAVE
  binds a distinct Split32 math identity and the admitted layer mask.

### Exact 350K/512 Push8 admission on amude

All quantities are bytes. Required free is the full known allocation census
plus the existing **805,306,368 B** reserve. Routed weights are **5,138,022,400 B**
per rank, +100,663,296 B (96 MiB) versus original: 24 × 4,194,304 B for Down128
padding/alignment. This adds no workspace and avoids a second resident bank.

| Rank | Known allocation | Required pre-init free | Card capacity | Capacity minus required | Historical R2 min free after allocation | Estimated Split32 min free minus reserve |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 7,056,557,824 | 7,861,864,192 | 17,163,091,968 | 9,301,227,776 | 9,867,100,160 | 8,961,130,496 |
| 1 | 13,003,171,584 | 13,808,477,952 | 17,163,091,968 | 3,354,614,016 | 3,896,508,416 | 2,990,538,752 |
| 2 | 13,003,171,584 | 13,808,477,952 | 17,163,091,968 | 3,354,614,016 | 3,888,119,808 | 2,982,150,144 |
| 3 | 7,634,254,592 | 8,439,560,960 | 17,163,091,968 | 8,723,531,008 | 9,286,189,056 | 8,380,219,392 |

Capacity and minimum free came from 19 checks/rank in the previous
`evidence/head-full40-r2-push8-state.stderr`. The last column subtracts only
96 MiB and the reserve; it is **not live free VRAM** and does not account for
changed graph overhead or other holders. GPU initialization prints
`HEAD_EP4_MEMORY_ADMISSION` with actual available bytes and rejects any rank
under its requirement. The existing reserve remains enforced after allocation
and before new graph creation. No GPU was touched by the CPU plan.

### Exact handoff commands

Run hardware commands only in the coordinating agent's owned GPU window.
`state` covers own T1/full-head logits versus every T1/T2/T3/T8 row and keep
prefix, A/B/A, in-flight cancel/abort, late-rank verdict and T512 reset replay.
Split32 extends that with T512→T3, abort and exact replay against the same
accepted bulk state. Cost is same-fixture complete body/host/commit, one block
per process; compare original vs Split32 in A/B/B/A. The existing phase
observer attributes full40 phases; on Split32 layers GU+hidden is one kernel,
so the separate hidden interval is only marker overhead.

```sh
rd=/home/radneon/strata-rd/architectural-frontier-20261211
r0="$rd/split-full40-r0"
models=/mnt/data-hdd/models/qwen4-35b-a3b-derived-20261208
pack="$models/pack-trunk40"
gguf="$models/trunk40.gguf"
ple=/home/radneon/models-nvme/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-UD-Q4_K_M-abliterated-00002-of-00002.gguf
ids=/home/radneon/strata-rd/qwen4-decode-frontier-20261209/head-ep4-gdn-runtime-6499676-r15-v3/actual-input-ids.private.txt
probe="$r0/qwen4_head_ep4_runtime_probe_split32_r0"
cost="$r0/qwen4_head_ep4_runtime_cost_probe_split32_r0"
"$probe" --hc-check --push8 --split32 --plan-original-r2 "$pack" "$ple" 350000 512 - "$gguf"

unset STRATA_Q4_PHASE_TRACE STRATA_Q4_PHASE_TRACE_WARM_ONLY STRATA_HC_SPLIT STRATA_GR_V3 STRATA_GR_SPLIT STRATA_HC_PERSIST
export STRATA_MMQ_KQ=1 STRATA_MMQ_QWEN4_BUCKET=1 STRATA_MMQ_QWEN4_GROUP_SORT=1 STRATA_MMQ_QWEN4_RESIDENT=1 STRATA_MMQ_QWEN4_COMPACT=0
export STRATA_Q4_HC=1 STRATA_Q4_HC_HPA_WEIGHTS=1 STRATA_Q4_HC_SMALL_ROWS=1 STRATA_Q4_MICROPIPE=4 STRATA_Q4_Q8_POLICY=1 STRATA_Q4_QSA_WIDE4=1
"$probe" --hc-check --push8 --split32 --check-original-r2 "$pack" "$ple" 350000 512 "$ids" "$gguf"
# Same cost command without --split32 is the original R2 control.
"$cost" --original-one-block --hc-check --push8 --split32 "$pack" "$ple" 350000 512 "$ids" 3 "$gguf"
STRATA_Q4_PHASE_TRACE=1 STRATA_Q4_PHASE_TRACE_WARM_ONLY=1 \
  "$probe" --hc-check --push8 --split32 --observe-original-r2 "$pack" "$ple" 350000 512 "$ids" "$gguf" \
  > "$r0/split32-phase.jsonl" 2> "$r0/split32-phase.stderr"
PYTHONPATH="$rd/source/bench/qwen4_decode" \
  python3 "$r0/bench/qwen4_decode/head_ep4_phase_trace.py" "$r0/split32-phase.stderr"
```

The native binary is `$r0/qwen4_head_ep4_native_split32_r0`; opt in with
`--expert-bank original-split32 --gdn-profile rows2-commit64 --hc-check --transport push8`.
No runtime GPU gate, filled-context claim, or service deployment is part of
this CPU-only handoff.

CPU verification: remote gfx906 compile/link reused `head-ep4-original-r2`
objects and `build-observe` archives. CPU native policy/layout tests passed
(2,553 cases); 66 retained Python tests passed. The updated phase analyzer
replayed the r2 Push8 receipt (four windows each at T2/T3). Final offline plan
ran under `strace` without `/dev/kfd` or `/dev/dri` access.

Final wave64 kernel metadata (VGPR / SGPR / LDS bytes): narrow GU **87 / 23 /
2560**, Down **20 / 20 / 0**; bulk GU **59 / 42 / 2560**, Down **36 / 18 / 0**.
All are spill- and scratch-free. Fully unrolled bulk GU was rejected before
hardware use (256 VGPRs, 20 spills); bulk-only loop unrolling was disabled.
Final ELF hashes (`elf-sha256-r0.txt` beside the binaries):

| Binary | SHA-256 |
| --- | --- |
| State/plan/observe | `f38e5c8325bd5aeb54c6a5a539220e026136db1a2ba8774c842691c8c11aba90` |
| Cost | `e3cf73d5794ca94c84e1f54da5b9358d2f66505524bcba60943a39cdf4c8eaac` |
| Native adapter | `c0eea6fe5b14286e4bdbb71214d12d814e2784ff597ef997b6f4d17a83df6ea4` |

### Split32 frozen routed differential (R1)

Build `qwen4_head_ep4_split_compare` with the existing Head EP4 runtime option.
`--fixture-check` is host-only. In an owned GPU window, using the paths above:

```sh
cmp="$rd/split-comparator-r1/qwen4_head_ep4_split_compare_r1"
"$cmp" "$pack" 8 - "$gguf"
```

Run once per eligible layer (8–31 for this trunk). `-` freezes 512 distinct
synthetic rows with expert 0 hot, rotating slots, all 256 experts and nonuniform
weights. Alternatively pass a private binary file instead of `-`: concatenate
row-major little-endian `mixed` f32[512,2048], `ids` i32[512,8], `probabilities`
f32[512,8] from the same layer and request, no header or padding. No recapture
or rerouting between arms. Keep private captures out of Git.

One visible gfx906 device suffices: the probe serializes four logical owners,
reusing a bank allocation and scratch. It calls the runtime's actual `Model::layer`
for each profile and `qwen4_split32::produce` versus original modulo EP4
`qwen4_ep4_experts` in 64 T8 windows (native Q8_1, deliberately **not** MMQ).
The native hidden diagnostic reads `native_expert_grouped`'s scratch after three
aligned FP32 arrays and scatters grouped rows by `plan.dst`; recheck this offset
if native scratch changes. Compare hidden Q8 symbols and half scales, all 4096
unweighted Down rows and 512 weighted outputs. Host FP32 pair-tree addition
models the rank reduction; this does not exercise transport, commit or abort.

Require byte-exact Split32 T512 vs every T8 slice plus first/last T1/T2/T3/T9
for hidden, parts and local weighted outputs. Rank 2 tests 18 actual bad routes
(-1, 256, duplicate at either endpoint, T8/T9/T512) for producer status and
finite affected output with poisoned parts. Native differential screening bounds
are provisional, not calibrated quality claims: ≤0.01% differing symbols and
scales separately, relative L2 ≤0.001 overall and ≤0.02 per row for Down and
weighted outputs. Inspect all reported errors even on success. A nonzero exit
or missing `complete` is not a pass. Still require full40 state and quality checks.
