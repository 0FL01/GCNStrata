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

The independent [R1 compact routed plan/grid](HEAD_EP4_COMPACT.md) has a
CPU-built same-ELF ABBA arm for the heterogeneous bank; R1 is pending hardware execution.
