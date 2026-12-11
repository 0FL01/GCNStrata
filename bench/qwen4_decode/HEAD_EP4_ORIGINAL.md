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
