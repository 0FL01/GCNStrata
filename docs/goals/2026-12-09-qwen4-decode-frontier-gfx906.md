# Qwen4 gfx906 decode frontier — 200+ tokens/s

Status: active implementation and hardware research. Started 2026-12-09.

## Goal and acceptance

Reach **at least 200 pooled generated tokens/s, single stream, on actual
AgentOps tasks** with the current Qwen4-35B-A3B UD-Q4_K_M abliterated target on
four gfx906 cards with 16 GiB each. Parallel-request aggregate throughput and
selected synthetic prompts do not satisfy this goal. Measure live task TTCR,
frozen exact request replay and prefill, retaining explicit task failures.

The outcome must include the working binary, actual production deployment,
implementation and reproducible evidence in `main`, and maintained correctness,
capacity, residency, tokenizer/quantization and other significant properties of
the qualified production profile. The previous prefill goal is closed; its
results and negative findings are context, not a reopened objective.

## Execution contract

The user explicitly authorizes production downtime, architecture changes and
direct integration of qualified improvements into `main` and production.
Operate autonomously in long cycles:

**Profile → hypothesis → executable prototype/benchmark → measure → analyze →
implement → E2E → commit/push main → production → profile again.**

Start with hardware profiling and the Qwen4 DFlash2 port while independently
probing a stronger verifier architecture. The plan is a navigation aid and may
change with measurements. Research includes code and execution, not only reports.
After failures, establish the mechanism and revise the hypothesis; do not repeat
rejected variants without new evidence. Reprofile substantial improvements and
use the deployed result as the new baseline. Use the independent `general` agent
to review important hypotheses, implementation and interpretation, and delegate
parallel RECON when it shortens the critical path. Continue architectural research
toward the actual throughput goal. Preserve significant evidence and remove only
owned, exhausted temporary artifacts.

Keep isolated worktrees and the installed guard/lease/identity/recovery contract.
Do not interfere with an existing owner. Prior authorization covers this goal's
necessary lifecycle operations; a stale selection binding is not permission to
bypass its check. CPU models and donor measurements are not hardware evidence on
this target. A change of arithmetic order needs explicit correctness qualification.

## Starting identities and evidence

- Main at task start: `fcfd761b1b748d15010076f3e80b7a41cb4f2e66` (newer than
  supplied `e3d5227fe864721c9f42b04a38cafb75163a3cc9`). The newer main fixes
  deterministic AgentOps tool feedback and fresh selected references.
- Qualified HC source: `6a9d326bc2dbf5e52d28d6a436cabd4428495e70`.
- Production ELF SHA256:
  `f78908ac11dcafd5f9c3579fc3f30bcd973df15c9ff0fda8a90dafd7d3dedc8d`.
- Production config SHA256:
  `24a11209df5557c685870457b2e017285ca03f15214db528f15b02f22b765276`.
- PP4 split10/20/30; spec4; pipeline-windows0; INT8 KV; context350000;
  all10240 experts resident; HC SMALL+weights-only HPA. Production PP64K ~2824.
- Supplied qualified frozen AgentOps replay:28 requests,12993 generated tokens,
  7888/15315 accepted/offered,184946.9 ms decode, **70.2525968264 t/s**.
  Context678–6701, acceptance51.51%. Pooled rate is total actual generated
  tokens divided by total native decode time.
- Anchor proxy5105 rounds,2.545 output tokens/round,36.229 ms/round is an
  offline estimate. Replace with counted runtime windows and depth distribution.
  The200 target requires5 emitted tokens/25ms or4/20ms. Perfect spec4 acceptance
  at the old estimated latency cannot close the goal.
- Historical closure and private original replay are retained under the supplied
  nc-lab paths. New private raw inputs, traces and lifecycle receipts belong in
  `qwen4-decode-frontier-private-20261209`; publish compact evidence without
  credentials, private request content or access routing.
- Harness v4 now has a fresh qualified HC live/replay reference. Preserve the
  old frozen28 request corpus, but do not relabel old live TTCR as harness v4.

## Current plan and discriminators

### P0: measured round and hardware critical path

Run the actual production ELF on actual AgentOps input IDs and the exact replay.
First collect low-perturbation `STRATA_DECODE_TIMING`, `STRATA_SPLIT_TIMING` and
`STRATA_SPEC_DEPTH`, then diagnostic `STRATA_VERIFY_PROFILE` and clean-path GPU
trace. Attribute draft, verifier by owner/operator, GDN/QSA, HC, routed/shared
experts, head, commit/rollback, host launches, P2P and waits. Record actual T1/T2/
T4/T8 routes, accepted depth, unique expert reuse, resources and device timelines.
Write and execute kernel/chain benchmarks. Keep diagnostic timing separate from
clean end-to-end performance and quantify their relationship.

Known profiler caveat: `prof_on_` disables several GDN/shared/fused fast paths.
The existing commit timer's process-static event pair is not an adequate
per-device PP4 timing oracle; inspect or fix ownership before interpreting it.

### P1: Qwen4 DFlash2 and speculative architecture

Port the donor at `webzone/strata-gfx906@57471502fcea7db6c958c67e86915ee92ab50b7d`
and the checkpoint `RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`.
Actual header:395.16M BF16 parameters, hidden2048,5 layers,Q16/KV2/D128,block8,
window2048,selector rank256/top16. Required block-input taps20/24/28/32/36
belong to GPU2/3. These are the donor's HC-mixed inputs, not residual means or
an additional normalization of those inputs. The existing width2560 Qwen3.8
implementation cannot be enabled unchanged. Confirm target/drafter tensor and
tokenizer compatibility, quantized selector/head, tap lifetime/transport and
commit-only context. Obtain actual AgentOps acceptance/latency early. Explore
depth/window/placement and a stronger speculative design when measurements
support it. Donor137.6–138.5 t/s uses another checkpoint/quantization/hardware.

### P2/P3: verifier architecture and narrow execution

Prioritize EP2×PP2, EP4 and selective TP according to measured cost. Preserve
whole expert quant bytes and original top-k contribution slots; canonical FP32
reduction cannot be replaced by rank-grouped summation. The retained CPU ordered
gather passed4194304 comparisons, while naive regrouping changed908879 words.
Offline T4 weight reuse speedups1.767/2.873/2.943 and PCIe payload estimates are
proxies, to be replaced by actual decode captures and GPU chains.

Measure narrow K-quant MMVQ/DP4A, persistent layouts, activation quant reuse,
grouped experts, fused GDN, QSA, HC and whole-window graph execution. Prior
prefill4096 failures do not reject T1–T8. Adapt distributed head only after
checking actual Qwen4 geometry/quant format. Do not spend the main budget on
small kernel gains while a dominant architecture bottleneck remains.

Donor pins: `mxxm-t/mx-llama.cpp@557a6068f4c5c8fb0ba9982d2a912eeeb2dcaa08`,
`sixvolts/llamacpp-gfx906-furnace@9e48825174260fe90190fbfeb80db46e024bcfe9`,
and llama.cpp PR33695. Retained native-planar fixtures and compressed layouts
are reproducible component inputs, not decode-speedup evidence.

### P4: overlap and parallel speculative windows

Revisit retained decode-arch/TP/specv6/wide-verifier/penalty-aware goals and
amude experiments for mechanism reuse: PW2/MTP, provisional context, zero-lag
drafter/verifier overlap, early taps and independent drafter placement. Qwen3.8/
Inkling observations do not establish Qwen4 results. Count wasted speculative
work and verify STOP/reset, rollback and canonical committed state.

## Journal

### Initial source and operational reconciliation

Created a separate worktree from current main. Independent DFlash2 implementation,
verifier executable RECON and `general` review are active. Read-only host check
found the earlier final-combined harness-v4 qualification still holding the GPU
lease; production selection remained qualified HC, while its service was absent
during the candidate window. This goal does not interrupt that owner. Prepare
profiling and implementation, then re-read the actual selection and recovery
binding before acquiring hardware. No speedup or deployment is claimed here.
