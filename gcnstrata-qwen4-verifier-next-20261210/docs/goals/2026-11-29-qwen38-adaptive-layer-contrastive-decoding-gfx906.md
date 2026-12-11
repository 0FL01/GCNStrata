# Goal: Qwen3.8-Flash-Next — Adaptive Layer Contrastive Decoding on gfx906

Status: active
Source: 2026-11-29 user request, §§1–5
Last updated: 2026-11-29

## Objective

Measure whether contrast against the target's intermediate representations improves B3 Abliterated reasoning, coding and AgentOps on four 16 GiB MI50s. Ship only a candidate whose task-level and deployment qualifications support it.

## Execution Directive

Complete the Required Outcomes using the measured evidence below. Take the smallest experiment that distinguishes the live hypotheses. Replan on observed evidence. A token replay is not an autoregressive evaluation; an experimental binary is not a release.

## Frozen Contract

| ID | Source | Acceptance and primary evidence | Status |
|---|---|---|---|
| R1 | §1, §5 | Verified literature/code recon; real, aligned B3 tapes at L24/32/36/40/44/48, including output HC, full-vocabulary dynamics and stratified reference-token analysis. | in_progress: sparse ladder witnessed; targeted late depths remain |
| R2 | §2 | Reproducible fixed, LoopCD-margin and DoLa-style replay; selected recipes tested with fresh autoregressive trajectories. | in_progress: first screened policies ran; no release candidate |
| R3 | §3 | For a demonstrated quality candidate, measure logit-space vs one-head Q6_K numerical error and head/kernel/exposed time; qualify sampling, penalty, speculative acceptance and promotion on guided target law. | pending quality gate; CPU Q6_K/Q8_1 witness already proved one-head differs |
| R4 | §4 | Separate dev and held-out executable coding, reasoning and tool/agent evaluation, paired by task/seed/config; report correctness, step/token costs, TTFT, decode/acceptance and seconds per solved. | in_progress: runnable split harness; limited actual dev pilot, wider tests remain |
| R5 | §5 | Versioned, reproducible receipts and checkpoint history here and in `artifacts/qwen38-layercd-20261129/`; commit/push confirmed engine changes and control repo. If qualified, release, deploy and verify health/auth with documented rollback; otherwise leave production unchanged. | pending |

Constraints: real B3 weights and gfx906 ×4; no training or weight edits; existing output HC/head first; preserve stock behavior when disabled; lab binaries not deployable; any GPU window must restore and verify production. Keep token and task quality, latency and speculative acceptance as distinct outcomes.

## Change Envelope

- GCNStrata clean worktree from fresh `origin/main`; native Qwen verifier/head/sampler and experimental bench first; serve/spec/cache integration only for a confirmed candidate.
- This journal, project artifacts and, after qualification only, authoritative release/runbook entries. Keep raw large tapes on benchmark host; publish manifests/aggregates and the recipe, not weights or sensitive traffic. Preserve unrelated dirty worktrees and control-plane changes.
- GPU on `benchmark host`; offline CPU for replay and oracles. Use only authored or benchmark prompts and isolated executable evaluation. No model or API credentials in receipts.

## Current Checkpoint

- Closes: R1 late-depth localization and the next R2 candidate screen.
- Action: keep L44/L48 controls; add L45/46/47 in the same `pre(l)` residual seam, and compare layer pairs against explicit final-only scaling before penalties. Use more development trajectories and run the corrected tool frontend with a non-saturating reasoning budget. Do not spend held-out samples choosing policy.
- Evidence: stock `memcmp` plus per-domain aligned ranks/calibration and task replays. Drop positive LoopCD with low-margin-only gating unless the late-depth witnesses overturn the observed failures. Do not optimize the measured L44 policies for production; if no task-level signal survives the corrected expanded dev runs, document a measured no-go before allocating an optimization window.

## Current State

- Fresh GCNStrata `origin/main` and production ELF source agree at `e65bb8ed` (V7 context384, `29c7b518…7be1c`). No runtime selection changed. Both lab ELFs are diagnostic-only. Control-repo research and scripts published at `26be5f3`.
- The control repo and its original `Strata/` checkout contain unrelated changes; neither is a staging area for those changes.
- [RECON, quantities and replay](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/qwen38-layercd-20261129/README.md): 328 B3 rows at six depths, L48 `memcmp`, stock and capture logpos identical. Full-vocab CPU replay on 207 assistant targets: stock 134/207, L44 margin `.25` 127/207, DoLa L44 119/207, interpolation 136/207 (mainly prose; reasoning −4). `.75 × z_final` yields most of the latter NLL change overall and beats it on reasoning/coding. The pilot has no established positive LayerCD quality signal.
- 32-row independent CPU Q6_K/Q8_1 oracle: reread native L44/L48 within `4.77e−5`; adding 20 low-gap L48 rows exposed two top-ID flips between the one-head and dual-head distributions (`ω=.1` and `.3`). No one-head GPU kernel/exposed timing or speculative acceptance was measured.
- Output HC ablation on 36 real readouts: independent mixer reconstructs the native activations within `1.19e−4`; RMS-matched raw mean retains only 3/12 native L44 top IDs vs 9/12 for weighted per-stream RMS without gating. Do not substitute DFlash2 averaged taps for the canonical lens.
- [Autoregressive evidence](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/qwen38-layercd-20261129/guide/paired.json): 12 pairs across 3 dev cases × 2 sampling settings × 2 guide variants, single seed 17. 10 diverge; no paired solve wins or losses after the standalone coding regrade. All reasoning runs capped; the archived tool adapter leaked the terminal sentinel into history. Its parsing is fixed but clean tool re-run, broader coding/agent tasks, multiple seeds, held-out and MTP remain outstanding.
- [Both original V7 runtime files and live ELF verified after the second window](https://github.com/0FL01/strata-mi50-lain/blob/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/qwen38-layercd-20261129/guide/window.log); `auth=42`, unauthenticated `401`, selected model healthy. No LayerCD deployment.

## R&D Handoff

- Distinguish representational sharpening (probabilities/ranks) from actual correction of a reference token and from solved tasks on changed trajectories.
- First compare native logit contrast to stock; hidden extrapolation is only algebraically equivalent **after** final normalization in a linear head, not in the actual Q6_K activation quantizer. Same-row final-pair confidence itself costs a final projection unless estimated or reused.
- Check outputs under the separately pinned artifact directory and the benchmark host lab; no source release or production change before qualification.

## Checkpoint History

- 2026-11-29: R1 capture and CPU R2 replay passed; prioritise late depth and calibration over scaling expensive early-layer selectors. First restore guard assumed a stopped container would still exist; recreated the unchanged V7 after device drain and verified health/auth/SHA. The guard now handles an absent container.
- 2026-11-29: numerical one-head test shows a small but nonzero quantization gap. Serial native R2 lab guide built as `7f461cb1…8511`; no main push or release for a diagnostic ELF. Runbook selection unchanged.
- 2026-11-29: AR dev pilot completed, showed changed trajectories but no paired solve gains and lower observed decode rate. Corrected terminal token handling and kept the original tapes and transcripts; move to late-depth and calibration controls, not R3 speedup/deploy for either L44 policy.
