# AGENTS.md

GCNStrata specializes in **gfx906 / Vega 20** and two target model families: **Qwen4Exp** (`qwen4exp`, Qwen3.8-Flash-Next and compatible derivatives) and **Inkling-2-Mini** (`inkling2` / compatible `inkling2_loop`). Native `strata` owns Qwen execution; `strata-poly` owns Inkling execution. CPU expert kernels, preparation tools, vision/drafter sidecars and host tests are retained where those engines need them. Other hardware and target model families are outside scope.

## Read before changing execution

Read [the goal map](docs/goals/README.md), [the ledger](docs/goals/ledger.md), [operations](docs/OPERATIONS.md) and the affected source. Historical receipts describe their own source, executable, weights, quantization and resolved profile. The observed Qwen Stock T1 R3 deployment and historical Inkling V8 qualification are different baselines; current HEAD is a third identity. Old README benchmarks are not a current deployment contract.

Use isolated worktrees. Inspect `git worktree list` and `git status -sb -uall` before resuming; leave other dirty trees and untracked research intact. Keep durable hypothesis decisions and compact, reproducible evidence in this repository. Large historical blobs are restored through [the evidence catalog](docs/EVIDENCE.md).

## Architecture invariants

- Build gfx906 with `STRATA_HIP_GFX906=ON` and `CMAKE_HIP_ARCHITECTURES=gfx906`. This enables the CUDA-shaped source graph through `include/strata/platform/hip_compat/`. CUDA names do not prove an NVIDIA-only path.
- Retain each quantization format required by actual target, drafter, PLE, dense and vision tensors. A model filename is not a tensor inventory; mixed models and metadata-only first shards are real cases.
- Preserve native SAVE identity, numeric format IDs, tokenizer metadata, exact reduction order and allocation ownership. The native gfx906 session backend label is historically `cuda`, while serving configuration uses `hip`; cosmetic relabeling changes identity. `tokenizer.ggml.pre=qwen35` belongs to retained Qwen4Exp.
- Preserve current KNOWN PP4, role-view and C2/C3 direct-HIP phase-heap work until its consumers and qualification are understood. PARK/default-off does not establish dead code. Retire a retained-scope experiment only with a concrete reachability, correctness, replacement, performance or maintenance finding.
- Validate actual dispatch and placement before interpreting a measurement. Cache sizing, ownership, scheduling and session hashes can depend on a control even when a device helper is a no-op.

## Validation and operations

Use host tests, synthetic GGUF fixtures, numerical oracles, configuration admission and isolated compile/link to establish the relevant closure. Device changes require real gfx906 parity, state/restore/STOP checks and matched workload measurements; CPU evidence does not substitute for them. For deterministic token checks use greedy sampling and a fixed adaptive-placement policy, recording the resolved settings.

For significant inference-engine changes after introduction of the permanent
[AgentOps Harness](tools/agentops/README.md), include live task TTCR qualification
and exact request replay where needed before the next production promotion,
alongside kernel, PP/TG and lifecycle evidence. Preserve explicit task failures
and compare matched source/ELF/configuration, tasks, sampling and budgets. The
full task suite is a promotion gate, not a requirement for every microbenchmark.
CPU/mock harness tests do not substitute for a live model baseline.

Follow the installed control plane's current guard, lease, identity and recovery contract before touching shared hardware. An idle sample is not a lease; a stale selected-config binding must not be bypassed. Do not restart, reselect or interrupt production as part of a source cleanup. Bind a new isolated candidate to the actual profile and preserve its rollback identity.

Build and configuration instructions live in [INSTALL](docs/INSTALL.md), [AMD/HIP](docs/AMD_HIP.md), [MODELS](docs/MODELS.md) and [runtime configuration](docs/RUNTIME_CONFIGURATION.md). Model preparation is explicit; it does not install toolchains or select a production preset. Keep documentation factual, with measured results tied to their exact source and conditions. Explain the behavior change and its evidence in commits and reviews.
