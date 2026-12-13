# GCNStrata engineering contract

## Product and objective

The active product is a **Qwen4 text-first native runtime on four Vega20 / gfx906 GPUs**. The performance objective is **at least 200 generated tokens/s, single stream, on correctly completed real AgentOps tasks**, with useful time to correct result (TTCR), working 350K context and warm prefix continuation.

Start with the [compact execution context](docs/goals/2026-12-09-qwen4-decode-frontier-gfx906.md), [handover](docs/HANDOVER.md), and the affected source. The [ledger](docs/goals/ledger.md) records decisions; [operations](docs/OPERATIONS.md) records deployed identities. Historical journals and receipts are available through [EVIDENCE](docs/EVIDENCE.md); reading them all is not a prerequisite.

The owner's architectural reset on 2026-12-11 supersedes historical architecture and compatibility requirements:
- PP4 is the current production baseline, not a required execution architecture. The next task is to find an architecture capable of the objective, rather than accumulate small PP4 optimizations. Full replacement of execution architecture, ownership, scheduling, memory layout, speculative verification and numerical arithmetic is authorized.
- Native arithmetic first. Different reduction order, quantization and old-target token IDs are acceptable when the new target is internally coherent and real task quality is retained.
- Modality bank rebinding, Resident Dual/host-one, legacy MTP1207 alternates, old SAVE layouts and old release recipes are not Qwen4 product obligations.
- Do not build campaign controllers, numerical qualification frameworks or compatibility matrices to replace removed ones. Use the existing benchmark, permanent harness and installed deployment tools.
- Keep useful unfinished implementations in Git refs until they are ready. Closed negative paths belong in history, not in the active runtime.

## Hardware and correctness constraints

- Build the maintained GPU graph with `STRATA_HIP_GFX906=ON` and `CMAKE_HIP_ARCHITECTURES=gfx906`. CUDA-shaped sources and APIs are compiled through `include/strata/platform/hip_compat/`; their names do not identify unsupported NVIDIA code.
- Hardware is four Vega20 / gfx906 GPUs with 16 GiB HBM each and about 121 GiB usable host RAM; up to 80 GiB host RAM is available when it helps measured AgentOps performance. Production currently uses PP4 and all **10,240 experts resident**. Its partitioning, placement and residency policy are baseline facts, not constraints on a replacement architecture. Respect actual ownership, tensor extents, stream/event dependencies and allocation lifetimes.
- Inspect actual target and drafter tensor inventories before deleting quantization code. GGUF type numbers describe external inputs; changing new runtime/session representations does not authorize misreading those inputs. A filename is not a tensor census.
- A new numerical target must have deterministic own semantics, coherent accepted-prefix commit/rollback, compatible checkpoint restoration and correct STOP/recovery. Do not compare uncommitted scratch bytes as canonical state.
- Production Swift R23 must keep [resident CPU vision](docs/OPERATIONS.md#current-production): `--vision`, `gpu=false`, `elastic=false`, no idle unload. Verify an authenticated image and tool call, not just text health.
- Keep the current production/rollback cache policy: `--prompt-cache 6 --prompt-cache-every 16384 --conversation-cache-mib 0`. A replacement must retain effective warm prefix reuse and 350K continuation with its own coherent state semantics. Cache0 is allowed only in an explicitly marked cold benchmark, never ordinary serving or rollback.
- `strata-poly` is the separate existing Inkling engine. Do not make its historical profiles a Qwen4 release gate or rewrite it during Qwen4 work. Verify shared changes against its compile/link and relevant functional dependencies.

## Execution and validation

Use [one native benchmark route](bench/qwen4_decode/README.md), the unchanged [permanent AgentOps harness](tools/agentops/README.md), and the [installed deployment route](docs/OPERATIONS.md).

Current profiler checks describe the measured PP4 baseline; they do not impose PP4 on future runtime designs. Adapt the existing profiler when a replacement needs different ownership accounting. Do not create another research or qualification framework. Previous EP/TP and speculative implementations remain useful architectural evidence; a failed implementation is not a permanent ban on its architecture.

Choose checks according to what changed. Source/dependency cleanup needs compile/link and meaningful host regressions. Arithmetic, scheduling or state changes additionally need affected own-state/rollback/STOP and actual hardware execution before promotion. CPU success is not hardware qualification. Actual filled-context evidence is different from allocating a 350K buffer.

A production improvement requires unchanged task/oracle outcomes, measured native decode and actual TTCR, working warm continuation and its own replay where relevant. Keep cold results separate from warm results; component gains do not add up to a measured model gain. Reuse completed gates for an unchanged executable/runtime instead of rerunning them for paperwork.

Before hardware work, inspect the real service, source/ELF/config and owned processes. Use the installed lifecycle tools, close owned jobs and restore the cache-enabled selection. Do not interrupt unrelated requests or kill unknown GPU holders. The owner reset explicitly retires the legacy compatibility obligations listed above.

Inspect worktree status before edits. Commit completed work, integrate it into `main`, push `origin/main`, and leave the main checkout clean. Preserve unfinished useful code in explicit archive refs. Never commit credentials, private keys, live request payloads or model weights. Access instructions are referenced in the handover.
