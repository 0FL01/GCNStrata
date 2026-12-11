# Multi-GPU execution on gfx906

A placement profile binds physical devices, peer access, model tensor formats, memory budgets and scheduling. Four gfx906 devices with the same advertised VRAM are not automatically interchangeable with another topology. Inspect actual owner assignments and resident allocations before comparing workloads.

## Qwen layer partitioning

Native Qwen uses `--layer-split` boundaries to assign contiguous layer ranges. `--pipeline-windows` controls overlapping verifier windows; it is not the number of GPU owners. The observed Stock T1 R3 deployment has boundaries `10,23,36`, four owners and two windows. That is a dated profile, not a default for another model or device count.

Each stage owns its persistent weights, cache and workspaces. Transfers, CPU expert work, MTP and prefill borrow/reuse interact with that ownership. Preserve stream/event ordering and drain outstanding work on success, STOP and exceptional unwind. A nonowning alias must not free storage or outlive the owning phase.

Greedy raw-ID comparisons should fix the adaptive placement policy and use identical residency/precision. Record per-stage slots, reserves and actual dispatch; old log counts are historical evidence rather than a live cache map. Useful Stock T1 and Loop paths remain separate experiments.

## Inkling TP2 and DualTP

Inkling's qualified V8 profile uses a TP2 target pair and DualTP stage work on the other pair, with resident experts, attention helpers and distributed output projection. Native DFlash2 verification has its own state and numerical obligations. The ordinary TP2/head/attention fallback paths remain part of the retained engine.

The [V8 summary](../bench/results/2026-11-27-gfx906-inkling2-v8/README.md) specifies its measured profile. Reproduce its source/ELF, target and drafter formats, context, KV representation, peer topology and resolved controls before a matched comparison. Loading its configuration with a new executable does not repeat that qualification.

## Tests and operational gates

See [RESEARCH_RUNS](RESEARCH_RUNS.md) for matched measurement and state checks. Exercise prompt processing, generation, long-context restore, STOP/drain and cache reuse for the affected placement. Count route takes and fallback/refusal outcomes. Kernel throughput alone does not measure overlap or client latency.

Shared hardware requires its current lease and identity guard. Production selection and installed launch scripts remain external to a source cleanup; [OPERATIONS](OPERATIONS.md) records those dependencies.

## Previous documentation

The [pre-cleanup guide](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/MULTI_GPU.md) is retained in Git history. Its platform recipes, defaults and benchmark results describe that source revision and their original measurement conditions.
