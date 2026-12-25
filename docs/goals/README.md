# Goal map

## Active research

**D14 — Native Sparse Decode & Adaptive Speculation**, Dec 25. Four MI50s, MAX, same ordered OFF Fix, H5MX1 and Engram `content-v3` as `d13-eg3.engram` (`54edcf8fb828`), 500K, RAM32, MTP and GPU Vision. T2 is backlogged. Improve useful wall time, not just proposal counts. Preserve generated IDs, target and committed draft digests, including restoration. Measure G32 post-quant routed sparsity and transactions, copy drafts net of MTP and corrected-token scheduling. Do not select on synthetic microprices alone; real Solo and the clean release gates precede deployment.

[D13 — Native gfx906](2026-12-22-nemo-d13.md) · H5MX1 ordered OFF Fix + Engram L1 V3 shipped. Keep Engram fixed on both sides of any subsequent T2 comparison.

[D12](2026-12-21-nemo-d12.md) — [unsteered MI50 plan shipped](../OPERATIONS.md#previous--d12-mi50), steering transfer incomplete. Qualitative reference only, no donor distillation; after [D11 closure](https://github.com/0FL01/GCNStrata/commit/1dc816d3).

## Nemo baseline

[D10 — NemoChonk Nano on four gfx906](2026-12-20-nemo-d10.md) is complete. D11 recurrence is a separate research branch, not a release. Consult the [ledger](ledger.md) before repeating experiments. [Production and rollback](../OPERATIONS.md) track deployments separately: the 2026-12-25 snapshot is `d13-eg3.engram` on unmodified H5, with the matched `d13-eg3.off` as recovery.

## Nemo history

[Architecture and qualification](2026-12-17-nemo-gfx906.md) · [cold prefill](2026-12-18-nemo-cold-prefill-gfx906.md) · [D5](2026-12-18-nemo-d5-decode-gfx906.md) · [D6](2026-12-19-nemo-d6-opencode.md) · [D7](2026-12-19-nemo-d7-speculation.md) · [D8](2026-12-20-nemo-d8.md) · [D9](2026-12-20-nemo-d9.md) · [testbench](2026-12-20-nemo-testbench.md).

## Swift rollback and previous frontier

[Qwen4 single-stream decode frontier](2026-12-09-qwen4-decode-frontier-gfx906.md): **≥200 generated tokens/s on correctly completed real AgentOps tasks**, four gfx906 GPUs, 350K context and working warm continuation.

See [Horizon61](2026-12-16-flow61.md) for the Swift rollback baseline.

## Separate engine

[Inkling / strata-poly](../INKLING.md) is an existing independent engine. Its historical TP2/DualTP and V8 qualifications do not create Qwen4 compatibility obligations.

## History

Older goals, prefill campaigns and model/platform experiments are preserved in [Git at the reset base](https://github.com/0FL01/GCNStrata/tree/dbecb5fc255a3366f764f116ef84050ea7556628/docs/goals) and indexed in [EVIDENCE](../EVIDENCE.md). Their dated status labels do not establish current deployment or current work. The active tree intentionally has one Qwen4 execution context.
