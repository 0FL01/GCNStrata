# Goal map

## Completed research

[D11: recurrent depth on H5](2026-12-21-nemo-d11.md) — closed without promotion. [D12](https://github.com/0FL01/GCNStrata/blob/research/nemo-d12/docs/goals/2026-12-21-nemo-d12.md) follows separately.

## Nemo baseline

[D10 — NemoChonk Nano on four gfx906](2026-12-20-nemo-d10.md) is complete. D11 recurrence is a separate research branch, not a release. Consult the [ledger](ledger.md) before repeating experiments. [Production and rollback](../OPERATIONS.md) track deployments separately: the 2026-12-21 02:23 UTC snapshot is D10 H5.

## Nemo history

[Architecture and qualification](2026-12-17-nemo-gfx906.md) · [cold prefill](2026-12-18-nemo-cold-prefill-gfx906.md) · [D5](2026-12-18-nemo-d5-decode-gfx906.md) · [D6](2026-12-19-nemo-d6-opencode.md) · [D7](2026-12-19-nemo-d7-speculation.md) · [D8](2026-12-20-nemo-d8.md) · [D9](2026-12-20-nemo-d9.md) · [testbench](2026-12-20-nemo-testbench.md).

## Swift rollback and previous frontier

[Qwen4 single-stream decode frontier](2026-12-09-qwen4-decode-frontier-gfx906.md): **≥200 generated tokens/s on correctly completed real AgentOps tasks**, four gfx906 GPUs, 350K context and working warm continuation.

See [Horizon61](2026-12-16-flow61.md) for the Swift rollback baseline.

## Separate engine

[Inkling / strata-poly](../INKLING.md) is an existing independent engine. Its historical TP2/DualTP and V8 qualifications do not create Qwen4 compatibility obligations.

## History

Older goals, prefill campaigns and model/platform experiments are preserved in [Git at the reset base](https://github.com/0FL01/GCNStrata/tree/dbecb5fc255a3366f764f116ef84050ea7556628/docs/goals) and indexed in [EVIDENCE](../EVIDENCE.md). Their dated status labels do not establish current deployment or current work. The active tree intentionally has one Qwen4 execution context.
