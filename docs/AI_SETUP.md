# Working on GCNStrata

Start with [AGENTS](../AGENTS.md), the [D10 goal](goals/2026-12-20-nemo-d10.md) and [ledger](goals/ledger.md). The [D10 H5 snapshot and rollback](OPERATIONS.md) describe amude, not what a new build selects. Check the actual service, live ELF, configuration and weights before hardware work. Never pass Nemo weights to the Swift runner.

Use [installation](INSTALL.md) for a standalone build. The [lab uploader](../tools/lab/push-build) sends local edits too; inspect the worktree and keep credentials, payloads and weights out. Record `BUILD.json` with results. Use the [control-plane runbook](https://github.com/0FL01/strata-mi50-lain/blob/master/docs/RUNBOOK.md) for access and `stratactl lab` leases. After a disconnect, reconcile jobs, GPU holders and service health before resuming; never launch a duplicate.

Use the [native runners](../tools/nemo_bench/README.md) and [permanent AgentOps harness](../tools/agentops/README.md). Host tests do not qualify hardware. Compare matched task outcomes, reasoning lengths and TTCR, not raw speed alone. Verify real context fill, warm continuation, state restoration, tools and vision before promotion. Report unexecuted gates and reuse results only for an unchanged runtime identity.

[Swift Horizon61](OPERATIONS.md#previous--swift-horizon61-multimodal-rollback) is a separate rollback with resident CPU vision. [Inkling](INKLING.md) remains independent.
