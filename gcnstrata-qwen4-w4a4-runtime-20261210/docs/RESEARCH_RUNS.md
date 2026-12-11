# Reproducible research on gfx906

Read the [goal map](goals/README.md) and [hypothesis ledger](goals/ledger.md) before choosing an experiment. They record positive and negative outcomes with their conditions. Deployment entries are dated observations; inspect the actual selected source, ELF, weights and configuration before using one as a baseline.

## Bind the workload

Qualify Qwen4Exp and Inkling-2-Mini separately. Record the source commit, executable hash, target and sidecar identities, tensor quantization, tokenizer, resolved arguments/environment, context, sampling, CPU/GPU placement, expert residency and session mode. Qwen Stock T1 and Loop, Inkling TP2 and DualTP, and different precision profiles are distinct experimental conditions.

For scheduling or allocation changes, collect actual dispatch and placement evidence. Compare deterministic raw token IDs, committed state and explicitly defined raw regions. Exercise SAVE/RESTORE, STOP/drain, cold and reused cache, speculation and error cleanup where affected. CPU oracles and source analysis do not establish device parity. A configured context limit is not a successful long-context qualification.

A performance comparison uses matched controls and candidate workloads with the same model, precision, context, placement and output policy. Keep pair-level PP, TG and client-wall results, including failed arms. Component throughput is evidence about that component; it is not an end-to-end speed claim. Preserve natural EOS and record any truncation. An enabled flag with no dispatch hits does not explain an observed gain.

## Safe hardware work

Use an isolated checkout and the deployment's current guard/lease/recovery contract. Idle status, current source/config/ELF identity and a free lease are required before the controlled experiment. A no-device CPU-only HIP build may still contend with production CPU experts and remains subject to its guard. Do not bypass identity drift, interrupt requests or substitute an older selected-profile verifier.

On the maintained four-card system, qualified profiles and operational control live in the [external control-plane runbook](https://github.com/0FL01/strata-mi50-lain/blob/master/docs/RUNBOOK.md). Repository cleanup does not select or restart production. Build/host tests can run on a separate CPU machine without those workloads.

## Evidence and previous work

Use the [immutable evidence catalog](EVIDENCE.md) to hydrate archived receipt paths. Keep original manifest hashes and the distinction between an original failure, a later narrower diagnostic pass and full qualification. Default-off or PARK OFF does not establish dead code.

The former upstream P100 research examples are preserved [at the cleanup base](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/RESEARCH_RUNS.md). They are historical method references, not current gfx906 performance or supported hardware instructions.
