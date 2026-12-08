# How GCNStrata executes a model

GCNStrata specializes two MoE model families for gfx906. Each token uses a small routed subset of the model's experts, together with dense attention/mixing, shared projections and model-specific state. Where those experts live and which device owns each phase determine both latency and memory use.

## Qwen4Exp

The native engine can keep hot experts in GPU memory and compute required misses on the CPU, using host storage and transfer scheduling appropriate to the profile. Dense and model-specific work includes GDN, QSA, hyper-connections and PLE/N-gram access. Several GPUs can own different layer ranges and overlap verifier windows.

MTP proposes tokens that the target verifies. The proposal count and accepted state are not interchangeable: the engine must commit only the accepted prefix and restore every affected state correctly. Stock T1 and Loop paths have distinct control and resource behavior. Their measured profiles are explicit rather than selected automatically by a generic hardware wizard.

## Inkling-2-Mini

The poly engine retains Inkling's resident expert, TP2 and DualTP execution, native DFlash2 proposals, attention helpers and distributed vocabulary projection. Extra GPU roles trade memory replication, peer transfers and concurrency. The target, drafter and optional CPU vision encoder have separate metadata and numerical contracts.

## Why sessions and memory matter

Long agent conversations repeatedly restore, extend and reuse prefixes. The fastest isolated matrix multiplication is not necessarily the fastest request once cache ownership, CPU work, transfers, restore and speculative verification are included. SAVE/RESTORE and STOP must preserve committed state and free/reuse storage only after outstanding work has drained.

A configuration binds weights, tensor formats, tokenizer, placement, context and execution controls. Changing one can change both arithmetic and memory. [DETAILS](DETAILS.md) maps the source contracts; [OPERATIONS](OPERATIONS.md) distinguishes observed deployment from historical qualification; [RESEARCH_RUNS](RESEARCH_RUNS.md) describes how to test an improvement.

## Previous documentation

The [pre-cleanup guide](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/HOW_IT_WORKS.md) is retained in Git history. Its platform recipes, defaults and benchmark results describe that source revision and their original measurement conditions.
