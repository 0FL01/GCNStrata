# GCNStrata architecture and runtime contracts

The product consists of two inference engines on gfx906: native `strata` for Qwen4Exp and `strata-poly` for Inkling-2-Mini. [HOW_IT_WORKS](HOW_IT_WORKS.md) gives the execution overview; [OPERATIONS](OPERATIONS.md) identifies observed and historical profiles. The previous monolithic guide mixed several products, platforms and dated benchmarks. Current feature details live with their source, tests and qualified profile.

## Qwen native execution

`src/program/` coordinates the native engine. Its retained dependency closure includes attention/QSA, GDN, hyper-connections, PLE/N-gram access, mixed-quantized expert and dense projections, CPU expert work, W2 prefill, MTP speculation, multi-GPU scheduling and conversation state. Stock T1 and useful Loop paths have different control and memory conditions. Do not combine their measurements or transfer a cache map between them without validation.

An expert cache is both a storage policy and an execution policy. Residency, CPU worker placement, pinned/mmap ownership, transfer scheduling, speculative width and stage overlap can change the selected work and the memory available to another component. Inspect the resolved profile and actual dispatch before treating a flag as unused.

## Inkling execution

`src/poly/` retains Inkling, DSpark and native DFlash2 components needed by the supported target and sidecars. TP2 and DualTP scheduling, resident experts, distributed head projection, attention helpers and verification share model-specific state and allocation ownership. Required ordinary/fallback paths remain even when a qualified configuration usually selects a faster route. Removing another model's similarly named attention kernel does not prove the Inkling path is equivalent.

## Formats and metadata

Admission checks the GGUF architecture in its role: target, drafter or vision projector. A file named Q4_0 or Q3_K_XL can contain many tensor formats. Keep numeric quantization IDs stable and inspect all shards; a metadata-only first shard is valid. [QUANTS](QUANTS.md) describes the retained-format policy and real baseline examples.

Qwen's tokenizer pre-processing marker can be `qwen35` although the target architecture is `qwen4exp`. Inkling's compatible loop target is not a foreign family. Sidecars are not independent target engines. See [MODELS](MODELS.md) for preparation and admission.

## Configuration and session identity

Explicit configuration carries executable, model/pack, tokenizer, resolved argv/env, placement, context, precision, sampling and cache policy. See [RUNTIME_CONFIGURATION](RUNTIME_CONFIGURATION.md). Setup validation cannot establish numerical parity or reconstruct a missing native pack from a guessed model name.

Native SAVE identity currently uses the backend label `cuda` for gfx906; serving uses `hip`. Changing this string for readability changes the hash. Preserve serialized numeric IDs and ordering unless a versioned migration explicitly handles older states. User SAVE files are runtime data and do not belong in source or evidence archives.

Correctness checks must distinguish raw scratch regions from committed state. SAVE/RESTORE, STOP, suffix reuse, speculation and adaptive placement expose lifecycle behavior that a one-token test cannot cover. Drain work before freeing owned allocations; views do not acquire ownership merely by aliasing the same pointer.

## Interfaces and optional behavior

- [Multi-GPU execution](MULTI_GPU.md) and [helper-device roles](SECOND_GPU.md).
- [Concurrent requests and batch slots](BATCHING.md).
- [DMA helper semantics](BATCHED_DMA.md).
- [Model preparation and serving](MODELS.md), [CPU vision](MODELS.md#sidecar-roles).
- [Research and qualification](RESEARCH_RUNS.md), [goals](goals/README.md) and [ledger](goals/ledger.md).

Keep evidence tied to exact source, ELF, weights and configuration. Historical throughput results do not define a current performance floor, and an isolated kernel speedup does not establish lower end-to-end latency.

## Previous documentation

The [pre-cleanup guide](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/DETAILS.md) is retained in Git history. Its platform recipes, defaults and benchmark results describe that source revision and their original measurement conditions.
