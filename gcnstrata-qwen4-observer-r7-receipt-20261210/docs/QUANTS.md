# Quantization in the retained engines

Format support follows real tensor consumers in Qwen4Exp, Inkling-2-Mini and their required sidecars. A target filename is not a uniform quantization contract. Inspect tensor metadata in every shard and distinguish experts, dense projections, output head, PLE/N-gram data, drafter, KV state and vision projector.

## Actual mixed profiles

The observed Qwen Stock T1 UD-Q3_K_XL profile contains Q6_K, Q8_0, F32, IQ4_XS, BF16, Q5_0, IQ2_S, IQ3_XXS, IQ4_NL and the fork's numeric type 42 (native Q2_0 in the affected tensors). Its first shard contains metadata and no tensors; the other shards and role view carry the payload. MTP and PLE have their own format requirements. “Q3” in the file name is not permission to remove the other formats.

The stored Inkling V8 target is mixed Q4_0, Q4_1, Q6_K, Q8_0 and F32. Its DFlash2 drafter uses mixed Q8_0, F16, F32 and Q4 tensors. The optional CPU vision projector has a separate `clip` architecture and tensor inventory. See [OPERATIONS](OPERATIONS.md) for profile identities and [MODELS](MODELS.md) for role-aware admission.

These inventories establish consumers in those profiles. They do not prove that every other format path is dead: compatible retained derivatives, CPU expert fallbacks and sidecars must be considered before retirement. Conversely, another model family's specialized kernel is not retained merely because it uses a common GGUF type.

## Preserve representation and arithmetic

Keep numeric quantization IDs and serialized session values stable. Native and poly format enums can have similar names but different consumers. Preserve byte layouts, scale handling, activation quantization and exact reduction order when a comparison requires exact outputs. A source-level cast, reassociation or “equivalent” dequantization can change speculative acceptance and state.

Keep native, poly and CPU NVFP4 support separate from retired hardware-specific MMQ instances. Q8 row helpers used by Inkling/DFlash2 remain even when an unrelated attention cache wrapper is removed. CPU tests and synthetic numerical oracles establish their specified representation; device parity still requires the actual gfx906 path.

## Inspect and test

`setup.py inspect` reads metadata without launching the engine. `tools/quant_formats.py` inventories GGUF tensor formats and supports local shard input; consult its `--help` before a remote metadata request. Keep header hashes and source revision with a result, and do not confuse a header hash with a complete weight-file hash.

For a format change, test actual routed/dense shapes, CPU and GPU consumers, mixed format pairs, staging/residency and required fallback paths. Then qualify the integrated model with the same target, drafter, KV precision, context and placement. Kernel throughput is not a measure of whole-model quality or latency.

## Previous documentation

The [pre-cleanup guide](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/QUANTS.md) is retained in Git history. Its platform recipes, defaults and benchmark results describe that source revision and their original measurement conditions.
