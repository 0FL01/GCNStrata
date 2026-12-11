# Goal: remove unused indexer V without silently misreading state

Status: complete
Source: user2026-09-11 separate memory experiment #28330; shared campaign constraints in `2026-09-11-next-incremental-optimizations.md`.

## Objective and boundaries
Independently qualify measured memory reduction by omitting only unused indexer V. Preserve real attention K/V, target/draft q4_0, private ownership, MTP2 and ranked112/2. No pooled summaries, cache resizing or promised TG gain. Source-only work can proceed during dummy timing; NO competing compilation/GPU/profile until that timing series ends.

## Required outcomes
- R1: donor and actual allocation/readers understood; construct minimal independently selectable change.
  - Source: unused-V section.
  - Acceptance/evidence: donor311d4211bf1611ff7ca6b67035a4a07c79766efc changes indexer-private MLA dimensions only; actual K shape/stride/type unchanged, no V readers, actual per-device bytes counted.
  - Status: verified
  - Evidence: actual serializer/allocator inspection observed13 unused q4_0 V roots (target12 + draft1), each[256,131072,1,1],18874368 logical bytes. Removed logical234MiB:108MiB onROCm0,126MiB onROCm1. Actual aligned buffers shrink113247744/132122368B, total245370112B, matching removed tensor payload+verified HIP row-padding/alignment. All remaining K and real-attention shape/stride/type/owner/bytes match exactly (`allocation-comparison.json`).
- R2: numerical and serialization compatibility qualified.
  - Source: explicit K/logits/reuse/restore/rejection and old/new state warning.
  - Acceptance/evidence: same-mode full/partial state and MTP rollback work; incompatible old/new layouts rejected explicitly, never silently shifted into subsequent sections. Ordinary unrelated cache formats unchanged. Runtime normal MTP, structured retrieval and API checks pass.
  - Status: verified
  - Evidence: 100 canonical live tensors bit-identical each for cold/reuse/after-restore; same-mode save/erase/restore whole-file SHA equal (274710676/246379972B); new reader rejects legacy with HTTP400 and legacy reader rejects new blob, both verified before normal restoration.
- R3: measured independent memory decision and release/rollback.
  - Source: user adopt profitable solution, memory-specific acceptance.
  - Acceptance/evidence: actual byte reduction agrees with removed V tensors and safe peaks, no other tuning changed, qualified final source/image and normal MTP runtime. Otherwise retain previous accepted config and document failure.
  - Status: verified
  - Evidence: normal MTP/API qualification passed (stream/cancel/tools/retrieval64k, forced all-reject with 94 drafts/0 accepted, normal restore plus 64-token smoke with 42/42 accepted). Final service is image be4163bc3aa149f04ca66c95b207d159f1210f955d5878efd6e8f35a939c26d9, health ok, idle 131072 speculative slot, exact B config. Source master/origin 62d3068d82683d9a6c966eb318af7669a70771f1 (implementation c9b422619 plus FEATURES.md only); feature branch pushed, master sync 0/0, protected dflash unchanged. Rollback is the accepted dummy image 96b3a8f with the same preset minus LLAMA_INDEXER_NO_V.

## Change envelope / concrete compatibility blocker
- Expected: `src/llama-memory-hybrid-idx.cpp`, focused tests/registration.
- Source inspection already shows generic KV state data writes v_trans+layer count, all K records, then present V records; V presence is not tagged. Removing V without a discriminator can make old state bytes be read as later memory sections. This blocks R2, not permission to ignore legacy blobs.
- Minimal permitted expansion: internal KV serialization header/check (`src/llama-kv-cache.{h,cpp}` if needed). Prefer a reserved non-boolean layout flag in the existing checked uint32 header for the custom no-V indexer only: old boolean readers reject it; new reader rejects old boolean header for that layout. Existing true MLA and ordinary attention state must retain old encoding. Verify against exact code before implementing; no broad session-version bump or public C API required by this plan.
- Add an opt-in diagnostic environment switch checked before indexer construction for same-source memory A/B. Off must preserve baseline allocation and encoding. No changes to weights, `.env`, persistent KV format or source branch protection.

## Current checkpoint
Closed. Qualified no-V image active with normal MTP2; diagnostics removed; source published. Rollback is the accepted dummy image/config in the artifact directory.

### Diagnostic corrections (not production regressions)
- Initial POST slot action failed at router because model must be in JSON body, not just query; corrected and resumed without replaying completed cold/reuse requests. Original failure log retained.
- First full-restore response invalidated a harness assumption: accepted R reprocesses all16384 tokens, because slot save files do not retain earlier server recurrent checkpoints (server-context.cpp3372–3407). Ordinary in-process prefix reuse still reevaluates4. B must match R's observed restore behavior, not an invented fast-restore guarantee. R-restored response preserved; no repeated generation to repair this check. Repeated only state I/O to save direct action records and whole-file SHA proof; original R.initial.bin retained.

### Source-only prototype, 2026-09-11
- Worktree: `/home/bench/src/mx-llama.cpp-indexer-no-v`, branch `perf/indexer-no-v`, originally02e853a44, now320bec8ae after dummy acceptance. Uncommitted. Historical initial source-only checkpoint below; current build/verification status above is authoritative.
- Exact `LLAMA_INDEXER_NO_V=1` is sampled before the private indexer hparam overrides. Only non-MLA models opt into the donor's two MLA dimensions; unset/0/other values preserve baseline. The internal KV constructor receives an explicit custom-layout flag. No ancestor `rope_type` or pooled changes were imported.
- Raw K still uses `n_embd_head_k(il) * n_head_kv(il)` with the pre-existing single indexer head. Neither this expression nor its tensor creation uses the two MLA implementation dimensions. The Qwen4exp indexer consumer calls `cpy_k`/`get_k`; source search found no indexer V consumer.
- Important correction to the proposed header guard: baseline `state_read_data` compares `this->v_trans != (bool) v_trans`, so a nonzero reserved bit alone does NOT reject a transposed old reader. The custom writer sets bit 2 in that word AND bit 31 in the already-checked layer-count word. The latter forces both old reader modes to fail the exact layer-count check before K/V reads. New readers compare both encoded words exactly. Valid ordinary/true-MLA words remain unchanged; custom readers reject legacy nonempty blobs.
- Rejection is before importing indexer tensor payloads, not transactional preservation of the entire destination: existing full restore clears buffers before metadata/header parsing; hybrid restore processes attention/recurrent first and drops the restored sequence/all caches on failure. Empty streams carry no tensor-layout header and are safely compatible. `PARTIAL_ONLY` excludes attention/indexer and remains recurrent-only.
- Added `tests/test-indexer-no-v.cpp` and internal-test CMake registration. Planned checks use actual CPU buffer sizes, Q4_0 K shape/strides/type and real-attention bytes, independent target/draft metadata models, full/fragmented sequence roundtrips, recurrent-only partial gating, on/off rejection through production KV and hybrid serializers, no indexer payload import/no following-section consumption, and unchanged ordinary/true-MLA headers (including transposed F16 coverage). The test also records the exact baseline header predicates; it does not compile a separate historical reader.
- Test assumptions: 64 CPU cache cells, synthetic byte payloads, one selected target/draft layer, two sequence IDs, recurrent layers filtered out. This is allocation/serialization coverage, not logits, MTP rollback execution or a production-context memory measurement. CPU checks are now passed as above; real-model gates remain separate.

## Completion
Verified memory-only adoption: 234MiB logical / 245370112-byte actual allocation reduction with exact remaining metadata, bit-identical live tensors, explicit cross-version rejection and full normal MTP/API qualification. Published source master/origin 62d3068d8; final runtime is the qualified no-V image with diagnostics removed. No throughput claim. Stop.
