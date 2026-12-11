# Goal: migrate benchmark host to Qwen3.8-Flash-Next

Status: complete
Source: user-approved migration, followed by stop/report request and the dedicated MTP plan approval with strictly q4_0 draft KV, 2026-09-10.
Last updated: 2026-09-10

## Objective
Serve UD-Q3_K_XL at 131072 context on both gfx906 GPUs in layer mode with RAM overflow, then add shared MTP on ROCm1 with q4_0 draft K/V and two-token drafting, retaining offline rollback. The user stopped the broader optimization phase before approving this dedicated MTP stage.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract
- R1: preserve rollback and retire old runtime.
  - Source: approved plan stage A.
  - Acceptance: old non-secret configs/template and exact image saved before shutdown; weights and secret unchanged.
  - Primary evidence: backup manifest/image archive and idle check.
  - Status: verified
  - Evidence: /home/bench/llama-backups/20260910-qwen38-next-layer contains old-runtime-image.tar, SHA256SUMS, configs, template and rollback-manifest.txt. Slots idle/GPU 0% immediately before approved stop. No secret/weight copy.
- R2: new model serves 131072 context, one slot, both GPUs in layer mode; GPU KV q4_0; PLE and overflow experts in RAM.
  - Source: user hardware/placement requirements and approved stages B/C.
  - Primary evidence: model load/memory logs, authenticated slots/API, long-context functional request.
  - Status: verified
  - Evidence: user confirmed working Next baseline; final authenticated slot n_ctx=131072. Main KV864MiB and indexer324MiB q4_0 on GPUs. MTP-enabled 11931-token retrieval passed. Full 128k prompt ingestion was not tested.
- R3: evaluate applicable TOP_K, expert placement/LRU, sparse QSA, pinned host and MTP optimizations; retain only correct improvements.
  - Source: approved optimization sequence, conditional on compatibility and evidence.
  - Primary evidence: targeted tests and identical-workload A/B; exact incompatibility evidence for rejected candidates.
  - Status: superseded
  - Evidence: user stopped broader tuning to request a report, then approved only the dedicated MTP plan. TOP_K work remains isolated and undeployed; LRU/sparse-QSA/pinned-host changes are not part of this release. Current MTP outcome is R5.
- R4: preserve API access/alias, verify streaming/cancel/multiturn and finalize reproducible image/source.
  - Source: approved acceptance and repository source workflow.
  - Primary evidence: API checks, source commit/push and image pin.
  - Status: verified
  - Evidence: multiturn, SSE/cancel/retry, tool call and final health checks passed. Commit b1354b8d83c88fefc4f9bf2a8b9bb56e38c2be7d integrated into canonical master and pushed to origin. Compose pins the verified image ID.
- R5: shared-Q8_0 MTP sidecar on ROCm1, nmax2, one slot, draft K/V strictly q4_0; preserve target context/mmap/batch/ubatch.
  - Source: latest user instruction: "сначала kv q4_0 для draft, никаких f16" and approval to implement/test the MTP plan.
  - Primary evidence: actual sidecar load/allocations, accepted proposals, forced rejection, state/API checks.
  - Status: verified
  - Evidence: shared sidecar SHA256 verified; draft weights2647.04MiB on ROCm1, private q4_0 KV72MiB plus indexer27MiB. EOS normal/forced-rejection exact match; 128-token normal and all-rejection outputs match each other and original-placement baseline. The reduced-placement no-MTP code output differs at token45; strict identity across verification modes is not established.

### Constraints / non-goals
- Latest approved stage: add shared-Q8_0 MTP on ROCm1, nmax2, one slot. Target AND draft K/V strictly q4_0; no f16/q8 fallback. Preserve 131072 context, mmap/lazy-off, batch/ubatch1024. User explicitly authorized implementation and tests after read-only MTP plan. Do not bundle LRU/TOP_K or unrelated optimization work into this stage.
- Remote llama/Docker only as radneon on benchmark host. Preserve existing weights, .env values, protected branches; no secrets in logs/backups/git.
- No tensor work, architecture replacement, multimodal port, unrelated optimizations, or performance claims from unrelated workloads.
- No task-provided fixed workload exists yet; functional probes cannot establish final comparative performance.

## Change Envelope
- Remote /home/bench/llama/{docker-compose.yml,models.ini}; backups under radneon's home.
- Canonical /home/bench/src/mx-llama.cpp-b10808; worktrees for isolation; minimal relevant llama/ggml changes and closest tests; integrate completed changes into master and push origin. Dockerfile builder-image selection is included to unblock offline CMake (Docker DNS failed).
- Compatible MTP sidecar download approved as part of plan; no existing model modification/deletion.
- Local document is execution state only.

## Current State
- Read-only recon: 2x16GiB gfx906, 121GiB RAM, ~202GiB free SATA SSD.
- Runtime image: llama.cpp-gfx906:qwen38-next-mtp-b1354b8d83c8, pinned as sha256:3e34ccf37b2bc5f84a33802836eb88fc4e95ff45b30059243ee764a6b047ee09.
- Canonical master/origin master: b1354b8d83c88fefc4f9bf2a8b9bb56e38c2be7d. Four changed source/build files, 68 insertions/31 deletions; MTP worktree clean. Protected dflash-tensor-b10808 unchanged. Separate earlier TOP_K worktree remains uncommitted/undeployed, as reported when that phase stopped.
- Release has exactly the tested candidate filesystem layers, with OCI source/revision labels added. Embedded build version remains unknown because the isolated worktree's Git metadata was outside Docker context. Offline builder override uses existing llama.cpp-gfx906:cmake-4.4.3; runtime base unchanged.
- Preset: mmap/lazy-off, ctx131072, parallel1, batch1024/ubatch1024, threads16/16, cache-ram0, FA on, target and draft K/V q4_0, draft-mtp/nmax2/ROCm1/all draft layers. GPU target experts5-13 on ROCm0 and33-38 on ROCm1; layers39-42 moved to RAM (~4.15GiB) to make room for draft. PLE remains in RAM. No synthetic rejection flag left enabled.
- Sidecar: /home/bench/models/Qwen3.8-Flash-Next/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf, size2786568256, SHA2565ff54097406a905cf3a724c709124ceb0e3e10235ee862298969e91c96fa96e6. Download proxy/forward stopped after transfer; no persistent service or DNS/firewall changes.
- Qwen target uses existing checkpoint-based speculative rollback (n_rs_seq=0), not unsupported GPU partial rollback. State checkpoint112.571MiB; draft borrows weights only and retains private KV.
- Post-11931-token/API-test VRAM used16046329856/16144580608 bytes; free about1.04/0.95GiB. No OOM, swap remained at pre-existing904KiB. Largest tested prompt11931; no full128k ingestion test or production performance claim.
- Test artifacts show EOS acceptance7/10; code acceptance84/84. Normal MTP and forced-all-rejection code outputs are identical and match original-placement no-MTP. Reduced-placement no-MTP differs from token45 (`merge` vs `_merge`); this token-identity check did not pass. No claim of strict numerical equivalence across execution modes.
- Native template non-thinking input is chat_template_kwargs={"enable_thinking":false}; reasoning_effort="none" is not supported by this GGUF template. No template change.

## Current Checkpoint
- Closed. No further tuning authorized by this completed stage.
- Current Next rollback: /home/bench/llama-backups/20260910-qwen38-next-mtp/{docker-compose.yml,models.ini,manifest.txt,SHA256SUMS}; same old888c6d43 image remains local and archived in the earlier migration backup. Restore these configs only during an approved idle window, then recreate llama. This restores Next without MTP, not old27B.
- Evidence in that directory: mtp-release.json, mtp-final-verification.json, mtp-final-startup.log and baseline/MTP API JSON results.

## Completion
- Resolved: R1/R2/R4/R5 verified; R3 superseded by the user's focused MTP stage.
- HIP build job1789028580774-127; normal/forced-rejection probes; API job1789030066755-170 (11931-token retrieval, SSE/cancel/retry, tool call); source/push job1789030205278-172; final pin/config/health/slot/EOS job1789030306783-177 all supply the evidence above. Exact reduced-placement token comparison remains a disclosed limitation, not a claimed pass.
- Final config hashes: Compose848dab7d47910fdf425f9ef8a90843e3f762a68913898dfe19000efa5d4ce62e; preset0bb370fbc1d9d98151f039a6aa70a5e4a63add9de33160f39b21aefe8b0f2afc.
- Constraint/scope check: only MTP compatibility/build path, image pin and required expert/draft preset changes; API alias/port/secret reference, target context/mmap/batch/ubatch and existing weights preserved. No TOP_K/LRU changes deployed.
- Final status: complete; full128k stress and real-workload performance remain unmeasured, not promised.
