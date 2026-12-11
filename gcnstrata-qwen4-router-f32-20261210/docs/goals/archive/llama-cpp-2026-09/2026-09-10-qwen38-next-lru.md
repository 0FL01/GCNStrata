# Goal: evaluate dynamic expert LRU on gfx906 Next + MTP

Status: complete
Source: user approved focused Dynamic LRU implementation after RECON; after the first measured rejection explicitly requested deeper LRU optimization instead of stopping.
Last updated: 2026-09-10

## Objective / execution directive
Implement and validate the smallest applicable dynamic expert cache; retain in service only if correct and faster than the current resident-layer MTP setup on the same workload. Finish with a verified image/source or restore the baseline and report the measured rejection. No unrelated optimization.

## Required outcomes
- R1: focused HIP cache with MTP verification support.
  - Source: approved Dynamic LRU plan.
  - Acceptance: cache hit/miss/eviction computation is correct on actual gfx906 and target weights, including batches 1–3, rejection/rollback and prefill fallback.
  - Primary evidence: targeted cache test plus real-model checks.
   - Status: verified
   - Evidence: latest overlap-kernel-ROCm0/1.log pass quantized staged-input/hit/miss/eviction tests for batches1–3 and exact routing counters. Real cached MTP decode exercises natural rejection/rollback;11931-token prefill fallback returns8471 correctly. No general bit-exact/quality claim; full128k ingestion and complete production qualification remain untested because this candidate was not adopted.
- R2: measure against the current baseline and retain only a demonstrated improvement.
  - Source: approved controlled A/B/C plan.
  - Acceptance: identical-workload results with memory and cache observations; current runtime restored if regression.
  - Primary evidence: baseline/cache-off/cache-on artifacts and final health/placement.
   - Status: verified
   - Evidence: final six warm512-token observations each: resident median16.743973, optimized LRU112 median17.187411t/s (+2.65%, not statistical significance evidence). Same11931-token prefill takes60.9744s resident versus68.1464s LRU; one observation each. Small TG gain does not justify slower prefill and extra RAM; exact baseline restored, healthOK, idle131072 slot, swap0. Final seven baseline outputs exactly match original A.
- R3: preserve rollback and publish completed source/runtime artifacts.
  - Source: repository workflow and approved release/rollback stage.
  - Acceptance: exact current nonsecret configs saved; tested source committed/pushed; image pinned only after acceptance.
  - Primary evidence: backup checksums, git/image IDs, config and health.
   - Status: verified
   - Evidence: exact pre-experiment configs restored byte-for-byte, original immutable image active. Latest experimental commit5f2a436b38f6d1e69636b596b27459d9602c7074 pushed to origin/feat/qwen38-next-lru, not merged. Canonical master remains b1354b8d83c88fefc4f9bf2a8b9bb56e38c2be7d; both worktrees clean. Tested overlap imagee858316d1d03e7e06a0b15b6696624d9fdde1ac8fa3f537613e90bdf705cfcfe retained; experiment-result.txt records source/image association.

## Constraints / change envelope
- Remote benchmark host only; canonical /home/bench/src/mx-llama.cpp-b10808 master/origin.
- Worktree /home/bench/src/mx-llama.cpp-qwen38-next-lru, feat/qwen38-next-lru, base b1354b8d83c88fefc4f9bf2a8b9bb56e38c2be7d.
- Keep target 131072, layer split, DIO, batch/ubatch1024, threads16/16, one slot; MTP ROCm1, nmax2; target/draft K/V strictly q4_0.
- Only cache CLI/context/graph/CPU miss path, cache ownership/storage and nearest test; runtime expert placement/cache flag/image and nonsecret backups.
- Preserve .env, weights, protected branches. Existing TOP_K worktree stays isolated. No thread tuning, static profile cache, new dependencies or persistent services.
- Disruptive tests only in approved idle window after slots/GPU preflight.
- User explicitly selected a synthetic code-generation workload for comparison. It establishes laboratory results only, not production speedup.

## Final state
- Complete as a measured decision to retain the original resident-layer DIO+MTP service, not a production LRU release. No ongoing jobs or further edits scheduled.
- Deeper optimization implemented queued uploads, ranked within-token admission and staged-input GPU-hit/CPU-miss overlap without weakening synchronization/lifetime guarantees. Tested admissions2/4, capacity96/112 and hybrid placement; no large overall improvement.
- Final restoration job1789044218846-490 passed. Current image3e34ccf37b2bc5f84a33802836eb88fc4e95ff45b30059243ee764a6b047ee09; context131072, batch/ubatch1024, DIO, layer split, MTP2 onROCm1 and target/draft q4_0 unchanged. Temporary scheduler profiling env removed.
- Final artifacts: overlap112-steady-0..5.json, overlap112-prefill-12k.json, overlap-kernel-ROCm0/1.log, A-final-0..6.json, A-final-prefill-12k.json, A-final.log and updated experiment-result.txt in the backup directory below.
- Closure: R1–R3 resolved; final runtime evidence successful; both source worktrees clean; protected dflash-tensor-b10808 remains3881d69861033cb1aa88fd6723b2f9537b6dcb53; weights/secrets and isolated TOP_K worktree untouched. Source diff reviewed and committed before closure. Stop.

## Historical checkpoints (superseded by final state above)
- Reopened by explicit user request after the first completed experiment below. Current service is experimental all-host LRU96 with queued uploads and MTP; rollback remains the exact original resident-layer DIO configuration. Preserve compute-before-evict and upload-before-next-compute ordering; no worker thread or new backend instance.
- Reuse the existing quantized regression and same synthetic workload at96 slots/2 inserts. If still insufficient, measure cache update time/hit/admission behavior before selecting another change; the first synchronous implementation is not a stopping boundary for this renewed request.
- Queued-upload patch reuses owning context backends (cache created after backend initialization), queues weights then table on the same stream, and synchronizes each changed backend once before returning. Tables with no admissions are not uploaded. No allocations/workers survive the existing context boundary. Build job1789038754531-366 reuses previous builder layers; HIP regression job1789038885179-371 targets both devices.
- Queued96 completed: GPU regressions passed both devices; same cold/warm output lengths and sequence patterns as synchronous96. Warm TG16.696/15.885(203-token EOS)/16.134, median16.134 versus synchronous96 median15.622 and restored resident baseline16.667. VRAM11341647872/14438313984B, available RAM35GiB, swap0. This proves modest improvement but not an adoption win.
- Exact route/hit and update/H2D counters passed both-device regressions job1789039662411-400. Logging changed to INFO because DEBUG is filtered by current verbosity. Profile-info image4f0d1a7d5ac5361ea0aa3783b45d4b53368085bcde777c30aad00d0916535161, builder1e1e9b72a4c0. Existing GGML_SCHED_TIMING/INTERVAL=128 enabled temporarily in Compose, no per-input trace.
- Diagnostic96/2 completed job1789040346839-417: cumulative hit61.9%, update10.51ms/step, expert upload205.3MiB/step at512 steps; warm TG16.547/15.603(203EOS)/16.468. Scheduler target99 splits/call, ~76ms fallback wait and ~60ms graph enqueue; these are scheduler wall timings, not isolated kernel/copy durations. Token outputs exactly match uninstrumented queued96.
- Inserts2→4 completed: hit65.6%, update20.15ms/step, upload394.3MiB/step; warm TG15.486/15.678/15.857. Rejected: near-double copy cost for small hit gain. Restored2 inserts.
- Ranked-admission change: timestamp order now favors first top-k routes within a token, preserving cross-token LRU. Previously the last, lowest-ranked routes were admitted first under the two-insert cap. Updated test preserves cold/mixed/eviction/all-hit and verifies new resident IDs; passed both gfx906s job1789041458148-435. Imagea86d311fa8ec7d24ce0276a574e9d2a918c8552d0252600cc45d8c9df7e06188, builder8b5c2501dc1d.
- Ranked96/2 completed: hit71.1% by512 steps, update9.72ms, upload183.5MiB. Cold16.348, warm17.523/18.688(all512 tokens)/15.173(222EOS). Promising but not a stable performance claim across output lengths.
- Hybrid96 completed: warm median16.694t/s, hit66.2%, no advantage over ranked all-host96. Ranked all-host112 completed next: warm18.836/15.262(222EOS)/16.920, median16.920; hit71.1%, update10.20ms, upload195.4MiB. Capacity increase was not a clear win; current runtime is experimental all-host112.
- Next controlled code change stages CPU miss inputs before enqueueing the independent GPU hit chain, then evaluates CPU misses. Existing graph expanded CPU misses before GPU hits; merely reversing branches would synchronize the queued GPU at CPU input-copy time. Minimal graph-order/CPU-dup change avoids that dependency without weakening stream barriers. Same quantized test now stages device inputs and expands hit-before-miss. Build job1789043121586-468; compare against ranked112 unchanged placement/capacity. Updated source remains uncommitted beyond e1c8d48c; remove temporary scheduler timing env on final release/rollback.
- Source port is committed/pushed on the isolated experimental branch. Parent fixed strided argsort-top-k flattening and marked device cache buffers WEIGHTS to preserve owning-device placement. Targeted regression passes on both gfx906 devices: F32/IQ3_XXS/IQ3_S/Q8_0, cold/mixed/eviction/all-hit and strided IDs for batches1–3; kernel-ROCm0.log/kernel-ROCm1.log in backup.
- PR27861 reference bccbacdb8945680f1cfc7e6bffd1e59014705750 adapted to context ownership and synchronous bounded uploads after graph synchronization, avoiding async lifecycle/inflight races.
- SSH jump forwarding failed during implementation; user restored server, access now works.
- Exact current DIO+MTP backup: /home/bench/llama-backups/20260910-qwen38-next-lru/{docker-compose.yml,models.ini,SHA256SUMS}. Idle slot131072 and GPUs0% verified; host75Gi used/46Gi available, swap0.
- HIP candidate sha256:1a314380fb7c2b6a3806e6c1fdeafc1cc521dfafcae4c4eb08362aa076a2e63e built and tested, then removed from service after rejection. Source runtime unchanged since build; test-only edits followed. Embedded build revision is unknown because worktree metadata was outside the Docker context; experiment-result.txt records exact source/image association.
- Synthetic request.json: merge_sort prefix, greedy/seed4242, max512 output, cache_promptfalse. Original resident+MTP A warm median16.9162t/s. Clean all-host/cache-off B median14.2611t/s (B-clean-0..2.json). Initial B-host-off timings overlap test-image compilation and are excluded. A/B token streams differ at token45 under changed placement, while each variant repeats identically; cache was OFF in B.
- All-host DIO target buffer81347.59MiB (79.44GiB). Context131072, batch/ubatch1024 and target/draft q4_0 preserved.
- Cache64 loaded all48 layers,6758.7MiB cache. Cold13.6764t/s, warm median14.6343t/s: slightly above all-host B, below current resident A. Real outputs coherent but token streams vary with cache residency/CPU-GPU numerical paths; no bit-exact claim. Post-run VRAM9.54/12.77GB, RAM35GiB available, swap0.
- Capacity96 used10086.0MiB cache, VRAM11.34/14.44GB,35GiB RAM available and swap0. Its full512-token warm samples15.674/15.622t/s also remained below A; no OOM but no acceptable speedup. Did not widen scope to asynchronous scheduling or a different fork.
- Restoration job1789037764077-343 passed: Compose config-q, exact config equality, loaded current, health OK, idle slot131072, original image sha256:3e34ccf37b2bc5f84a33802836eb88fc4e95ff45b30059243ee764a6b047ee09. Target/draft q4_0 and draft ROCm1 confirmed in restored-startup.log. Final VRAM15.86/16.01GB, RAM51GiB available, swap0.

## Previous checkpoint completion (superseded by renewed request)
- Resolved R1–R3 as a measured rejection, not a production LRU release. Full128k ingestion, forced-all-reject and long-context/API qualification were not pursued after performance rejection.
- Current DIO+MTP service restored; no ongoing benchmark/build jobs from this stage. Batch/ubatch1024, threads16/16, target131072, layer split and one slot unchanged.
- Source scope checked once after implementation, staged diff-check passed; protected dflash-tensor-b10808 remains3881d69861033cb1aa88fd6723b2f9537b6dcb53. No weights/secrets changed; old TOP_K worktree untouched.
- Artifacts: backup directory above, experiment-result.txt, benchmark-summary.json, A/B/C JSON responses, kernel logs and restored-startup.log. No further work scheduled.
