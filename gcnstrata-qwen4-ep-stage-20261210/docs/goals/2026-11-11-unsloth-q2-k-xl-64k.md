# Goal: Q2_K_XL download, shared engram and production comparison

Status: complete
Source: user instructions 2026-11-11 following disk RECON
Last updated: 2026-11-11

## Objective
Delete only the three explicitly approved obsolete items, download Unsloth UD-Q2_K_XL without fetching/duplicating engram, compare PP/TG at65536 prompt tokens against current production UD-Q2_0, then switch production to Q2_K_XL as newly instructed. The existing benchmark first restores baseline safely; the final deployment is Q2_K_XL.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied. Stop substantive work at a proven external blocker, an approved budget boundary, or when no remaining in-scope action has a falsifiable expected result; record the exact evidence and smallest unlock.

## Frozen Contract
- R1: Delete the explicitly named obsolete items while preserving engram for reuse.
  - Source: user: Coder GGUF27.80GiB, old IQ1_M on NVMe, entire `strata/retired/dflash2-20261020T1013Z/` are trash and must be removed; latest engram instruction takes precedence over deleting its only copy.
  - Acceptance: those obsolete weights/archive are absent, existing engram retained and actual free space measured; no other candidate deleted.
  - Primary evidence: exact path deletion manifest, retained file identity, absence checks and df.
  - Status: verified
  - Evidence: only the three approved paths removed; engram moved by same-filesystem rename (inode453 retained) into shared-engram. `/home/bench/strata/deploy/unsloth-q2-k-xl-20261111/cleanup.json`. Actual post-cleanup free: SATA64,619,008,000B; NVMe74,181,976,064B.
- R2: Download UD-Q2_K_XL through resumable SSH-independent aria2c, omitting engram transfer.
  - Source: approved HF plan and latest instruction to download the model.
  - Acceptance: first3 GGUF shards match pinned sizes/SHA256 and required pack is prepared with existing mechanism if compatible.
  - Primary evidence: systemd results, SHA256/size/GGUF validation and packer result.
  - Status: verified
  - Evidence: all3 aria2 units successful, shard2 completed07:31; job `1794378199860-2` passed full sizes/SHA256 and existing packer. `download-verified.json` and model source-manifest.json persist. Candidate4 is shared symlink, not downloaded. Pack1079 indexed/302 native, dense arena1.43GiB;195 rounded auxiliary tensors with max abs error0.0154, expert/table payloads unchanged; no experts.bin duplicate.
- R3: Do not duplicate engram; use soft links and reuse it everywhere in the affected model layouts.
  - Source: user: «ngram там не дублировать, софт линк сделай и переиспользуй его везде».
  - Acceptance: model-directory engram paths are symlinks to shared storage; no second physical table payload; current production and new candidate retain correct split-header validation.
  - Primary evidence: symlink targets, reflink success for header variants and published hashes, current production health after affected mount/link change.
  - Status: verified
  - Evidence: old SATA hash job `1794378212322-3` passed both copies. Inline transaction `1794378488793-5` applied links after60s idle, recreated same production config with added RO shared mount, waited healthy and removed renamed original copies only then. `shared-links-result.json` passed. All affected model table paths are soft links; `filefrag` shows identical last physical extents with shared flags for all Btrfs header views. Production config unchanged.
- R4: Compare PP/TG at64k against current production deployment.
  - Source: user: «далее сравнивай скорость работы с текущим прод деплоем так же64к, PP и TG T/s интересует».
  - Acceptance: matched65536 input/512 output, two fresh runs per model in ABBA, same production binary/env/settings/MTP/Q8 PLE, no prompt-cache reuse; report raw rates and limitations and restore UD-Q2_0 production.
  - Primary evidence: existing fixed fixture and adapted existing controller, per-case native DONE/results plus restore health.
  - Status: verified
  - Evidence: systemd `strata-q2k-64k-20261111.service` exited0/success. All4 ABBA cases passed65536 prompt_read/512 generated/reused0/length. summary.json SHA256 `8fe0193615ad99b1de0df45e82e6f8f6f272e6735b8ada61180881ba69cebfae`; restore.json passed same baseline container/config/context262144/vision. Native evidence `run-20261111T063248Z-e8d7fc`; rates below. R5 separately authorizes subsequent production switch.
- R5: Switch production to Q2_K_XL after the comparison.
  - Source: latest user: «Потом как прогоны завершишть, переключить прод на `Q2_K_XL`».
  - Acceptance: after benchmark restoration/closure, production selects Q2_K_XL config using same image/qualified binary, model-independent flags/env, Q8_0 PLE, existing MTP and CPU vision; healthy loaded/context262144/auth/images, successful text/image API smokes.
  - Primary evidence: saved before/after config+compose and narrow diff, rollout result/health plus API smoke artifacts, rollback path.
  - Status: verified
  - Evidence: rollout job `1794380161666-22` exited0 after60s idle, invariant/syntax checks, force-recreate without pull/build, healthy loaded target and successful authenticated text/image API smokes. `result.json` and final `closure.json` pass in `/home/bench/strata/deploy/unsloth-q2-k-xl-rollout-20261111/`. External HTTPS /health also returns target loaded/context262144/images/auth. Same image/binary/MTP/Q8 PLE/CPU vision/settings; current container `2d43d18b75c572eeb3fb69f9f173f0b36dd564722c756c78b0b517e9b4c40f31`.

## Constraints and Change Envelope
- Remote operations only on benchmark host as radneon. No secret output. No new dependency or engine/source/API change without a concrete blocker and permission for material expansion.
- Exact deletions: `/home/bench/models-nvme/model-coder-iq1-deploy-20261028/pack-input/Qwen3.8-Flash-Next-GSQ-RCO-Coder-Uncen-IQ1_M-00001-of-00002.gguf`; `/home/bench/models-nvme/qwen38-flash-next-IQ1_M/` only AFTER preserving its engram; `/home/bench/strata/retired/dflash2-20261020T1013Z/`. No blanket cleanup, other original weights, caches, derived packs or unique diagnostics deletion.
- New model `/home/bench/models-nvme/qwen38-flash-next-ud-q2_k_xl/`; shared engram `/home/bench/models-nvme/shared-engram/`. Preserve existing IQ4_NL source by same-filesystem rename; create small Btrfs reflink header views2/2,3/3,4/4, not full payload copies. Model directories use symlinks. Different required split headers cannot be represented by one byte-identical GGUF file; data extents remain shared.
- Existing active and saved SATA IQ4_NL duplicates may be replaced by symlinks only after corresponding shared variant has matching verified hash. Q8_0 runtime PLE is a different quantization and remains the identical existing table for both comparison arms.
- To resolve absolute shared symlinks in both host and container, add a narrow read-only shared-directory bind at the same absolute host path if required. No model-independent flag changes. Read exact compose immediately before patch; preserve rollback. Recreate/check affected current production during approved idle window before benchmarking if necessary.
- Stop/restart/recreation/benchmarks only after request/queue/GPU idle checks. Never interrupt active user requests; downloads/deletion of verified-unused targets can proceed while production busy. Approved disruptive stages were idle-gated; final closure busyfalse/queue0/both GPUs0%.
- Do not infer quality or EOS fixes from speed. Latest user now explicitly requests final Q2_K_XL rollout after completed comparison. New config `/home/bench/strata/configs/unsloth-q2-k-xl-20261111.json` and Compose selected-config path may change; preserve all model-independent settings, same shared RO mount, Q8_0 PLE, MTP and CPU vision. Existing exact shared-Q8 MTP limitation is not this goal.

## Current Checkpoint
- All R1-R5 verified. Final closure passed; no next execution step. Stop rather than beginning extra cleanup/tuning or repeating benchmarks.
- Historical outage resolved09:21+03 without host reboot; no tunnel/network/system service restart was performed by this task. Earlier502/connect failures did not establish a host crash.

## Current State
- Final production Q2_K_XL healthy and externally reachable, context262144/images/auth, busyfalse/queued0/GPUs0%. Container `2d43d18b75c572eeb3fb69f9f173f0b36dd564722c756c78b0b517e9b4c40f31`, selected config `/home/bench/strata/configs/unsloth-q2-k-xl-20261111.json`, SHA256 `55960348257ace6ad9b574482430f90e6968313fe22f7f343599d017b0bdb39e`. Baseline was restored before this separately approved rollout. Historical interrupted helper file was never executed.
- Initial free: SATA58,379,333,632B, NVMe52,919,496,704B. Explicit deletion removes obsolete NVMe first shards29,854,370,336B and29,608,446,496B, keeping28,800,138,432B engram; DFlash archive~6.24GB on SATA. Actual Btrfs reclaim must be measured, not assumed from du.
- Candidate sizes/SHA256: shard1 10,946,618B `297e174dc185f2bf3ab1856461059cb8a05aa741bc27edf42461cde87e5420af`; shard2 49,732,486,272B `a4782511810bb61bd6b3236607a0aad05b1bfa04b90356defd202bb17e7db16d`; shard3 1,037,181,344B `4dffc4a1cea7ad484f2d5c711b747840e459b040b636cc8ddaa524d01e60662e`. Shard4 table is reused, not downloaded.
- Shared hashes in `/home/bench/strata/deploy/unsloth-q2-k-xl-20261111/engram-hashes.json`:2/2 `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`,3/3 `05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6`,4/4 `5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36`. SATA validation complete in `sata-engram-before.json`. Both former SATA copies replaced by matching shared soft links; no `.pre-shared` backups remain. Reflink header variants share physical table extents (last extent101623986..101630903 with shared flag on all3); different view file sizes must not be counted as three physical tables.
- Existing controller/fixture copied into `/home/bench/strata/deploy/unsloth-q2-k-xl-20261111/`. Controller compiles, uses baseline prod-q2_0/candidate q2_k_xl ABBA, removes baseline native shard args before candidate4, keeps identical Q8 PLE/MTP/env/flags. Fresh setup.json/config snapshot were generated from new current container after shared mount recreation and before benchmark; fixed fixture SHA256 `63ce3d4042027a00b2193feab143f1d9443b5c31a863a962ec9543ccb54d9695`.
- Compose delta is one added RO mount `/home/bench/models-nvme/shared-engram:/home/bench/models-nvme/shared-engram:ro`; now required for the host-absolute symlinks and applied. DO NOT blindly restore pre-link compose without that mount (it is historical evidence, not sufficient rollback after physical dedup). Same current model config is still selected. No source/binary/secret/tuning change. Failed helper write left only empty staging file, never executable; successful replacement was inline transaction, not that file.
- Final free: SATA122,201,374,720B (~113.8GiB), NVMe60,162,605,056B (~56.0GiB). No additional cleanup beyond R1 and explicitly requested engram dedup.
- R5 rollback snapshot `deploy/unsloth-q2-k-xl-rollout-20261111/compose.before.yaml` is current baseline with required shared mount retained. Baseline config unchanged at `configs/unsloth-q2-20261110.json`. New config `configs/unsloth-q2-k-xl-20261111.json` preserves all non-model parameters and explicit native-dense4 set. Compose final delta versus task start is shared RO mount plus selected model-config path only.
- Preliminary downloaded headers: candidate tensors1203+20 plus table1 =1224, mixed IQ2_XXS/IQ2_S/IQ3_XXS gate/up and IQ4_NL/Q2_0/Q5_0 down; declared quant name does not imply actual Q2_K experts. Installed source has generic GGML CPU path and Q5_0 native matvec support. Actual target binary load not yet verified.

## Checkpoint History
- 2026-11-11: contract frozen from explicit deletions, shared-engram symlink instruction and new current-production64k comparison. RECON/preflight complete; no deletion yet.
- 2026-11-11: R1 verified, first3 downloads started in independent systemd jobs; candidate4 symlink and shared header reflinks ready/verified. Benchmark controller adapted/compiled. Shared production mount staged; deferred link switch while original-copy hashes run. SSH interruptions did not stop downloads.
- 2026-11-11: external target connection lost; bridge reverse listener2222 absent and WAN health502. No destructive action beyond approved completed cleanup, no production stop/recreation and no benchmark. Marked unresolved work blocked rather than claiming autonomous completion; next action is read-only state recovery when access returns.
- 2026-11-11: resumed09:21+03; host/API reachable, all downloads successful. No cleanup/download repeated. Shared-script state inspected (empty temp only); current hash+pack and unfinished SATA hash validation launched, goal active again.
- 2026-11-11: R2/R3 verified; all hashes/pack complete, shared soft links applied with successful current-production restart, physical reflink extents confirmed. ABBA benchmark started independently under systemd; observer only monitors. R4 pending completed four-case and restoration evidence.
- 2026-11-11: user explicitly added R5 (final Q2_K_XL rollout) while benchmark restoration pending. Four result files passed; preserve controller restoration, then apply minimal model-config/Compose selector change and verify actual API modalities.
- 2026-11-11: R4 verified, benchmark/restoration success; R5 config and Compose selector prepared, independent rollout transaction launched after exact invariant checks. No engine/source/binary/dependency edits.
- 2026-11-11: R5 verified, both API smokes successful (FIFO explanation; red square centered on blue background). Final local/external health and scope closure passed, benchmark containers absent, startup has no fatal errors; all R1-R5 verified, goal complete.

## Comparison Result (R4)
Same fixture65536/512; arithmetic means of2 runs, fresh engines, no prompt/conversation reuse; temp1/top_p0.95/top_k20/seed12345, same actual Q8_0 PLE/MTP/native binary/runtime flags.

| Model | PP1 t/s | PP2 t/s | Mean PP | TG1 t/s | TG2 t/s | Mean TG |
|---|---:|---:|---:|---:|---:|---:|
| Production UD-Q2_0 |630.505474|622.284343|626.394908|57.326481|55.396267|56.361374|
| UD-Q2_K_XL |657.013045|656.360950|656.686998|58.076225|57.904796|57.990511|

- In this series Q2_K_XL +4.83594% PP and +2.89052% TG by arithmetic means. Two repeats/one synthetic workload; no general speed/quality/EOS claim. Same-arm output IDs identical, different models produce different output streams.
- Actual cache slots16174/23343MiB baseline vs12839/22984MiB candidate despite same requested9900; arena35625 vs43900MiB. MTP accepted/offered213/269 baseline and224/274 candidate per run. Engine0.1.45/KVint8 resident32768/context262144/prefill4096 identical. All DONE file_mb0 and offloaded0.
- Baseline main GGUF lives on SATA, candidate on NVMe; fresh engine is not cold OS cache, and model load/startup is excluded from PP/TG. Thus this compares these deployments, not isolated quantization kernels or a universal ranking.

## Completion
- All R1-R5 verified; status complete. No remaining blocker or unapproved waiver.
- Evidence: cleanup.json, download-verified.json/source-manifest.json, shared-hash/SATA-hash/shared-links-result.json, metadata-compatibility.json, ABBA summary+restore, rollout result/text-smoke/vision-smoke/startup.log/closure.json. Artifact roots: `/home/bench/strata/deploy/unsloth-q2-k-xl-20261111/` and `/home/bench/strata/deploy/unsloth-q2-k-xl-rollout-20261111/`.
- Final scope check: only explicit obsolete paths plus hash-identical IQ4_NL duplicate replacement; original quant payload unchanged, shared Btrfs extents and model symlinks; Compose changes limited to shared RO mount and selected model config; new config retains all non-model settings. Same qualified binary SHA256 `67877d40ee363a4f33e7d9cd35da73e1d7c6ac284f5c9ee26870315552a52234` and image `sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646`. Baseline config remains unchanged, no engine/source/dependency/secret edits.
- Rollback evidence: rollout `compose.before.yaml` selects original UD-Q2_0 with shared mount retained. Any future rollback/recreation still requires its own explicit approval and idle gate; no rollback is being performed now.
