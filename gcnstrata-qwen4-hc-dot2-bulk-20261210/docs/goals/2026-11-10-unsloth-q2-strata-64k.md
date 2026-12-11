# Goal: Unsloth Q2 on Strata and 64k comparison

Status: blocked
Source: user request 2026-11-10; RECON and plan in conversation
Last updated: 2026-11-10

## Objective
Download Qwen3.8-Flash-Next UD-Q2_0 to benchmark host, qualify it with existing Strata components where compatible, and compare its 64k prompt-processing (PP) and token-generation (TG) speeds with the current shefowl hybrid on the same workload.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied. Stop substantive work at a proven external blocker, an approved budget boundary, or when no remaining in-scope action has a falsifiable expected result; record the exact evidence and smallest unlock.

## Frozen Contract

### Required Outcomes
- R1: Download the UD-Q2_0 GGUF into a new directory under `/home/bench/models/` using resumable aria2c independent of the controlling SSH session; initially omit engram when an existing compatible one can be used.
  - Source: user initial download request and approved RECON plan.
  - Acceptance: target files are present and validated, and the engram required by the runtime is available and compatible without altering existing weights.
  - Primary evidence: pinned Hugging Face revision, file sizes/SHA-256, GGUF metadata and compatibility evidence.
  - Status: verified
  - Evidence: all three sizes/SHA-256 match published HF revision. Shards 1/2 downloaded through aria2c; shard 3 reconstructed from an independent copy of existing IQ4_NL engram by changing only split.no/count; resulting full-file SHA-256 exactly matches official shard 3. Original weights unmodified.
- R2: Use the model with MTP and CPU/RAM vision, reusing existing compatible components first; use the requested shared-Q8_0 sidecar when MTP is not embedded, and download mmproj only if required.
  - Source: initial user request explicitly links `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` if MTP is absent from the target; approved RECON plan reuses compatible existing assets. Exact sidecar qualification was implicit in the initial wording here and is now made explicit, not waived.
  - Acceptance: model, requested MTP and vision function together in Strata, with CPU vision and existing components reused when compatible.
  - Primary evidence: model/MTP load and text/image smoke results, documented component provenance.
  - Status: blocked
  - Evidence: Unsloth text and CPU vision work with existing Strata MTP (Q2_0 experts/Q8_0 projections). Image smoke correctly describes red square on blue background; requested shared-Q8_0 GGUF already exists and full SHA-256 passes, but this exact sidecar is NOT used by the runtime. Native MTP loader takes a fixed Q2_0 expert blob, so direct shared-Q8 qualification requires an engine extension outside the approved artifact/config envelope or explicit user acceptance of the existing compatible MTP.
- R3: Compare shefowl-hybrid and Unsloth PP and TG at 64k tokens/s.
  - Source: user 2026-11-10: «сранвить скорость работы shefowl-hybrid и unsloth интересует PP и TG на 64к t/s».
  - Acceptance: report comparable PP and TG measurements for both models at 64k with the same workload and parameters, recording configuration, cache state and limitations.
  - Primary evidence: preserved requests/responses and timing records from the two actual model runs.
  - Status: verified
  - Evidence: four successful fresh-engine 65536/512 text runs in ABBA; full prompt_read, zero reuse, identical tokenizer/input/parameters; per-model repeats have identical output streams, streams differ across models. Raw timings and results below; large shefowl variation prevents a confident winner claim.
- R4: Switch production to the qualified Unsloth configuration.
  - Source: latest user instruction: «переключай прод на unsloth».
  - Acceptance: production Compose selects Unsloth, loaded/healthy authenticated API passes text and CPU-vision smoke; previous shefowl configuration remains available for rollback.
  - Primary evidence: Compose diff/config validation, live container invocation, health and API responses.
  - Status: verified
  - Evidence: rollout `/home/bench/strata/deploy/unsloth-q2-rollout-20261110/result.json` passed. Compose selects candidate config, new production container healthy, Unsloth loaded with context262144/images/auth enabled; authenticated text and image API requests return coherent answers. Only Compose config path changed; original binary and shefowl config hashes unchanged; no load/runtime error lines observed.

### Constraints
- Operate Strata and Docker only on benchmark host as radneon. Do not print secrets.
- Do not modify or delete existing model weights. Validate disk space, destination conflicts, GGUF and hashes. New model destination is `/home/bench/models/`.
- Downloads use aria2c with resume and must survive management SSH disconnect; proxy only if direct network requires it.
- Before approved disruptive model tests/benchmarks/rollout, check active requests and GPU use and use an idle window. The completed isolated comparison restored shefowl. Latest instruction now authorizes a permanent Unsloth selection; preserve rollback and revert if rollout load/smoke checks fail.
- Compare using the identical 64k workload and generation parameters. Report model/tokenizer differences and avoid a speed claim if exact comparability is not established.

### Non-goals
- Unrelated tuning, deleting weights, changing firewall/DNS or claiming a quality comparison. Permanent Unsloth selection was authorized by latest R4 instruction; unrelated settings remain unchanged.

## Change Envelope
- Target: new GGUF directory and required model-specific Strata pack/artifacts on benchmark host; isolated test configuration and benchmark evidence; this goal document.
- Direct consumers: Strata engine, PLE loader, MTP pack, CPU vision and API. R4 permits changing only the selected config path in `/home/bench/strata/compose.yaml`, recreation of the service, rollout evidence/rollback copy; existing weights, binary and model-independent configuration remain unchanged.
- Reuse existing installed tools and benchmark fixtures where suitable; no new dependency, persistent service, production API or unrelated source edits.
- No explicit time or spending budget given. Ask before material scope expansion or other irreversible action.

## Current Checkpoint
- R4 is complete; R2 exact-sidecar limitation remains separate and is not silently waived by rollout. No further rollout action or benchmark is needed.
- Blocker: current Strata `src/core/mtp.cpp` loads `<rt>/dense.bin`, `<rt>/dense.txt` and fixed Q2_0 `<rt>/experts.bin`; `tools/mtp_rt.py` likewise expects Q2_0 expert tensors. Passing a Q8_0 GGUF is not an existing supported mechanism. No native-Q8 implementation or requantization was made.
- Smallest unlock: user explicitly accepts existing Strata MTP as satisfying R2, or approves separately scoped engine/packer work to support the exact shared-Q8 sidecar. Do not rerun the completed comparison or alter the now-qualified Unsloth production selection by default.

## Current State
- HF revision `084c631ac221016019d6e0a863afe92d90edd3b0`; model ready in `/home/bench/models/qwen38-flash-next-ud-q2_0/`, with source-manifest.json. All three shard files exactly match published hashes. Benchmark uses the same existing shefowl Q8_0 PLE table for both arms, not the bundled IQ4_NL table; full target split set remains present for validation. `/home/bench/models` has 55 GiB free at final check and is mounted as `/sata`.
- Requested `/home/bench/models-nvme/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` full SHA-256 verified: `5ff54097406a905cf3a724c709124ceb0e3e10235ee862298969e91c96fa96e6`. It is available but NOT used by this benchmark. Existing `/home/bench/strata/runtime/mtp` is used identically in both arms. Existing CPU mmproj `/home/bench/models/shefowl-qwen38-hybrid/mmproj-Qwen3.8-Flash-Next-f16.gguf` works with the new target; no new vision download required.
- Download destination `/home/bench/models/qwen38-flash-next-ud-q2_0/`; system units `aria2-unsloth-q2-00001.service` and `aria2-unsloth-q2-00002.service` both finished successfully; no `.aria2` remains; sizes match HF. Both ran as radneon independently of SSH, with resume and restart-on-failure; no proxy was needed. Systemd jobs are transient, not reboot-persistent.
- Second shard has 1223 tensors, including IQ2_XXS/IQ2_S gate/up experts and Q2_0/IQ4_NL down experts; no MTP/nextn named tensors. Full downloaded hash verified.
- Both models have identical tokenizer tokens, merges, token types, pretokenizer and BOS/EOS IDs, and identical checked qwen4exp metadata. Pinned runtime's actual target support is verified by image smoke and both 64k cases.
- Full shard-2 hash job `1794339722800-1` succeeded; local third-shard copy/header-stamp/hash job `1794339798858-9` succeeded. SHA-256: shard 1 `38803c4e8d13077165aa9854502b3d4e7fef750e72a21d27a38ee42089f96ad6`; shard 2 `57af20207d5f18fa72fba503806d98d65f58ba3982fe55c89c6ed6e691471acc`; shard 3 `05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6`. Original shefowl files are not edited.
- MTP constraint discovered: current Strata's runtime loads its fixed Q2_0 expert blob, not the requested shared-Q8_0 GGUF directly. Existing provenance `/home/bench/strata/deploy/mtp-transfer-manifest.json`: official Qwen checkpoint `de4b8e4d43b917e7706784d8bb445c9af86a3540`, Q2_0 experts and Q8_0 dense projections. Use this same MTP for both benchmark arms; this does not qualify direct use of requested Q8_0 sidecar. User informed of this distinction; no requantization or engine change authorized/implied.
- Pack `/home/bench/models/qwen38-flash-next-ud-q2_0/pack` built with existing `tools/iq_pack.py --compat-bf16` inside existing image: 1079 indexed tensors, 302 native; 291 conversions, 96 exact and 195 rounded (max abs error 0.0262); expert and PLE payload bytes unchanged. No experts.bin emitted (native GGUF source). Complete split headers, 1224 tensors and payload bounds validated by packer Model. CPU vision evidence: `/home/bench/strata/deploy/unsloth-q2-vision-20261110/encoder-result.json`; image smoke input `smoke.json` in same directory.
- Candidate config `/home/bench/strata/configs/unsloth-q2-20261110.json`, not selected by production. Uses original Q8_0 PLE plus three explicit repeated `--native-dense-gguf` target paths; necessary because default auto-discovery appends external PLE and NativeDense correctly rejects its incompatible 2/2 split metadata. No engine source/binary change.
- Benchmark controller `/home/bench/strata/deploy/unsloth-q2-64k-20261110/controller.py`; fixed fixture hash `63ce3d4042027a00b2193feab143f1d9443b5c31a863a962ec9543ccb54d9695`. Same production image and executable `67877d40ee363a4f33e7d9cd35da73e1d7c6ac284f5c9ee26870315552a52234`, env and model-independent params; prompt/conversation caches off, EOS sentinel, sampling 1/.95/20/seed12345, int8 KV resident32768, context262144, expert-cache9900, prefill4096, split27, same MTP. Measures PP65536/TG512, two fresh engines per arm in ABBA; image smoke excluded from averages. Fresh engine does not imply cold OS cache or identical output across models.
- First controller job `1794340586548-54` failed before DONE at NativeDense validation; evidence directory `run-20261110T195548Z-f2c497`, restore.json passed. Explicit native shard list fixed the inputs. Retry `1794340787023-65` completed all cases and restored production. MCP control-plane restart lost the wrapper exit status (`state_lost`), NOT the run artifacts: summary.json and restore.json independently pass all validations. Idle/queue/GPU gates ran before stops.
- Comparison closure (before R4): original `strata-api` restored healthy with shefowl and unchanged config. This was superseded by the explicitly approved R4 production rollout below. No engine source/binary, existing model weights, secret, DNS/firewall or new persistent-service change.

## Current Production (R4)
- `/home/bench/strata/compose.yaml` now selects `/src/configs/unsloth-q2-20261110.json`; diff is one config-path line only. Compose `config -q` passed and existing service recreated without build or image pull. Image unchanged, container `8f93042541acc73709da26846ae8842972bea59c343822e85623e32fbe096e0b`.
- Loaded model: `Qwen3.8-Flash-Next-Unsloth-UD-Q2_0-Q8-PLE`, max_context262144, CPU vision, existing Strata MTP. Production conversation/prompt-cache settings remain enabled as before (unlike the isolated text benchmarks).
- Local authenticated API text smoke correctly explains FIFO; image smoke correctly describes red square centered on blue background. Docker health healthy, health loaded/images/api_key true, busy=false/queued=0. Final GPU use0% both; no load/runtime error lines in post-apply logs; CPU vision16 threads confirmed. External WAN path was not retested; listener/port/auth/tunnel unchanged.
- Rollout evidence and rollback copies: `/home/bench/strata/deploy/unsloth-q2-rollout-20261110/` (result.json, text-smoke.json, vision-smoke.json, compose.before.yaml, shefowl-config.before.json, unsloth-config.json, SHA256SUMS.before).
- Rollback, only in an approved idle window: restore `compose.before.yaml` to `/home/bench/strata/compose.yaml`, then run `docker compose --env-file [private access path] -f /home/bench/strata/compose.yaml --project-name strata up -d --no-build --pull never --force-recreate strata`. Shefowl source config remains intact with SHA256 `961da921458099c727dc22c7b7ad769e046f270d27342c0be902ee128d6dc612`.

## 64k Results

Evidence directory on benchmark host: `/home/bench/strata/deploy/unsloth-q2-64k-20261110/run-20261110T195908Z-c1625b/`.
Primary files: summary.json, per-case .manifest.json/.stdout/.stderr/.result.json, vision-smoke.decoded.txt, restore.json. Summary SHA-256: `a296498bd800ce9efd15c735e10ecc60fbde85b359445b908443104e3552c89c`.

| Arm/run | PP t/s | TG t/s | Prompt ms | Decode ms |
|---|---:|---:|---:|---:|
| shefowl-1 | 580.762 | 56.521 | 112844.8 | 9058.5 |
| Unsloth-1 | 664.013 | 57.105 | 98696.9 | 8966.0 |
| Unsloth-2 | 649.822 | 57.023 | 100852.3 | 8978.8 |
| shefowl-2 | 671.319 | 68.950 | 97622.7 | 7425.7 |
| shefowl arithmetic mean | 626.041 | 62.736 | — | — |
| Unsloth arithmetic mean | 656.917 | 57.064 | — | — |

- Aggregate tokens/aggregate native time: shefowl PP622.766/TG62.120; Unsloth PP656.841/TG57.064. These are different aggregation methods, not extra runs.
- Shefowl varies by ~15.6% PP and ~22.0% TG between repeats despite identical within-arm output and MTP counts; cause not established. Report observed ranges/means, not a statistically established winner. This is one synthetic code-review input, no quality/equal-output comparison and no general throughput promise.
- Same requested expert-cache9900 is subject to runtime fit: actual combined slots18024 shefowl versus16174 Unsloth (23,761/23,343 MiB); resident arena32,400/35,625 MiB. This is comparison of the two models under the same settings, not equal expert-slot capacity.
- MTP accepted/offered: shefowl222/264 and Unsloth213/269 in both repeats. CPU image smoke accepted22/39; correct answer: “The image features a solid red square centered on a solid blue background.” EOS was deliberately disabled to measure fixed output counts, so subsequent special tokens in that bounded smoke are not an API EOS test.

## Checkpoint History
- 2026-11-10: RECON completed; original plan copied into this contract with the user's 64k PP/TG comparison added. No weights or runtime changed.
- 2026-11-10: started two direct-HF, SSH-independent resumable systemd/aria2 downloads. Shard 1 passed its SHA-256; shard 2 still downloading. Inspected split handling and matching tokenizer metadata; no benchmark or production stop performed.
- 2026-11-10: resumed after user requested status/continuation. Both downloads successful; full hash and local engram reuse verification started. All qwen4exp metadata keys match the shefowl baseline; separate matched-benchmark preparation underway. No production stop performed yet.
- 2026-11-10: R1 verified; pack and CPU encoder complete. First candidate native load rejected auto-appended foreign PLE split; production restored with evidence. Existing repeated native-shard flag fixes the input list without source changes; image smoke and ABBA series retry running.
- 2026-11-10: corrected image smoke and all four text cases passed; original service restoration and live health/idle verified. R1/R3 resolved. R2 remains blocked only for exact shared-Q8 sidecar runtime support; compatible existing Strata MTP and CPU vision work. No further benchmarks, tuning, rollout or engine extension authorized by this result.
- 2026-11-10: user subsequently explicitly authorized production switch to Unsloth (R4), superseding the no-rollout boundary only. Existing exact shared-Q8 limitation is unchanged.
- 2026-11-10: R4 verified: permanent Unsloth Compose selection, healthy loaded authenticated text+CPU-image API, existing MTP/cache settings retained, original binary/config unchanged and rollback preserved. Stop; only previously recorded exact-sidecar R2 blocker remains.

## Completion
- Resolved: R1, R3, R4 and the CPU vision/existing-compatible-MTP portion of R2.
- Not complete: exact requested shared-Q8 sidecar runtime qualification (R2); explicit user decision/engine-work scope required.
- R4 closure checked against live runtime, one-line Compose diff and preserved source/binary hashes. Production is now Unsloth; rollout is complete. Full goal remains blocked only for original exact-sidecar R2, not for rollout.
