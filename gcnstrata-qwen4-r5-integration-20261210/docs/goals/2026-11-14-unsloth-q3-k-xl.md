# Goal: UD-Q3_K_XL download and comparison

Status: complete
Source: user approved RECON plan and implementation, explicitly requires aria2c for unstable network.
Last updated: 2026-11-14

## Objective
Remove unused UD-Q2_0 from SATA, download UD-Q3_K_XL without ngram, reuse existing IQ4_NL, compare current and candidate quantizations, then promote qualified Q3_K_XL + IQ4_NL to production (latest user instruction).

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract
- R1: Remove only `/home/bench/models/qwen38-flash-next-ud-q2_0` after checking consumers/open files; preserve shared symlink targets.
  - Source: user deletion request and approved plan.
  - Acceptance/evidence: deletion manifest, directory absent, shared targets present.
  - Status: verified
  - Evidence: remote deletion-manifest.json; directory absence and all three shared target paths checked. Root-owned pack required sudo deletion of exact approved directory. SATA free 188 GiB afterwards.
- R2: Download first three UD-Q3_K_XL shards with resumable aria2c; reuse existing IQ4_NL fourth shard; prepare verified runtime pack.
  - Source: user HF URL, no-ngram requirement, aria2c instruction.
  - Acceptance/evidence: pinned HF manifest, sizes/SHA256, shared link, pack compatibility verification.
  - Status: verified
  - Evidence: download-verified.json, metadata-compatibility.json, pack-verified.json in remote task directory. NVMe SHA256 all three shards match pinned HF; shared fourth hash verified; 776 dense tensor contents, 303 native tensor index entries and 48 expert layers verified.
- R3: After download, benchmark current and new quant using saved 65536/512 workload, then restore original healthy production.
  - Source: user benchmark request and approved plan.
  - Acceptance/evidence: comparable timing/telemetry artifacts and production restore check.
  - Status: verified
  - Evidence: comparison-iq4-64k.json contains two completed 65536/512 runs per quant; original production restored healthy before promotion. Failures and timing variance disclosed below.
- R4: Following successful comparison, switch production to Q3_K_XL + IQ4_NL and verify health/API, retaining rollback.
  - Source: latest user explicitly requests full 64K comparison table, then production switch.
  - Acceptance/evidence: completed comparison table; active production config Q3+IQ4, healthy container, API smoke and preserved vision functionality.
  - Status: verified
  - Evidence: closure.json and rollout-api-checks.json; production Q3+IQ4 healthy, authenticated text and vision successful, rollback compose preserved.
- R5: Download UD-IQ3_XXS weights only through resumable aria2c onto SATA SSD; reuse shared IQ4_NL; add same 64K/512 comparison.
  - Source: latest user HF UD-IQ3_XXS URL, SATA preference, calculate ETA and sleep/wait after starting download, then continue tests; final table all three quants with IQ4_NL.
  - Acceptance/evidence: first three shard SHA256, shared fourth link, verified pack and two same-workload IQ3 results; table Q2_K_XL/Q3_K_XL/IQ3_XXS all with IQ4_NL.
  - Status: verified
  - Evidence: iq3-download-verified.json, iq3-pack-verified.json, bench-20261114T140329Z/1-C.result.json and 2-C.result.json. Both 64K runs passed; short smoke failure separately retained.

### Constraints and non-goals
- Remote operations only on benchmark host as radneon. Never expose secrets.
- Preserve UD-Q2_K_XL, shared-engram, shefowl, MTP and vision weights.
- Production stop only after download and verified idle window. No GPU frequency/voltage changes.
- Production promotion to qualified Q3+IQ4 is now explicitly authorized; no unrelated cleanup.
- aria2c: resume, unlimited retries with delay, one file/four connections, background log, retain .aria2 files.

## Change Envelope
- Remote target: old Q2_0 directory, new `/home/bench/models/qwen38-flash-next-ud-q3_k_xl`, task-specific deploy artifacts/config and minimal benchmark adaptation.
- Local: execution record and current production config pointers in AGENTS.md/RUNBOOK.md. No new inference dependency/service; temporary systemd download/test jobs used after DNS/SSH failures.
- Shared IQ4_NL must not be modified. Preserve old production config; new task-specific config and compose config-path switch allowed after qualification, with rollback copy.

## Material Decisions
- At RECON production was UD-Q2_K_XL with Q8 PLE, not deleted UD-Q2_0. Final production is Q3_K_XL with IQ4_NL.
- Initial P-A-B-B-A-P comparison was interrupted; final expanded user requirement compares A=Q2/IQ4, B=Q3/IQ4, C=IQ3/IQ4 in recorded batches. Q2/Q3 on NVMe, IQ3 on SATA per user. Load time excluded from PP/TG; no claim of storage-independent performance.
- Existing sweep defaults are stale (two-GPU config); adapt from actual current config, reuse safety/restore mechanisms.

## Current Checkpoint
- Closed R1–R5. No test workloads remain. Production Q3+IQ4 healthy; stop substantive work.

## Historical Checkpoints (chronological, not current state)
- RECON: old directory ~41 GiB; SATA free 148 GiB, NVMe 82 GiB. aria2c installed and direct HF API works.
- HF revision observed: f5d175de2cf7f720d45d6064019a81fcf056e986. Download ~56.50 GiB.
- Existing shared IQ4_NL 4of4 recorded hash matches HF fourth shard: 5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36. Fresh hash pending.
- Production healthy but GPU busy at RECON; idle window not yet verified.
- Download launched via remote MCP background job `1794647248914-9`, PID 232405. Log: `/home/bench/strata/deploy/unsloth-q3-k-xl-20261114/aria2.log`; spool `/run/user/1000/ssh-mcp/1794647248914-9.log`.
- Remote task directory contains `source-manifest.json`, `deletion-manifest.json`, `aria2-input.txt`. aria2 input includes per-file SHA256. First shard downloaded and integrity verified; second downloading at last check. Fourth shard excluded.
- Command uses continue=true, max-tries=0, retry-wait=10, connect-timeout=30, timeout=60, max-concurrent-downloads=1, max-connection-per-server=4, split=4, file-allocation=none, auto-file-renaming=false, allow-overwrite=false, check-integrity=true. Retain partial files/.aria2 for resumption.
- Download job completed exit 0 in 01:01:25; aria2 log confirms SHA256 verification of all three shards. File sizes independently checked and .aria2 sidecars absent.
- Fresh shared IQ4_NL hash verified (job `1794658916896-5`, exit 0); fourth shard symlink created on SATA. Evidence `download-verified.json` in remote task directory.
- Tokenizer and architecture metadata match current Q2_K_XL; evidence `metadata-compatibility.json`.
- NVMe staging + native pack background job `1794658983825-11`, log `/run/user/1000/ssh-mcp/1794658983825-11.log`: copy three shards and symlink without dereferencing, run existing `tools/iq_pack.py --compat-bf16` in CPU-only container (4 GiB/2 CPUs), output `/home/bench/models-nvme/qwen38-flash-next-ud-q3_k_xl/pack`. This makes candidate storage match production NVMe; SATA source retained.
- Benchmark runner preparation delegated independently; no GPU tests or production stop yet.
- Staging/pack job exited 0. Native expert index v4 (layer 38 spans shards); 1079 indexed tensors, 1.38 GiB dense arena. Verification finished successfully; stdout initially contained one diagnostic line, preserved as `pack-verified.stdout`, normalized JSON saved as `pack-verified.json`; verifier now sends diagnostic to stderr.
- Task runner `/home/bench/strata/deploy/unsloth-q3-k-xl-20261114/runner.py` reviewed; added equal GPU-table requirement and explicit fan-percent 100 before monitoring. Short B smoke (128 input/512 output) precedes measured P A B B A P. Syntax and read-only runner check passed, no missing paths.
- Benchmark launched job `1794659660253-41` (PID 285929), spool `/run/user/1000/ssh-mcp/1794659660253-41.log`, output `bench-20261114T103348Z` in remote task directory. Idle gate passed; production is STOPPED and isolated smoke Q3 container is loading. Runner restores original production on ordinary completion/failure; hardware failure leaves production stopped. Do not interrupt with SIGKILL.
- Latest checkpoint: job failed exit 1 after 28:43, A QUIT/cleanup exceeded deadlines. Docker eventually removed test container; only stopped production remains, GPU use 0 and no engine processes. P and A DONE present, B smoke passed (128/512); measured B not run. No hardware monitor faults; journal has 10 corrected UMC errors on 0e, no UE observed. Fan service remains inactive/full speed. Preserve incomplete series as evidence, not final comparison. Task runner repair delegated; no shared runtime edits planned.
- Runner repaired/reviewed: task-local run_case with durable DONE metrics, 600s QUIT and bounded async cleanup, pinned stopped-window resume and current HTTP `aux_cpus=1` request transformation. Fresh full series job `1794662038747-87` (PID 293357), spool `/run/user/1000/ssh-mcp/1794662038747-87.log`. Original production remains stopped during series; runner restores it on safe completion.
- Prepared but NOT deployed: `configs/unsloth-q3-k-xl-4gpu-f16-iq4-20261114.json`, preserving production caches/env/vision/MTP, changing only model and PLE paths/name. API test `deploy/unsloth-q3-k-xl-20261114/api-smoke.py` validates health/context/auth/model, text and existing image fixture after rollout. `report.py` summarizes only complete PABBAP series. Existing compose SHA256 before promotion: 04122bb10e0bb4d2787ff2390ce307c0e8bb2a6ad17a7785327120e18e2774f6.
- Second series `bench-20261114T111327Z`: 1P,2A,3B,4B passed generation, graceful exit and cleanup. B outputs identical across both 65536/512 runs; PP 1156.50/1150.13, TG57.316/57.207. P PP1239.82/TG70.673; A PP1338.74/TG71.797. No RAS changes; max edge/junction/HBM36/55/48 C.
- Job `1794662038747-87` failed after 1h: 5A hit native watchdog (60s no progress at prompt token65535 during graph capture), no hardware monitor faults. Old production restore then exceeded900s while startup logs still progressed; runner stopped it. No test containers/holders remain, fan inactive/full. Task-local continuation of ONLY A/P controls and longer1800s restore is being prepared. Do not treat missing repeat as passed or deploy until qualification decision.
- Controls continuation reviewed/launched job `1794665907391-101`, PID307944. Runs5-A/6-P with preserved settings; task-local restore now1800s. Latest5-A DONE PP692.01/TG11.60 (significant variation; retain/report, do not cherry-pick), awaiting cleanup.
- Latest user expands comparison to UD-IQ3_XXS on SATA, no ngram download; existing Q3 promotion request remains final step after comparison. New target `/home/bench/models/qwen38-flash-next-ud-iq3_xxs`; do NOT stage on NVMe.
- IQ3 aria2 job `1794666553225-104`, PID310097, spool `/run/user/1000/ssh-mcp/1794666553225-104.log`; log `iq3-aria2.log`, pinned manifest `iq3-source-manifest.json`, input `iq3-aria2-input.txt` under task deploy directory. First3 total54,826,299,994 bytes (~51.06GiB). Same HF revision as Q3; fourth hash equals verified shared4of4. aria2 same resume/retry settings as Q3. SATA free132GiB before download. ETA based on previous16–17MiB/s:51–55min transfer plus hashes/retries, ~1h total; user requests wait then continue.
- IQ3 initial download stopped with DNS error19; resumed as transient `aria2-iq3-20261114` with async-dns=false and Restart=on-failure, same .aria2. Temporary reverse SSH2222 outage recovered without intervention. Download complete (~17MiB/s); all3 SHA256 verified, shared4of4 linked, metadata matches. Pack CPU build+verification completed; `iq3-download-verified.json` and `iq3-pack-verified.json` prove776 dense/303 native/48 layers and full SATA-file hashes.
- Control continuation `bench-20261114T121755Z`:5-A fully passed (PP692.01/TG11.60, output same as first A),6-P aborted by BrokenPipe from MCP output channel. Runner no longer running; original production manually restored after zero-holder/RAS/kernel gate and became healthy. Significant A performance variability must be disclosed. Final user table needs A/B/C IQ4 variants, not a second Q8 control.
- IQ3 smoke via transient `iq3-bench-20261114`, artifact `bench-20261114T134209Z`, failed Native engine error: pipelined verify window did not finish, waits released but GPU did not finish within5s (#267). No monitor faults; cleanup and old production restore succeeded. IQ3 not qualified. Because requested64K uses distinct large-prefill path, task runner now skips repeating short smoke and attempts two64K cases; any repeated failure is reported, no arbitrary tuning/retries.
- Full IQ3 64K qualification started transient `iq3-64k-20261114`, durable log `iq3-64k.log` in task dir. Output redirected to persistent file to avoid BrokenPipe. Parent must inspect artifacts and restored production before Q3 promotion. No promotion yet.

## Completion
All R1–R5 verified. Evidence root on benchmark host: `/home/bench/strata/deploy/unsloth-q3-k-xl-20261114/`.

| Quant + IQ4_NL | PP1 / PP2 tok/s | TG1 / TG2 tok/s | Prefill1 / 2 s | Decode1 / 2 s |
|---|---:|---:|---:|---:|
| UD-Q2_K_XL | 1338.74 / 692.01 | 71.80 / 11.60 | 48.95 / 94.70 | 7.13 / 44.14 |
| UD-Q3_K_XL | 1156.50 / 1150.13 | 57.32 / 57.21 | 56.67 / 56.98 | 8.93 / 8.95 |
| UD-IQ3_XXS | 1252.85 / 1255.91 | 66.20 / 66.26 | 52.31 / 52.18 | 7.73 / 7.73 |

- Same saved65536-token prompt,512 generated tokens,seed12345,4GPUs,FP16,MTP,aux_cpus=1; prompt/conversation caches off. Output identical within each quant's two successful runs. Quality beyond smoke not measured.
- Q2 variation remains unexplained; earlier Q2 watchdog failure retained. IQ3 short128-token smoke failed verify-window #267, while both full64K runs passed. Do not claim universal stability or cherry-pick fastest Q2 result. Earlier10 corrected UMC errors retained; no new non-CE RAS at rollout.
- Final comparison and source hashes: `comparison-iq4-64k.json`. Successful IQ3 series `bench-20261114T140329Z`; preceding A/B source paths are recorded in comparison JSON.
- Active config `/home/bench/strata/configs/unsloth-q3-k-xl-4gpu-f16-iq4-20261114.json`, SHA256 `0a67728bf26672823945510da5565d5a4a1bd373111e5d578567313d1224b692`. Compose changed only config path. Original config/caches/vision/MTP settings preserved in candidate except model/PLE paths/name.
- Health,262144 context,required auth,text FIFO and vision red-square/blue-background tests passed (`rollout-api-checks.json`, `rollout-text.json`, `rollout-vision.json`). Fan policy active; no test containers; GPU tables unchanged. `closure.json` passed.
- Rollback: `compose.before-q3.yaml` in evidence root; restore it to `/home/bench/strata/compose.yaml` and recreate with `docker compose --env-file [private access path] up -d` only in approved idle window. Never launch alongside tests.
- No engine/source changes, no model-weight edits beyond explicitly deleted UD-Q2_0. Shared ngram retained; IQ3 remains SATA. Final status complete.
