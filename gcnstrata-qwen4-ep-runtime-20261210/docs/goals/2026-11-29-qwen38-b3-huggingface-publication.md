# Goal: publish the production Qwen B3 weights on Hugging Face

Status: complete
Source: user-approved RECON plan and «заливай всё это дело», 2026-11-29
Last updated: 2026-11-30

## Objective
Publish the exact production B3 checkpoint and agreed runtime components to
`MECHUK/Tideglass-OrcaRouter-Qwen3.8-Flash-Next-GGUF`, with a factual model card,
license, integrity manifest and GCNStrata usage example.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, subagents, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes
- R1: Publish the three exact production GGUF shards, Strata pack, MTP runtime and preserved shared-Q8_0 GGUF, and vision projector.
  - Source: approved publication plan, sections 1–2 and 4–5.
  - Acceptance: remote file inventory, sizes and SHA-256 match a locally verified allowlist.
  - Primary evidence: publication receipt from the authenticated Hub API.
  - Status: verified
  - Evidence: `artifacts/hf-qwen-b3-20261129/publication-receipt.json`: all 27 planned files / 107,576,537,122 bytes verified at Hub revision `1b05f377c68f50825e731b06195f2b78ad694563`. Final independent metadata check matched every size and LFS SHA-256 or Git blob ID; local checksum list and manifests agree.
- R2: Publish README, LICENSE, SHA256SUMS, public manifest/build details and a portable GCNStrata example.
  - Source: approved plan, user asks for no apologetic README and a link to https://github.com/0FL01/GCNStrata.
  - Acceptance: published card describes the exact derivative and optional components, gives download/inference instructions, credits pinned sources and uses Qwen Community License 1.0.
  - Primary evidence: published documents and local validation receipt.
  - Status: verified
  - Evidence: published README downloaded at the final revision and HF ModelCard validation passed, with the GCNStrata link present. LICENSE matches upstream text. Main-only and ready-text download CLI dry-runs select the expected files. Portable example flags were checked against qualified-binary help/live argv. `artifacts/hf-qwen-b3-20261129/closure-verification.json` records closure checks.

### Constraints
- No subagents. Never expose credentials or .env/Docker environment contents.
- Preserve production files/configuration, model bytes and unrelated dirty worktrees; no production stop is required.
- Do not upload the redundant 28.8 GB PLE donor, internal deployment logs or internal-path manifests.
- Use existing host authentication. Do not reinstall/update HF CLI or duplicate 100 GB of weights for staging.

### Non-goals
- Model modification, engine changes, new quantizations, benchmarks, or changing the existing Inkling repository.

## Change Envelope
- Local: this goal and `artifacts/hf-qwen-b3-20261129/` publication documents/helpers/receipts.
- Remote staging/cache: `/home/bench/strata-rd/hf-qwen-b3-20261129/`; read-only sources under the production B3 directory and relevant provenance directories.
- External: the explicitly user-created HF model repository above only.

## Current Checkpoint
- Closes: R1, R2
- Closure: publication and final verification passed; no next action.
- Evidence: local publication receipt, upload events and closure verification under `artifacts/hf-qwen-b3-20261129/`.

## Current State
- Resolved: complete public bundle, exact integrity checks, model card/license/build notes, portable example and download instructions. No production files changed or service stop by this task.
- Last relevant evidence: publisher completed at 2026-11-29 23:03:55 UTC, revision `1b05f377c68f50825e731b06195f2b78ad694563`. Receipt and events fetched locally; all 27 files checked again against current Hub metadata. Three-shard and text-bundle CLI dry-runs passed.
- Production at closure: healthy, B3 loaded, zero inflight/queued. A separate deployment advanced the engine to V8 `2dcd45be` / SHA `48362526…8d98` while the upload ran; publication did not change the service and did not roll that deployment back.
- Publisher exited successfully with a verified receipt. PID monitor `aut_22954446d001Pe3vQX6ViXgD9Y` ended automatically on completion. Earlier monitors are paused/done; no further checks or subagents required.
- Blocker: none.
- Next: none.

## Material Decisions
- 2026-11-29: Preserve original shard names because the native-expert index references them. Brand the repository/card, not the production files.
- 2026-11-29: Include the preserved MTP GGUF separately from the active Q2_0-layout runtime pack; exclude the already embedded PLE donor.
- 2026-11-29: The default Xet upload-grant path stalled: roughly 100 grant HTTP 400/403 rejections and 249 request timeouts; only four confirmed new xorbs (263,057,610 serialized bytes) after ~34 minutes. The publisher was intentionally stopped (exit 143). Resume with only `HF_XET_CLIENT_LEGACY_DIRECT_XORB_UPLOAD=true` changed, keeping Xet chunk deduplication and the same cache. Installed hf-xet 1.8.0 confirms this option through `XetConfig`; no dependency updates or production changes.
- 2026-11-29 17:20 UTC: direct-CAS with default timeout also produced `TimedOut` at 17:19:39, before a complete ~64 MB xorb, after 57,671,680 observed transmitted bytes and zero confirmed xorbs. Installed `XetConfig` validates `HF_XET_CLIENT_READ_TIMEOUT=1800s` as 0:30:00. Set that one additional variable, deliberately stop only publisher PID 587583, preserve its stdout as `publish-direct-300s.log`, and resume with the same Xet cache as job `1795972833577-30`.

## Checkpoint History
- 2026-11-29: User approved publication after RECON and created the target repository.
- 2026-11-29: R1 source checks complete; R2 documents validated. Started low-priority resumable Hub publication with the existing HF CLI environment; generated reports use sanitized public copies, runtime payloads retain production bytes.
- 2026-11-29: User requested live progress/Xet confirmation. Read native Xet logs, established the grant-path failures, paused the old monitor and started direct-CAS retry `1795972457016-23`; prior grant-path stdout is preserved as `publish-grant-path.log` remotely. Verify new confirmed CAS transfers before estimating throughput or ETA.
- 2026-11-29 17:15:40 UTC: new native log confirms `legacy_direct_xorb_upload = true (user set)`, no request errors yet, 7,864,320 observed outgoing bytes and two concurrent streams; no complete new xorb yet. Preliminary native predicted bandwidth is 126,684 B/s, not a stable successful-file throughput. The default `client.read_timeout` is 300 s; if the direct path also times out before a ~64 MB xorb finishes on this weak link, inspect the exact failure and use the installed XetConfig-supported timeout setting rather than disable dedup or update dependencies. Public license remains the only committed payload; 0/3 complete main shards.
- 2026-11-29 17:21 UTC: replacement log confirms `read_timeout = 1800s (user set)` and `legacy_direct_xorb_upload = true (user set)`, zero initial request errors. Initial card/example validation passed again and existing LICENSE was verified/skipped; first shard is uploading. Next sufficient evidence is a confirmed completed native xorb beyond the old five-minute cutoff, not merely outgoing byte counters.
- 2026-11-29 17:31 UTC: transport change has completed five new CAS xorbs (333,997,337 serialized bytes); latest three successes are within the last minute. Four OS-level connection timeouts occurred earlier, but subsequent successful inserts prove ongoing recovery/progress. No further setting changes or restart; existing monitor remains active. No routine user-facing update sent.
- 2026-11-29 18:01 UTC: 40 inserted xorbs / 2,671,051,143 serialized bytes confirmed. Five cumulative request errors (one additional connection reset at 17:44, recovered); successive completed blocks through 17:59. No restart or transport change; monitor continues. No routine user-facing update sent.
- 2026-11-29 18:31 UTC: 55 inserted xorbs / 3,670,958,173 serialized bytes confirmed, latest at 18:30:53. Error count unchanged at five; no restart, transport change or routine user-facing message. Monitor continues toward the first full-shard commit.
- 2026-11-29 19:01 UTC: R1 milestone: shard 1 published at 18:58:51, exact 39,975,938,400-byte size and full SHA-256 verified against Hub LFS metadata at `28f29697…`. Shard 2 is uploading; native total 68 inserted xorbs / 4,468,212,983 bytes, latest successful insert seconds before the check. No new transport errors or configuration changes; no routine user-facing update.
- 2026-11-29 22:01 UTC: SSH background channel reported `state_lost` without an exit status. Direct `/proc` cwd/argv inspection and live Xet log prove the original PID 589957 is still running and advancing (199 inserted xorbs / 13,194,789,332 bytes). Do not restart. The old monitor ended itself on `state_lost`; automation has no action-update tool, so re-established the sole active monitor against the live PID/receipt, without replacing the actual upload job or changing its settings. Announced the channel issue and resolution to the user.
- 2026-11-29 22:42 UTC: shard 2 published at 22:26:26 with exact size/SHA verified at `a750bf8e…`; shard 3 is uploading. Current native total is 315 inserted xorbs / 20,893,227,259 serialized bytes, with no new request errors since 21:53. Same process/settings and active PID monitor; no routine user-facing message.
- 2026-11-30 closure: verified completion receipt (publisher finished 2026-11-29 23:03:55 UTC), downloaded/validated published README, checked all 27 remote files and local public checksum/manifest consistency, passed both download dry-runs, and confirmed healthy production. Corrected only the final validator invocation (`ModelCard.load` in this SDK does not accept `revision`; fetched the pinned small README first). R1 and R2 complete.

## Completion
- Resolved outcomes: R1 and R2 verified.
- Commands and artifacts: low-priority `prepare.py` full source readback; resumable `publish.py` through existing authenticated HF SDK; `publication-receipt.json`, `upload-events.jsonl`, public manifests/SHA256SUMS and `closure-verification.json` in `artifacts/hf-qwen-b3-20261129/`.
- Constraint and diff-scope check: no subagents, model/production edits, dependency updates, second weight copy, redundant PLE donor upload or credential exposure. Public reports have internal paths removed. Remote verification used metadata plus a small README download, not a full weight re-download. Production healthy; concurrent V8 deployment preserved.
- Final status: complete. Public repository: https://huggingface.co/MECHUK/Tideglass-OrcaRouter-Qwen3.8-Flash-Next-GGUF .
