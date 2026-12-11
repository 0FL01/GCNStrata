# Goal: temporary paired gfx906 undervolt calibration

Status: blocked
Source: user instructions 2026-11-13; latest correction accepts the second-pair test as unqualified without waiving equality, authorizes restoring original production on verified known-working 05/08 independently, and forbids more GPU writes, calibration tests or reboot.
Last updated: 2026-11-13
Approved plan snapshot: `docs/plans/2026-11-13-gfx906-undervolt.md`

## Objective
After the approved recovery reboot, verify stock then manually set 05/08/0b nominal 925 mV and 0e 950 mV temporarily without changing each card's clocks, HBM or power cap. Run the selected Strata 65536-input/512-output workload twice on 0b/0e, report power and correctness, recover service only if safe, and commit/push. No undervolt autostart.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied. Stop substantive work at a proven external blocker or the bounded experiment budget; report the exact evidence and smallest unlock. A lack of a successful candidate is not permission for unbounded tuning.

## Frozen Contract

### Required Outcomes
- R1: Preserve the execution goal and approved plan in the repository.
  - Source: user: «Делай копию цели в план».
  - Acceptance: this current-state document and the linked plan snapshot exist and reflect the latest temporary-only requirement.
  - Primary evidence: these two documents.
  - Status: verified
  - Evidence: created before delegation; the new temporary-only contract supersedes the previous boot-time candidate plan.
- R2: GPU candidates are transient; reboot does not automatically restore old or new undervolt settings.
  - Source: user: «все настройки андервольта гпу добавлять как временные (без авто старта) ... после ребута получить сток настройки».
  - Acceptance: no tuning autostart/dependency path reapplies a profile; candidate application is explicitly manual and volatile. Existing first-pair boot tuning must not defeat this requirement. No automatic rollback to the old boot undervolt.
  - Primary evidence: exact before/after tuning unit and Docker dependency state, all directly relevant activation paths, manual application/readback evidence; distinguish a verified activation configuration from an actually performed reboot test.
  - Status: verified
  - Evidence: old tuning unit disabled, Docker Requires removed. Approved reboot changed boot ID from `[host-specific ID]` to `[host-specific ID]`; before manual writes all four cards read back stock `3d341947...`, nominal 1162.5 mV. Unit remained disabled with no reverse pull dependencies; 925/925/925/950 were subsequently applied only by manual volatile writes.
- R3: Obtain comparable baseline measurements for both pairs.
  - Source: user: baseline first, saved 64k workload selected, calibration two cards at a time.
  - Acceptance: pair-specific baseline on BDF 05/08 and 0b/0e, verified HIP placement, identical workload/measurement policy, per-card temperature/power/voltage/clocks and native PP/TG. Distinguish current-settings baseline from factory stock.
  - Primary evidence: sanitized setup, raw measurements and paired summary from the native Strata workload.
  - Status: superseded
  - Evidence: latest user asks to reuse available before data, without an additional baseline matrix. 05/08 925 load baseline was completed twice: PP 641.724/640.190, TG 56.068/55.291 tok/s; GEN 111.26/111.64 s; matching output/MTP 219/271, no RAS/kernel fault. Artifacts under `artifacts/gfx906-undervolt-20261113/` and remote `deploy/gfx906-baseline-20261113/baseline-20261113T111903Z/`.
- R4: Run bounded paired temporary calibration and report before/after results honestly.
  - Source: lower GPU temperatures with minimal performance loss; iterative pairs; Pareto, no dozens of tests; «жду результаты до и после».
  - Acceptance: compare each tested candidate with its own pair's baseline at unchanged SCLK/HBM/power cap and cooling. Proposed plan budget accepted by execution instruction: at most 3% median loss in PP and TG individually, lower temperatures beyond observed measurement spread, no new hardware/RAS errors, output IDs and MTP accepted/offered consistent with that pair's baseline. Stop at a sufficient qualified improvement; if no candidate qualifies within the bounded budget, report that result, not successful undervolting.
  - Primary evidence: before/after per-card table, raw per-run PP/TG/output/MTP/thermal/power data, candidate field diff/readback and error checks.
  - Status: superseded
  - Evidence: latest explicit instruction fixes 925 mV on all four cards rather than searching for improved temperature or enforcing a 3% performance gate. Earlier 05/08 900 candidate failed its temperature gate and was reverted to the captured working 925 profiles.
- R5: End in an explicitly verified safe runtime state.
  - Source: approved plan restoration/safety; user permits production stop and iterative workloads.
  - Acceptance: no owned test containers remain; resume original Strata GPU assignment only on known-working or qualified settings and healthy hardware. Restore normal fan policy only when safe. On hardware/cleanup uncertainty, leave production stopped and fan at maximum, record blocker rather than falsely claim restoration. R2 remains in force after cleanup.
  - Primary evidence: cleanup, qualified/working table identity, RAS/kernel/thermal checks, original Strata health and filtered status; explicit recovery status on failure.
  - Status: verified
  - Evidence: original Strata container restored `running healthy` with compute placement on qualified 05/08; actual engine binary SHA `67877d40...`, `HIP_VISIBLE_DEVICES=0,1`, mapped renderD128/129. It nevertheless holds open FDs for all four render nodes, so future GPU writes still require an exclusive-holder window. 0b/0e were idle throughout 91 startup-monitor samples and VRAM changed only 126,976 bytes per card; neither is qualified. Model/context/images/auth and filtered loaded/busy/queued/in_flight verified. Normal fan policy and original `unless-stopped` restored; no new GPU/RAS faults or GPU writes. See `restore-production-result.json` and telemetry.
- R6: Commit and push only this task's artifacts and report exact revisions/results.
  - Source: user: «потом коммит пуш».
  - Acceptance: task docs, minimal reproducible helpers and sanitized result summary committed/pushed to this control repository's origin; unrelated changes excluded.
  - Primary evidence: task diff, commit hash, push result and remote branch match.
  - Status: verified
  - Evidence: previous task checkpoint committed and pushed at `3486c1140ee4c4e21535e33161b57183815bc082`; this authorized restoration checkpoint will receive its own task-only commit/push.
- R7: Apply temporary nominal 925 mV MaxVoltageGfx to all four cards, preserving each card's other table bytes, clocks, HBM and power cap; no tuning autostart.
  - Source: latest user instruction 2026-11-13.
  - Acceptance: all four own-table readbacks have scaled limit 3700, all other bytes unchanged; production safe, no automatic activation.
  - Primary evidence: staged original/target hashes, exact field diff, guarded write/readbacks, clocks/power and final systemd state.
  - Status: superseded
  - Evidence: latest approved instruction raises only 0e to 950 mV; 925 on all four was verified before the 0e fault and is retained as historical evidence.
- R8: Report measured per-card and simultaneous all-four PPT mean/peak under each pair's selected 65536/512 workload, actual VDDGFX, temperatures, clocks and native PP/TG, including the idle other pair.
  - Source: latest user instruction 2026-11-13.
  - Acceptance: one or two bounded valid runs per pair, all-four 1 Hz samples, actual simultaneous aggregate not sum of independent peaks, output/MTP/RAS/thermal guards.
  - Primary evidence: baseline 05/08 telemetry already captured at 925; new 0b/0e telemetry and summarized comparison.
  - Status: blocked
  - Evidence: first-pair 925 run passed. At 925/950 two 0b/0e runs completed and power/PP/TG recorded, but output IDs and MTP counts differed, so the required matched pair is not established. Raw telemetry and results are in `artifacts/gfx906-undervolt-20261113/`.
- R9: Controlled recovery reboot and temporary 925/925/925/950 profiles, preserving each own clock table, MCLK and power cap.
  - Source: latest approved user instruction 2026-11-13.
  - Acceptance: reboot changes boot ID, stock is read back before any writes with production held stopped; exact per-card targets and no tuning autostart are verified.
  - Primary evidence: before/after boot, profile hashes, guarded readbacks and activation state.
  - Status: verified
  - Evidence: approved reboot completed, boot ID changed, all four read back stock 1162.5 mV nominal with no GPU clients and zero RAS. Tuning autostart remained disabled. Own targets applied and verified 925/925/925/950, with original SCLK/MCLK states and power caps unchanged.
- R10: Two matched native 64k tests on 0b/0e at 925/950 with no new fault, identical output IDs and MTP counts; report measured per-card and simultaneous total power.
  - Source: latest approved user instruction 2026-11-13.
  - Acceptance: two consecutive valid 512-token results with 1 Hz thermal/power/RAS monitoring; on any failure stop without additional voltage changes.
  - Primary evidence: sanitized results, raw telemetry, filtered fault checks and phase bounds.
  - Status: blocked
  - Evidence: both runs generated 512 tokens without new GPU/RAS fault, but output IDs differ starting at index 20, MTP 210/264 versus 203/269. The explicitly required output/MTP equality fails; no additional runs, voltage changes or automatic service restoration were attempted.

### Constraints
- Run host operations only through the approved management channel; no nested SSH.
- Do not expose secrets, full Docker environment, raw authenticated status, or user prompts. API key may be consumed in memory for filtered activity checks only.
- Stop/start and benchmarks are approved in the maintenance window: freshly check filtered activity, queue and GPU work immediately before graceful production stop, abort/wait on observed activity, then confirm the container and port are stopped. Idle sampling is not an atomic admission barrier; do not add firewall/proxy/admission infrastructure.
- Temporary fixed fan100 during measurement is approved; verify actuator/tach. Operator confirmed effective airflow on both pairs; do not assume the second fan shares PWM2.
- Native OD curve support is unproven; historical `pp_table` writes on busy GPUs caused Oops/D-state. Do not assume an idle loaded model means GPU devices are released. Prove a safe manual transient application window before any write; otherwise escalate rather than install a boot-time workaround.
- No new undervolt boot service/timer, persistent GPU profile activation, BIOS flash, kernel upgrade, model/source/API changes or production GPU-layout change.
- A planned reboot beyond an actually needed recovery remains a material operation to escalate if not explicitly authorized. The user's reboot-to-stock recovery requirement is not evidence a reboot test occurred.
- Preserve unrelated local `.opencode` edits and all remote Strata source/deploy changes. No blanket git add/reset/clean.

### Non-goals
- Four-GPU simultaneous qualification, universal stability across models, lowest possible voltage, new benchmarking/monitoring framework, fan-policy redesign, unrelated repository cleanup.

## Change Envelope
- Local: this goal, its plan snapshot, and a small `artifacts/gfx906-undervolt-20261113/` directory if needed for reproducible helpers and sanitized summaries.
- Remote: new `/home/bench/strata/deploy/gfx906-baseline-20261113/` experiment directory; volatile GPU sysfs only after safety gates; temporary existing fan control; minimum removal/disablement of old undervolt activation in `amd-gpu-tuning.service` and Docker's tuning dependency. Back up exact originals outside active autostart paths before changes.
- Reuse the existing Strata native controller/fixture rather than build a generic harness. Do not run the old two-model controller unchanged.
- Pareto budget: 05/08/0b 925 and 0e 950 mV nominal, two consecutive second-pair runs; no further voltage sweep or long soak. Report actual tested duration and do not claim universal stability.

## Current Checkpoint
- Closes: R2, R5, R8, R9 and R10.
- Smallest next action: parent decision on the unqualified second-pair equality result; no further GPU table write, calibration workload or reboot within the current checkpoint.
- Expected evidence: original production recovered on the independently qualified pair; second-pair equality remains unresolved and is not waived. Open device FDs on all four cards do not imply second-pair compute placement but preclude assuming exclusive access.
- Stop reason: two 0b/0e runs at 925/950 mV respectively completed but output IDs and MTP counts were not identical. No new RAS or GPU fault observed; stability is not established.

## Current State
- Local initial HEAD: `05b5aef27f217fea408ce4af8f6456b06253fee4`, branch `master`.
- Pre-existing local changes were left untouched.
- Remote Strata RECON HEAD: `ab495ec341ec4848cd08aee8a655bf73274de14f`; 17 modified tracked files plus untracked deploy artifacts. Running binary identity, not source HEAD, is authoritative.
- Production: `strata-api`; `/home/bench/strata/compose.yaml`; selected `configs/unsloth-q2-k-xl-20261111.json`; gpu[0,1], layer split27, context262144, parallel1, prefill4096, KV int8/resident32768, MTP max-t2.
- Old autostart removal: backed up `/etc/systemd/system/amd-gpu-tuning.service` and Docker drop-in under `/var/backups/gfx906-undervolt-20261113/`, disabled the unit, removed `/etc/systemd/system/docker.service.d/amd-gpu-tuning.conf` and reloaded systemd. Unit disabled with no `RequiredBy`, `WantedBy`, or `TriggeredBy`; Docker no longer Requires it. After the approved reboot all four tables read stock before manual writes.
- Prior targets: first pair `face662c...`, 0b own-table 925 `d992d0f9...`, and 0e own-table field-only 950 target `8c3d8af0362d2c41251478cd7948aef8d32a0ea812424b6f3dad3851063a888e`. Original per-card stock tables are retained under remote `all-925-20261113T120714Z/` and will be captured again after reboot.
- Approved recovery reboot verified all-four stock 1162.5 mV, then manual application/readback confirmed 925/925/925/950, preserving prior SCLK/MCLK/power settings. After the nonmatching 0b/0e runs, separately verified original production was restored healthy on 05/08; normal fan and `unless-stopped` policies restored. 0b/0e stayed idle, with no model allocation evident, and remain unqualified. RAS zero and no new GPU faults. Three headless 05 display connector EDID boot messages were distinguished from compute faults using exact matching.
- Read-only 2026-11-13 10:55 UTC idle snapshot, not the later load baseline: BDF 05/08/0b/0e edge 20/20/19/15°C, junction 22/23/21/16°C, HBM 20/20/19/26°C, PPT 24/24/20/14 W, VDDGFX 743/743/743/750 mV.
- An idle snapshot is not atomic exclusion. The maintenance-window stop was approved without an added barrier. Existing duct fan control observes only 05/08 junction; the operator confirmed effective airflow for both pairs.
- Exact source package `linux-source-7.0.0=7.0.0-30.30` SHA256 `cc4a1eb27b03bf384293f203fb7a59850008038d4af4fee77c5e4b6b8e7700aa` matches APT metadata and running kernel package. It shows PowerPlay reset under PM mutex, not proof that a reset cannot hang or that the voltage cap is physically binding. The old `fuser` check gave a false negative; root `/proc/*/fd` character-device major/minor scanning instead detected the running Strata descendant and then zero holders after stop.
- First baseline attempt stopped before any engine due to an overly strict fan guard: real `pwm2=255`, mode1, tach >2300 RPM reports `pwm2_enable=0` for full-speed override. The nct6775 driver maps mode0+pwm255 to enable0. The guard was corrected and the same maintenance window resumed; two runs and guarded production/fan restoration succeeded.

## Material Decisions
- 2026-11-13: user approved execution/stop/tests/commit/push, then superseded all candidate autostart with temporary-only settings and reboot-to-stock recovery. Preserve this precedence.
- 2026-11-13: bounded comparisons replace the earlier broad final-soak proposal under the latest Pareto instruction. Claims are limited to the executed workload and observed duration.
- 2026-11-13: maintenance-window instruction supersedes the invented admission-barrier prerequisite: use fresh idle checks and graceful stop, not a firewall/proxy framework. An unknown second-pair airflow does not block the 05/08 baseline. The old `fuser` false negative calls for namespace-aware detection, not a conclusion that a quiescent window is impossible.
- 2026-11-13: operator supplied a photo and explicitly confirmed airflow works for both paired ducts; physical setup is outside scope. Do not assume both fans use PWM2; retain actual sensor/thermal monitoring.
- 2026-11-13: latest user fixed all four nominal caps to 925 mV, superseding optimization, temperature-improvement and 3% qualification; per-card actual watts and simultaneous totals are now required. Preserve own clocks and all other table bytes, no autostart, no four-GPU model conversion.
- 2026-11-13: user explicitly approved a controlled recovery reboot and one fixed correction: 0e 950 mV, other cards 925 mV, each own clocks unchanged; exactly two matched second-pair tests, stop on any fault. This supersedes the all-925 target and prior lack of reboot approval.
- 2026-11-13: parent clarifies previously approved restoration permits known-working production on 05/08 despite the distinct 0b/0e output/MTP mismatch, provided real placement and hardware safety are verified. This does not waive the failed second-pair gate or authorize further voltage writes, load tests or reboot.

## Checkpoint History
- 2026-11-13: read-only RECON and plan review completed; measurement review accepted within-pair methodology, safety review required guarded restoration instead of unconditional production restart. Goal/plan copied; implementation delegated next.
- 2026-11-13: R2 partial: removed effective old systemd activation without touching live tables or restarting Docker; backups under `/var/backups/gfx906-undervolt-20261113/`. Verified no reverse pull dependencies and service health. Second-pair physical airflow is not established by current fan tach or temperature sensors; an ingress barrier also remains to be established before stopping production.
- 2026-11-13: R4 blocked before writing by missing proof of runtime table reinitialization/voltage semantics and a demonstrated false-negative holder check; R3 second pair needs physical airflow confirmation. No load baseline or before/after result was obtained. A first-pair baseline may remain feasible after a separately validated ingress barrier; it was not attempted, not ruled out. The goal remains active rather than declaring that all approved work is impossible.
- 2026-11-13: R3 partial: 05/08 two-run native load baseline completed and production/fan restored, despite one pre-engine fan-check false positive. User superseded the previously asserted ingress-barrier prerequisite. Exact running kernel source and 900-field identity established; a concrete exclusive manual-write guard was independently reviewed; no candidate written at this checkpoint.
- 2026-11-13: 05/08 900 mV nominal trial: PP 638.233/639.350, TG 55.783/56.084 tok/s; identical output/MTP, no RAS/kernel fault; rejected under then-current thermal gate. Reviewed guarded recovery restored the exact captured 925 tables and production/fan. Latest user then superseded that gate with explicit fixed 925 on all cards and an all-card wattage report.
- 2026-11-13: R7 partial: all four 925 field readbacks verified, without other table/clock/power-cap changes. All-four-925 05/08 workload passed; 0b/0e returned `DONE nonfinite` at first decode with zero outputs, no RAS/kernel fault. Its 925 settings remain but are not correctness-qualified. Full raw telemetry and failure summary preserved; production remains stopped and fan100 pending safety disposition.
- 2026-11-13: R5/R7/R8 blocked: one manually initiated monitored retry on 0b/0e stopped on 0e gfxhub no-retry VM page faults at 12:21:12 UTC; all RAS counters remain zero. No further GPU writes or production restart attempted. Evidence and bounded power statistics in `artifacts/gfx906-undervolt-20261113/results.md`; request an explicit recovery/reboot window rather than claiming completion.
- 2026-11-13: R2/R9 progress: user approved reboot and 0e950. Snapshotted `unless-stopped`, temporarily set `no`; reboot changed boot ID and all four read back stock 1162.5 with zero holders/RAS and tuning autostart disabled. HIP ordinals 0/1 under visibility2,3 again resolve 0b/0e. Three headless-connector EDID boot messages were distinguished from compute faults. No post-reboot GPU-setting writes yet.
- 2026-11-13: R9 verified/R10 blocked: manually applied 925/925/925/950, checked each target and prior clocks/power. Two 0b/0e runs completed 65536/512 with no new GPU/RAS faults: PP 748.396/743.032, TG 62.956/61.562 tok/s. Output IDs differ at index 20, MTP 210/264 versus 203/269; equality gate fails. Strata stopped, fan100 and restart policy `no`; no further writes or tests.
- 2026-11-13: R5 verified: after parent clarification, restored original known-working 05/08 production without any GPU-table write, reboot or model benchmark. Confirmed actual qualified engine HIP0/1 and renderD128/129 placement, 0b/0e idle, healthy loaded model/context/images/auth, zero RAS/new GPU faults, normal fan policy and original `unless-stopped`. R10 remains blocked; the mismatch is not proven to be voltage instability.

## Completion
- Overall objective remains blocked by R8/R10: second-pair outputs and MTP counts did not match. R5 production restoration is verified independently on 05/08; this does not waive or qualify the second-pair result.
