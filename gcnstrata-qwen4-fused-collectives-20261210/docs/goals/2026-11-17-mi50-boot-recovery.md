# Goal: recover four MI50s and qualified Strata after boot

Status: blocked
Source: user, 2026-11-17: «там гпу есть, четыре ми50 стоит, выясняй почему они не загрузились, ребут разрешён, нужно поднять гпу»; previous explicit authorization to restore existing production/autostart.
Last updated: 2026-11-17

## Objective and execution directive

Restore enumeration and amdgpu/KFD accessibility for all four installed MI50s, then restore the existing qualified Strata configuration and autostart safely. Complete the frozen outcomes with minimal reversible action and direct evidence; stop at a proven external blocker or before a persistent risky boot change needing a separate decision. A reboot is explicitly authorized; it is not proof of recovery by itself.

## Frozen outcomes

- R1: Four AMD gfx906 devices enumerated and driver/KFD/render devices available. Evidence: PCI vendor/device IDs, driver links, `/dev/kfd`, render nodes and GPU idle/holders. Status: blocked: target access lost before the authorized attempt.
- R2: Existing qualified 1350 MHz / 1000 mV profile verified for all four, selected existing binary/config unchanged, Strata healthy with expected model and binary. Evidence: existing table hashes, tuning status, `stratactl status`, safe smoke as applicable. Status: blocked by R1 and access.
- R3: Existing production autostart remains enabled without bypassing safety or manual stop semantics. Evidence: Docker/unit state and limited boot/start checks; separately label an actual reboot observation. Status: blocked by access and the pre-existing ungated tuner-failure path described below.

## Constraints and envelope

- Preserve production config/image/binary, weights, foreign dirty deployment checkout and parent untracked files. No Q4 downloads, benchmarks, new model, engine code, tuning experiments or ad hoc voltage/clock writes.
- Use benchmark host via mi50 MCP, no nested SSH, no secrets or expanded compose. Check clients, test jobs, GPU holders and ongoing important I/O before disruption. Prevent unqualified automatic inference during an authorized reboot; restore intended autostart afterwards.
- Read exact runtime files before edits. Existing tuning service/profile may be restored as previously qualified; no arbitrary PCI/sysfs writes, BIOS/firmware changes, package upgrades or physical cold power without evidence and required approval. Persistent boot-risk changes require explicit escalation.
- Expected surfaces: read-only PCI/driver/boot logs; existing Docker restart policy/tuning service and, only if justified, temporary bounded lifecycle control. Record rollback and runbook only for durable findings. Hybrid goal stays separate.

## Current checkpoint

- R1: determine whether PCI endpoints are absent versus driver binding failure; inspect current and previous boot PCI/firmware/resource evidence, actual IDs, driver policy and kernel. Establish safe reboot controls before any disruptive action.
- Baseline: prior benchmark host boot 2026-11-17 16:06:59 +03, PCI sysfs had zero AMD devices, former GPU paths 05/08/0b/0e absent, `/dev/kfd` and `/dev/dri` absent. Docker is enabled with `unless-stopped`, attempted and failed to start `strata-api`; tuning unit failed waiting for GPU interfaces. Qualified binary SHA `a4f4e40862be165d9eb9b9c1c8fc2e8952d07fcd756308b0f87488ef4aefb15b`, config SHA `61c26552f2955e52dfcbceb1236ae7662f8fc25aaedcd01c6b5c38196183b62f`.
- Current boot ID `[host-specific ID]`, kernel `7.0.0-30-generic`. Previous boot had PCI root ports 00:02.0/02.2 and VEGA20 `[1002:66a1]`; current root tree omits those ports and has `00:03.0`/`00:03.2` links width x0. This is upstream PCI enumeration/link evidence, not proof of a specific hardware cause. Reference qualified table root-read SHA `5c2c879f66d7046b4cce0b670516f11011144d5d842d7ee14eeaff7ad494b51c`.
- One soft reboot was proposed, with prechecks and temporary suppression of unqualified automatic startup. No changes were made at this checkpoint.
- Independent review found that success of tuning and profile checks on one boot does not protect later automatic starts: Docker has `After=amd-gpu-tuning.service`, not a requirement that the tuner succeeded. Thus do not restore `unless-stopped` after a future temporary suppression based only on current-boot qualification. A safe future-boot gate requires a separately assessed/approved persistent boot change or explicit operator decision; the existing `unless-stopped` is a pre-existing unsafe-on-tuner-failure risk, not a verified gate. Preserve manual stop semantics. Starting the existing qualified service after recovery and idle/profile checks is distinct from verifying safe future autostart.
- Blocker: the management channel timed out, and service health returned HTTP 502. Target state was unknown after the last read-only snapshot.
- Stop before speculative persistent kernel/BIOS/firmware modification or physical power cycle; record evidence and exact minimum unlock.

## Checkpoint history

- 2026-11-17: user explicitly authorized targeted GPU recovery and reboot; production down, PCI GPUs absent in prior snapshot. No GPU or deployment changes by this executor.
- 2026-11-17: root-port/link comparison established the fault precedes AMD driver binding; one controlled reboot was planned but access failed before its safety preconditions or execution. Sol independently identified the future-boot tuner gating gap; no operational change was made.
- 2026-11-17 13:55:51 UTC: access restored, boot ID `[host-specific ID]`. Four `1002:66a1` devices 05/08/0b/0e bound to amdgpu, `/dev/kfd` and four render nodes present; all four `pp_table` hashes matched `5c2c879f66d7046b4cce0b670516f11011144d5d842d7ee14eeaff7ad494b51c`. Tuning unit `active`/`success`; Strata running healthy on expected model/binary, config SHA unchanged, Docker policy `unless-stopped`, one in-flight request. Current recovery observed; physical cause and safe future boot-gate behavior remain unverified. No lifecycle/tuning action by this executor. User directed return to Q4 work; incident goal remains blocked for the unqualified future-boot gate, not an active hardware investigation.

## Completion

- Pending real device/profile/runtime recovery, independent review and affected-constraint check.
