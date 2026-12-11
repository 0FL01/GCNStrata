# Goal: Test usable HBM above 16 GiB on GPU 08

Status: complete
Source: User instructions on 2026-08-31 and the accepted staged RECON plan
Last updated: 2026-08-31

## Objective
Determine whether `0000:08:00.0` has independently usable HBM above 16 GiB, or obtain a decisive negative result, while preserving a verified stock-kernel and llama-service rollback path.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes
- R1: Backups and rollback are prepared before disruptive work.
  - Source: User: "бекапы и rollback не забудь сделать".
  - Acceptance: Current boot/service state and changed boot files are backed up; stock kernel is the persistent GRUB default; experimental boots are one-shot; service restart is known.
  - Primary evidence: Backup manifest/checksums, installed-kernel listing, generated GRUB entries/default, and `systemctl` unit state.
  - Status: verified
  - Evidence: `/home/bench/mi50-hbm-experiment/backups/20260831T111535Z/SHA256SUMS` verified; stock boot archive, read-only hardware capture, and identical per-card sysfs ROM backups were archived. `GRUB_DEFAULT=saved` points explicitly to `7.0.0-30-generic`. Final service ownership was restored to `/home/bench/llama/docker-compose.yml`; the compose container is healthy with `restart=unless-stopped`, and the conflicting systemd unit is inactive/disabled.
- R2: Establish a stock-memory baseline on GPU 08.
  - Source: Accepted staged plan.
  - Acceptance: HIP/BDF mapping is explicit and a 15 GiB sparse test plus one full test complete on stock kernel without mismatch, GPU fault/reset, or new UMC RAS errors.
  - Primary evidence: Tester logs, sysfs VRAM/GTT deltas, RAS snapshots, and bounded kernel logs.
  - Status: verified
  - Evidence: HIP mapping was `HIP0=0000:05:00.0`, `HIP1=0000:08:00.0`. `logs/stock-baseline/15GiB-sparse` passed two iterations with zero errors; `15GiB-full` passed one 2,013,265,920-word iteration with zero errors. Full-test monitoring reached 16,161,234,944 bytes VRAM used while GTT stayed near 14.9 MB; all before/after UMC CE/UE/DE counts were zero and the host kernel-since-start logs were empty. The kit analyzer's two fault indicators were false positives from its own grep command text.
- R3: Prove the custom kernel is behaviorally neutral with the override disabled.
  - Source: Accepted staged plan.
  - Acceptance: One-shot custom-kernel boot returns to SSH; both GPUs remain 16368 MiB, mapping is unchanged, health checks pass, and no new faults/RAS errors appear.
  - Primary evidence: `uname`, GRUB state, GPU inventory, RCC/sysfs/RAS, and kernel logs.
  - Status: verified
  - Evidence: Built and installed separately named `7.0.12-mi50-exp` from Ubuntu `linux-source-7.0.0` package version `7.0.0-30.30`; the image package SHA-256 is `b2fc66322db62afb7ae51a890c8d4826e93ce93a3f7dc27fd2148bea883b460a`. A one-shot boot returned to SSH with no override in the cmdline and module value `0`; both GPUs and HIP reported 17,163,091,968 bytes, mapping remained HIP0/05 and HIP1/08, RCC remained `0x3ff0`, UMC CE/UE/DE remained zero, and the boot log had no GPU fault/reset/timeout. Evidence archive: `logs/custom-no-override.tar.gz`, SHA-256 `dda16434c52e686906cb4a320bea33afea9e423946393087190ed661978cd43a`.
- R4: Apply the accounting override only to GPU 08.
  - Source: Accepted staged plan.
  - Acceptance: In a one-shot boot, GPU 08 reports 32752 MiB while GPU 05 remains 16368 MiB; HIP/BDF mapping is unchanged and RCC/RAS checks remain clean before allocation testing.
  - Primary evidence: Kernel cmdline/logs, sysfs/KFD inventory, RCC value, and RAS snapshot.
  - Status: not_applicable
  - Evidence: The requested clean pre-allocation state does not exist. The override was scoped correctly: GPU 05 initialized at 16368 MiB and GPU 08 reported 32752 MiB. GPU 08 then issued DMA reads/writes at `0x87fef00000`/`0x87fec00000` without IOMMU PTE access, failed the KIQ ring test with `-110`, hit fatal GPU initialization, and drove the host into soft/hard lockups before SSH returned.
- R5: Resolve whether memory above 16 GiB is independently usable.
  - Source: User request to begin the experiment and accepted staged plan.
  - Acceptance: Either the first 18 GiB boundary-crossing test produces a decisive failure and the host is restored, or clean 18 GiB evidence is cold-repeated and advanced to 24/28 GiB sparse plus one full highest-size test with VRAM growth, flat GTT, no alias/mismatch/fault/reset/RAS.
  - Primary evidence: HIP fold-test logs, monitor snapshots, kernel logs, and final stock rollback/health state.
  - Status: not_applicable
  - Evidence: The accepted stop condition triggered during GPU initialization, before HIP allocation was reachable; no 18 GiB test was run. `logs/override-boot-failure.tar.gz` (SHA-256 `1ebe3400896ee313f0a768c1e95bd1a79fdb76cbf19dcd6f6713b9eb168f4848`) is the decisive negative for the approved accounting-override route. It does not independently prove the absence of physical upper HBM; it proves this route cannot expose it safely.

### Constraints
- C1: All normal execution is through SSH; physical reset/power-cycle is available if SSH is lost.
- C2: Check active requests and GPU use before service stop, reboot, or standalone allocation tests.
- C3: Preserve `0000:05:00.0` as the control/console GPU; experiment only on `0000:08:00.0`.
- C4: Read exact remote files immediately before patching because the target directory is not version-controlled.
- C5: Never read, print, copy, or commit `[private access path]` values.

### Non-goals
- Direct RCC/MMIO writes.
- VBIOS flashing or model-weight changes.
- Testing the control GPU or both GPUs simultaneously.
- Automatic broad size matrices before the 18 GiB boundary result.

## Change Envelope
- Target: `benchmark host`, GPU `0000:08:00.0`, and a separately named custom Ubuntu kernel.
- Expected paths: a dedicated `/home/bench/mi50-hbm-experiment/` workspace, exact Ubuntu kernel source/build artifacts, `/etc/default/grub` or a minimal custom GRUB entry, `/boot/grub/grub.cfg`, and llama service state only.
- Allowed artifacts: backups, checksums, source/build packages, test binaries, bounded logs, and one BDF-scoped amdgpu patch.
- Forbidden artifacts: secrets, model copies/changes, persistent benchmark services, RCC writes, and VBIOS writes.
- User budget: llama downtime and host reboots are approved; use one controlled variable at a time.

## Current Checkpoint
- Closes: R1-R5
- Smallest next action: None; closure and rollback checks passed.
- Expected evidence: Stock kernel/default, clean GRUB, healthy compose-owned llama service, zero current GPU faults and UMC RAS errors.
- Stop or replan if: A new user instruction explicitly opens a different experimental route.

## Current State
- Resolved: R1-R3 verified; R4-R5 are not applicable because the approved stop condition fired before allocation.
- Last relevant evidence: Physical reset returned to stock `7.0.0-30-generic`; both GPUs report 16368 MiB with RCC `0x3ff0`, zero UMC RAS, and no current boot faults. Compose-owned llama is healthy.
- Blocker: None.
- Next: None.

## Material Decisions
- 2026-08-31: GPU 08/HIP1 is experimental; GPU 05/HIP0 remains control and console.
- 2026-08-31: A failure at the first boundary-crossing test ends the HBM route; no RCC/VBIOS escalation.
- 2026-08-31: Initialization failure is earlier and stronger than the boundary-test stop condition; no IOMMU/TMR workaround, RCC write, or VBIOS escalation is attempted.

## Checkpoint History
- 2026-08-31: Contract activated after RECON and explicit approval for downtime, reboot, and physical recovery.
- 2026-08-31: R1 verified; service stopped cleanly after five zero-connection samples, backups validated, and stock GRUB rollback made persistent.
- 2026-08-31: R2 verified on stock `7.0.0-30-generic`; both sparse and full 15 GiB tests passed with physical VRAM placement evidence and clean RAS/kernel state.
- 2026-08-31: R3 verified; separately packaged `7.0.12-mi50-exp` booted one-shot without override and preserved GPU size, mapping, RCC, RAS, and kernel health.
- 2026-08-31: The BDF-scoped override made GPU 08 report 32752 MiB but immediately caused upper-address DMA faults, fatal GPU init, IOMMU timeouts, and host lockup; physical reset recovered the stock one-shot fallback.
- 2026-08-31: GRUB override text was removed, stock remained the saved default, systemd ownership was disabled, and the compose service was restored healthy.

## Completion
- Resolved outcomes: R1-R3 verified; R4-R5 not applicable after the approved initialization-failure stop condition.
- Commands and artifacts: Backup manifest under `backups/20260831T111535Z`; stock sparse/full archives; custom no-override archive `dda16434c...`; failure archive `1ebe3400...`; final service archive `454047aa0dbe6203ecb154e5563425f5a6f804f28f44255b6bf7dc4896cf9140`.
- Constraint and diff-scope check: Only GPU 08 received the software override. No RCC/MMIO/VBIOS write or model change occurred. Final runtime is stock kernel, clean GRUB, zero UMC RAS, and healthy compose-owned llama.
- Final status: Complete with a decisive negative for the approved accounting-override route; physical upper-HBM capacity was not directly tested because initialization failed first.
