# Goal: move llama models to Btrfs NVMe

Status: complete
Source: user-approved NVMe migration plan, preserving Btrfs with `nofail` and `compress=zstd:1`, 2026-09-10
Last updated: 2026-09-10

## Objective / execution directive
Mount the existing NVMe Btrfs persistently, copy and verify every model, then switch only the Compose model bind and prove faster DIO startup. Keep the SATA model tree as rollback.

## Required outcomes
- R1: persistent Btrfs mount is safe when the disk is absent.
  - Acceptance: fstab uses the existing filesystem UUID with `nofail`, bounded device wait, `noatime`, and `compress=zstd:1`; effective options are verified.
  - Primary evidence: exact fstab entry, `findmnt --verify`, remount and effective mount options.
  - Status: verified
  - Evidence: existing empty Btrfs retained at UUID `[host-specific ID]`; fstab uses `defaults,nofail,x-systemd.device-timeout=10s,noatime,compress=zstd:1`. `findmnt --verify` reports zero errors, remount succeeds, effective options contain `compress=zstd:1`, and the kernel reports `use zstd compression, level 1`.
- R2: all models are copied intact to NVMe.
  - Acceptance: all source relative paths and SHA256 values match the destination; SATA source is unchanged.
  - Primary evidence: source/destination manifests and filesystem capacity.
  - Status: verified
  - Evidence: rsync copied all15 regular files and133299374992 logical bytes in766s. Complete source/destination SHA256 maps match; relative paths, sizes, modes and ownership also match after an unmount/`mount -a` cycle. Btrfs reports121874604032 bytes available. Allocated size133237547008 bytes, so quantized models compress negligibly as expected.
- R3: Compose serves the same model from NVMe and startup is measured.
  - Acceptance: only the host model bind changes; current reaches loaded with health, one 131072 slot, MTP and q4_0 target/draft KV intact; startup is compared with the recent 237.7 s SATA DIO observation.
  - Primary evidence: Compose config, mount source, startup logs/timing, authenticated model/slot and health checks.
  - Status: verified
  - Evidence: only the host bind changed to `/home/bench/models-nvme:/models:ro`; `models.ini` is byte-identical. Two load-to-ready observations are158.422s and159.921s versus the recent237.662s SATA observation. Final container mount source is NVMe; current is loaded, healthOK, one idle131072 slot, and logs confirm target/draft q4_0 plus draft-mtp onROCm1.

## Constraints / change envelope
- Exact device: Samsung MZALQ256HBJD-00BL2, serial S65FNX3T615714, stable by-id path; root remains `/dev/sda2`.
- Preserve the existing Btrfs filesystem and UUID; no ext4, repartition or format. Existing NVMe data need no backup.
- Mount at `/home/bench/models-nvme`; keep `/home/bench/models` unchanged for rollback.
- Preserve model preset, image, API secret reference, context131072, DIO, layer split, batch/ubatch1024, MTP2 on ROCm1, and target/draft q4_0 KV.
- Never print or copy `.env`; no model deletion, new dependency or service.
- Copy may run before cutover; recreate only after idle-slot and GPU checks.

## Current checkpoint
- Closed. All required outcomes verified; stop.

## Current state
- NVMe `/dev/nvme0n1p1` is an unmounted single-device Btrfs filesystem UUID `[host-specific ID]`; no fstab entry or holders were found during RECON.
- Destructive preflight confirmed the stable Samsung serial and that root is `/dev/sda2`. Read-only inspection found the Btrfs empty with253861625856 bytes available. It is now mounted persistently at the approved path with the verified options above.
- Source contains 15 regular files, 133299374992 logical bytes, no symlinks. Compose currently binds `/home/bench/models:/models:ro`.
- Recent same-runtime SATA DIO load-to-ready observation: 237.7 s.
- Evidence directory: `/home/bench/llama-backups/20260910-nvme-models`, including complete hash maps, copy/load timings, exact pre/post configs, startup logs, smoke result and `migration-summary.txt`.

## Completion
- Resolved outcomes: R1–R3 verified.
- Evidence: effective Btrfs mount and kernel zstd confirmation;15-file SHA256/metadata equality after remount; two reproducible NVMe load timings; final authenticated runtime and immutable Compose/preset checks.
- Constraint check: existing Btrfs/UUID and SATA models preserved; no partition, model, preset, image, secret or source-code change. `nofail` and bounded device wait are persistent. Runtime keeps DIO, ctx131072, layer split, batch/ubatch1024, MTP2 onROCm1 and q4_0 target/draft KV.
- Final status: complete; NVMe runtime active and rollback remains the one-line SATA bind restoration.
