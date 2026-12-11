# Goal: MTP draft-quant ablation shared-Q8_0 vs shared-Q4_K_M (16k)

Status: complete
Source: user 2026-09-12 instruction (aria2c download shared-Q4_K_M, parallel 16k A/B, compare Q4 vs Q8)
Last updated: 2026-09-12

## Objective
Decide by measured 16k A/B whether the shared-Q4_K_M MTP sidecar (1.78GB, vendor-claimed ~2pts less acceptance) matches shared-Q8_0 warm TG while freeing ~0.8GB GPU1 VRAM. Adopt only on parity-or-better TG with acceptable acceptance; keep everything else frozen.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. One variable per comparison (only `model-draft` path). Finish when resolved.

## Frozen Contract

### Required Outcomes
- R1: Q4 file on disk, intact (size ~1.78GB / 1911MB, GGUF magic readable)
  - Source: user download instruction
  - Acceptance: aria2c completes, .aria2 control gone, file size matches HF length, first bytes parse as GGUF
  - Primary evidence: ls + size + magic check
  - Status: verified
  - Evidence: size 1907151936B == HF API size exactly; GGUF magic ok. Two infra faults fixed along the way: (1) first aria2c session stalled at 99.8% (killed, resumed with -x4 + timeouts, completed); (2) downloaded to SATA but container mounts NVMe → `No such file` on first D load; copied to `/home/bench/models-nvme/.../MTP/`, verified. Q4-1 first attempt failed on `model not loaded` due to (2); resume script recreated D in place after guarded stop/release and completed the matrix.
- R2: 16k A/B timing Q8 vs Q4 (same image be4163, MTP2, ts 1,1; only draft path differs)
  - Source: user A/B instruction
  - Acceptance: 2× 16k blocks per arm (full PP + 2 warm prefix-reuse, 512-out greedy seed4242 ignore_eos), exact output streams compared per arm (streams MAY differ across draft quants — acceptance-gated comparison, report draft accept rates), PP/full-wall separate; adopt Q4 only on TG parity-or-better AND acceptance drop ≤ ~3pp
  - Primary evidence: comparison JSON + raw blocks + VRAM
  - Status: verified
  - Evidence: `draftq-comparison.json`, A/B/B/A q8-1/q4-1/q4-2/q8-2 (unit llama-draftq-resume2). Warm harmonic pooled — Q8 13.564 (13.555/13.573, repeatability ±0.1%) vs Q4 13.141 (13.107/13.176) = −3.12%. Acceptance — Q8 92.5/97.4/87.0% vs Q4 76.8/89.6/89.9% (drop ~5–16pp cold, ~8pp warm1; worse than vendor-claimed ~2pts). PP unchanged (97.8–98.6s both). VRAM saved as predicted: GPU1 14.50→13.68GB (−0.82GB), GPU0 11.64 unchanged. Within-arm streams deterministic (q4-1≡q4-2, q8-1≡q8-2 counters). DECISION: REJECT Q4, stay on shared-Q8_0.
- R3: requalify + deploy winner (or retain Q8)
  - Source: standing production-quality bar
  - Acceptance: full qual suite on final config if changed; otherwise retain Q8 with final-state check
  - Primary evidence: qualified.json or final-state check
  - Status: verified
  - Evidence: winner = unchanged Q8 baseline (already fully qualified); final state 2026-09-12: models.ini model-draft=Q8_0, image be4163, health ok, q8-2 block ended idle. Rollback = same config (nothing changed in prod).

### Constraints
- C1: image be4163 frozen; ONLY models.ini `model-draft` path changes between arms.
- C2: MTP ON, ranked112/2, graphs-off, PLE, dummy-skip, no-V, DIO/NVMe, ctx131072, b/ub1024, q4_0 target KV frozen.
- C3: guarded switch with idle/GPU/Shmem gates; downtime approved.
- C4: no source/image/model-weight changes except the new sidecar file download; no `.env` reads.

## Change Envelope
- Target: production preset `model-draft` path only + new sidecar file
- Expected paths: `/home/bench/llama-backups/20260912-mtp3-split` (mode D harness), `/home/bench/models/.../MTP/mtp-...-shared-Q4_K_M.gguf`
- Forbidden: source/image changes, other preset changes

## Current Checkpoint
- Closed. Q4 rejected on data (TG −3.1%, acceptance −8pp); Q8 retained and verified. Stop.

## Completion
- Resolved outcomes: R1/R2/R3 verified (R2 negative on data; R3 = no-op, Q8 already qualified + final-state check).
