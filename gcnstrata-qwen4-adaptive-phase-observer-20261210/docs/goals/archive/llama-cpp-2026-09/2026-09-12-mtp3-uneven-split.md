# Goal: MTP 2→3 and uneven layer-split A/B on accepted be416 baseline

Status: complete
Source: user 2026-09-12 instruction + compressed Reddit/HF research (b22); two approved crumbs
Last updated: 2026-09-12

## Objective
Decide by measured A/B whether (1) MTP draft depth 2→3 with the same Q8_0 sidecar and (2) an uneven layer split shifting ~2 layers GPU1→GPU0 improve warm TG on the frozen 16k/64k workload. Adopt winners sequentially with full requalification; keep everything else frozen.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. One variable per comparison. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes
- R1: MTP3 functional gate (no timing until passed)
  - Source: user crumb 1 + known risk (verify batch up to 4 tokens vs cache/MMVQ qualified on 1–3)
  - Acceptance: short greedy request + forced all-reject (`--spec-synth-rates 0,0,0`) on MTP3 config show sane draft counters (draft_n>0, accepted 0 under synth), no new errors/CPU-fallback, exact output IDs deterministic; GPU1 VRAM headroom confirmed
  - Primary evidence: raw responses + startup log + rocm-smi
  - Status: verified
  - Evidence: unit `llama-mtp3-probe` success. Post-load VRAM 11.25/14.04GB (guard 16.5GB holds). Natural 64-token probe: draft 49/41 accepted (84%), no errors. Forced 16k/96 reject: 140 proposed, 0 accepted. Baseline A restored afterwards.
- R2: MTP3 A/B/B/A timing decision (same image, only `spec-draft-n-max`)
  - Source: user crumb 1
  - Acceptance: warm harmonic TG at prespecified 64k endpoint (+16k control), exact output streams per arm compared (streams MAY differ across MTP depths — acceptance-gated comparison, report draft accept rates), PP/full-wall reported separately; ~2% to adopt
  - Primary evidence: comparison.json + raw blocks
  - Status: verified
  - Evidence: unit `llama-mtp3-matrix` success, 4 full blocks. Warm harmonic TG pooled over both blocks per arm — 16k: MTP2 13.628 (15.153/12.452/15.163/12.305) vs MTP3 11.291 (11.166/11.413/11.070/11.527) = −17.1%. 64k: MTP2 7.849 (7.652/8.074/7.681/8.007) vs MTP3 7.362 (7.051/7.733/6.998/7.733) = −6.2%. Repeatability good (mtp3-1≈mtp3-2, mtp2-1≈mtp2-2). Draft accept 16k: MTP2 87–97% (302–333/342–347) vs MTP3 78–84% (326–343/407–418) — 3rd draft accepted rarely, extra draft work costs more than it gains. PP unchanged (97.3–97.4s / 505–506s both arms). DECISION: REJECT MTP3, stay on nmax=2.
- R3: uneven-split A/B/B/A timing decision vs phase winner
  - Source: user crumb 2 (OP uses -ts 26,10; ours 1,1 with GPU1 fuller: 15.3 vs 12.2GB, draft on GPU1)
  - Acceptance: same bar as R2; candidate `tensor-split = 26,22` first (≈2 layers GPU1→GPU0); verify actual per-device layer counts from startup log; VRAM peaks both devices
  - Primary evidence: comparison.json + startup logs + VRAM
  - Status: verified
  - Evidence: unit `llama-split-matrix` success, 4 full blocks. VRAM moved as intended: GPU0 11.71→12.34GB, GPU1 14.56→13.91GB (gap 2.85→1.57GB). Warm harmonic TG pooled — 16k: base 13.624 (13.553/13.696) vs split 13.850 (13.886/13.829) = +1.66% (pairs +2.4/+1.0). 64k: base 7.845 (7.837/7.853) vs split 7.907 (7.918/7.895) = +0.79% (pairs +1.0/+0.5). All 4 pairs same sign but BOTH pooled magnitudes below the ~2% bar (64k primary less than half); pair spread tight (±0.3), so a 3rd pair cannot plausibly lift pooled 64k to +2%. Draft acceptance identical (deterministic per config), PP unchanged. DECISION: REJECT split, stay on ts 1,1.
- R4: winner requalification + deployment
  - Source: standing production-quality bar (stream/cancel/tools/retrieval64k, forced all-reject, state save/restore, normal MTP acceptance, idle/health)
  - Acceptance: full qual suite passes on final config; exact config snapshots + rollback preserved
  - Primary evidence: qualified.json + final-state checks
  - Status: verified
  - Evidence: winner = unchanged baseline A (both crumbs rejected). This exact config already passed the full long-context qual suite; fresh final-state check 2026-09-12: config byte-matches A, image be4163, model loaded, health ok, idle 131072 slot, smoke 64 tokens tg=16.61 with draft 42/42, VRAM 11.71/14.56GB. Rollback = the same config (nothing changed in prod). No deployment action needed.

### Constraints
- C1: image be4163 frozen; ONLY models.ini `spec-draft-n-max` / `tensor-split` change between arms. No source edits, no new images.
- C2: MTP stays ON in all arms; ranked112/2, graphs-off, PLE, dummy-skip, no-V, DIO/NVMe, ctx131072/slot1, b/ub1024, threads16/16, q4_0 everywhere frozen.
- C3: guarded stop/release/recreate with idle + GPU/VRAM + Shmem/MemAvailable gates (existing matrix.py pattern). Downtime approved; never interrupt active requests.
- C4: no model/secret edits; protected branches untouched.

### Non-goals
- q8_0 KV, W4A16 requant, vLLM stack, FP8 PLE, NVMe-offload of PLE (all rejected in b22 research).

## Change Envelope
- Target: production preset only (`/home/bench/llama/models.ini` two keys)
- Expected paths: remote artifact dir `/home/bench/llama-backups/20260912-mtp3-split` (scripts, snapshots, raw blocks, comparisons)
- Allowed: A/B harness scripts (copy of proven matrix/long-block pattern), diagnostic transient units
- Forbidden: source/image changes, model weight changes, `.env` reads

## Current Checkpoint
- Closed. Both crumbs rejected on measured A/B; baseline retained and verified. Test sweep green. Stop.

## Completion
- Resolved outcomes: R1/R2/R3/R4 verified (R2, R3 negative on data; R4 = no-op, baseline already qualified + fresh final check).
- Commands and artifacts: `/home/bench/llama-backups/20260912-mtp3-split` (matrix, probe, summaries, memory samples, final-smoke); `/home/bench/llama-backups/20260912-tests/build.log` (test build).
- Constraint and diff-scope check: preset-only changes during A/B, all restored to byte-identical baseline; no source/image/model/secret changes; guarded transitions throughout.
- Final status: complete.

## Current State
- Resolved: baseline verified; harness built (matrix A/B/C + probe); probe unit running since 2026-09-12
- Last relevant evidence: batch-4 source audit — moecache step() is token-count agnostic (observation-driven); risk isolated to graph/MMVQ batch-4 paths, gated by functional probe instead of full static audit
- Blocker: none

## Current State
- Resolved: baseline verified (image be4163, ts 1,1, nmax 2, NVMe bind, idle preflight pending)
- Last relevant evidence: b22 research summary
- Blocker: none
- Next: batch-4 source audit

## Checkpoint History
- 2026-09-12: goal frozen from user instruction; baseline config re-read from benchmark host

## Completion
- Resolved outcomes:
- Commands and artifacts:
- Constraint and diff-scope check:
- Final status:
