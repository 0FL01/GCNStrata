# Swift R23: handoff from decode to prefill qualification

## Freeze the decode reference

- Use the documented installed Swift R22 runtime `898054e5` (ELF `02f9d24b…`, config `bb135761…`, cache6/16384/parking0) as the decode comparator. Check actual service identity, traffic and GPU lease on amude first. R20 `580762ca` is the documented rollback and the cold-prefill performance comparator, not the decode target.
- [R22 AgentOps receipt](2026-12-13-swift22-live.json): basic 8/8 at 254.34 native tok/s, 122.703 s summed time to correct result. Advanced 8192/low 2/4, 200.56/200.31 tok/s on solved tasks only; prefix-arena 184.80/184.51. Preserve outcomes, time to correct result and per-task visibility. Do not gate on an invented 200 tok/s for every task.
- Close this decode pass after preserving any reportable profiler / wire changes on their own research refs. Do not bundle the in-progress verifier, phase observer, wire or arithmetic modifications into the prefill candidate. If the owner elects to promote a later decode result, pin and qualify that exact runtime before making it the comparator.

## Existing candidate, no duplicate implementation

- This branch carries the existing prefill-only `17ef87b9`, directly on `b34220d7`. It enables rolling and next-PLE gather for eligible cyclic reads with existing four slabs. No weights, verifier, sampler or cache policy changes. Earlier split toggles are archived in `archive/swift22-rolling` and `archive/swift23-prefetch`.
- Its recorded segmented 68,285-token A/B: R22 waves → rolling 30.84→28.60 s (2,214→2,388 tok/s); rolling → rolling plus PLE 28.56→27.26 s (2,391→2,505 tok/s). Separate pairs, not one cold request or proof at 349K. GPU release qualification remains open.

## Qualification order and stop criteria

1. On a reserved four-gfx906 window, with the permanent benchmark and exact pinned config/weights/chunks/input IDs, compare clean R22 vs candidate (ABBA) on fully cold 65,536, 200,000 and 349,000 and on a same-policy warm append. Request fixed output length and report read/reuse counts, prompt-phase wall time and generated tokens separately. Record a fresh R20 cold comparator on the same fixtures, or label the historic R20 349K **144.47 s / 2,416 tok/s** as historical. The two R22 cold runs were **191.95/191.98 s / ~1,818 tok/s**. Require no repeatable slowdown vs R22 across the tested shapes; reclaim the R20 cold regression before claiming it gone. Same build settings, no concurrent labs, no expert streaming, still six checkpoints every 16,384. Don't keep an instrumented build as the timing control.
2. Run the existing state/replay harness on the exact candidate: physical GDN/QSA comparisons, greedy IDs and finish, committed positions and per-layer ordering, SAVE/RESTORE on candidate's own state, full 349,000+16 fill with 349,015 reuse/read1, STOP/retry and forced reject. Exercise a STOP with look-ahead in-flight and an uneven final chunk at a capture boundary. Match application-level replay and report raw adaptive differences separately.
3. Re-run matched basic ABBA and advanced 8192/low against the pinned R22; publish native decode, prefill and time to correct result, and grade before comparing speed. Prefix-arena is a separate row. Keep prod and rollback untouched unless the exact candidate passes.
4. If 349K still misses, profile only the gap: H2D/D2H and host/stream waits per visit, per-owner idle at wave/capture boundaries, PLE gather and checkpoint publication. Up to 15 FP32 handoffs vs three in R20 is a transport hypothesis, not a measured allocation of the 47.5 s. Price a bounded FP32 stripe/event handoff using the current staging route before changing chunk geometry, precision or save cadence. The prior direct-peer variant produced wrong outputs and is not the first retry.

Commit measured findings even on a negative result. Push each qualified change with its exact build/config and receipts after validation; do not promote a partial result. This handoff records source and CPU evidence, not a deployment or a new GPU pass.

Local verifier: extracted CPU `cycle_wave_test`, GCC C++20 with optimizations, 10/10 passes on NC Lab. No new GPU run.
