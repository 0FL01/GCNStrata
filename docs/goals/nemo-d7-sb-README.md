# D7 small-batch verification kernels (paused research)

Exact specialised kernels for verifying n=2..8 consecutive rows in one pass on 4× MI50 gfx906, plus a real-trajectory replay/audit harness. Context and economics: [D7 goal](https://github.com/0FL01/GCNStrata/blob/main/docs/goals/2026-12-19-nemo-d7-speculation.md) sections SB1–SB3, BV1–BV3 and "Outcome". Not wired into the production decoder.

## What is here

- `src/nemo/sb_replay.hpp` — forced real-trajectory window replay, per-stage/per-component HIP-event timing, bitwise audit vs sequential n=1 (normalized hidden, all 262144 logits per row, recurrent state, committed KV suffix).
- Kernels (mode bits select variants; best modes: n=1/2 `6359599`, n=3 `4262447`, n=4 `2198063`): Q8 GEMV with LDS activation stripes and fixed K128 panels, dense 96-block chunks, MXFP4 via the decode two-output LDS tile per routed slot, GDP recurrence across rows in registers, shared router gate weights, paired causal DSA scoring + per-row radix + causal attention, spill-free batched split head.
- Evidence: `nemo-d7-sb.csv`, `nemo-d7-sb2.csv`, `nemo-d7-sb3.csv` (aggregate medians, bytes, GB/s, floors), `nemo-d7-sb-resources.csv` (VGPR/LDS/occupancy). Raw logs on amude `~/strata-rd/d7-20261219/SB/v1…v10`.

## Measured (90K, ms; 138K ratios within 0.02)

| n | S0 | S1 | S2 | S3 | Forward | Ratio | Head | Window | Payload floor |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.288 | 2.305 | 2.282 | 2.342 | 9.222 | 1.000 | 0.423 | 9.651 | 5.99 |
| 2 | 2.916 | 3.054 | 3.031 | 2.974 | 11.972 | 1.298 | 0.527 | 12.507 | 6.73 |
| 3 | 3.377 | 3.607 | 3.603 | 3.436 | 14.032 | 1.522 | 0.611 | 14.653 | 7.37 |
| 4 | 3.858 | 4.143 | 4.126 | 3.992 | 16.133 | 1.749 | 0.697 | 16.832 | 7.94 |

Generic multi-row path for comparison: n=2/3/4 windows 19.95/29.35/32.65 ms. All 270+ first-window comparisons bitwise exact (not a qualification of rollback/STOP/scheduler integration).

Second-row cost per stage: +0.63…+0.75 ms; GDP+MoE blocks +280…+420 µs (main stream and concurrent route compete: recurrence, GDP output, router, MX up/down), DSA blocks +185…+225 µs. Negative: explicit MX up→act→down fusion (n=2 forward 12.0 → 17.9 ms), shared-LDS two-query attention, deduplicated KV gather, paired radix (neutral).

## Resume when

1. A two-row stage reaches **≤1.15–1.17× of one row** (three rows ≤1.27–1.31×) — the pipelined +8% break-even on real 90K/138K trajectories (needs −1.2…−1.4 ms per n=2 forward); or
2. a predictor yields long verified spans on the representative workload (frozen-source copy runs ≥16 tokens are mostly in tool calls; ceiling ≈+2.5% on the 32-request OpenCode replay with today's coverage); or
3. a better draft lifts chain acceptance substantially (today depth 1 70–73%, depth 2|1 62–67%, restart positions 58–62%).

Integration outline (for 2): enter only on a verified frozen-source run with four committed source rows; drain/reconcile B/C; verify causal rows with independent GDP promotion boundaries and shadow DSA rows; sample sequentially with unchanged seeds; commit the accepted prefix, repair committed MTP KV; flush at first mismatch, STOP or `[ARGS]` checkpoint and return to pipe3.
