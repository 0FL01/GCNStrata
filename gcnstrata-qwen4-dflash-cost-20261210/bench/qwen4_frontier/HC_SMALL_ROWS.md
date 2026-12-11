# HC measured small-row admission

Status: default off; the selected PP4/pipe512 SMALL+HPA profile is
[production-qualified](receipts/hc-production.json). The retained component
matrix passed all sixteen actual-prefix cases and eight library-dispatch
diagnostics. [Native85](receipts/hc-native85.json),
[canonical40](receipts/hc-canonical40.json), long-context and live AgentOps
gates are complete for that profile. Other pipeline policies remain separate
experiments.

## Runtime contract

`STRATA_Q4_HC_SMALL_ROWS=1` extends only `STRATA_Q4_HC=1` (the separate exact
BF16 K16 down plus GSU3 injection pair) to these six values:

`512, 1024, 1792, 2047, 2048, 4095`.

This is an exact set. Intermediate, adjacent, decode-sized, negative or oversized
values remain declined. The new variable accepts only the literal string `1`;
absent, empty, `0` and other strings leave the extension disabled. Configuration
is sampled once per process, as with the existing HC controls.

The original T2560/T4096 predicate is unchanged. Mode0 remains off; mode2 keeps
its original T2560/T4096 gate because the new component experiment measured the
separate pair. HPA or other independent paths do not inherit this admission.

Only the host row gate changes. Kernel arithmetic, launch shapes, BF16 storage,
FP32 accumulation, pointer/alignment/disjointness checks, device ownership and
the caller's same-stream order are unchanged. Injection still borrows precisely
`3*T*4` FP32 words from dead `lo` after its `gr_silu` consumer. There is no new
allocation, synchronization, general GEMM interception or decode path.

The existing `STRATA_Q4_HC_REPORT=1` diagnostic counts actual down/injection
dispatch; its per-run geometry and the pipeline route trace establish which
measured shapes executed. Keep observers out of clean timing. A flag alone is
not dispatch evidence.

## Component evidence

The matrix used source `881d27666e4fbe01a1c6b7013c9a00db1716e2e8` and standalone
ELF `9d644ce81df67c5361c9e889b2aa780ed53daca7780fd1312615077653b048da`.
It replayed exact first-T rows of retained layer0 attention and FFN X4096 with
their actual down/injection weights. This includes a T2560 prefix control, not
a separately captured T2560 trajectory. Complete raw receipts remain with the
campaign owner; the compact numeric component receipt is
`receipts/hc-small-components.json`.

All sixteen clean cases passed complete FP32-word equality, finite outputs,
all guards, unchanged input readback, unused poison and the separate dead-lo
lifetime witness. No shape was numerically rejected. Eight separate diagnostics
observed the same default library solution families at all tested shapes.
The code-object identity of the three production numerical kernels remained
the same as in the earlier standalone build.

Representative attention event medians for the complete down/injection pair:

- T2048: library 5.589397 ms, candidate 3.884904 ms.
- T1792: library 4.897983 ms, candidate 3.299971 ms.
- T1024: library 3.448091 ms, candidate 2.825158 ms.
- T512: library 2.701264 ms, candidate 2.376931 ms.
- T2047: library 5.574756 ms, candidate 3.841797 ms.
- T4095: library 9.976445 ms, candidate 6.285035 ms.

Each arm used two mirrored rounds of six complete-pair repetitions. Validation
and readbacks were outside the event and host intervals; both clocks are stored
separately. These component reductions are not PP gains, nor a qualification
of smaller pipeline policies. Removing the previous HC fallback penalty may
make such a policy worth measuring; fixed launch/expert overhead and pipeline
fill still have to be measured end to end.

## CPU proof and next gate

`test_hc_small_rows.py` compiles the actual production host gate functions and
the new header with memory-only launch/device substitutes under UBSan. It
checks the entire interval T−4096..8192 plus both int64 extrema, absent/invalid
flags, all existing modes, exact new rows, rejected adjacent rows, wrong device,
pointer overlap/alignment and the exact minimum dead-lo scratch extent. It
does not load HIP or execute a numerical device kernel.

The accepted baseline predicate and standalone probe seam are retained. The
CPU receipt also binds unchanged existing numerical function bodies. This is
source/host evidence; the next native binary must independently pass actual
dispatch, same-policy owner/canonical/raw-MTP state and STOP/recovery, followed
by clean cold/append and a decode guard on matched token IDs. Small-chunk
captures remain part of that qualification. No admission should be promoted
from the component timings alone.
