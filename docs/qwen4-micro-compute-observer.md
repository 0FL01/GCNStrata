# Qwen4 micro pipeline compute observer

This diagnostic is omitted at build time by default. Configure
`-DSTRATA_QWEN4_MICRO_TRACE=ON` to include the device observer; this adds the
private compile definition only to `native_mmvq.cu`. Ordinary builds retain
empty, force-inlined device hooks with no device-control loads, clock reads,
record buffers or phase/calibration kernels. Requesting the runtime observer
on such a build is an explicit admission error. A standalone probe likewise
requires `-DSTRATA_Q4_MICRO_TRACE_BUILD=1`.

Even in diagnostic builds it is runtime default off
(`STRATA_Q4_MICRO_TRACE=0`). Enabling it requires
the existing strict resident PP4 micro contract, requested cap4, capacity8 and
fixed `STRATA_DFLASH2_T=8`. It observes the third executed T8 window on every
owner. T1 and other widths do not increment that counter. All four window
positions must match. This is diagnostic source, not a production selection.

The original Q8 wave and LDS-wave templates keep their signatures, grid,
thread layout, arithmetic and dispatch selection. Thread0 of every sixteenth
CTA timestamps its dot/reduce/write body; LDS preload is outside the interval.
Recording happens after the second timestamp. A bounded65536-record buffer
counts every overflow explicitly. The existing verifier profiler stays off;
its dispatch and fusion changes are not inherited by this observer.

Separate single-thread graph markers record stage entry/exit and each group's
wait, payload, compute and publication boundaries. Shared-expert joins remain
in place before each compute-end marker. These envelopes include marker cost
and do not establish continuous useful compute. Only sampled kernel intervals
enter the overlap calculation. They show work in flight, not uninterrupted
instruction issue or total GPU occupancy.

## Clock evidence

A bounded coherent host/GPU mailbox exchanges32 timestamps before capture and
32 after the owner's streams drain. CPU `CLOCK_MONOTONIC_RAW` readings bracket
each GPU `wall_clock64()` read. Each raw request/ack round trip, queried HIP wall
clock rate and host clock resolution is retained in `Q4TRACE` lines. The
calibration spin kernel is outside inference and excluded from useful compute.
It has its own500ms device bound and a200ms CPU bound per exchange; no existing
inference timeout is loosened.

The reader intersects all clock constraints with exact rational arithmetic.
It admits an affine constant-frequency mapping within5000ppm of the queried
nominal rate, reports the resulting rate interval, round-trip spread and
maximum endpoint uncertainty, and refuses extrapolation or inconsistent
calibration. The nominal rate is not treated as an exact conversion factor.
Two nominal ticks plus CPU clock resolution conservatively cover timestamp
quantization. This model assumes clock frequency remains constant between the
brackets; both ends and every intermediate calibration exchange constrain it.

For each sampled body, the sure interior begins at the latest possible start
and ends at the earliest possible end, rounded inward. Interiors on one GPU
are unioned before counting simultaneous distinct GPUs. Empty interiors
establish no overlap. All four devices, phases, groups, positive compute
intervals and zero dropped records are required. Group envelopes are never
supplied to the overlap routine.

## Qualification contract

Before interpreting a timeline, run original e12 ELF, diagnostic ELF OFF and
diagnostic ELF ON with the same target, actual inputs, widths and sampling.
Compare exact IDs, A/O, work counters and canonical state. The original versus
diagnostic OFF comparison is necessary: added dormant device branches and
clock temporaries can change register pressure. OFF versus ON bounds observer
perturbation. Neither diagnostic timing is a clean speed claim.

The v2 qualifier deliberately pins the completed R7 041 same-geometry T1
reference: original selected64 and e12 emitted identical128 IDs and matched
the four-owner committed state; e12 additionally supplies all30 GDN hashes.
Its checkpoint1/cache geometry includes PP3747 before PP3750. The historical
cache0 comparison lacks PP3747 and differs after83 tokens even with selected64
actualT1. The original040 failure remains a failed historical comparison;
neither the historical oracle nor the measured diagnostic12f ELF is changed.
Observed boundary differences do not isolate their causal effect.

Each arm runs actual/cold followed by hot/repeat in the same process. There
is no RESET command. The first request must match the pinned fresh T1 IDs,
work, PP boundaries and canonical state. The second must report actual reuse
and compare IDs, reuse/read counts, PP boundaries, A/O and all-owner/all30
state with the original ELF's hot repeat. It is not labelled a cold request.
Raw rows are persisted before assertions. The third executed T8 window is in
the first request: cold ON/OFF therefore bounds that whole request's native
TG with recording, under cold/graph mixed conditions. Hot OFF/original bounds
dormant code-generation cost separately; hot ON/OFF covers marker overhead
after focused recording has ended. These single matched trials do not bound
the overhead of the isolated focused window.

Start R7 with separate calibration/component evidence, then a short full
fixedT8 request under the owned worker. Preserve every failed calibration or
coverage result. The reader prints positive overlap only if conservative
compute interiors intersect; otherwise report inconclusive overlap with its
actual uncertainty. Per-group and per-stage budgets can still explain wait,
payload, pipeline imbalance and the final head tail under instrumentation.

The earlier R6 SDK061 failure is separate: tracing failed in initial T1 before
any successful T8 decode. Of1107 post-capture kernel records,990 had zero
duration; the three handoff waits took approximately30s. Such records cannot
establish useful four-GPU overlap. The original raw trace SHA256 is
`2b68d7d79259c3f4879b94846d8a45183955a1a23142ac88424b8216811482df`.
This observer does not repeat that profiler path or claim its cause is proven.

CPU reader tests: `python3 -m unittest discover -s bench/qwen4_decode -p test_micro_trace.py`.
No device or E2E outcome is implied by those tests.
