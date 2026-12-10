# Adaptive T2/T3 phase observer

This diagnostic fork starts from selected e12. It measures the current adaptive
DFlash2/MICRO4 trajectory; it never forces T2/T3 proposals. Build explicitly with
`STRATA_QWEN4_PHASE_TRACE=ON`, then set `STRATA_Q4_PHASE_TRACE=1`. The selected
inline shared-expert path is required. The old verifier profiler stays OFF.

The only device additions are one-thread marker and clock-calibration kernels
in a new translation unit. Native arithmetic kernel bodies and launch shapes
are untouched. Two host launch markers are inserted between the existing routed
GU, hidden-image preparation and down launches. The scope is active only during
eligible verifier captures, never during prefill or other grouped callers.
Default OFF adds no graph nodes. Original e12 versus this ELF OFF remains a
mandatory code-generation/control comparison, including exact target/state.

Every replay increments an owner window sequence; only the first 48 actual
windows of each width T2 and T3 per process are recorded. The fixed 32768-record
buffer is bounded. Complete four-owner metadata, 64 clock brackets per owner,
width censuses, all expected per-layer phases and final footers are mandatory.
Dropped records, absent/duplicate phases, inconsistent owner width/position
sequences, errors and clock extrapolation invalidate the measurement.

Per layer the markers separate HC reads, mixer, router, shared expert, routed
GU, SwiGLU/hidden quantization, routed down, shared join, combine and residual
tail. GDN recurrence and QSA attention receive additional subinterval markers;
the full mixer interval still includes its dense projections and other state
work. The target head separates HC mix, input quantization, dense dot and pick.
Payload, wait and publish markers bound the owner critical timeline. These are
stream envelopes including marker overhead, not continuous compute/occupancy
evidence. The inline shared path means these phase intervals can be reconciled
without inventing overlap savings.

Clock calibration uses the previously qualified bounded host-bracketed
`CLOCK_MONOTONIC_RAW`/GPU wall-clock protocol. Rate and offset uncertainty remain
explicit. The consumer must apply the pre/post feasible affine clock region,
not divide raw clocks by advertised GPU core frequency.

Before interpreting routed cost as an EP2/EP4 budget, the hardware packet must
compare original e12, same-ELF OFF and same-ELF ON with the same actual corpus
requests and adaptive profile. Preserve raw rows before assertions. Require
identical inputs, outputs, work and canonical owner/GDN state; retain acceptance
and actual width sequences separately because an adaptive cost policy can react
to timing. Bind sampled windows to the ON run's actual native sequence. Bound
the observer's cold and warm request cost. Arithmetic is unchanged here, so no
new numerical-target exception applies. If perturbation is material, report it
and reduce marker scope before drawing a latency conclusion. No inference or
performance claim follows from source/build evidence alone.
