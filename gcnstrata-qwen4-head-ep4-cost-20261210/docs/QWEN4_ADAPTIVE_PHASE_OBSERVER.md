# Adaptive T2/T3 phase observer

This diagnostic fork starts from selected e12. It measures the current adaptive
DFlash2/MICRO4 trajectory; it never forces T2/T3 proposals. Build explicitly with
`STRATA_QWEN4_PHASE_TRACE=ON`, then set `STRATA_Q4_PHASE_TRACE=1`. The selected
shared-expert scheduling is preserved, including its actual side stream. The
old verifier profiler stays OFF.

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
evidence. The ordered main-stream partition retains dispatch and join intervals.
Separate markers surround actual shared work on its resolved stream. Their
elapsed and intersection envelopes are subsets, never added to the main
partition or interpreted as simultaneous-compute evidence.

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

## R11 forked shared-stream correction

R10/070 ON exited at initialization, before requests: the admission guard
incorrectly assumed the selected runtime used an inline shared expert. Its
actual host flags include `STRATA_HIP_GFX906` and `__HIP_PLATFORM_AMD__`, while
the retained `sh_stream_on()` default checks `STRATA_USE_HIP`. The latter is
absent from `strata_engine`; therefore the selected default is forked. The
diagnostic does not change this scheduling or add a device-wide define.

Protocol v3 records the actual shared-fork setting for each owner and requires
the shared markers to follow the HC input and precede the existing join.
Cross-stream record interleaving is admitted; ordering within each stream,
complete phase identity, clock bounds and route census remain mandatory.
A separate same-original-ELF `STRATA_SH_STREAM=0` control may measure inline
scheduling against selected e12, with its own output/state and timing checks.
It is a candidate scheduling change, not observer-overhead evidence.

R11/030 passes original/OFF/ON output and all-owner/full-GDN state, 48 actual
windows of each T2/T3, all clocks, all forty layers, route census and the frozen
perturbation limits. The selected shared path is confirmed forked. The separate
inline candidate is slower: 86.39090 to 84.01431 t/s in this state-instrumented
1024-token screen, so it remains unselected.

Instrumented routed GU/hidden/down totals are 4.67294/6.44130 ms at T2/T3.
HC reads total 3.52108/4.08225 ms, mixer 7.13487/8.24507 ms and router/plan
1.98069/2.09751 ms. The route-count maximum over balanced mean averages
1.62461/1.56979 for four ranks; those counts are not weighted kernel cost.
Global EP4 alone lacks the routed budget needed by its idealized 15 ms target.

The main-stream gap from RouterDone to SharedBegin costs 1.44054/2.47582 ms,
with no native model operation between the two markers. The first marker's
serial quadratic route census accounts for material observer work. This is
retained instrumented evidence, not an exact subtraction from OFF timing.
A successor replaces that census with a route-ID snapshot and host analysis
before drawing finer body-cost conclusions. See
`bench/qwen4_decode/receipts/20261210-r11-adaptive-phase-fork.json`.

## R11 native route snapshots

Protocol v4 copies the actual 16/24 router IDs into the bounded record instead
of calculating distinct counts on the GPU. The host calculates the census;
the strict reader independently checks it against all original IDs, their
per-token uniqueness, range and inactive padding. Non-route markers write only
their header. Native operators, adaptive policy and shared scheduling remain
unchanged.

R11/031 passes all three original/OFF/ON arms, exact output and committed/full
GDN state, 48 T2 plus 48 T3 windows, four clocks and all forty layers. Its
RouterDone-to-SharedBegin gap falls to 0.28208/0.37272 ms from the retained
v3 1.44054/2.47582 ms. ON/OFF native-width mean ratios fall from 1.14137/1.10796
to 1.10607/1.07752. These are bounded single-trial diagnostics; adaptive paths
can differ and no marker-cost subtraction or clean speed claim follows.

The v4 instrumented routed budgets are 4.59530/6.39036 ms at T2/T3. The mixers
cost 7.07711/8.15346 ms: GDN layers contribute 3.46875/4.23873 ms and QSA layers
3.60837/3.91474 ms. GDN recurrence is a 0.47178/0.59753 ms subset; QSA attention
is a 1.03968/1.14140 ms subset. The remaining mixer cost motivates complete
front/output projection work with native arithmetic and its own numerical
target. The routed budget still does not support Global EP4 as a sufficient
standalone route to the target. Native ID count imbalance averages
1.62578/1.56962 across four ranks and remains a count metric, not achieved EP
speedup. Receipt:
`bench/qwen4_decode/receipts/20261210-r11-adaptive-phase-route-snapshot.json`.
