# Complete layer0 EP4 / selected cost discriminator

This component compares the complete frozen GDN4/whole-expert EP4 layer with
an explicit extraction of the selected e12 runtime's layer0 operators. It
does not extrapolate one layer to 40 layers or qualify model task quality.

Both arms read the same actual frozen token IDs, original device-dequantized
embeddings, layer0 Q8 dense matrices, BF16/F32 body weights, and all 256 original
IQ4_XS/Q5_K expert banks. Layer0 is outside the phase profile's transformed
expert range 8..31. The old layer8 T512 component is not this control.

## Selected control

The control is bound to source `e12e899feb9d40353267c149f2876946aa184e56`.
Its narrow calls follow `src/core/verify.cpp`: fused HC read, original Q8_1
dense projections, full GDN verify, generic FP64 router normalization, resident
plan, original shared expert, native grouped GU/SwiGLU/Down, ordered combine,
and accepted-state commit. The complete residual is materialized after the
layer in both arms. The one-layer commit is reported separately; its launch
overhead is not multiplied by 30 to model the actual batched runtime commit.
The HIP selected environment leaves one-token self-commit disabled. Its T1
combine uses the single-token wrapper; T2/T3 use the multi-token wrapper.
The gfx906 Q8 interleaved MMVQ dispatcher must report unsupported at startup.

The bulk control follows `src/prefill/prefill.cpp`: HC norm/weights-only HPA
down/injection, original BF16 up, original native dense GEMMs, the complete
batched GDN recurrence, BF16 router projection/native routing, shared GEMMs,
and the actual `try_qwen4_bucket` GU/SwiGLU/Down path. The mixer residual write
and FFN HC norm use the selected fused `gr_write_norm_rs` call. It includes mapped route
readback and CPU grouping. Shared computation is submitted after the route
boundary and overlaps host grouping. Original full-group count sorting,
activation scatter, bucket tile selection, combine and residual write remain
in the measured operator. Bulk control deliberately retains this host
boundary; it is not replaced by a cached route or a synthetic GPU-only plan.

Each arm reconstructs its own declared GDN prefix from the same actual token
embeddings in chunks of at most 512. Numerical equality between arms is not a
gate. The selected control additionally proves exact A/B/A output, routes and
state, and each narrow accepted frontier against its sequential own T1 calls.
The EP4 arm retains the reviewed 070 producer, transport and commit code and
checks captured results against its eager own-target output/state.

## Measurement

Widths are T1, T2, T3 and T512. Every clean cycle is selected/EP4/EP4/selected;
all raw samples are retained. The interval excludes immutable weight loading,
input upload, reset, numeric readback and diagnostics. It includes the full
producer/consumer chain and both EP4 exchanges. Verifier GPU time, GPU span
through host join and accepted-state commit, and complete host wall time are
reported separately. Bulk selected GDN commits during its ordinary prefill
call; EP4's current bulk producer and explicit commit both remain measured.
Both host envelopes include their elapsed-event reads after the final join.

Event-instrumented diagnostic captures run only after the clean samples.
Their HC, GDN, routing, shared, routed and exchange costs are reported per
rank; maxima from different ranks must not be added as a critical path.
Full per-expert route histograms and actual selected bucket CTA receipts
expose work differences. The EP4 rectangular `max_rows=T` launch is a
performance hypothesis until those measurements identify its actual cost.

No production dispatch, existing 070 packet, model identity or lifecycle
control is changed. A hardware receipt must bind source, coherent device
objects, selected environment, actual input provenance and campaign ownership
before any performance conclusion is published.

The first CPU-only build inherited `STRATA_QWEN4_MICRO_TRACE=ON` from the 070
dependency cache. A device-code audit found dormant instrumentation in 48 Q8
kernels; this build was not admitted to hardware. The successor must configure
that option explicitly OFF and bind the selected control's machine code to the
qualified selected e12 ELF. The original 070 receipt is retained with its own build
configuration; its absolute timings are not substituted for the paired run.

The phase-bound `e90d573` predecessor was never admitted to hardware. Phase
production promotion subsequently failed its vision semantic gate and restored
e12, so this successor explicitly names the actual selected e12 reference.
All 13 linked control device codeobjects occur byte-for-byte in the selected
`ae46a9d6` ELF. Its config is the same control environment with the transformed
expert profile absent; layer0 never enters that profile. The retained source
diff confirms that the original layer0 verifier and prefill calls are unchanged.
This changes the reference binding and report metadata, not either arm's
operator implementation or arithmetic. A fresh campaign and independent
concrete packet admission are required.

R14 job061 completed its T1 own-target gate and clean ABBA samples, then failed
while reading the first event-instrumented diagnostic interval. The original
failure and complete T1 samples are retained; T2, T3 and T512 were not measured.
The diagnostic successor records explicit external event nodes during capture,
checks captured and uncaptured elapsed-time intervals on each of the four
streams before the width sweep, and validates event completion and finite
nonnegative intervals. The latter covers the selected bulk host-route path.
This corrects diagnostic event materialization only. Clean samples still use
the unchanged uninstrumented graphs and every operator remains unchanged.

## R14 measured complete-layer result

Job062 passed all four own-target width gates, both captured/uncaptured event
preflights and exact raw recomputation of128 clean samples. The complete-layer
GPU body is slower than selected e12: T1 348.640→478.880µs, T2
425.759→565.439µs, T3 521.440→644.000µs, and T512
19.369→29.564ms. No candidate is promoted by this result.

The separate bulk diagnostics identify approximately4.0–4.4ms per rank in
each of the two exchanges, and6.52–6.92ms for local routed work versus5.32ms
for the selected whole-layer bucket. Narrow GDN4 also deserves a bounded
discriminator; instrumented rank sums include material event and launch-skew
overhead and must not be used as clean subtraction budgets.

The next isolated transport experiment retains all numerical expressions,
narrow publishing and the original causal/cancel/commit checks, replacing
only bulk publish with captured DeviceToDevice copies. It must verify the
exact graph memcpy-node inventory before replay.

The [public receipt](../bench/qwen4_decode/receipts/20261210-r14-head-ep4-paired-cost.json)
retains the original failed061, all successful062 width/phase/route/bucket
results, and hashes of27 rechecked source and raw-evidence files.
