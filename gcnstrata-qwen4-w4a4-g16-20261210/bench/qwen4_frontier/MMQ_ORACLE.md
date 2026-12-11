# MMQ micro oracle: independent writes and pre-quantization GU

This is a **benchmark-only correction**, shared by the ordinary, bucketed and
I64 probe targets. Numerical MMQ kernels and the production runtime are unchanged.
The source review covers bucketed scheduling and I64 commit
`8218dad1596a14f10261cc532607378977d0727c` against the pinned GGML numerical headers.

## Why the old comparator was insufficient

The old probe compared canonical final down outputs after repeated writes into
buffers already populated by the reference or a previous arm. An omitted CTA
could leave a correct old value and escape detection. Small GU differences could
also disappear during SwiGLU/hidden quantization and produce identical down bits.
Therefore historical `different=0` receipts establish the observed final down
comparison, **not independent write coverage or GU bit identity**.

This limitation does not invalidate independent production state/trajectory,
lifecycle or clean E2E gates. No runtime mismatch was discovered in this review.
The strengthened oracle is required before interpreting new bucketed/I64 trials.

This document retains the initial comparator correction. The later
[device-integrity extension](MMQ_GUARDS.md) adds full input readbacks and
allocation guards without changing the numerical kernels.

## Corrected validation

- The gathered ID/hint0 reference begins with all GU/H/down and Xq/Hq buffers
  poisoned. Every FP32 word and Q8 scale byte starts at `0xff`; live FP32/scale
  slots therefore contain NaNs until written. The reference must finish with
  finite complete GU and down output.
- The unchanged warmup/timed loops retain their event boundaries and dispatch
  collection on the excluded first warmup. No poison, comparison or readback
  was added between timed begin/end events.
- The previous last-timed-down comparator is retained. An additional **untimed**
  replay poisons the buffers again, invokes the same selected schedule/hints
  without receipt collection, synchronizes, and compares all GU and down float
  bits after canonical routing.
- JSON uses `oracle=poisoned_replay_gu_down_v1`. Existing `different/nonfinite`
  describe the new down replay; `timed_different/timed_nonfinite` retain the old
  check. `gu_different`, `gu_nonfinite`, `gu_values` and poison-word counts make
  the stronger scope explicit. `exact=true` requires all three checks to pass.
  Any failed arm makes the process exit2; an invalid reference exits1.

The identity allocation also gains 128 initialized entries. Pinned gathered
GGML loads all J output IDs before masking its partial-column writeback. At
T1/R8, a final expert starting at7 with J8 reads IDs through14, beyond the old
eight-entry allocation. This guard makes those ignored reads valid. Logical IDs
0..R-1, writeback bounds and all model arithmetic are unchanged. The resident,
bucketed and I64 kernels already mask their ID loads against `left`.

## Source review findings

Global down coordinates in phased/bucketed are consistent: whole-layer hidden
quantization uses R=T*top-k, its K-plane stride is R, down retains absolute
expert bounds and an unadvanced destination base. Grouped down keeps local
bounds, group row count and its advanced output base. Mixing the two coordinate
systems would be incorrect; the inspected code does not mix them.

Each bucket retains its original 16-expert group's selected J. The prefix maps
nonempty expert/column tiles bijectively to their same I/J/K numerical tile;
the expert index chooses absolute bounds while the matching plan slot chooses
the native weight pointer. The maximum active ordinal255 fits uint8, and the
3336-byte by-value descriptor plus other arguments fits its 4-KiB budget.
The ordinary Q8 allocation has 128 extra 144-byte blocks, sufficient for the
unmasked activation loads of J<=64 partial tiles. Invalid columns never enter
valid output reductions or writeback.

I64 changes only the pinned non-fallback Q4_K/J64 configuration from I128 to
I64. Its source selector still prices J64 using original I128 shared bytes.
Per-output K iteration and dot/scaling order are unchanged; independent output
rows move to separate CTAs. GU1024/K2048 divides both tile dimensions exactly.
The static source argument does not replace HIP build/resource inspection or
actual-GU float-bit parity: a different compiler allocation remains untested.

Counters describe submitted dispatch, not active GPU time. Bucket counters
must preserve each product's selected-J group histogram while reducing launches
to its nonempty J buckets; CTA counts reflect useful tiles. I64 must show
nonzero `q4k_i64_applied_gu_groups` and I64 resource/ISA evidence. Applied0 is
an unchanged-path control, never evidence that the new kernel is faster.

## Bounded first hardware matrix

First build `qwen4_mmq_bucket_probe` and `qwen4_mmq_i64_probe` from the same pinned
R2 tree containing this fix. Record source/tree/ELF, GGML shadow manifest,
compiler and resolved controls. Inspect the actual bucket/I64 code objects;
I64 should use 19232 dynamic LDS bytes, but VGPR/private bytes must be measured.
Neither build success nor a reduced resource count establishes numerical parity.

Use only the existing actual-weight/activation captures: layer0 IQ4_XS/Q5_K
T4096, layer8 Q4_K/Q5_K T2560, and layer32 Q5_K/Q6_K T4096.

1. Bucket smoke: each pair at prefix1, runtime-full order, hint0 for GU/down,
   grouped/phased/bucketed, three samples. This is nine arms and exercises the
   short identity/tile tails before long work. Stop on any oracle/CUDA failure.
2. Full captures: both ID and runtime-full order, the same three schedules and
   hint0, six samples. Eighteen arms; reverse schedule order once. This separates
   phase-wide elementwise/quantization work from the bucket launch change.
3. Tail follow-up: prefixes33 and257, runtime-full order, hint0 and all three
   schedules for each pair. Eighteen more arms; compare complete GU/down bits.
   Preserve active-expert and selected-J receipts to establish actual tails.
4. I64 primary: layer8 full capture, grouped rectangular execution, GU/down
   hint0, ID/full order, switch0/1 in reversed process order on the same ELF.
   Only groups whose original selector chose J64 may be replaced.
5. I64 controls: GU hint64 with switch0/1 on layer8 full capture establishes
   deliberate candidate execution; hint16 must apply0. At prefixes1/33/257,
   hint64 tests partial-column I64 tiles. Other two quant pairs with switch1
   must apply0 and remain exact. These controls do not qualify fixed-J runtime
   policy or extend I64 admission beyond Q4_K GU.

For every arm require exit0, the new oracle label, `exact=true`, zero differing
and nonfinite values for timed down/replayed down/GU, zero poison remnants, and
the intended dispatch. Keep elapsed-chain gains separate from E2E PP. No kernel
or runtime integration follows automatically from this component matrix.

Example controls within the parent's already admitted lease (paths supplied by
the private packet, not deployment settings):

```sh
STRATA_MMQ_KQ=1 STRATA_MMQ_QWEN4_RESIDENT=1 STRATA_MMQ_QWEN4_COMPACT=0 \
STRATA_MMQ_PROBE_GU_HINTS=0 STRATA_MMQ_PROBE_DOWN_HINTS=0 \
STRATA_MMQ_PROBE_ORDERS=id,full STRATA_MMQ_PROBE_SCHEDULES=grouped,phased,bucketed \
qwen4_mmq_bucket_probe LAYER_META ACTUAL_CAPTURE 6

STRATA_MMQ_KQ=1 STRATA_MMQ_QWEN4_RESIDENT=1 STRATA_MMQ_QWEN4_COMPACT=0 \
STRATA_MMQ_PROBE_Q4K_I64=1 STRATA_MMQ_PROBE_GU_HINTS=0 STRATA_MMQ_PROBE_DOWN_HINTS=0 \
STRATA_MMQ_PROBE_ORDERS=id,full STRATA_MMQ_PROBE_SCHEDULES=grouped \
qwen4_mmq_i64_probe LAYER8_META LAYER8_CAPTURE 6
```

## CPU evidence and its limits

`python3 -m unittest discover -s bench/qwen4_frontier -p test_mmq_oracle.py -v`
builds the actual probe host source in all three target macro modes with fake
CUDA/MMQ. Six tests pass: complete writes; a skipped down write that passes the
old stale comparator; a skipped GU write; a GU one-ULP change hidden by down;
nonfinite reference rejection; partial-group/global-down host closure.
The mock checks initialized identity reads and prohibits poison/readback inside
events. Its deliberately unchanged down output exercises the GU-oracle barrier.
This is host control-flow evidence, not GPU numerical, MMQ dispatch or timing
evidence. Temporary compiled mocks and fixtures are removed automatically.
