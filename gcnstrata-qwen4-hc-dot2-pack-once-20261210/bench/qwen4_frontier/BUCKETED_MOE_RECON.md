# Resident MoE phase and bucket micro-prototype

Status: explicit micro target only, no production call site or admitted runtime
policy. Host mapping/syntax evidence is available; HIP compilation, device
parity and measured speed are still required.

## Hypothesis and controls

The current resident path executes GU -> SwiGLU -> hidden quantize -> down for
each group of at most 16 experts. Even after weight gathers disappear, this
leaves 15 or 16 independent chains on the actual captures. The prototype
separates three schedules:

- `grouped`: the unchanged group chain and oracle arithmetic.
- `phased`: all existing group GU launches, one whole-layer SwiGLU, one
  whole-layer hidden quantize, then all existing group down launches.
- `bucketed`: retain each original group's selected J, group equal-J/I work
  into one compact useful-CTA grid, then whole-layer SwiGLU/hidden quantize and
  similarly bucketed down. It calls the same pinned
  `mul_mat_q_process_tile<T,J,false,false>` numerical body.

For 16 groups the original chain has 65 launches including initial activation
scatter/quantize; phased has 35. A bucketed chain has 3 + GU-buckets + down-buckets.
This is a launch-count hypothesis, not a time or PP prediction. Wider live
intermediates may lose cache locality; a 256-expert prefix search costs more
instructions than a 16-expert lookup. Round04's individual-group compact grid
already showed that removing empty CTAs alone need not improve time.

## Same-tile mapping on actual routes

[Host mapping receipt](receipts/bucketed-host-mapping.json) binds the three real
capture hashes and full routing histograms. It covers 864 cases: three captures,
12 token-prefix lengths, three order modes and eight J hints. For 231520 useful
expert/column tiles, the bucket search is a bijection onto the exact original
group-selected J tile set. It changes no expert's logical column boundaries.
This is an addressing proof over the captures, not a GPU numerical result.

At hint0 the full captures have the following original-product -> bucket-product
launch counts:

- Layer0 ID: 16 -> 1; runtime-full order: 16 -> 6.
- Layer8 ID: 15 -> 2; runtime-full order: 15 -> 6.
- Layer32 ID: 16 -> 1; runtime-full order: 16 -> 6.

I, K, thread count and numerical layout remain those of the selected type/J
configuration. Full and partial groups retain their original selection; no
global fixed-J policy is introduced.

## Workspace and lifetime

`prefill.cpp::moe_bufs` already reserves, for R=T*top-k, `R*FF2` floats of GU,
`R*FF` floats of H, `q8_bytes(R,N)` Xq bytes and `q8_bytes(R,FF)` Hq bytes.
`carve` places them at disjoint offsets within the MoE phase of
`max(GDN,QSA,MoE)` scratch. Dm also has its complete R*N-float extent. The
prototype uses those extents; it needs no larger GPU intermediate allocation.

The necessary coordinate change is explicit. Current per-group hidden
quantization reuses Hq from row0, and down uses relative group bounds with
total_rows=group_rows and Dm advanced to the group's start. Phased/bucketed
quantize all R hidden rows once. Down consequently uses absolute bounds,
total_rows=R and the unadvanced Dm base. Reusing the previous relative down
coordinates would read another expert's hidden activations.

All operations remain on one stream. Every down consumer finishes before the
next layer reuses phase scratch for attention. No cross-layer/chunk overlap is
introduced. Native resident pointers stay live through the last down reader;
future runtime admission would have to reject borrowed, streamed, peer or
mixed fallback entries. Existing gathered GU/down group buffers only hold
16 experts and are not enlarged or used by the bucketed path.

The launch descriptor contains at most 256 native pointers, 257 integer prefix
entries and 256 byte expert indices. Its host size is 3336 bytes and it is passed
by value, with remaining arguments staying below a 4-KiB payload. This avoids a
new device descriptor allocation or asynchronous host-pointer lifetime. The
explicit micro target's new code objects are not linked into `strata`.

## Build and screen

```sh
cmake --build /path/build-frontier --target qwen4_mmq_bucket_probe -j 4
STRATA_MMQ_KQ=1 STRATA_MMQ_QWEN4_RESIDENT=1 STRATA_MMQ_QWEN4_COMPACT=0 \
STRATA_MMQ_PROBE_DEFAULT_ONLY=1 STRATA_MMQ_PROBE_ORDERS=id,full \
STRATA_MMQ_PROBE_SCHEDULES=grouped,phased,bucketed \
/path/build-frontier/qwen4_mmq_bucket_probe /path/layer0.meta /path/layer0.bin 6
```

Use the admitted hardware lease and matching runtime libraries. Repeat for
layers8/32 and token prefixes before any runtime integration. Reverse the
schedule order for a repeat. The unchanged gathered ID/hint0 chain remains the
reference for every complete canonical down output. Do not select an arm with
different float bits or nonfinite values.

The ordinary `qwen4_mmq_probe` also supports `phased`; `bucketed` requires the
new target. With SCHEDULES absent, only the old `grouped` chain runs. Independent
GU/down hint lists work in each schedule, but first compare hint0 to isolate
scheduling. Actual selected-J group histograms, product launch counts and CTA
counts are recorded during the excluded first warmup, never timed samples.
The bucketed kernel always uses a compact prefix; the COMPACT environment
switch only changes the grouped/phased controls. JSON `grid` disambiguates it.

Validation so far: the complete probe C++ source passes host syntax checking
under both target macros using temporary CUDA declarations; the actual host
descriptor layout compiles under C++20 with warnings treated as errors.
These are not HIP compile/link or device-execution evidence. Temporary host
validation artifacts were removed.
