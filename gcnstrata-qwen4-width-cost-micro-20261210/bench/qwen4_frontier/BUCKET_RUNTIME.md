# Exact Qwen4 resident bucket runtime candidate

Status: source and CPU closure only. Device compilation and runtime E2E/state
qualification are pending. The default remains the original grouped path.

This candidate was prepared from `a6e51c5`. It transfers the measured
`mmq_bucketed_probe.cu` kernel into a production-only implementation;
the engine has no dependency on a bench header or translation unit. The I64
experiment is not integrated.

## Evidence and hypothesis

The round09b real-weight/real-routing prototype used the strengthened poisoned
GU/down oracle, including prefixes 1, 33 and 257 across all three quant pairs.
The reported reversed-order full-sort chain times were approximately
24.05 → 22.88 ms for IQ4_XS/Q5_K, 15.391 → 13.893 ms for Q4_K/Q5_K at T2560,
and 26.034 → 24.930 ms for Q5_K/Q6_K. These are component observations,
not a measured gain for this runtime integration or an E2E claim.

The hypothesis is that coalescing equal-J useful CTAs across the original
16-expert groups removes launches and redundant per-group SwiGLU/quantization
setup. Each expert retains the J/I selected for its original group. No fixed J,
new reduction, weight conversion, routing permutation, or I64 override is added.

## Admission and execution

`STRATA_MMQ_QWEN4_BUCKET=1` is literal, read once, default off, and additionally
requires the existing `STRATA_MMQ_QWEN4_RESIDENT=1` admission. It is independent
of full-group sorting and compact-grid flags; the current order of experts is
consumed unchanged. This candidate admits only the compiled Qwen4 native path:
40 layers, hidden 2048, FF512, 256 experts, top8, T32..4096 and an existing
workspace capacity at most 4096. The three pairs are Q4_K/Q5_K,
IQ4_XS/Q5_K and Q5_K/Q6_K. Gate/up/down offsets must exactly match their
native matrices, without an expert tail or scales.

Before dispatch, the runtime checks all 256 cache identities for the current
layer against the published host map and `ExpertCache::slot_of()`, physical
slot bounds and slot room. Unselected experts are checked too. `resident()`
is deliberately not used as a slot-index frontier: sparse/fixed/per-layer
cache layouts can have holes. Every matrix pointer must be aligned and enclosed
in the cache allocation. Every active route must occur exactly once in the
ordered bounds, with count at most T and total R=T×8.

Borrowed/spilled storage, loop/serial visits, peer work, CPU work, helpers,
global prompt FP16, and any actual streamed sequence entry for this layer
are excluded. The global `stream_all` mode can be enabled when a fully
resident layer has an empty sequence; that case is admitted. Skipping the
old walk then skips no copy wait, ring release or issuer credit.

The existing full-R GU, H, Hq, Dm and Xq spans must fit their original region,
be aligned and pairwise disjoint. Q8 activation storage includes the unchanged
128-block guard. There is no added scratch allocation, host heap allocation
in the clean path, synchronization, stream, weight gather or ownership change.
The fixed host plans are temporary stack objects passed by value in kernarg.

Both product plans are validated before the first enqueue or timer callback.
A failed preflight returns false to the original grouped walk. A launch error
uses the existing fatal MMQ error semantics; it cannot fall back after partial
execution. The admitted chain on the original compute stream is:

1. All GU buckets, preserving each original group's I/J/K body.
2. The existing split-half SwiGLU over all R rows.
3. The existing Q8_1 MMQ quantizer over all R hidden rows.
4. All down buckets, followed by the unchanged weighted combine in the caller.

The down products use **absolute bounds, total_rows=R, the identity map of R
rows, the complete Hq base and the original Dm base**. Group-relative down
bounds and a shifted Dm pointer would be incorrect after whole-R quantization.
`qwen4_bucket_product()` is used by both the production launcher and the host
address proof to keep these arguments tied to the tested construction.

T1..31, including short decode-related prefill calls, take the existing path.
No decode implementation or MTP policy is changed.

## Dispatch evidence and accounting

Existing `STRATA_PREFILL_PIPE_TRACE` emits `backend=qwen4_bucket` only for
successfully submitted bucket kernels. Rows retain type, matrix shape, I, J,
threads and LDS bytes. `launches` is the number of actual kernels;
`full_groups` and `tail_groups` count the original groups assigned to that J,
and `experts` counts their active experts. `ctas` and `useful_ctas` are equal
for the compact bucket grid; `rectangular_ctas` is the original rectangular
comparison grid. Resident and bucket records cannot merge during aggregation.

Resident/direct/eligible expert counts and skipped gather bytes are incremented
once per active expert, after successful bucket submission. No streamed, CPU
or gathered counter is fabricated. The existing optional phase timer marks
GU+SwiGLU and hidden quantization+down; its intervals include any stream/host
gaps and are not pure kernel busy time. Summing overlapping owner intervals
does not establish wall time or E2E gain.

## CPU closure and reproduction

The actual production admission and plan headers are exercised by
`test_bucket_runtime.cpp`, without a GPU, model weights or a numerical mock.
Run from the source root:

```sh
g++ -std=c++17 -O2 -Wall -Wextra -Werror \
  -fsanitize=undefined -fno-sanitize-recover=all \
  -Iinclude -Isrc/prefill bench/qwen4_frontier/test_bucket_runtime.cpp \
  -o /tmp/qwen4-bucket-runtime-host
/tmp/qwen4-bucket-runtime-host
rm /tmp/qwen4-bucket-runtime-host
```

The recorded run passes 56 negative admission cases and four invalid down
selectors after a valid GU plan. It proves a bijection of 5,859,592 useful
tiles across 1,440 cases: all three quant pairs; T32/33/257/2560/4096;
uniform and skewed distributions; active-expert counts including partial
groups; ID, full-group-sort and all-sort orders. It checks weight ownership,
masked identity frontiers, global Q8/down addresses and trace aggregation.
Planned but unlaunched buckets do not count as dispatch. UBSan found no error.

After removing whitespace and line comments, the runtime kernel body is
byte-identical to the measured prototype body, normalized SHA-256
`69e9f96d3352b6cfffae0dc5537ffc12904e7f17ddad9dd33e330ee94caca774`.
This is source evidence, not proof that another compiler invocation generates
the same ISA or that the new runtime callsite is device-qualified.

There was no HIP toolchain on the CPU preparation host. The host test compiles
the production admission/address/trace code; it does not compile the HIP kernel
or the full prefill translation unit. Use the existing gfx906 build with
`STRATA_HIP_GFX906=ON`, `STRATA_MMQ_KQUANTS=ON` and
`CMAKE_HIP_ARCHITECTURES=gfx906`; no new build option is required. The new
kernel header is included only in the existing gfx906/K-quant guarded unit.

## First hardware acceptance matrix

1. Build the actual runtime and bind its source/ELF/config identities. Verify
   the new kernel resource metadata and instruction family against the measured
   prototype; the source clone does not itself prove compiler resource parity.
2. Compare R1 settings with only bucket off/on. Use one diagnostic request at
   a medium context and at 32K to witness actual `qwen4_bucket` dispatch on all
   four owners and all three quant pairs. Check that original group counts,
   routed rows, resident/direct counts and no-streamed-blob invariants agree.
   Include T32/33/257 and T2560/4096 tails where the harness can pin these
   chunks. T1/31 and disabled flags must retain the grouped backend.
3. Run deterministic raw-token and committed-owner/state comparisons, including
   cold and append, MTP counters/trajectory, STOP/reset, park/restore and the
   admitted disk-session refusal. The prototype's GU/down oracle is supporting
   component evidence; it does not replace runtime state qualification.
4. Only after parity, run matched profiler-free cold and append E2E in reversed
   order at short, medium, 32K and 64K contexts on identical token IDs. Retain
   real AgentOps input and the matched decode guard. Compare wall time and
   sustained PP, not the sum of GPU event intervals. Repeat the near-capacity
   and memory/full-residency gates before any production promotion.

Reject or narrow admission on any mismatch or material decode regression.
Keep the flag off if launch savings do not survive E2E. The R1 production
baseline is not changed by preparing this candidate.
