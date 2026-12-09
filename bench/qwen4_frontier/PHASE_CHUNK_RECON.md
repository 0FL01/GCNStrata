# Qwen4 chunk scheduling: calibrated CPU falsifier, 2026-12-09

**Decision:** reject a small-prefix ramp and a larger successor queue as the next
runtime implementation. Keep uniform logical chunks of 2560 as an unresolved,
separate hypothesis. The existing allocation-cap switch cannot test it while
preserving the qualified QSA arena. No serving code, policy or allocation changed.

The observations below bind the current R2 source
`b0af266c2c57eb0e437160dfd5ec2ea390767917` and executable SHA256
`64aa6dddcf11132beb965f6a5a9f67aab1e29f0f68fc705c7c1d5dd7cba77710`.
The private receipt pins the actual selected configuration, both raw logs, the
validated phase report and the retained DAG reader. This is a CPU sensitivity
study on diagnostic traces, **not new clean PP or hardware qualification**.

## What is actually measured

The unchanged executable used four ordinary owners, split 10/20/30, allocation
capacity 4096, startup pipe512, pipeline windows zero and synchronous owner3 MTP.
Both histories read a cold 32K request and then a cold 64K request in one process.
Each request batches all but its final token: 32767 or 65535 rows. CONTROL already
contains trace/state observers; TIMING additionally enables the existing phase
events. Neither is an observer-free timing arm.

- CONTROL32K: root wall 14040.890 ms; 12 chunks of 2560 and tail2047.
- TIMING32K: root wall 14060.348 ms, with the same chunk boundaries.
- CONTROL64K: root wall 23462.748 ms; 15 chunks of 4096 and tail4095.
- TIMING64K: root wall 23475.089 ms, with the same chunk boundaries.

In TIMING64K, the last owner's timeline closes as fill3095.891 +
service18596.882 + callback1668.059 + other post-ready work0.219 +
interchunk gaps113.684 + final0.354 = 23475.089 ms.
The other owners execute concurrently. Their service intervals are not added to
this wall, and service is not asserted to be pure device busy time.

The CPU replay reproduces **every owner chunk start/end and each root wall with
zero microseconds of error**, for all four observations. This is calibration:
some future-return delays are inferred from blocking `get()` witnesses; an
immediate `get()` only gives an upper bound. The receipt retains those samples
and the inference. New schedules do not become validated hardware predictions
merely because this replay closes.

## Source-backed dependency model

See `Prefill::pipeline_chunk`, `plan_chunk`, `run_impl`, and the final handoff in
[`prefill.cpp`](../../src/prefill/prefill.cpp). Current jobs do the following:

1. A stage computes its chunk into its single residual arena, then completes
   the ordinary D2H handoff before `trace.ready()`.
2. It waits for its direct successor's **previous complete `run_impl`**, not for
   the whole remaining pipeline. The final owner's complete job includes MTP
   and publication.
3. It assigns the successor's shared input/error/flags, submits the successor
   job, toggles the two host handoff slots and starts its next local chunk.
4. Final drain joins every remaining downstream job. STOP and checkpoint owners
   still depend on completed, not merely queued, frontiers.

The counterfactual preserves FIFO of each owner's complete job, including its
waits and callback. Removing the direct-successor credit constraint must not
accidentally allow two jobs to mutate the same Prefill/session concurrently.

`generate.cpp` plans a whole read segment once. `PromptPlan` persists its chunk,
segment and pipe key through checkpoint/yield/resume. The fixed `C` also controls
PLE prefetch boundaries. Replacing just the loop increment with variable sizes
would not preserve these dependencies or resume identity.

## Why a prefix ramp does not remove the measured fill

For identical linear stages with unlimited interstage buffering, the flowshop
recurrence is `finish(i,j)=max(finish(i-1,j),finish(i,j-1))+a*rows(j)`. Its makespan
is `a*sum(rows)+(stages-1)*a*max(rows)`. Splitting or reordering a short prefix does
not lower this ideal value while the same maximum chunk remains later.

With the actual finite-credit handoff, downstream blocking can add time beyond
that ideal. A CPU permutation test caught an initially overbroad equality claim:
the bounded toy sequence 4/1/2 takes20 instead of the unblocked19 units. The fixed
test requires the ideal lower bound for finite credits and equality only for
unblocked scheduling. The failed first test is retained privately.

The actual-trace model is more specific than this simple bound. It integrates
each owner's measured service density by token position, conserving total work
when the declared fixed cost is zero. It also conserves the measured callback
cost by position. This deliberately omits any new callback fixed cost and any
penalty for changing kernel shapes.

On 64K at zero extra fixed cost:

- A 512/1024/2560 prefix followed by4096 bulk adds0.170 ms in TIMING and4.236 ms
  in CONTROL. The shorter visual fill reappears as later waiting.
- Eight chunks of2560 replacing five4096 chunks, then4096 bulk, adds6.853 and
  13.503 ms. Even this prefix uses only already-admitted HC/QSA sizes.
- Isolated first-chunk reductions shift the result by only a few milliseconds.
  Adding a positive per-chunk fixed cost makes all tested ramps worse.

This is sufficient to reject a ramp implementation on the present mechanism.
It is not evidence that all nonuniform schedules are impossible: a future
mechanism must change service cost, a real dependency or the maximum chunk.

## Why extra credits are currently low value

With all measured service/callback durations and per-job lags retained, but zero
new queue/copy/allocation overhead, a second successor credit saves:

- 32K:25.029 ms in CONTROL and34.548 ms in TIMING (about0.18–0.25% of the wall).
- 64K:4.258 ms in CONTROL and11.803 ms in TIMING (about0.018–0.050%).

Credit3 and an unbounded queue produce the same modeled result. These are
conditional schedule sensitivities, not physical ceilings: changing overlap
could also change clocks, contention or service cost, which this model does not
measure. The observed final owner is already nearly continuous after initial
fill, so most extra queue depth lets upstream stages finish earlier without
shortening the request materially.

There is also an ownership cost. Two current host slots represent the older
consumer and the current producer. Two outstanding jobs plus one newly produced
chunk need a third slot, or a new input-consumed event protocol proving early
reuse. A naive additional full4096x8192xFP32 slot is128 MiB per link,384 MiB across
three links. Queued jobs also need independent input/error/plan metadata and
exception-safe STOP/drain accounting. Simply launching another `std::async`
would race shared state. This complexity is not justified by the measured slack.

## Uniform2560 is a different, unqualified question

All logical2560 changes the maximum chunk. The 64K partition becomes25x2560 plus
tail1535. A residual fixed-cost sensitivity changes its conclusion:

- At zero assumed fixed cost, TIMING saves1213.899 ms (CONTROL1231.438 ms).
- At ratio256 token-equivalents per chunk, it saves461.292 ms (CONTROL476.517 ms).
- At ratio512, it loses207.693 ms (CONTROL194.524 ms).

These ratios are **assumptions**, not estimates of the live scheduler's `b/a`.
The current startup pipe512 is a policy value, not a new measurement proving a
fixed cost. The two current prompts differ in length/context/routing/history;
their aggregate costs cannot identify one affine per-chunk cost.

Retained dense component measurements likewise do not supply that missing
whole-owner estimate. The QKV2560/4096 pair is nearly linear (an unconstrained
affine fit even has a small negative intercept), whereas the output projection
and indexer have different intercepts. Those probes excluded dequantization and
were measured in an earlier window. They cannot predict the total new26-chunk
cost, host grouping, MoE routing or MTP behavior.

### Existing controls do not express the clean comparison

The CPU script compiles the **actual extracted production planner** and executes
every integer ratio1..1048576 for65535 rows, capacity4096 and four stages. The
reachable results are:

- ratios1..63:1024;
- 64..85:1280;
- 86..127:1536;
- 128..153:1792;
- 154..229:2048;
- 230..1048576:4096.

All positive ratio inputs above one round/clamp into this tested integer domain.
The disabled/equal modes also retain4096 for this length. The strict97% planner
acceptance test prevents2560 from being selected; changing the pipe value is
not an equivalent control.

`--prefill 2560` does produce logical2560 but changes allocation capacity. Both
the runtime ordinary scope and [`q4_qsa_wide.hpp`](../../src/prefill/q4_qsa_wide.hpp)
require the exact4096 allocation/layout. A CPU test of the actual pure admission
header admits logical2560/allocation4096 and rejects allocation2560. Thus this
cap switch disables QSA wide4 and is not the desired same-arena comparison.
The source's loan path also changes ownership and is outside the resident scope.

With allocation4096 retained, HC and QSA already admit full logical2560 chunks;
the new1535 tail follows the existing fallback. GDN's16-token recurrence fold
and MTP's grouping are compatible in shape with full2560 chunks. That is not a
proof of identical state: new boundaries, routing batch sizes, BLAS dispatch,
tail arithmetic and frontier ownership still need actual parity.

### Smallest useful future falsifier

A genuine default-off logical-chunk policy would need an explicit admission and
a persisted plan/cache identity. It should preserve allocation4096, owner map,
residency and the current kernels, and keep the plan constant across the whole
segment and resume. No such runtime patch is included here.

If pursued, first establish the old-runtime/new-OFF bridge. Then one fresh64K
matched state/raw-MTP pair at the same executable/allocation can reject numerical
or dispatch changes; only a passing pair should lead to a short mirrored clean
comparison at cap128. The receipts must prove actual25x2560+1535 boundaries and
wide4 admission on the full chunks. Append, checkpoint, STOP/resume, full-context
and decode gates remain necessary before any promotion. An allocation-cap arm
may answer a different combined-policy question but must not be relabelled as
this falsifier.

## Reproduction and limits

[`chunk_schedule_sensitivity.py`](chunk_schedule_sensitivity.py) takes explicit
paths to the retained hash-pinned DAG reader, raw CONTROL/TIMING logs, validated
phase report, selected configuration and b0af source tree. It verifies source
bytes against that git object, hashes all inputs before/after, compiles only the
scalar planner/pure header in a temporary directory, and writes a fresh private
JSON result. It neither imports a device runtime nor runs a service binary.

[`test_chunk_schedule_sensitivity.py`](test_chunk_schedule_sensitivity.py) passes
eight CPU groups: ideal bound and finite-credit distinction; prefix splitting;
same-owner callback serialization; position-integral conservation; added fixed
cost; unchanged stock replay under the sensitivities; exact partition/tail; and
invalid-input refusal. Actual four-trace calibration and the million-ratio
source planner proof are separate passing checks in the analysis receipt.

The new artifacts are bench/research only. There is no new kernel performance,
PP gain, changed serving policy, memory allocation or hardware execution claim.
