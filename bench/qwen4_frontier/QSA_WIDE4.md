# Qwen4 QSA wide4 scratch experiment

Status: default-off runtime candidate. The actual-input component experiment,
HIP compilation and initial native state comparisons passed, but round11
dispatch rejected every wide request. The ordinary-path predicate incorrectly
required the attached decode CPU pool to be absent, although it is idle when
prefill CPU sharing is off. No wide-path device parity or E2E gain was
established by that round. The corrected predicate rejects actual CPU sharing,
a held pool lease or pending CPU work; an idle pool pointer is allowed.
The actual production predicate now has a compiled host regression test,
in addition to the scratch-bound and launch-loop tests. Device qualification
of this correction remains open.
`STRATA_Q4_QSA_WIDE4=1` changes only the scratch budget supplied to the existing
PATTN host batching function. Kernel arithmetic, reductions, INT8 KV, GQA8,
query order, `m.attn_batch=32`, and the batching balance formula are unchanged.

## Evidence and falsifiable expectation

The history-matched round10d acquisition used separate fresh control/capture
processes at 32K and 64K. Committed owner state, trajectories and raw MTP state
matched. The captured layer 39 / owner 3 cases had logical T2560/Q396 and
T4096/Q400, both with allocation capacity 4096. Stock versus wide replay used
the same production score/value kernels and checked every FP32 output word,
guard, and uploaded input section.

Component source was `a2889428dabfa1086d85d595821954b8a598d6e6`, diagnostic
runtime ELF SHA256
`7577dc9279ed73fcdc2c948ab1d32e663613362a45237d15f75b674ff4529ebf`,
and replay ELF SHA256
`93d36977815804be7fa960c306c62cdeb70ea0f742f7f11c2686919468fa8eaf`.
These identities describe the acquisition/replay experiment; they are not a
build identity for this runtime candidate.

- Q396: full score/value pair 6.147907 to 4.303667 ms, 30.00% lower latency.
- Q400: full pair 6.1977735 to 4.3297865 ms, 30.14% lower latency.
- The value portion fell from about 3.62 to 1.76 ms. The score portion changed
  little. Increasing concurrent value CTAs is the supported mechanism;
  no measured occupancy or HBM-utilization claim follows from these timings.

The component runs replayed four former batches as one. Production retains
its balance formula. For T2560 the new maximum 396 gives actual batch 366,
7 score/value pairs, final batch 364; stock uses batch 99, 26 pairs, tail 85.
For T4096 maximum 400 gives actual batch 373, 11 pairs, final batch 366; stock
uses batch 100, 41 pairs, tail 96. These actual batches have not yet been
qualified on device by this patch. The component gain is not an E2E gain.

The experiment should reduce the attention component with unchanged outputs
and scratch ownership. If clean PP does not improve, inspect the actual
dispatch and per-owner critical path before expanding the admission or
changing batching policy.

## Admission and exact byte bound

`src/prefill/q4_qsa_wide.hpp` is a host-only, allocation-free preflight. The
callsite admits only ordinary owned Qwen4 main prefill, 40 layers, hidden 2048,
HC4/rank 256, FF512, 256 experts/top-8, local unrotated INT8 KV mode 0, capacity
350000, 87500 pages, 87502 indexer rows, 16 query/2 KV heads of width 256,
page 4, GQA8, cap 2051, selection batch 256, and unchanged attention batch 32.
Logical T must be exactly 2560 or 4096 and both allocation and maximum chunk
must be 4096. Other shapes keep the stock budget.

The phase allocation must be an entry in `m.owned`, start on a 256-byte
boundary, and be exactly 623830016 bytes. Scratch must start at offset 452461056.
The preflight verifies all 10 preceding QSA carve pointers against the actual
capacity 4096 layout, including each 256-byte guard. It also checks all 20 live
external spans for nonnull, overflow-safe extents disjoint from the entire
phase region: steps, residual/output, page table, K/V codes and scales,
indexer pools/tail/dead row, and HC buffers.

The exposed suffix has 171368704 bytes after keeping the final 256-byte guard.
Only 68580864 bytes (Q396) or 69273600 bytes (Q400) are supplied to PATTN; the
remaining suffix is not advertised. The old budget is 17444864 bytes. No
allocation, free, memory relocation or context/expert capacity change occurs.
Borrow/spill, peer/helper, CPU share, loop/serial draft, staged KV, padded or
alternate HC/precision layouts fail the admission and keep stock dispatch.

The constants deliberately tie this first experiment to the measured carve.
A layout change fails closed and must be re-reviewed; this is not a general
allocator or an automatic request to enlarge all attention scratch buffers.

## Liveness and ordering argument

The address proof is combined with the ordinary-path restrictions; a pointer
bound alone cannot prove that a buffer is dead.

1. `Prefill::carve` overlays GDN, QSA and MoE views in one owned allocation.
   For QSA, K/V projections, Q/gate, indexer inputs, attention output,
   converted attention, selected IDs and selection scores all precede
   `attn_scratch`. The prefix check protects them until output projection.
2. Preceding GDN/MoE work and current QSA enqueue on `m.cs`. Their preceding
   layer/phase results have been folded into the separate residual/HC path
   before QSA uses this suffix. The next MoE view is used only after the same
   stream's attention gate/output projection. No cross-stream overlap is
   introduced; the original stream ordering remains authoritative.
3. HC down/up/injection, residual, output and steps are separate allocations
   and are checked outside the region. The old borrowed HC region experiment
   is excluded. GEMM workspace, weights and expert slots are also independent
   owned allocations; they are never carved from this phase region.
4. Expert copy destinations are ring/group buffers outside the phase region.
   Peer/helper and CPU-share variants are excluded. KV mode 1 staging and
   prefetch are excluded; mode 0 uses the checked persistent local pools.
5. PP stage handoff uses the separate residual/pinned transport. Each stage
   owns its phase allocation and serializes its own chunks. The last-stage
   callback runs after the existing stream completion; the small MTP graph
   has separate buffers. `Prefill::draft_kv` may reuse the phase region only
   in its separate synchronized call, outside the admitted ordinary visit.

Relevant source anchors are `Alloc::take`, `Prefill::carve`,
`Prefill::run_impl`, `Prefill::draft_kv`, `kv_prefetch_after` in
`src/prefill/prefill.cpp`; `qsa_state_init` and `qsa_attn_pools` in
`src/core/layer.cpp`; and the unchanged score/value bodies in
`src/kernels/cuda/qsa_pattn.cu`. The admission checks actual pointers rather
than treating source layout as a substitute for runtime allocation evidence.

## Configuration and actual dispatch proof

Absent or `0` leaves the experiment disabled. A value other than `0`/`1`
fails `Prefill::init`. Requesting wide4 without the gfx906 build or enabled
Qwen4 PATTN also fails initialization. An active
`STRATA_Q4_QSA_CAPTURE_DIR` conflicts with wide4: the existing fixture v1
records stock dispatch, so initialization explicitly rejects that pair.
Serve initializes prompt paths before READY. No fixture v2 or silent capture
reinterpretation is introduced.

With `STRATA_PREFILL_PIPE_TRACE=1`, `PFTRACE span name=qsa_pattn_dispatch`
records actual score/value launch and CTA counts, balanced batch/tail,
budget and used floats, admission reason, and verified offset/available
bytes. The receipt is filled inside the existing enqueue loop and cleared on
rejection or launch failure. It proves submitted work; existing stream/error
and state gates must still prove completion. Its interval is host enqueue
time, not GPU busy time. The existing generic span parser and Perfetto view
retain the additional fields.

Validate new-binary OFF and WIDE diagnostic logs separately:

```sh
python3 bench/qwen4_frontier/qsa_wide_trace.py NEW_OFF_LOG --enabled 0
python3 bench/qwen4_frontier/qsa_wide_trace.py NEW_WIDE_LOG --enabled 1
```

Each input must cover logical chunks 2560 and 4096. An explicit
`--require-shapes` list can narrow an individual diagnostic case, for example
`--require-shapes 4096`. The validator requires one dispatch per QSA
owner/layer/chunk seen in route records; unexpected fallbacks, false counts,
duplicates and partial trace coverage fail. It complements the existing
full-request native dispatch validator. The old R1 binary has no new spans
and remains an independent numeric/clean control, not input to this checker.

## Explicit partition for a split screen

The checker defaults to the original `10,20,30` partition. A caller may declare
the single candidate `10,20,31` through `--layer-split`; arbitrary cuts and
automatic detection are not accepted. Every route and QSA dispatch must have
the exact physical owner and interval for that declared map, including the
non-QSA layer30 that moves. Wrong, mixed or omitted candidate declarations
fail. The JSON receipt records `layer_split` and all four `owner_layers`.

```sh
python3 bench/qwen4_frontier/qsa_wide_trace.py NEW_SPLIT_LOG \
  --enabled 1 --layer-split 10,20,31
```

Python callers use the keyword-only `layer_split='10,20,31'`; the existing
three positional arguments keep the original behavior. No counter, shape,
fallback, scratch-bound or route/dispatch equality check is weakened. The
actual2560/4096 balanced batches remain366/373. The existing full-request
dispatch and logical-state gates are separate and must also use their own
explicit partition contracts.

Source review of `request.ordinary_scope` in `Prefill::run_impl` and
`q4_qsa_wide::decide` finds no hardcoded stage boundary or layer count per owner.
They admit the same local QSA geometry, complete owned arena, capacity and
nonoverlap/stream restrictions. The two cuts keep QSA layers23/27 on owner2 and
31/35/39 on owner3. Thus this checker extension requires no runtime change.
It does not prove that a new split actually preserves allocation admission,
logical state, expert residency, capacity or performance. Those remain hardware
gates; the canonical observer's `same_split` mode alone is insufficient.

## Host tests and remaining device gates

```sh
python3 bench/qwen4_frontier/test_qsa_wide.py
python3 bench/qwen4_frontier/test_pattn_probe.py
```

The first test compiles only host code with UBSan. It covers bad configuration,
every prefix and external span, overflow/alignment, measured and excluded
shapes, and the actual production host balance/enqueue loop with GPU calls
replaced by argument recorders. It checks query offsets, CTA grids, tails,
error receipts, unchanged device source against qualified R1, and trace
coverage/parser compatibility. The second retains the capture/probe host
oracles. Host tests neither compile HIP kernels nor establish device parity.
The compact source/CPU receipt is `receipts/qsa-wide-cpu.json`.

The owner must rebuild the native binary and PATTN targets with the pinned
q4_lite/gfx906 configuration, then qualify source/ELF/resolved configuration.
Required first matrix: new OFF versus WIDE all-owner state/trajectory and raw
MTP with fresh matched histories; both measured shapes plus stock tails;
explicit startup rejection for malformed flag/capture conflict; clean
alternating 32K/64K and real AgentOps append requests; short/medium/long cold
contexts and a matched decode guard. Retain full residency, INT8 KV and 350000
capacity, and repeat the operational long-context gate before promotion.

Capture/profile overhead must be absent from clean PP. Compare elapsed
request wall time; overlapping owner or kernel intervals are never summed
into an E2E performance number. Only a repeatable clean E2E gain with all
numerical/runtime gates permits enabling the flag in a qualified release.
