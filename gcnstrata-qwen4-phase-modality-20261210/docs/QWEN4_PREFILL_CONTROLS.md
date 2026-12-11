# Qwen4 prefill scheduling and selection controls

These two native controls are independent and disabled by default. They retain
the model weights, quantization, KV representation and arithmetic inside the
selected kernels. Enabling a control does not establish device parity or a
performance improvement; qualify the resolved configuration under `AGENTS.md`.

## MTP completion scheduling

`STRATA_QWEN4_MTP_PREFILL_PIPE` accepts exactly:

- Unset or `0`: the existing synchronous callback path.
- `1`: copy each needed residual suffix into one owned snapshot, enqueue MTP,
  and wait before returning from that callback. This is the synchronous control
  for the snapshot path.
- `2`: use the same snapshot and enqueue path, then retire the previous MTP
  work at the next callback or the final pipeline drain. A checkpoint forces
  completion before it is published.

Other values, including an empty string, are rejected. The opt-in requires
native Qwen4 on gfx906, four ordinary owners split at `10,20,30`, all experts
resident locally, INT8 KV, context capacity 350000, a 4096-row prefill arena,
and the existing spec-4 / MTP-group-8 configuration. Pipeline windows, loop or
serial placement, CPU or helper experts, borrowed prefill storage, automatic
chunk resizing and conflicting MTP diagnostic controls are excluded by the
startup admission. Unsupported opt-in configurations fail before READY.

The last owner reserves one 128 MiB FP32 residual snapshot at startup. Each
callback waits for its snapshot copy before releasing the producer's residual
storage. MTP then reads its owned snapshot and its existing state. There is at
most one pending callback; this control does not add an unbounded queue or move
MTP to another GPU. The original four-token skip rule determines which suffix
needs copying, including when MTP widens its prefill group internally.

Completion publishes progress and checkpoint state only after the corresponding
consumer work has drained. Normal completion, early STOP and recoverable host
failures join all owner futures and drain pending work before releasing the
snapshot. A device failure during draining terminates the process. A prefill
STOP may finish with a partial committed frontier; it is not reported as
full-request completion. Decode execution remains on its existing path.

## Cooperative prefill top-k

`STRATA_QSA_TOPK_PREFILL_COOP` accepts unset or `0` for the existing dispatcher,
and `1` for the cooperative prefill candidate. Other strings are rejected at
prefill initialization. An enabled control requires a Qwen4 gfx906 build.

The candidate is called only from the ordinary batched prefill selection loop
with the 40-layer Qwen4 geometry, GQA8, resident INT8 KV and capacity 350000.
Its per-batch admission requires 1–256 queries, an actual counted active-block
bound of 7168–16385, a score stride of 87502 blocks, selection capacity 2051,
and an indexer with four 128-wide heads, block size four and top-k 2048.
Unadmitted batches use the existing dispatcher.

Any explicit `STRATA_TOPK_OLD` setting retains the legacy policy.
`STRATA_TOPK_REG_MIN_BLOCKS` must be absent or exactly `7168` for the new path.
Decode and captured-graph callers retain the general top-k entry point.

The candidate instantiates the existing cooperative streaming radix body with
its optional sampled/decode guards disabled at compile time. Weighted radix
passes, float-key conversion, partial-block counts, tie handling and ascending
selected-cell emission keep their existing order. It uses the caller's stream
and buffers, without new allocations, copies or synchronization. A launch
error terminates the native process; it never falls back after an unsuccessful
enqueue.

## Using both controls

Set `STRATA_QWEN4_MTP_PREFILL_PIPE=2` and
`STRATA_QSA_TOPK_PREFILL_COOP=1` to request both paths. Each keeps its own
admission and fallback rules. Disabling either control does not disable the
other. Existing HC prefill controls retain their independent behavior.

With `STRATA_PREFILL_PIPE_TRACE=1`, `MTP_SCHEDULE` records completion frontiers
and drain counters, while `PFTRACE qsa_topk` records successful host enqueues
by owner, layer and chunk. These records describe host scheduling and dispatch
decisions; they are not GPU launch-name, occupancy or clean timing measurements.
