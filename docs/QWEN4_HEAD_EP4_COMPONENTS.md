# Head-owned GDN4/QSA2 and whole-expert EP4 components

The explicit target is `qwen4-head-ep4-gdn4-qsa2-f32rank-v1`. The additive
`STRATA_QWEN4_HEAD_EP4_COMPONENTS` build option does not enable product runtime
dispatch. A complete-layer discriminator and full40 runtime qualification are
still required. CPU operation counts and allocation plans are not speedups.

## Owned producers

`Qwen4HeadEp4Layout` owns each GDN key head and both value heads that use it
through the native modulo mapping. Its four local states have shape
`[128,8,128]` and conv history `[2048,3]`. Independent axis-tagged CPU fixtures
cover every canonical word; a bijection alone would not prove axis correctness.
Front Q8_0 rows are copied whole. Output K shards preserve whole quantization
blocks, then produce complete 2048-float partials. Every original output column
is covered exactly once.

QSA producers are ranks 1 and 2: each has eight query heads and its one KV head,
with the full indexer replicated on those two ranks. The four-way G4 inventory
remains an earlier alternative. The two-producer census retains one global
copy of each KV head. Its prefill and state consumers need their own local
shape implementation and qualification.

The GDN producer uses original native Q8_0 front/output weights and a fixed
FP32 gate/convolution/recurrence contract. It has 64 independent recurrent
column blocks per rank. T1 and verifier widths use native Q8_0 MMVQ. Bulk widths
use a warmed MMQ context on the same packed weights. Both use the same fixed
recurrence expressions; bulk projection arithmetic is an explicit phase of the
new target. Verification never writes accepted state. Commit replays only the
accepted prefix; zero keep changes no state, and an invalid keep reports an
error without modifying state. This is not an equality claim against PP4.

Each expert owner stores 64 whole original native expert blobs, selected by
`expert_id % 4`. The device plan keeps original top8 slots in each local output
buffer; only local slots are read in its first-product/ordered-FMA reduction.
No GU or hidden activation all-gather occurs. Narrow rows use native grouped
operators. Bulk rows use four resident MMQ tables of sixteen owned experts,
with dynamic device bounds and explicit rectangular launch envelopes. Empty
tiles and plan/quantization overhead belong in the full operator timing. The
original compact bucket policy is not claimed for this first prototype.

## Transport and lifetime

Every phase publishes an optional FP32 partial and every rank participates in
the barrier. QSA's data mask is 6; its barrier still contains all four ranks.
Reduction is `((p0+p1)+(p2+p3))`, with explicit FP32 additions and positive zero
for inactive producers. Shared expert output is added once after reduction.

Two uncached inbox slots are reused. Publishing phase p+1 on a rank follows
that rank's consumption of phase p. Acquiring all four p+1 signals therefore
proves all readers are done with phase p before its slot is overwritten by p+2.
The exhaustive host dependency model visits 861 reachable states across four
phases and detects the unsafe one-slot and producer-only barrier alternatives.
That model does not prove GPU visibility; skew/replay stress remains required.

The transport accepts captured schedules only: complete ordered phases, equal
token counts and masks across ranks, and explicit sealing after every capture
ends. Replay advances a nonrecycled epoch after the prior four streams drain.
RESET cannot reset it. Completion checks all sixteen final producer/receiver
epoch witnesses. Cancellation and every execution error poison the arena.

The control allocation is mapped, portable and coherent, with a device alias
obtained on every GPU. Every publishing CTA performs a system fence; a later
same-stream kernel signals readiness. Receivers poll uncached flags, perform a
system fence, then read the uncached payload. All four streams drain before
any peer-visible allocation is freed. If a common join cannot be established,
the allocation is retained until process exit. Width 2048 covers body outputs;
seed and PLE residual broadcasts require separate explicit full40 handling.

## Required discriminator

The first hardware result must include both HC reads, the real mixer producer,
two exchanges, router, complete local expert operators, shared output and
commit. State prefix/rejection, all-rank route equality, repeat/RESET and delayed
inactive QSA rank cases are correctness gates. Report complete layer wall time
and resource ownership with actual input provenance. Partial-matrix timing
cannot qualify this architecture or predict a fourfold QSA speedup.


## Complete layer discriminator

`qwen4_head_ep4_layer_probe` executes original layer0 weights through replicated
HC0, owned GDN4 projection/state/readout, exchange, replicated HC1/router/shared,
whole owned original experts, exchange and final HC consumer. Canonical GDN
state remains read-only throughout verifier execution. Commit is submitted only
after the collective's complete all-rank finish witness succeeds AND all four
local GDN/route-plan status words are validated. The harness reads all owners
before it submits the first commit; an injected rank2 plan failure must leave
every canonical state unchanged and poison the failed arena.

The input is a hash-bound real AgentOps token sequence. Its original embedding
rows are compacted without changing bytes, decoded by `iq_embed_rows`, copied to
host and the temporary preparation buffers are released before layer owners
allocate. The probe never assumes the embedding is Q8 or approximates its device
dequantizer on the CPU. Layer0 can reconstruct its accepted state from these
actual tokens alone: selected prefill/verify broadcast embedding before layer0;
PLE first modifies the residual at layer1. Prefix construction runs the declared
own bulk HC/GDN arithmetic and commits each chunk, then snapshots it for replay.
A second token slice is an explicit changed-proposal payload at the same prefix;
it is a dataflow stress, not a second observed closed-loop trajectory.

Narrow T1/T2/T3 must agree exactly with sequential own T1 outputs, route IDs,
probabilities and every accepted-state frontier, including reject-all. Bulk
uses its declared MMQ mode; it is not required to equal narrow MMVQ arithmetic.
For both modes an eager path transfers partials to the host and independently
computes `((p0+p1)+(p2+p3))`, then resumes the real consumers on each rank. The
captured transport must reproduce every active output and all four replicas.
All immutable loaded weights receive full byte readback; allocations are guarded.

The four-phase stress chains two complete producer/consumer bodies inside one
replay: the second consumes the first body's output while canonical GDN state
stays read-only. An eager host-reduction chain is the reference. Both reused
slots must have distinct producer payloads, and the final output must differ
from the first body's output, so an early overwrite cannot hide behind identical
data. This exercises slot reuse, staggered producers, A/B/A inputs and fresh
epochs after checkpoint RESET. Its timing is not reported as model work.
Cancellation must fail finish, poison the arena,
leave canonical state unchanged and preserve canaries; the next measured case
uses a fresh, drained arena. On exceptional exit the harness cancels and globally
joins all rank streams before releasing any graph or peer-visible memory.

Measured rows report the complete body critical GPU interval, the interval through
host join and accepted-state commit, and the full host begin/finish/commit wall
envelope separately. They include both exchanges, routing, full GU/SwiGLU/Down,
shared and final HC write. They do not include one-time model preparation or
untimed checkpoint restoration. Actual route counts per owner and exact
cross-device payload/inbox bytes are emitted. This is not a selected-production
speed comparison, a 40-layer latency forecast, task qualification or capacity
qualification. A matched selected complete-layer control and QSA2 producer are
still required before a performance advance.

## R13 complete layer hardware result

Frozen source `23e9a95537bd9fca2c98597cb6fc9358c8420fb6` and ELF
`62ae1ab48e9c60a4e30796ee6076f015c0a8e2d587299813a43c3b75dfe0bccf`
passed the complete layer0 gate on four gfx906 devices. The immutable receipt is
[`head-ep4-r13-complete-layer.json`](../bench/qwen4_decode/receipts/head-ep4-r13-complete-layer.json).

All T1/T2/T3/T512 cases passed full output/route replica comparison, read-only
verification state, accepted-prefix commits, guarded allocations and full weight
readback. The distinct-payload causal four-phase graph, staggered A/B/A replay,
fresh epochs, cancellation poison and injected local-producer no-partial-commit
checks passed. Worker exit was zero and all KFD owners drained.

Complete body GPU medians were 511.359, 468.479 and 553.600 microseconds for
T1/T2/T3. The respective host envelopes through global join and accepted-state
commit were 850.640, 798.243 and 891.996 microseconds. T512 body cost was
29.5654 milliseconds and its full host envelope was 31.6801 milliseconds.
These are twelve-sample absolute component timings; there is no selected paired
cost or full-model speed claim. The original layer0 expert formats are IQ4_XS
and Q5_K, outside the phase-W4A4 eligible layers. Earlier measurements from a
different layer or operator are not a valid speed comparison.

The next cost gate is the same actual layer0 producer/consumer workload through
the selected runtime arithmetic, with clean full-body timing and separately
measured diagnostic phase budgets. A full40 implementation must retain each
layer's GDN producer inputs and QSA transaction until the global head acceptance
is known, admit every producer before any canonical commit, and account for
bulk scratch in the maximum-rank 350K memory budget. QSA2 integration, real
AgentOps task quality and full-context capacity remain separate gates.
