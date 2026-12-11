# Qwen4 whole-expert EP4 with head-sharded mixers

## Decision and scope

This is a feasible ownership design, not an implemented runtime or an achieved
speedup. It removes a concrete cause of the old TP4 failure: a head's projected
features stay local through GDN/QSA, and the output projection produces one
full-width partial per rank. Whole experts also stay local from GU through Down.
There is one mixer exchange and one routed-expert exchange per layer, rather
than intermediate front-projection/GU/HQ allgathers.

The proposed four-way QSA variant requires new G4 attention support, twice the
global KV storage, a replicated indexer, a new session ownership identity, and a
real bulk-prefill implementation. It cannot be implemented by changing layer
split or passing a smaller geometry to the existing prompt path. The measured
body budget also does not establish that this placement alone reaches 200 t/s.
The right next hardware discriminator is a complete layer body with its real
producers, two exchanges, state and downstream consumers, followed by a full
40-layer clean screen if it wins. A transport-only result cannot admit it.

The owner permits new deterministic arithmetic. In particular, a K-sharded
output projection and a fixed rank-local routed reduction define a new target;
matching historical MMQ rounding is not a requirement. Own-target T1/spec state,
real AgentOps quality, full prefill cost, and supported 350K capacity remain
requirements before promotion.

The reproducible CPU inventory is
[head_sharded_ep4_inventory.py](../bench/qwen4_decode/head_sharded_ep4_inventory.py).
Its [receipt](../bench/qwen4_decode/receipts/20261210-head-sharded-ep4-inventory.json)
pins the retained 1021-tensor inventory and affected source files. No GPU was
used to produce it. The predecessor is
[Global EP4 with replicated body](QWEN4_GLOBAL_EP4_BODY.md).

## Actual geometry and projection ownership

The target is `q4_lite`: N=2048, 40 layers, 30 GDN and 10 QSA. GDN has 16 key
heads and 32 value heads of width 128, conv width 4 and 8192 projected channels.
QSA has 16 query heads, two KV heads of width 256, and a separate four-head
indexer of width 128. Each layer has 256 routed experts, top8, FF512. These are
the compiled geometry and tensor-layout facts in
[geometry.hpp](../include/strata/core/geometry.hpp) and
[layout.cpp](../src/core/layout.cpp), not the defaults for another model.

### GDN: paired value heads, not contiguous quarters

The recurrence selects the query/key head with `value_head % 16`. Rank r must
therefore own key heads `4r..4r+3` and value heads
`4r..4r+3, 16+4r..19+4r`, in that local order. Local modulo4 then reproduces the
correct query/key ancestry. A contiguous block of eight global value heads
would silently pair some values with the wrong key heads. The rule is explicit
in [gdn.cu](../src/kernels/cuda/gdn.cu),
[native_gdn.cu](../src/kernels/cuda/native_gdn.cu), and the verifier kernels.

The original QKV matrix is K2048 by M8192. Per rank its output rows are Q512,
K512 and V1024, gathered from the three original planes; the V rows have two
separated groups. Gate/z rows, alpha/beta rows, `ssm_a`, `ssm_dt`, conv channels
and the output-projection K columns use the same value-head ordering. The
128-element `ssm_norm` is shared by heads and is replicated intact.

The original gate matrix is 2048 by 4096; each rank keeps 1024 output rows. The
original output projection is K4096 by M2048; each rank keeps 1024 K columns and
all 2048 output rows. These projections operate on the rank's local recurrence
output and emit a 2048-value partial. Every selected head boundary is aligned to
32-element quantization blocks. K sharding still changes the summation order,
so alignment establishes a legal packing boundary, not equality to old math.

Canonical GDN state is `[i, value_head, j]`, with j fastest, as documented in
[gdn.hpp](../include/strata/kernels/gdn.hpp). It is not one contiguous whole
head-major array. A local representation can use `[i, local_head, j]`; the
import/export map must gather the global head axis at every i. The CPU proof
checks all 524288 recurrent words and all 8192 conv channels of one layer for
complete unique ownership, including the modulo-head association. The proof
does not qualify GPU import, commit or restore.

The selected native/verifier/prefill conv history is `[channel, past]`, indexed
as `hist[channel*3+past]`, with oldest history first. The older generic header's
`[past, channel]` comment must not be used to implement a native state importer;
`verify_kernels.cu`, `native_gdn_preprocess.cu` and `prefill/kernels.cu` are the
actual consumers. The runtime layout oracle separately tags recurrent i/head/j
and conv channel/past axes; a permutation/roundtrip proof alone would not catch
a consistently transposed implementation.

The selected generic multi-row/commit recurrence accepts runtime `h_k,h_v` and
uses dynamic strides. That is a useful implementation foothold, not a speed
claim: four-way local recurrence has only eight value heads, and smaller grids
may underfill Vega20. Existing specialized tree and capture paths also contain
full-shape assumptions and need explicit admission or a default-off rejection.

### QSA: four query shards require paired KV replicas

QSA uses division, `query_head / (n_head / n_head_kv)`, not GDN's modulo rule.
Global query heads 0..7 use KV0, heads 8..15 use KV1. Rank r keeps query heads
`4r..4r+3` and KV head `r//2`. Ranks 0/1 duplicate KV0; ranks 2/3 duplicate KV1.
The four-head indexer, pooled keys, selection and indexer norms remain complete
on every rank so each rank can select its own local KV pages without another
per-layer indexer exchange. See [qsa.hpp](../include/strata/kernels/qsa.hpp).

The Q projection contains query and gate values: 2048 by 8192 becomes2048
output rows per rank. K and V are each2048 by 512; each rank keeps 256 rows. The
output projection is4096 by 2048; each rank keeps 1024 K columns and all 2048
output rows. Query/key per-head norm weights remain replicated. Full indexer
Q/K projection weights remain replicated, not quartered.

This gives local Q4/KV1, or G4. The selected native attention and PATTN paths
currently compile G8 and reject `n_head != G*n_head_kv`:
[qsa_decode_attn.cu](../src/kernels/cuda/qsa_decode_attn.cu) and
[qsa_pattn.cu](../src/kernels/cuda/qsa_pattn.cu). New G4 decode and bulk variants
must preserve row/tail ownership, INT8 scale reads, causal selection and
scratch bounds. Existing G8 defaults should remain unchanged.

A smaller implementation alternative is two QSA producer ranks, each Q8/KV1,
with all four ranks still doing GDN and expert work. That keeps G8 and stores
each KV head once, but only halves QSA head work; it still needs the output
partial reduction and replicated indexer on both QSA producers. It does not
remove the global-EP/session/prefill work. This variant is useful if G4 or KV
capacity blocks the four-way design; it has its own identity and must not
inherit a four-way timing assumption.

## Whole experts, replicated body and pending state

Expert `(layer, expert_id)` belongs to `expert_id % 4`; its local slot is
`expert_id // 4`. Each rank owns 64 whole experts in every layer, or 2560 expert
identities across 40 layers. GU, SwiGLU, activation quantization and Down all
consume that rank's bank. There is no HQ allgather and no retained original
PP4 expert-bank duplicate. Both prompt and decode must use this placement.

HC, router and shared-expert weights are replicated. All ranks consume the
same full mixed2048 vector and produce the same route/top8 decisions. Each
rank accumulates its routed contributions in ascending original top8 slot
order, then the rank reducer uses explicit FP32
`((rank0 + rank1) + (rank2 + rank3))`. Empty-owner contributions are zero.
The shared-expert result is computed locally and added once after the routed
reduction; adding every replicated shared result would be a fourfold error.

The residual/HC state `R` remains the full 8192-value state on every rank. Each
mixer exchange distributes only the 2048-value output partials, after which
each rank performs the same HC transition. Keeping `R`, pending `BO`, and
inject values coherent is part of the dataflow, not a later checksum repair.
The embedding seed is broadcast from rank 0. PLE remains on rank 0 and broadcasts
the changed pending state at its layer boundary. The final target head and
drafter can remain on their existing owner after the last body output is
replicated; this avoids inventing a new vocabulary collective in this design.

The runtime needs explicit head/expert ownership metadata separate from the
logical model geometry. `WeightRef` local extents and typed images must match
the packed row/K slices, while model identity still describes the real 16/32
GDN heads and 16/2 QSA heads. Faking global GGUF geometry would weaken loader
checks and does not repair existing allocation consumers.

## State, memory and prefill

The CPU receipt uses the existing fully resident INT8 allocator formulas from
[layer.cpp](../src/core/layer.cpp), configured 393216 cells, no tree spare pages
and retained RoPE tables. It counts canonical state, not all process memory.

Original-format weight payloads by rank 0..3 are 6,658,440,064;
6,266,698,624;6,266,698,624;6,815,464,320 bytes. Each rank contains
5,037,359,104 expert bytes,270,353,280 GDN bytes,104,232,960 QSA bytes,
678,952,960 HC bytes,42,106,880 router bytes and133,693,440 shared bytes;
embedding/PLE/head retain their declared owners. New numerical sidecars and
allocator padding are not included.

A complete original GDN layer has 2,195,456 state bytes; a local shard has
548,864. Every rank holds 30 local GDN layers, for 16,465,920 bytes. Across all
four ranks this is the same unique recurrent/conv state as the original model.

The QSA cache is the large tradeoff. Original global KV is 4,152,360,960 bytes;
the paired replicas make it 8,304,721,920. The pooled FP32 indexer grows from
503,326,720 to 2,013,306,880 bytes across the process. Each rank's 10 local QSA
states include one 96 MiB RoPE table, page tables, index tails, step metadata and
allocator padding. GDN plus QSA canonical state totals 2,700,593,536 bytes/rank.

Weights plus canonical state therefore total 9,359,033,600;
8,967,292,160;8,967,292,160;9,516,057,856 bytes by rank, approximately
8.35–8.86GiB. Relative to the same original PP4 inventory, the increases are
2,620,725,536;2,027,192,880;2,486,507,808;1,205,109,296 bytes. This does not
prove 350K capacity: verifier history, speculative/shadow state, bulk staging,
scratch, graphs, drafter, expert caches, conversation cache, fragmentation and
format-specific images remain uncounted. Replicating an HC mixed sidecar for
all 40 layers would itself add 645 MiB on each rank, not the 161.25 MiB/rank of
the PP4 mixed candidate. New expert formats need their own exact extent census.

The existing session carve owns a contiguous layer range and whole-layer
state, with geometry-derived strides; see [session.cpp](../src/core/session.cpp)
and [conversation_state.cpp](../src/core/conversation_state.cpp). A shard session
instead owns all 40 layer ordinals with local head extents. Commit, rejection,
STOP, reset, park/restore, reuse, state hashing and session identity must
understand that representation. A KV replica mismatch cannot be hidden by
hashing only one of the two copies. Own-target qualification should hash all
rank states and additionally prove equal replica contents at accepted steps.
Original PP4 disk-session refusal remains a separate contract; this research
does not grant support for disk SAVE.

Bulk prefill is an implementation blocker, not an optional followup. The
existing [prefill.cpp](../src/prefill/prefill.cpp) has `C`, `ZV`, `HV`,
`kNHead` and `kQFull` as constants derived from global compiled geometry, and
uses them for arena sizes, strides, alpha/beta projection packing and RoPE.
Passing a smaller runtime geometry is insufficient. A new local bulk path must
consume the same expert/head banks, maintain local GDN/INT8 KV state directly,
perform the two full-width reductions for each chunk, and hand the final
prompt token to the same own-target decode state without a whole-model state
import/export tax. Keeping old PP4 prefill alongside missing original expert
banks is not a valid fallback.

## Communication: fewer phases, more payload

The direct allgather/reduce contract has 82 logical exchanges per window:
40 mixer partial exchanges,40 routed partial exchanges, one seed broadcast
and one PLE pending-state broadcast. A logical exchange may contain several
GPU nodes; it is not a measured one-launch or one-barrier implementation.

With FP32 full-width partials and 64 bytes of route witness per rank/token, the
aggregate directed payload is 8,116,272 bytes/token:98,304 seed,122,928 PLE,
3,932,160 mixer and3,962,880 routed bytes. T2/T3 require16,232,544 and
24,348,816 aggregate bytes per window; T512 needs 4,155,531,264 bytes per
full40-layer chunk. Flags, epochs, alignment and local copies are excluded.
The receipt uses the same explicit peer-copy model as the predecessor; a
different reduce-scatter protocol needs a new census and measurements.

The old full40 TP4 graph had 340 allgathers and 12 broadcasts. Its T3 directed
payload was 16,233,984 bytes, less than this new design, although its number of
dependent phases was much larger. Reducing phase count therefore does not
establish lower latency. Production/consumer timing, PCIe direction, cache
policy and rank skew matter. Producer outputs should be written in cached
local memory, then published with the existing tested system-scope release/
acquire protocol. A polling grid must leave producer progress possible. None
of these rules supplies an assumed overlap or bandwidth result.

## What the measurements actually permit

[R11 actual phase/route snapshot](../bench/qwen4_decode/receipts/20261210-r11-adaptive-phase-route-snapshot.json)
measured 48 T2 and 48 T3 instrumented windows. Routed GU/hidden/Down envelopes
were 4.5953 and 6.3904 ms; mixer envelopes were 7.0771 and 8.1535 ms. HC halves
together were 3.4835/4.0523 ms and router/resident-plan 1.9679/2.0727 ms. The route
count imbalance means were 1.6258/1.5696 times a balanced four-way count,
with maxima 3.25/3.5. Those are counts, not weighted rank compute times.

The measured `C+E` equals the 40-layer body envelope. It excludes final head,
entry gaps and commit. Assuming ideal quartering of *all* mixer and
routed work, the algebra `C-M+(M+E)/4` gives roughly 10.166 ms at T2 and
11.797 ms at T3 before communication, imbalance, head and commit. It is an
optimistic illustration on instrumented ON costs, not an OFF prediction or
a lower bound for a changed-arithmetic runtime. The ON/OFF width ratios were
1.1061/1.0775; no marker cost is subtracted. The replicated indexer and smaller
local grids also prevent an automatic fourfold mixer gain. The fixed-output
200 t/s budget needs a mean verifier+commit near 11.846 ms across the actual
width mixture, so this census does not support a standalone 200 claim.

The previous negatives have different but directly relevant causes:

- Full40 TP4 T4 regressed 27.042→37.680 ms; fusing an exchange into one CTA
  regressed 37.685→44.252 ms. Preserved full-K row arithmetic required the
  intermediate collectives that this proposal removes. See
  [full40 ownership](../bench/qwen4_decode/receipts/20261210-full40-persistent-ownership-screen.json)
  and [fused collective](../bench/qwen4_decode/receipts/20261210-full40-fused-collective-screen.json).
- The T3 transport-only graph took 6.8614 ms TP4 or 5.5075 ms TP2. A 16-CTA
  cooperative persistent version regressed all tested widths; T3 TP4 grew
  from 6.9043 to 8.4493 ms. Dividing these times by 352 and multiplying by 82
  would ignore the changed producer/consumer chain and larger payload. See
  [transport floor](../bench/qwen4_decode/receipts/20261210-transport-window-floor.json)
  and [persistent negative](../bench/qwen4_decode/receipts/20261210-persistent-transport-window-negative.json).
- Whole-expert EP avoids the MoE TP GU/HQ allgather and original PP owner
  dependency. The latter's T4 body grew 27.194→31.589 ms; cached input/HQ
  still left a 4.305 ms penalty. The new proposal is a different dataflow,
  not permission to reuse the losing path. See
  [MoE TP screen](../bench/qwen4_decode/receipts/20261210-moe-tp-worldgraph-screen.json).

## Complete discriminator and acceptance boundary

The first implementation should use explicit new ownership descriptors and
one deterministic rank reduction, with an own-target single-process oracle.
Its meaningful component boundary is a complete GDN layer and a complete QSA
layer: incoming pending HC state, HC/mixed input, local front projections,
stateful mixer, local output projection, first exchange, HC/router/shared,
whole-expert GU/SwiGLU/Down, second exchange, and the next layer's pending
state. A GEMV-only or recurrence-only win cannot admit the architecture.

Use retained actual inputs/routes where available, narrow T1/T2/T3 and bulk
T512 with observed route skew. Repeated T8 rows are a packing/ownership
fixture, not evidence about actual T2/T3 or natural bulk scheduling. Measure
the slowest rank's complete work and exposed exchange/dispatch time from real
producers, including terminal state commit. A transport-only replay is useful
for debugging, but is not a substitute for this boundary.

Numerical checks must independently cover the modulo-head permutation,
all local weight bytes, KV replica agreement, INT8 scales, output-partial
reduction, rank-local top8 order, rejected speculative suffixes and accepted
state. Compare T1/spec/forced rejection against the candidate's own target;
old PP4 outputs remain quality/performance baseline diagnostics. Failure
recovery must reset epochs and release all owned allocations without leaving
waiters or stale peer pointers in another graph.

If the full boundary has a useful measured gain, implement all 40 layers with
the same bulk ownership before a clean native28 screen. Admission then needs
fresh selected control, acceptance/generated work, full verifier+commit,
clean pooled decode, actual64K and349K prefill, full own state/STOP/reuse, and
live AgentOps TTCR/task quality. Capture setup, session migration and request
boundaries belong in wall time. Publish successful qualified improvements
incrementally; no benchmark claim here depends on waiting for a hypothetical
final rewrite.

## Reproduction

Run the CPU tool with the retained full inventory whose SHA is
`179ff5cfdc6c506fe649aa9a16bc0adec7a7b4690edf9e09b2c2743c3cb4baa1`:

```sh
python3 bench/qwen4_decode/head_sharded_ep4_inventory.py \
  --global-inventory /path/to/inventory-full-v2.private.json \
  --output /path/to/head-sharded-ep4-inventory.json
```

The source/header/index hashes, all derived payloads, canonical-state formulas,
phase census and symbolic head-ownership proof are retained in the public
receipt. Private access details and captured request data are not required in
Git. This document does not select a runtime, change a guard, or qualify
production.
