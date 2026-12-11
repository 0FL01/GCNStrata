# Qwen4 tree with whole-stage MICRO4

Status: default-off implementation with R11 device component proof and a
closed-loop runtime screen. It is not promoted: the fixed tree policy did not
improve the complete verifier operator. This branch joins the existing tree
target with the qualified e12 whole-stage micro pipeline. It makes no live task
quality or full-model 350K claim.

## Explicit policy

The new typed control is `STRATA_QWEN4_TREE_MICRO=1`. It requires all of:

- `STRATA_QWEN4_TREE=1`, `STRATA_Q4_MICROPIPE=4`;
- `STRATA_QWEN4_TREE_QSA_BATCH=1`, tree DFS disabled;
- an explicit `STRATA_DFLASH2_T` from 2 through the configured capacity,
  at most 8. Unset, 0, 1, noncanonical spellings and values over capacity fail;
- the ordinary micro policy: single-stream native DFlash serve, PP4 boundaries
  10/20/30, capacity 2..8, immutable fully resident experts, no borrowed
  prefill buffers, no external windows, expert helpers, dense peers or mixer
  branches. Separate numerical/rank-owned experiments are also refused.

Default or `TREE_MICRO=0` retains existing dispatch. The first pending-token
T1 remains the ordinary path. Later tree windows use the explicit fixed node
budget, clipped only by existing capacity/context limits. This is not an
adaptive-tree policy. A T1 reference for qualification disables the tree
controls while retaining the same target arithmetic and prefill geometry.

## Dataflow

Node IDs remain the original topological rows: parent ID is less than child
ID. The micro pipeline uses its established cuts
`G=min(4,max(1,T/2))`, `begin[g]=ceil(T*g/G)`. At T8 each group has two rows.
Each group traverses its owner's ten complete layers before publication to
the next GPU. The final owner evaluates the target head for the full window.

Ordinary linear MICRO replays each GDN layer's recurrence prefix `[0,te)`
for every group. At T8 that is 2+4+6+8=20 state updates per layer. The new
tree path updates each of the 8 nodes once, resuming its actual parent's
post-state. These are operation counts, not a latency or throughput forecast.

Each thread retains the same state words and native FP32 reduction/FMA order
as the existing parent-state kernel. Adjacent children in the same group
continue from registers. A parent needs a checkpoint only if a later child
is non-adjacent or begins another group. Its lifetime ends after the last
such child loads it. A slot can be reused by that child's post-state only
after the load. There are no cross-CTA recurrence waits or peer state polls.

Checkpoint storage belongs to each owned GDN layer for the complete window.
It cannot be shared by successive layers of one micro group. Enumerating all
topological trees through T8 and both admitted group caps gives 11,828 plans
and 455,136 symbolic per-layer parent reads with no collision. Four slots per
layer suffice. Each slot contains 2 MiB. Owners with 8/7/8/7 GDN layers use
64/56/64/56 MiB, plus one 64-byte device schedule. Relative to the historical
T8 tree's shared 16 MiB per owner this is an additional 48/40/48/40 MiB.
This allocation must be included in an actual future 350K capacity gate.

GDN convolution reads the original global ancestor rows from the layer's
retained QKV plane. The fused Q8_1 image, when selected by the existing QFUSE
control, uses local output rows for the following projection and the same
finite conversion/XOR sum as the native helper. The component oracle must
compare that complete byte image; source similarity is insufficient.

QSA keeps the full tree descriptor and global logical positions. Ranged
indexer, score-patch and KV-overlay calls write only the current group, while
ancestor raw keys and quantized node KV stay in their per-layer full-window
buffers. The attention descriptors point at the current rows' ancestor page
tables. Canonical prefix tables, indexer state and KV are unchanged until
accepted-path commit. The indexer snapshot is taken only for group zero.
No future sibling enters a query's history. PLE restores each node's parent
snapshot and restores the canonical prefix after its group.

The existing full-window accepted-path gather, target sampler, pending-token
rule, taps and commit remain authoritative. Every owner records its device
error status before an early stage return, including a one-group T2/T3 tree.
The host drains the owner stream and checks that status before any commit.
Initial T1 and post-reset T1 keep the existing inactive tree-commit gate.

## Budget and falsifiers

The retained e12 full native corpus has 4,195 noninitial windows. T2/T3 account
for 2,331 windows and 47,766.443 ms of verifier+commit/output cost. Full decode
took 115,218.7 ms for 12,993 generated tokens. Reaching 200 t/s at that output
count permits 64,965 ms, requiring 50,253.7 ms of actual whole-run savings.
The unassigned 15,269.888 ms between decode and measured window costs cannot
be assigned to a specific kernel without further evidence.

Historical pure-tree warm samples emitted 127 tokens in 49 B4 windows or
40 B8 windows. Those observed yields allow at most 12.959 or 15.875 ms per
window for 200 t/s even with zero other cost. Current e12 mean B4/B8
verifier+commit costs are 23.512/34.369 ms. The old pure-tree and e12 micro
percentages cannot be added: arithmetic widths, state work and acceptance
must be measured together. This prototype changes the GDN state dataflow;
it does not repeat unchanged pure-tree B8.

Before a model run, the frozen component gate must cover:

- full-parent native references versus grouped execution for branches,
  non-adjacent parents, all widths 2..8, odd group cuts and multiple distinct
  layers interleaved by group; stale A/B/A scratch must be harmless;
- convolution/output parity, canonical prefix immutability, complete Q8_1
  image parity and output/checkpoint canaries;
- QSA range execution with future inputs poisoned until their group, native
  ancestor attention/indexer equality, immutable prefix and accepted-path KV
  commit, including page/block boundaries and near-context positions;
- invalid plan/schedule status and stream-ordered error readback. A failed
  component does not advance to full runtime.

The first model discriminator compares a same-ELF T1 target, ordinary e12
linear policy and the combined tree at explicit B4/B8. Record actual executed
widths, drafted nodes, kept inputs, emitted outputs, drafter time and complete
decode time. Match all canonical GDN/QSA/PLE/residual owners, including initial
T1 -> tree -> STOP/reset -> T1, forced branch rejection and sampled/penalized
requests. Fixed proposal replay is a state oracle, not real acceptance or
speed evidence. Only a useful complete closed-loop result justifies broader
native/full28, 350K and actual AgentOps qualification.

Historical pure-tree negatives and selected production e12 remain unchanged.

## R11 hardware discriminator

The [R11 receipt](../bench/qwen4_decode/receipts/20261210-tree-micro-r11.json)
binds source `a69b4c7` to the unchanged `200ead8` runtime ELF. The new probes
exercise the grouped APIs rather than only the historical whole-window tree.
Explicit default-stream joins publish fixtures before nonblocking streams.

Grouped GDN passed 276 cases and 576 groups across three distinct interleaved
layers, both complete fused Q8_1 and nonfused output paths, stale A/B/A payloads,
future-input poisoning, parent-slot and output canaries, and four malformed
schedules. The independent historical native-path oracle passed 552 nodes.
Grouped QSA passed 168 graph frames / 756 nodes at widths1..8, page boundaries
and near350K positions, including immutable canonical prefixes and chosen-path
KV commit. A first grouped GDN fixture failed its host tree validator because
sibling token IDs were duplicated; the corrected fixture passed.

The same-ELF, exclusive PP4 pilot used two actual frozen AgentOps requests with
128 output tokens each, live DFlash proposals, and timing instrumentation.
All six arms matched the T1 output IDs and output work. Pooled decode was
58.847 t/s T1, 81.492 linearB4, 76.914 treeB4, 68.786 linearB8, 70.906 treeB8
and 70.834 adaptive. These short diagnostic figures are not the live production
throughput baseline. TreeB4 was5.62% slower than linearB4. TreeB8 was3.08%
faster than linearB8 through acceptance (75 versus82 noninitial windows),
but its warm complete verifier+commit cost rose34.016 ->35.667ms.

The recurrence count reduction is therefore real source/dataflow work, but
it is not a measured complete-operator speedup. This fixed tree profile does
not advance to live AgentOps or deployment. The useful next discriminator is
linear MICRO with per-layer recurrent carry, retaining native linear QSA and
commit, which isolates the avoided prefix recurrence from tree bookkeeping.
