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
