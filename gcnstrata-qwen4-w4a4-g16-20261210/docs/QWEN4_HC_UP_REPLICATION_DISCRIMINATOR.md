# Full40 HC up replication discriminator

This is a source-derived hypothesis against full40 source
`0ea16f317ceeb8cfe8d5090e4129812cb6d15fd8`. It is not an implemented runtime,
hardware capacity result or speed prediction. Full40 T4 and phase evidence must
decide whether the additional local work is justified.

## The MoE output reduction is already local

`Qwen4RankOwned::Impl::record_full_moe` computes complete down rows into local
`parts[T,8,512]`, computes the local shared output, then calls
`qwen4_rank_moe_combine` before the output allgather. That kernel retains the
original top8 order and native shared add. Only final `BO[T,2048]` crosses ranks.
Moving this combine before the gather again saves zero bytes and zero launches.

At T4 the existing MoE output traffic is3,932,160 remote bytes per full40 window,
not an eight-expert parts gather. The complete source-derived wire budget is
21,645,312 bytes, excluding flags, cache-line transactions and request-boundary
state import/export. HC mixed values are its largest component:7,864,320 bytes.

## Proposed bounded change

Keep HC down row-sharded: each rank computes64 complete rows, then allgathers
the256-element low-rank vector. Instead of computing512 mixed features and
allgathering2048, every rank computes all2048 mixed features locally from the
identical cached residual, RMS values and low-rank vector.

Only HC up coverage changes. The256-element dot, XOR32 reduction and four-stream
mix order must remain identical. Every rank already has full cached residualR.
HC begin already applies the entire pending residual update once, before the
native full-N RMS. The new finish must read that materializedR without applying
the pending update again. Calling ordinary native up with `apply=true` would
double the update and is not equivalent.

For each half the current up bank contains4×512×256 BF16 values, exactly1MiB.
Full up contains4×2048×256 BF16 values, exactly4MiB. Across80 halves:

- Packing all full matrices adds240MiB per rank over the current80MiB bank.
- Borrowing the20 native full matrices already owned by that rank and copying
  only60 foreign full matrices changes new up storage from80MiB to240MiB:
  an additional160MiB. This requires explicit borrowed-pointer lifetime and
  original layout proof; it cannot free the canonical owner matrices.
- Removing the unused80 mixed receive planes saves5MiB per rank at allocated
  T8. Removing their80 phase slots could save another20,480 bytes.

The simpler full-copy implementation therefore adds about235MiB per rank after
receive-buffer removal; the owner-borrowing variant adds about155MiB. Actual
GPU3 free space after full40 graph capture must still leave the768MiB reserve.
The earlier estimated free VRAM is not substituted for that observation.

## Work and communication exchange

The change eliminates80 mixed collectives per window, or320 existing
publish/signal/wait/cached-copy kernel nodes per rank. T4 remote traffic falls
by7,864,320 bytes (36.33% of the current21,645,312), to13,780,992 bytes. It retains
HC low-rank exchanges, mixer/MoE outputs, whole-Q8 exchanges and canonical
PLE/QSA islands.

Each rank reads an additional240MiB of up weights per window. Existing up loads
each weight once before iterating theT token columns, so this extra weight
traffic is independent ofT. T4 adds503,316,480 dot-product MAC-equivalents per
rank, excluding sigmoid, epilogue and shuffle work. Per-rank up launch grids
grow from32 to128 blocks at256 threads; this changes occupancy as well as work.

Across all ranks, additional weight traffic is128 times the eliminated remote
payload. A bandwidth-only argument does not establish a win. The measurable
break-even condition is:

`sum(old mixed collective time on the critical path)`
`> sum(full-up time - quarter-up time on the critical path)`.

The80 removed synchronization phases and different occupancy may matter more
than bytes. Their absolute milliseconds must come from the retained full40
timeline or a bounded same-ELF discriminator, not from an assumed link speed.

## Acceptance before any E2E claim

First establish the baseline full40 T4 result and actual GPU3 reserve. A proposed
implementation then needs the retained actual-frame HC oracle acrossT1..T8,
including pending/inject variants and A→B→A graph reuse. Check complete mixed
rows and residual state, plus source bank bytes and borrowed owner pointers.
The existing full40 distributed state/STOP/reset and350K/full-residency gates
remain required. Compare complete-window latency against both full40 control
and the best qualified PP4 micro profile. No component result establishes the
>=200t/s live AgentOps goal.
