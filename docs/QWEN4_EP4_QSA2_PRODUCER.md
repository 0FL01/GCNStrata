# QSA2 producer for head-sharded EP4

This additive component owns eight query heads and one KV head on each of producer ranks1/2. It preserves the model's global Q16/KV2 geometry and G8 mapping; it does not create a QSA4 approximation. The full four-head128 indexer is replicated on each producer. The caller reduces the two 2048-wide output partials with active mask6, participates in the all-four transport barrier, and adds shared output once outside that reduction.

The separate identity is `qwen4-ep4-qsa2-q8kv1-nativeq8-fixedg8-v1`. Original local Q8_0 projections use native MMVQ for T1..8 and warmed MMQ for T9..512. BF16 indexer projections consume direct FP32 inputs. Norm/RoPE, INT8 KV with stored FP16 per64 scales, chronological native indexer append, causal block selection, the fixed existing G8 chunk kernel and explicit v2 merge feed native gate application and the original local output projection. Neither a global head-count override nor an environment-selected attention merge is used.

## Ownership and transaction API

The header provides checked256-aligned state/scratch arena sizes and bindings. The state owns identity page tables with four cells per page, local INT8 K/V and scales, canonical indexer tail/dead/pooled/block position, and a generation/position frontier. Captured caches with permuted pages must be imported into that identity layout. Caller-owned weights, input, output, ticket and keep buffers are disjoint from mutable arenas. The complete producer needs one ordered nonnull stream; it allocates or synchronizes nothing.

Before the first reset, the caller zeroes frontier and scratch control and joins initialization onto that stream. Reset increments the device generation on each execution, including captured graph replay. It clears the accepted position and canonical empty indexer state, reinitializes identity page tables, and cancels pending work. Generation exhaustion fails closed instead of wrapping. Invalid suffix KV/pooled capacity is outside the logical state and is never treated as accepted history.

Produce snapshots the accepted position/generation into a caller-owned device ticket, adds a monotonic transaction serial and a state-address cookie, and marks one transaction pending. It copies only the tiny indexer tail/dead into private scratch; it does not copy the entire350K pooled history. Current KV and completed indexer blocks are written only at speculative/future positions. Causal selection reads the accepted prefix plus each query's own visible new cells, using the private dead key for an incomplete block.

Commit requires the exact immutable ticket, matching state generation, serial, base, token count and state cookie. It replays only the first device-selected keep rows into the canonical indexer and restores the current pooled spare to the canonical dead key. A successful keep0 consumes the transaction. Duplicate, stale, cross-state and out-of-range commits cannot advance the accepted frontier; an invalid operation cancels pending work and reports nonzero device status. The next producer may not overwrite pending scratch. Inputs, projection values and scales must be finite and FP16-representable where the declared indexer/KV stores require it.

The original KV append entry assumes valid device positions. This helper therefore uses an isolated guarded writer with the same max64, stored-half-scale and nearest-even code arithmetic. Its uniform bounds checks run before the block barrier. The existing native indexer append already skips negative positions, which supplies rejected commit rows safely.

## Equality and evidence scope

Numerical state comparisons include the committed logical KV prefix and scales, completed pooled blocks, canonical tail/dead/block position, current pooled spare after commit, and accepted frontier position. They exclude invalid speculative suffixes and transaction bookkeeping. Generation/serial/cookie freshness is tested independently; differences in operation counts are not numerical state divergence.

The CPU layout fixture covers fifteen combinations including350K capacity and T512, verifies all extents/disjoint regions, and rejects malformed capacity, short arenas, misalignment and address wrap. Maximum scratch for this supported set is347599616 bytes per producer. These are allocation bounds, not a complete-model350K qualification.

The initial HIP object compiles with the selected exact gfx906 SDK. A complete producer probe must compare narrow batch execution with an independent existing-kernel serial consumer, validate bulk with the same declared projection phase arithmetic, check fresh reset/keep0/partial/reject/stale/cross-state transactions and A/B/A graph reuse, and retain input/weight provenance. Synthetic or reconstructed prefix state is explicitly separate from an original layer3 model prestate. No runtime, complete-layer performance, AgentOps quality or deployment is qualified by source/build evidence.
