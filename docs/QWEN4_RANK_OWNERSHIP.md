# Persistent rank ownership: architecture discriminator

The target remains a 10–15 ms verifier window. MoE output-row TP, its ordered
40-layer world graph and a cached-input follow-up were exact but slower in real
AgentOps two-request screens. See
`bench/qwen4_decode/receipts/20261210-moe-tp-worldgraph-screen.json` on the
experimental MoE branch and the goal journal. Those dataflows are parked.

## First closed chain

The next executable experiment is one persistent four-rank context across all
30 GDN mixers, ordered with the remaining ten QSA owner islands. The closed
distributed chain is original mixed input → QKV/Z row projections → conv/AB →
GDN recurrence and output gate → whole Q8_1 blocks → output projection. QKV,
conv outputs, gate/beta histories and state stay on their rank; only the
producer's Q8 blocks cross before the output consumer. The residual/HC/MoE
owner boundary remains an explicit measured barrier in this first experiment.
It is a discriminator for persistent state and a larger consumer chain, not a
claim that the full verifier is already tensor-parallel or near 200 t/s.

Each rank owns four key heads and eight value heads. For rank r the global value
heads are `[4r..4r+3]` and `[16+4r..19+4r]`, because the native recurrence uses
`qh = value_head % 16`. A contiguous eight-head split is wrong. Every 128-column
head and each complete 32-value Q8 block stay together, preserving the existing
GDN normalization and the original Q8 max/sum butterfly without cross-rank FP32
reductions. `qwen4_rank_partition.hpp` is the canonical mapping.

Canonical session state remains available for prefill, HTTP checkpoint/restore,
hashes and other existing consumers. It is imported once at a new explicit
state generation and materialized at an external boundary. Per-round
`wait_commit()` is only a drain; it must not copy all distributed state.
Generation invalidation is required even if a restored sequence has the same
position. The initial prototype excludes tree, batch slots, pipeline windows,
LoRA, split overlap and other peer experiments; unsupported combinations must
fail admission before capture.

The four device graphs have one ordered child per original PP stage. A foreign
child runs that stage's GDN chains, while its owner child runs the retained
ordinary operators. All owner inputs are staged before any graph launch, and
all four children meet at a bounded epoch barrier before the next stage. This
ordering avoids independent peer wait graphs ahead of later owner work.

## Absolute budget and capacity

`rank_ownership_budget.py` calculates source-derived payloads for T1..T8 and
the actual resident context allocation. It does not substitute bytes for a
timing measurement. At T4 the first closed chain publishes 98,304 bytes of
mixed input, gathers 55,296 bytes of Q8 blocks and returns 24,576 bytes of foreign
output rows per GDN layer: 5,345,280 bytes across 30 layers per window, excluding
cache and protocol traffic. Window histories/state contribute zero payload.
Boundary state import/export is separate and must be visible in E2E timing.

At 393,216 resident cells, ten ordinary INT8 QSA layers require 4,152,360,960
bytes of K/V codes and scales before indexer/rope/scratch. Distributing four
query-head groups while each rank stores one of only two KV heads doubles that
aggregate KV storage. QSA therefore remains an owner island until a separate
shared-KV transport design proves the 350K capacity gate.

Measured diagnostic T4 windows attribute 7.514744 ms to routed MoE,
5.863392 ms to target Q8 and 4.689955 ms to HC. Even perfect four-rank MoE alone
saves at most 5.636058 ms; HC alone at most 3.517466 ms. The clean native T4
screen is about 27 ms and is not interchangeable with that instrumented trace.
The full architecture must reduce several of these terms and their collective
boundaries. A component improvement does not establish a window improvement.

## Exact K/lane-sharding feasibility

For native dot products, rank = original lane % 4 can retain every original
per-lane accumulator. The high XOR bits remain local, followed by canonical
rank XOR2/XOR1: `(p0+p2)+(p1+p3)`. The host oracle tests both warp32 and wave64
trees with adversarial dynamic ranges. This does not permit arbitrary
contiguous-K partial sums.

The input mapping differs by native format: Q8 owns eight values per 32-value
block, K-quants own two groups of four, IQ4_XS owns complete 32-value blocks.
Further, Q8_1 `ds.sum` stores the native FP32 sum of original activations, not
an integer code sum. Cutting its XOR tree into contiguous rank chunks and
reducing four scalar sums changes arithmetic. The first closed chain retains
whole Q8 blocks to avoid this barrier.

For MoE down, every expert's dot must finish before the expert weight and
canonical top8 sum. A lower bound for four-rank FP32 reduce-scatter of all
expert slots is `40 * 3 * T * 8 * 2048 * 4` bytes/window, 31,457,280 at T4.
Combining experts before that reduction changes the order. Full K-sharding
therefore needs a concrete measured collective design, not just a faster
single-rank dot kernel.

## Evidence and gate

CPU oracle command:

```sh
c++ -std=c++17 -O2 -ffp-contract=off -Iinclude bench/qwen4_decode/test_rank_partition.cpp -o /tmp/qwen4-rank-partition
/tmp/qwen4-rank-partition
python3 bench/qwen4_decode/rank_ownership_budget.py --width 4 --cells 393216
```

The mapping oracle passed 1,326,573 checks. Runtime integration, coherent build,
GPU arithmetic, state/restore/STOP, capacity, native E2E and live qualification
remain separate proof obligations. No promotion or speed claim follows from
this host-only evidence.
