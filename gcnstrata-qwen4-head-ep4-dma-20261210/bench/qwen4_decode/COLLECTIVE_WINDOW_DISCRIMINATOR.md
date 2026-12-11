# Complete-window communication discriminator

This standalone probe compares the communication schedule of the measured
full40 TP4 prototype (`0ea16f317ceeb8cfe8d5090e4129812cb6d15fd8`) with a proposed
TP2 by PP2 schedule. It does not execute the model, matrix kernels, recurrent
state import/export, the LM head, commit or the drafter. It does not establish
model correctness, occupancy, 350K capacity, overlap of model computation or
decode throughput.

## The question

The original full40 T4 path takes 37.680 ms per warm window against 27.042 ms
for its local reference. Combining 340 collectives into two nodes per exchange
made the complete model slower, 37.685 to 44.252 ms. The next experiment must
price the full dependency chain before another model rewrite.

This probe retains the original four-node mechanism: a 16-CTA parallel
producer with per-writer system fences, a signal kernel, a bounded wait and a
16-CTA copy into a cached consumer plane. No one-CTA fused transport is used.
All four graphs are captured before launch; the launch order is 3,2,1,0, with
no host scheduling inside the layer chain.

## Exact phase and state-transfer contract

The TP4 schedule has 340 allgathers and 12 broadcasts: initial residual seed,
post-PLE residual, 80 HC-low, 80 HC-mixed, 30 GDN Q8_1, 30 GDN output, 10 QSA
owner outputs, 40 routed Q8_1, 40 shared Q8_1 and 40 combined MoE outputs.
The GDN mapping preserves paired value heads and whole Q8_1 blocks. Native
QSA owners remain `layer / 10`.

TP2 uses GPUs0/1 for layers0..19 and GPUs2/3 for layers20..39. It keeps the
same 352 ordered phases and adds one cross-pair handoff before layer20:
8192 FP32 residual values, 2048 pending BO values and four injection values
per token. GPU1 publishes all 10244 words to both GPUs2/3. It does not receive
its own handoff, and GPU0 has no handoff operation. Pending BO has not been
materialized in R at this boundary. This is a declared contract for a future
runtime, not proof that such a runtime already exists.

At T4, the CPU census is 21645312 remote payload bytes for TP4 and 7542912 for
TP2/PP2, including 327808 handoff bytes. Cached consumer copies total 28860416
and 14758016 bytes. Flag and cache-line traffic are not included. Graph nodes
per GPU are [1392,1390,1388,1390] and [702,702,696,698]. The two sequential
pairs retain almost the same critical phase count; halving total node count
does not imply halving critical latency.

## Evidence and measurement

The CPU test checks T1..8 for both schedules, rejects unsupported shapes and
proves complete, single-writer destination coverage independently of the
device offset implementation. It also checks owner islands, the handoff and
the source-derived byte/node census.

The hardware probe runs T2,T3,T4. Each width uses TP4, TP2/PP2, TP4 in that
order. Every graph has a separate inbox and padded flag plane per phase, held
until the entire window completes. Before timing, retained-graph payloads
A/B/A must match every source, cached output, inbox, inactive plane, guard and
epoch against the CPU oracle. The captured node count must match the census.
There are three untimed warm launches and eleven timed launches per arm;
the final payload and all epochs are checked again.

Timing is the host monotonic interval around epoch publication, all four graph
launches and their final drains. No clock alignment or model-compute overlap
claim is made. The median and every sample are retained. Empty compute changes
GPU clocks, cache behavior and the spacing between exchanges: the result is
an empirical communication-only schedule cost, not a mathematically additive
lower bound to subtract from full-model latency. A TP2 gain would justify
further examination of exact full-model dataflow and row efficiency; it would
not by itself qualify the architecture. A weak or negative result must remain
visible and should stop an unchanged transport-based rewrite without a new
measured mechanism.

The probe requires four gfx906 GPUs with peer access and the retained 25000kHz
wall-clock rate. Its five-second device waits use the checked 40ns conversion.
Run only under the existing exclusive campaign owner. No STOP, late-cancel,
model-state or release qualification is inferred from this transport test.
