# Bulk DMA publish for the head-sharded EP4 component

**R14/063 result: own-state PASS, complete-cost regression. Keep shader
publication; do not enable this experimental option in full40 or production.**

R14 paired062 passed the complete own-target layer gate but lost to the selected
e12 layer0 on every width. T512 GPU body was29.564ms versus19.369ms. Separate
diagnostic captures observed approximately4.0–4.4ms per rank in each of the
two exchanges. Their intervals are not exact clean subtraction budgets.

## Explicit scope

`Qwen4EP4Exchange::init(..., bulk_dma)` defaults to false. A true option changes
only T>8 publish: four ordinary captured DeviceToDevice copies on the source
stream write the exact `[T,2048]` FP32 partial to the existing inboxes. The
local copy is included. The subsequent signal, acquire, fixed RN32 reduction,
all-four barrier participation, two-slot lifetime and generation rules remain
unchanged. No allocation or numerical expression changes. T1 through T8 use
the original publish kernel and the original command order.

The copy API is the verified captured path from `EP_WINDOW_GRAPH.md`;
`cudaMemcpyPeerAsync` is not used. Every component graph is inspected before
instantiation: no child graphs and exactly four memcpy nodes per active rank
per bulk phase. The GDN4/full-expert component therefore requires8 copies per
rank for one body and16 for the causal two-body schedule; narrow graphs
require zero. A QSA2 integration must count its inactive ranks explicitly.

The transport also preserves the independently admitted a35 host cancellation
semantics: atomic host cancel, no clearing a terminal cancel during begin,
recheck after draining and acquire-load cancellation checks in finish.

## Hardware admission

The fresh complete-layer executable enables the transport explicitly and
retains actual original layer0 weights and frozen token embeddings. It must
pass A/B/A with skew, all narrow accepted prefixes and0/1/T−1/T bulk prefixes,
exact own state, the causal two-slot schedule, submitted cancellation and
no-commit producer faults at both T1 and T512. Memcpy-node observations are
part of the output, not a source-only expectation.

Only after that gate does the paired cost executable run unchanged clean
selected/DMA/DMA/selected samples at T1/T2/T3/T512. Its bulk case additionally
runs shader/DMA/DMA/shader from the same ELF over the complete operator, with
exact output and committed-state agreement. This causal comparison has no
diagnostic events. Diagnostic captures remain separate.

These are isolated layer components. No full40, AgentOps quality,350K capacity
or production qualification is inherited, and existing frozen packets remain
unchanged.
## Measured R14/063 result

The fresh functional gate passed T1, T2, T3 and T512, including all required
accepted prefixes, A/B/A skew, the two-slot causal schedule, cancellation,
unchanged canonical state during verification, and no partial commit on
injected producer failures at both T1 and T512. Captured graph inspection
observed zero memcpy nodes per rank at narrow widths, eight at T512, and
sixteen in the two-body T512 schedule, with no child graphs.

The separate same-ELF complete-operator comparison is decisive. At T512,
shader publication took 29.544 ms GPU body and 31.634 ms complete host time;
DMA took 32.649 ms and 34.755 ms. The increases are 10.51% and 9.87%.
Full output and committed state were exact between these two arms, and the
comparison excludes diagnostic events.

Against the selected e12 complete layer, T512 DMA body was 32.471 ms versus
19.346 ms; complete host time was 34.604 ms versus 19.380 ms. The independently
interleaved same-ELF comparison has its own samples and is not substituted
into these headline numbers. Narrow dispatch remains unchanged and all three
narrow complete-layer comparisons also lose to the selected control.

The worker exited zero with clean GPU ownership after both subprocesses.
CPU reparse rehashed six immutable raw files and 32 evidence files in total,
recomputed all 128 selected/DMA and 32 same-ELF timing samples, and matched
both original decisions exactly. The original failed R14/061 diagnostic and
the complete negative R14/062 measurement remain retained.

See `bench/qwen4_decode/receipts/20261210-r14-head-ep4-bulk-dma.json` for all
widths, diagnostic intervals, route counts, graph witnesses and evidence
hashes. These measurements reject this DMA dataflow. They do not establish
that transport is free, and they do not qualify the full40 model or tasks.
