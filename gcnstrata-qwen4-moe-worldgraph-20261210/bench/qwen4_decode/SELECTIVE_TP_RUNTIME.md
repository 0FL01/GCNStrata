# Selective Qwen4 TP runtime

`STRATA_Q4_TP_SELECTIVE=1` is an experimental, default-off serial PP4 path.
It partitions the output rows of the large Q8 front projections and LM head
over four gfx906 devices. Each row retains the original full-K dot product
and wave64 arithmetic. Small QSA K/V projections, output projections,
attention, recurrence, HC and experts keep their local implementations.

## Why this differs from the retained dense helper

The earlier dense helper also distributed small operators and returned each
compact result to staging before an owner gather. This path selects the
8192-row front, 4096-row GDN Z and 248320-row head only. Peer kernels write
their original output rows directly. There is one owner graph and three
foreign graphs per ten-layer stage, with a stage-end drain before the next
owner. The owner never runs a foreign wait graph at the same time.

The component at `d902e9b235e080f8cf3c01d54414e71ec89663e1` compared local,
compact-return and direct-return execution using actual captured inputs,
changing A→B→A payloads, full-word references and a device consumer before
host readback. An ordinary cached-output case failed that device-consumer
check. The failure log does not identify which transport mode failed.
Uncached-output cases passed. Their timing uses an uncached local control;
it is not a measurement against the production cached verifier.

## Output ownership and graph contract

Before any owner or commit graph capture, the verifier allocates separate
uncached QKV history, Q-full, Z and final-owner head outputs. Full history
and max-T extents remain intact: `nG*maxT*C`, `maxT*8192`, `maxT*4096` and
`maxT*248320` FP32 words respectively. The original cached arena remains
owned by the verifier; the helper owns the new buffers and frees them only
after graph drain. All consumers, including commit and state readback, see
the rebound pointers. Allocations remain stable across width changes.

The owner graph is recorded first, then the foreign graphs bind its exact
output pointers and Q8 input pointer. Admission checks the input copy-node
inventory: exactly ten captured device-to-device copies per foreign GPU,
or eleven on the head owner. Each copy must have the expected source,
destination and byte extent. Startup weight copies retain their separate
byte-equality proof. Direct stores use system publication ordering before
the owner join. Cancellation remains bounded and terminal.

The path admits Qwen4, PP4 split10/20/30, resident experts, one stream,
PW0 and speculative capacity2..8. T1 keeps local computation but uses the
same stable uncached outputs. The old dense helper, EP helper/window,
split overlap, branch and side-mixer paths are rejected. Combining TP and
EP requires a single explicitly ordered foreign graph; independent wait
graphs on the same foreign GPU are not an admitted composition.

## Evidence and remaining gates

The frozen four-file source passed independent source review and exact-SDK
CPU compilation of the native HIP helper and the verifier/generator host
translation units. `selective_tp_runtime.cpu.json` records those hashes.
This is not a linked-engine or device qualification.

The next gates must compare the real cached local engine with this
uncached candidate, including every downstream consumer and added memory.
They require changing-width and hot-reuse token equality, partial-accept
and forced-reject committed state, STOP/restore, capacity at the selected
context, actual AgentOps decode/TTCR and matched prefill. The implementation
checks a 768 MiB reserve during allocation/setup and after owner/commit
graph instantiation. No throughput gain or deployment is claimed here.
