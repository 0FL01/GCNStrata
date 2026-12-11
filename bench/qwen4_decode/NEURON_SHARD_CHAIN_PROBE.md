# Actual-weight EP/neuron steady-state chain discriminator

This component experiment separates recurring compute/transport cost from the
one-time four-rank graph launch and exchange lifecycle costs in the R2 single
layer measurement. It does not execute a 40-layer model or claim AgentOps speed.

## Fixed scope

The source reuses the unchanged R2 native Q4_K/Q5_K packers, native GU dispatch,
128-neuron lossless Q5_K slices, scalar original-block oracle, and fixed FP32 rank
tree from `neuron_shard_probe.cu` at d7b44b14. The reference entry point is renamed
inside this benchmark translation unit; it is not called. Best measured dispatch
choices are compared independently: modulo EP uses `plan64_grid8`, while neuron
ownership uses `plan64`.

Each rank captures one strictly linear graph with K=1 or K=16 repeats of the
same actual layer10 frame. Each repeat performs seven compute kernels, one
rank-output reduction, then exactly one addition of the already-gated shared
contribution. The next repeat uses the same captured input and routing, not the
previous output. All repeats are serialized on each rank's stream; each exchange
joins all four ranks. Thus the chain preserves recurring arrival/transport
interactions, but does not model changing layer weights, routing, HC, mixer, KV,
accepted state, input replication, or the shared expert matmul.

`current` uses the existing four-kernel exchange. `push8` explicitly selects the
reviewed transplant from 74b26a48, with eight resident CTAs and one kernel per
phase. The only phase-admission exception is the existing probe-only K=1 macro;
normal runtime phase admission remains unchanged. Each chain owns its arena and
epoch. The tested implementation retains the current mapped-control polling
frequency; it does not include subsequent control-poll experiments.

## Gates and retained evidence

All K output slices are retained on every rank. This replaces the original
output store with a store to a distinct slice, and introduces no copy kernel.
Every slice must exactly match a separately captured R2 one-step graph with the
same arithmetic. The same clean chain graph is replayed A/repeat-A/B/A. B is a
diagnostic -0.75 input perturbation with the actual routing and shared values;
only actual A is timed. The exchange epoch advances exactly once per replay,
and the exchange's final witness checks completion. Captured original-owner
parity, native GU/SiLU/Q8 slicing, original-block scalar Q5 oracle, CPU fixed-rank
tree, numeric tolerance, immutable input/bank bytes and allocation guards are
also checked. All gates are repeated or checked after timing.

The graph census rejects any hidden memcpy/child/nonkernel node and requires one
linear chain with 12 kernels/repeat for current, or 9 for push8. Every repeated
kernel function and launch geometry must match the first repeat. The optional
stage graph is a clone of the captured definition. Its events are inserted at
compute/publish/signal/acquire/reduce/shared boundaries for current, or at
compute/push/shared boundaries for push8. Event graphs never supply clean speed
claims. Graphs are destroyed after all four streams drain and before exchange
arenas; a failed join quarantines referenced objects until process teardown.

## Running under the existing exclusive GPU lease

Enable the existing CMake option `STRATA_QWEN4_NEURON_SHARD_PROBE` and build
`qwen4_neuron_shard_chain_probe`, or compile/link the two source objects with the
same gfx906 build and probe macro as the R2 probe. No new build framework is used.

```sh
qwen4_neuron_shard_chain_probe GGUF_CSV ACTUAL_CAPTURE_CSV 5 current clean
qwen4_neuron_shard_chain_probe GGUF_CSV ACTUAL_CAPTURE_CSV 5 push8 clean
qwen4_neuron_shard_chain_probe GGUF_CSV ACTUAL_CAPTURE_CSV 2 current stages
```

Use the actual T2/T3/T8 capture files, not prefixes of T8. An optional final
argument is a launch-order permutation, for example `3,2,1,0`. The default is
`0,1,2,3`. Inputs must be layer10, all-resident, already-gated shared captures.
Inherited expert-dispatch environment overrides are rejected.

Clean timing uses EP/neuron/neuron/EP within each K and reverses the K order on
alternate cycles. Raw records include each rank's HIP elapsed time, the maximum
rank elapsed time, host begin, sequential enqueue, finish/witness and event-query
costs separately. Enqueue offsets are keyed by rank and include device switching
and restoration. Host completion stops before event queries. Each record includes
CLOCK_MONOTONIC and CLOCK_REALTIME anchors for external clock telemetry. No clock
lock is requested; the owner must retain the actual clock evidence.

The two-point estimate is `(median(K16) - median(K1)) / 15`. It is a component
slope, not a 40-layer prediction. HIP clocks are per device; rank-local stage
offsets must not be interpreted as synchronized cross-device timestamps.

## Interpretation

A neuron K1 disadvantage that disappears from the clean slope supports a startup
explanation. A recurring slope disadvantage, especially with larger balanced
publication/acquire tails, supports per-phase arrival/transport contention.
A change under push8 identifies a transport-dependent result. Stage traces can
locate the recurring region, but their event overhead can change arrival order,
so clean results decide the winner. If clock drift or launch order still explains
the gap, rerun only that discriminator with the reversed launch order and matching
clock scope. Full model state/quality, longer contexts and AgentOps remain
separate gates even after a favorable component result.

## Build receipt (2026-12-11)

Compile and link on amude, gfx906, completed with exit0. No GPU execution was
performed by the implementation agent. Existing ignored-return warnings in the
inherited helper were retained; no new kernel arithmetic was introduced here.
The transport/lifetime/stage-DAG diff received an independent dataflow review.

- ELF: `p1-neuron-chain/neuron_shard_chain_probe_v1` under the architectural
  frontier experiment root; SHA256
  `65a6ce37e42ad580bf57e92cb1122b9b47784787a2d77ecaf3d50b8806dfd1a0`.
- Chain source SHA256:
  `156bbc4f0732fffc6de82d906685a5e61a22e05cecf25cbb9dfc77683d527f6a`.
- Probe exchange source SHA256:
  `2323fc6aa6b5a2897c5b1b50fe861a1c35e98edad782ee896aaf004c6f5f501b`.

Hardware acceptance and slope results are pending the root-owned GPU window.
