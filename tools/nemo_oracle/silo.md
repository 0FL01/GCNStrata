# Silo: independent alternatives at one S0 position

Build with `tools/lab/push-build NAME --probes`; inside a guarded lab job use
`~/strata-rd/builds/NAME/src/native/nemo-silo 96` (one visible MI50, about
2 GB of synthetic device data). No model file, network, sampler or server.
A mismatch exits nonzero. All arms use the H5MX1 plane layout (no Down
escapes in the fixture), G32 weights, two-digit MX activations and FP32 GDP.

## What the timer measures

One interior GDP+MoE fork, from ready normalized mixer and shortcut inputs to
residual, shared FFN and routed FFN ready for deferred update. `front` isolates
the six GDP input projections; `main` adds two **independent** reads of the
same parent (one for `single`), output projection, residual update + FFN
norm and shared FFN. `route` runs BF16 router through expanded expert mix.
`fork` starts both streams with a ready event and waits for both. Do not sum
component times. Median of six event intervals (reversed arm order every
round), following five warm iterations each. Includes submission starvation.

- `single` uses the singleton projection, router, recurrence and expert paths.
  Every arm calls `Block::step`'s `pending_norm` with the mixer update and
  no route or shortcut (`update_norm<false,false>`), one launch per alias.
  Each repetition gets fresh in-place residuals seeded before the start event.
  The old out-of-place substitute failed at `ffn[0]` by one ULP on gfx906
  even though both projected inputs and updated residuals matched.
- `inline` preloads a weight stripe for both dots and encodes both inputs
  in the CTA, using nine-word LDS stride. No second weight load or change of
  lane tree. `prepack` changes only the six-way front: one extra dispatch to
  encode the two vectors once, then stage the 6912 bytes per CTA. Both use
  stock `project_planes` at grid.z=2 for routed MX.
- `union` uses inline Q8 plus a GPU match map after two independent top-10
  selections. One CTA tile per **distinct** expert loads weights and decodes
  planes and nibbles once, accumulating either one or both products. Matched
  secondary tiles return. No requirement of equal pick rank, gate score or
  activation. Scatter to original slots before packing Down and again before
  `mix_norm`, preserving ordered FP32 accumulation. The controlled BF16 gate
  sees orthogonal first two shortcut coordinates; the rest are independent.
  Sweep 0/5/10 overlaps, with reversed ranking, **not** an estimate of
  natural overlap. Both heads still launch separately, not chained. Separate
  event records differ from the engine's producer-attached events.

`logical_MB` counts Q8 matrix bytes, router per query and MX per scheduled
expert, not counters, activation/state traffic, cache hits or transactions.
The fork has 97.24 MB Q8, 3.15 MB gate per query, 3.20 MB per expert pair.
At fixed effective bandwidth, union's weight-only ratios are 1.266/1.145/
1.024. With fewer than four overlaps, even 1.18 requires higher effective
bandwidth or hidden reads. Check `fork` against `single`, including the zero
intersection case, before pursuing integration. Front alone cannot establish
an S0 gain. This is not a causal verifier, whole-stage bound, natural decode
or qualification: no DSA, dense blocks, first-layer memo, stage transfer,
Engram, Lite, sampling, real route distribution or final decode fence.

## Integration condition (not implemented by the probe)

Both token IDs must be available before the fork. Retain the immutable
parent generation; branch `(generation,pos,id)` owns its residual, GDP
matrix/history destinations, and private DSA index/KV row at `pos`. DSA reads
only the prefix below `pos` plus that branch's row for both selection and
attention. Do not use the causal batch path or write both to the same cache
slot. After both streams join and **the unchanged exact draw** identifies a
winner, switch the winning GDP pointers and install only its DSA rows before
any descendant reads them. Forward just its residual. A miss, stale parent,
STOP or rewind discards both after completion; identical IDs need one call.
No speculative RNG movement, prefix publication or loser state copy. Require
matched D/J, IDs, accepted/restarted trajectories, STOP/replay and full
36997+4096 wall time through the fence before claiming any gain.
