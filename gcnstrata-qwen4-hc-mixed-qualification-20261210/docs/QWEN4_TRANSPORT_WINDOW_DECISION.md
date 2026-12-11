# Complete transport window: first hardware decision

The source-pinned graph probe `dd0cf04` compares the original 352-phase TP4
schedule with two permanent 20-layer TP2 pairs and their 353-phase schedule.
Every phase uses a unique inbox and independently preloaded payload. It
preserves complete Q8 blocks, paired GDN value heads, canonical QSA/PLE islands
and the pending `R+BO+inject` tuple at the pair boundary. There is no model
compute. The host clock includes epoch publication, all four graph launches
and complete drain. It is not an additive component of an engine clock.

## R8 graph result

All nine arms pass the A/B/A and final payload, source, canary, inactive-plane
and epoch oracle: 611,578,560 compared words. Each arm has three warmups and
11 timed windows. At T2, TP4 controls average 6.396175ms and TP2 takes
5.213721ms. At T3, the controls average 6.861412ms and TP2 takes5.507507ms.
At T4, the controls average7.431065ms and TP2 takes5.644641ms. All paired
control max/min ratios are below1.0086.

The T3 pair schedule saves1.353905ms, approximately19.73%, while its logical
aggregate peer payload is approximately65.15% smaller. The result does not
separate launch, waiting, fence or copy costs. Its5.507507ms exceeds the
predeclared3.795383ms allowance by1.712124ms. Park the unchanged353-phase
TP2 model rewrite until a materially different transport/barrier mechanism
passes a new screen. The allowance is an optimistic planning model toward
15ms; this result does not prove that every TP2 runtime must fail.

[The compact receipt](../bench/qwen4_decode/receipts/20261210-transport-window-floor.json)
pins source, ELF, raw/build records, native libraries and both source and raw
independent reviews. Hardware receipt `41f9b795…` and build receipt
`65274639…` are distinct. The R8 lease binds installed e12 for both admission
and recovery; it was still open at this measurement.

## Frozen next discriminator, before GPU execution

Source `36bd433f5c4420a9db4cec712319b6a12661b9da`, ELF
`48d36e155784bbf562cfc2b60cad7a705f92161850aec9152c1650969c9beb6c`,
keeps sixteen256-thread copy CTAs and executes all phases in one cooperative
kernel per device. Every active phase has three grid ordering points. The
runtime must admit actual cooperative support and compiled-resource residency
on each60-CU device; there is no ordinary spinning-grid fallback. These
resource results apply only to the transport kernel, not future model compute.

The frozen qualifier checks graph/cooperative/graph for T2/T3/T4 and both
TP4/TP2 schedules:18 timing arms,18 rejected/reset flights and1,534,505,040
compared words derived independently from the pinned C++ phase planner.
Each successful arm checks A/B/A, three warmups, eleven samples and final
payload. Every injected rejection must drain, then reset explicitly and
pass a fresh payload/epoch check. The stricter host criteria are:

- Pre-cancel: cancellation1 and errors `[4,4,4,4]`.
- Future epoch: cancellation0, at least one error8, and every error in
  `{2,8}`. A timeout or unrelated failure cannot satisfy this fault test.
- Late cancel after the final valid wait: cancellation1, rank3 error4,
  all errors in `{0,2,4}`, and output rejected after all streams drain.

A T3 graph-control max/min ratio above1.05 makes the comparison inconclusive.
The TP2 T3 candidate must save at least20% and0.5ms and take less than
3.795383ms to earn a bounded complete compute-chain prototype. Passing this
component never promotes an engine. Cooperative graph capture, external
QSA/PLE progress, arithmetic, full state,350K capacity and AgentOps remain
untested by this experiment. The immutable private criteria digest is
`becc50f395b0a465041df88be8dc335f7d3da45a58a948a238cd36d530425575`.

## R8 cooperative result: correct transport, negative timing

The frozen discriminator passes all18 timing arms,18 precisely classified
failure/reset cases and1,534,505,040 compared words. Actual admission reports
60CUs,7 blocks/CU,31 registers/thread and zero static LDS/local bytes for each
of the four devices in all six persistent worlds. The transport grid is
within its compiled resource limit. This says nothing about the resources
of a future fused compute kernel.

At T3, the same TP2 graph controls average5.434740ms while cooperative
transport takes6.872401ms:1.437661ms slower,26.45% higher latency. TP4 controls
average6.904314ms while cooperative transport takes8.449299ms:1.544985ms
slower,22.38% higher latency. Every T2/T3/T4 case regresses by1.406–1.545ms;
all within-pair control max/min ratios are below1.0055. The predeclared
absolute T3 allowance also fails. Park this unchanged cooperative barrier
mechanism. The evidence cannot attribute the regression specifically to grid
barriers, fences, waiting or another part of the complete execution path.

[The negative receipt](../bench/qwen4_decode/receipts/20261210-persistent-transport-window-negative.json)
retains all198 timed samples, actual admission resources, all18 fault
signatures and the frozen criteria. Both graph and cooperative payloads are
synthetic transport; no model arithmetic, state, capacity or TG is qualified.
A new ownership prototype must materially reduce cross-rank phase dependence
or change its compute/communication contract before reusing this schedule.
