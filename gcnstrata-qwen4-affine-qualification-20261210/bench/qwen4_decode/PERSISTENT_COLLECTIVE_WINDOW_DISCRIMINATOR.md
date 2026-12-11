# Cooperative full-window transport discriminator

This experiment tests a materially different transport execution mechanism
before changing the model. The retained graph uses four device nodes per
gather: parallel copy, signal, wait and cached copy. The previously rejected
fusion reduced copy parallelism to one CTA. This candidate keeps sixteen
256-thread copy CTAs and executes an entire 352/353-phase schedule in one
cooperative kernel per device, with three grid ordering points per active
phase. It requires actual cooperative-launch support and a compiled-resource
occupancy bound from each device; an ordinary spinning grid is not a fallback.

The standalone source includes the unchanged retained graph comparator from
`collective_window_probe.cu`, renaming only its unused host entry point. The
phase planner, original graph kernels and independent CPU payload oracle are
shared byte-for-byte. The persistent device mapping is spelled independently.
Original TP4 and proposed permanent TP2 pairs preserve full Q8 blocks, unique
phase inboxes, original QSA owner islands and the complete 10244-word/token
pending tuple at layer19→20. Preloaded source payloads are independent across
phases; there is **no model compute** and no model-state/capacity/TG claim.

## Measured contract

Run T2/T3/T4 and both TP4/TP2 plans with graph→cooperative→graph arms. Each
arm checks payload A/B/A, all source/output/inbox words, inactive planes,
canaries and epoch flags; then performs three warm and eleven timed complete
windows and a final exact check. The host clock includes coherent epoch
publication, all four launches in reverse device order and full drain.
Report every sample and the median; do not subtract these synthetic clocks
from an engine clock to infer compute time.

The retained arm uses HIP graphs. The candidate uses four explicit
`hipLaunchCooperativeKernel` calls. Cooperative graph capture and canonical
external-island progress are deliberately **not tested here**; they remain
integration requirements. The printed device admission records actual CU
count, resident blocks/CU, VGPR count, static LDS and local bytes. These
resources belong to this transport kernel, not an unimplemented compute
kernel. A later compute kernel must establish its own admission.

The candidate also injects three failures for each plan/width: cancellation
before launch, a producer publishing a future epoch, and cancellation after
the final valid wait. Every flight must drain and be rejected. Each rejection
is followed by an explicit drained reset and fresh payload/epoch check. The
four ranks own distinct coherent error words; no inter-device competing
stores can clear an error. Cancellation is checked again by the host after
all four streams drain, including after the last device wait.

## Predeclared decision before GPU execution

Correctness, cooperative admission and all eighteen failure/reset cases are
mandatory. Compare the two graph control medians for each plan/width; more
than5% relative separation makes that comparison inconclusive. A mechanism
with at least20% and0.5ms complete-window saving at T3 earns further work only
if the TP2 candidate also fits the existing3.795ms planning allowance. This
allowance is the optimistic15ms budget described in the pair-ownership
document, not a mathematical or additive lower bound on model execution.

A positive screen earns a bounded complete compute-chain prototype with
actual resource residency, external QSA/PLE progress and canonical state
lifecycle. It never directly earns a production promotion. A negative result
parks this unchanged barrier mechanism. Numeric arithmetic/representation
experiments remain independent; existing exact receipts are not rewritten.
