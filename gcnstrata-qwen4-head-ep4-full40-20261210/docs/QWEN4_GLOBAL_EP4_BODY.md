# Global EP4 with replacement expert placement

This is the next whole-model architecture discriminator, conditional on the
current adaptive phase observer. It is not the earlier PP4 owner plus temporary
EP4 helpers. No runtime, speed, capacity or task-quality result is claimed here.
The reproducible CPU inventory is
`bench/qwen4_decode/global_ep4_inventory.py`; its inputs are the retained original
GGUF header and native pack index, not a new model download.

## Permanent ownership and computation

All four ranks execute all forty layers. Each rank holds a complete copy of
the HC, GDN, router and shared-expert body, with complete original row and K
dimensions. Every routed expert has exactly one fixed owner `expert_id % 4`,
across all layers. Each rank therefore holds 64 experts per layer and 2560
experts total. This **replaces** the original PP4 expert allocation. Keeping the
old full PP4 expert bank as a prefill duplicate is outside this design.

QSA remains on its original `layer // 10` owner, including projections, indexer,
KV, attention, output and accepted-state commit. All ranks have the same input;
the QSA owner broadcasts the resulting 2048 output floats. PLE stays on GPU0,
and the original target head and drafter stay on GPU3. Every GDN layer has a
complete local state on every rank. Canonical owner checks alone would miss
stale replicas; all replica states must be covered by the new qualification.

The useful distinction is that the next body consumes the merged expert output
locally. There are no foreign helper launches per PP4 stage, no GU allgather,
no per-projection return to a third owner and no pair handoff after layer19.
Every rank runs one persistent graph per admitted width/window. Graph launch
and cancellation must not place a waiting graph ahead of its own producer.

## An explicit numerical target

Each rank accumulates only its owned routed slots in ascending original slot
order. The first term is a rounded binary32 product, later terms use FMA and an
empty rank emits positive zero. All four partial vectors are exchanged. Every
rank computes `round(round(p0+p1)+round(p2+p3))`, then a rounded addition of the
already-gated shared output. This is a new reduction target. Original ordered
top8 bits are diagnostic, while the candidate's actual T1, speculative path and
accepted state must agree with its own declared target.

Both prefill and decode must implement this placement and arithmetic. Running
the old PP4 prefill with missing foreign experts, reading remote weights inside
the old MMQ path or copying complete banks at every request is not an implicit
fallback. A clean same-ELF OFF control must retain selected e12 execution.
Native W4A4 or HC DOT2 can be separate explicit additions once their complete
decode/prefill costs and target semantics are established; their earlier local
gains are not automatically additive.

## Weight payload and collective inventory

The retained 1021 GGUF tensor records and 901 nonexpert native index rows agree.
The original expert payload is 20,149,436,416 bytes. Global EP4 holds exactly
5,037,359,104 bytes of those experts per rank, with no second PP4 copy. The
complete replicated HC/GDN/router/shared payload is 1,936,120,320 bytes per
rank. Including each rank's unique QSA/PLE/embedding/head payload, the proposed
weight-only totals are 7,428,403,712 / 7,068,253,696 / 7,036,662,272 /
7,617,019,392 bytes. They are 1,740,251,648 / 1,642,079,488 / 1,606,033,920 /
819,995,904 bytes above the corresponding original PP4 weight-only totals.
The proposed eligible-layer W4A4 blob would add another 704,643,072 bytes per
rank; that is a conditional format budget, not an installed allocation.

These are payload inventories, not device memory accounting. Alignment,
duplicate native caches, HPA images, graph allocations, scratch, verifier
histories, drafter and 350K KV/index pools remain excluded. An actual runtime
must prove every resident byte and reserve on all four cards before capacity
can pass. The original index's storage kind4 means raw BF16 input; a later typed
FP16 HC replacement needs its own loader witness even when its byte count is
the same.

There are 52 logical exchanges per window: a seed broadcast, a complete PLE
carry broadcast, ten QSA returns and forty expert-partial allgathers. The PLE
carry includes R8192, pending output2048 and inject4; an R-only handoff is not
assumed correct. With each sender writing its partial and exact route-ID/weight
witness to the other three ranks, total remote payload is 4,429,872 bytes per
window token. Flags, alignment and local copies are excluded. This counts
logical exchanges, not GPU nodes or latency. One allgather round avoids the
extra forty rendezvous of a two-round pair reduction at the price of more
payload; the actual small-width critical path decides that tradeoff.

## Real routes and early decision

The retained actual layer10 T512 prefill has 4096 route entries assigned
1449/861/953/833 across ranks, with 48/47/51/52 distinct experts. The busiest
rank has 1.415 times the balanced mean. Counts alone omit group reuse, native
format costs and kernel geometry; this frame is neither an adaptive T2/T3
sample nor a model-wide load-balance prediction. The repaired R11/031 observer now measures actual adaptive T2/T3 routes
and operator envelopes. It reports routed work of 4.59530/6.39036 ms and body
work excluding that routed work of 14.3252/16.3150 ms. Four-way route-count
imbalance averages 1.6258/1.5696 times the balanced mean. These counts are not
weighted expert costs or achieved EP scaling. The instrumented width cost is
10.61%/7.75% above OFF, so its phase sums must not be subtracted as exact OFF
operator costs. The original/OFF/ON runs preserve output and committed state.
See the [retained observer receipt](../bench/qwen4_decode/receipts/20261210-r11-adaptive-phase-route-snapshot.json).

With unchanged local body cost C, routed costs E0..E3 and all uncovered extra
cost H, the candidate costs `C + max(E0,E1,E2,E3) + H`. Ideal four-way balance
would require at least 9.879 ms of current routed work at T3 to reach a 15 ms
window when H is zero, or 11.212 ms when H is 1 ms. The observed T3 routed envelope is below that standalone condition, even
before route imbalance or new communication. Defer the unchanged-body ownership
rewrite and first reduce the measured dense/HC body. This does not rule out EP4
as a later contribution with a faster native body. The original CPU calculator
retains its historical unknown and must not substitute the actual T512 histogram
into a T3 latency forecast; the subsequent observer is separate evidence.

The first hardware candidate must execute the complete forty-layer model and
its prompt path, own-target T1/spec/rollback/lifecycle and all canonical plus
replica states. Report whole-window and whole-request time, cold setup and
actual allocation. A transport-only result or isolated expert rate does not
admit this architecture. Useful intermediate gains can advance through real
AgentOps quality, TTCR and 350K gates; the selected e12 control and the >=200 t/s
single-stream objective remain unchanged until then.
