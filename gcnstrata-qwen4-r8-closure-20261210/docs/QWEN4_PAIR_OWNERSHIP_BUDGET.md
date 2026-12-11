# TP2 × PP2 and persistent compute: the next full-runtime discriminator

## Decision and measured baseline

Do not repeat the measured full40 TP4 or its one-CTA fused transport. The next
bounded discriminator is the complete zero-compute communication schedule of
TP4 versus two permanent TP2 pairs. The probe is source-pinned at
`dd0cf04d478592c8073dea91a6c87e73c2a463b9`. It preserves the parallel 16-CTA
copy path, all unique phase inboxes, whole Q8 blocks, and the pending residual
handoff. Its result must precede an unchanged-phase TP2 runtime rewrite.

The current native e12 control measured T2 **18.566171969ms** and T3
**22.409233733ms** in the actual 28-request adaptive replay. These clocks
include verifier, commit and output, exclude the following drafter interval,
and exclude initial windows. T2/T3 account for 2331 of 4195 noninitial windows.
The source-pinned full40 TP4 screen was already slower at T4:
27.042→37.680ms; its fused exchange screen worsened 37.685→44.252ms despite
680 fewer kernel nodes per rank. Neither result isolates launch, fence, copy,
or compute costs. Sources:

- [e12 native receipt](../bench/qwen4_decode/receipts/20261210-micro-min2-native-r6.json).
- [full40 ownership receipt](../bench/qwen4_decode/receipts/20261210-full40-persistent-ownership-screen.json).
- [fused transport receipt](../bench/qwen4_decode/receipts/20261210-full40-fused-collective-screen.json).

The reproducible model is
[`pair_ownership_budget.py`](../bench/qwen4_decode/pair_ownership_budget.py).
It requires the exact hashes of those receipts and never supplies a guessed
link rate. The validator independently compiles the pinned C++ phase planner
and original full-shape Q8 policy before comparing the Python model.

## Permanent pair ownership

GPUs0/1 jointly own layers0–19 during decode; GPUs2/3 jointly own layers20–39.
Each pair owns 15 GDN and 5 QSA layers. Each rank computes complete output
halves with the original full K dot and quantization bytes. HC, dense/GDN and
MoE partitions continue into the next consumer. This changes ownership for
the entire 20-layer stage; it is not an expert helper attached to the original
four serial owner stages.

Canonical prefill retains the existing four PP4 sessions, expert banks, QSA
KV and PLE ownership. QSA mixer islands still execute on their original
owners; their complete output is delivered to the active pair. The final head
remains on GPU3. Canonical prefill allocations cannot be counted as free
memory while the decode banks are present.

The layer19 FFN output is still pending. The pair boundary must carry all of
`R[8192]`, `BO[2048]` and `inject[4]` per token. This is 40,976 bytes per
receiver, or 81,952 aggregate peer bytes per token when owner1 sends to both
GPUs2/3. Layer20 HC0 applies the pending update with the original arithmetic.
Sending only R loses the FFN update; applying it early requires a separate
equivalence proof. The communication probe models the explicit pending tuple.

GDN pair rank0 owns key heads0–7 and value heads0–7 plus16–23. Pair rank1 owns
key heads8–15 and value heads8–15 plus24–31. Contiguous 16-value-head halves
would be incorrect. Each 128-column value head retains complete Q8 blocks.
Each rank holds 1,097,728 state bytes per layer over15 layers, exactly
16,465,920 bytes, equal to the full40 TP4 quarter-state allocation.

Canonical import plus export remains 131,727,360 logical bytes per request.
Only the remote fraction changes from3/4 to1/2; the measured 28ms boundary
cannot be rescaled by that ratio. Import occurs after canonical prefill and
the initial canonical T1. Export/drain remains inside TG and precedes state
hashing/cache publication. Reset, restore and park require a new generation,
even when the token position repeats. Accepted-prefix commit updates each
local state shard; deferred per-round `wait_commit` is not an export boundary.
These are design contracts, not new lifecycle qualification.

## Exact transport budget and its limit

The existing full40 chain has340 allgathers and12 broadcasts per window.
Two permanent pairs still need340 allgathers and12 corresponding broadcasts,
plus the single cross-pair pending-tuple handoff: **353 ordered phases**.
Each rank now executes only its half of the model, but the two halves remain
sequential for a single unsplit token window. The serial phase chain does not
halve when aggregate work across the four devices halves.

Source-derived T2/T3/T4 aggregate remote payloads are respectively:

- Full TP4: **10,822,656 /16,233,984 /21,645,312 bytes**.
- TP2 × PP2 including handoff: **3,771,456 /5,657,184 /7,542,912 bytes**.

For T4, total payload writes including local destinations and cached receives
each fall28,860,416→14,758,016 bytes. These counts exclude flag traffic,
cache-line transactions, request state and packing the pending tuple.
Captured transport node counts are predicted as
`[1392,1390,1388,1390]` versus `[702,702,696,698]` per GPU and are asserted by
the probe against actual HIP graph nodes. The sum5560→2798 is not a twofold
reduction of the critical path: the two pair graphs execute in series.

The probe measures host all-device launch-to-drain duration with no compute,
fresh payload A/B/A checks and TP4→TP2→TP4 arms. It is an experimentally useful
transport envelope. It cannot be subtracted from the full engine time to
produce a compute cost: adding compute changes cache state, producer gaps,
rank skew and clocks. It also does not qualify TP2 model arithmetic or state.

## Grid widths: where a pair can help, and where the claim is unsupported

The following are source-derived launched CTA counts, not measured occupancy.
The HC kernels use logical32-lane reductions within native wave64; the Q8
MMVQ kernels use four wave64 groups per256-thread CTA. Changing those reduction
maps would need a new numeric proof.

HC down uses34 CTAs of64 threads in full40 TP4: two complete rows per CTA,
including four replicated injection rows. Half-row TP2 gives66 CTAs. HC up
uses32 CTAs of256 threads versus64 in TP2. The retained
[hardware identity](../bench/results/2026-12-08-qwen4-prefill-frontier/README.md)
records60 CUs on the actual Radeon Pro VII. The quarter up grid can occupy at
most32 distinct CUs, regardless of registers;
the half-row grid removes that particular grid-size limit. This does not
establish achieved occupancy or a twofold gain. HC down dynamic LDS is
8192/12288 bytes forT2/T3; up static LDS is2560/3840 bytes.

Using the original full-matrix Q8 policy at T2/T3:

- GDN QKV:256→512 CTAs; Z:128→256 CTAs.
- GDN output:64→128 CTAs.
- Each shared gate/up projection:32→64 CTAs.
- Shared down:64→128 CTAs.

The selected R2/LDS policy belongs to the original matrix geometry. A half-row
implementation may preserve its arithmetic but is not covered by the original
shape's timing claim. It must not regress to the earlier dense helper's
unconditionally R1/global dispatcher without recording that change.

Routed expert counts need more care. Let G be the actual unique experts across
the window, with8≤G≤8T. The retained grouped plan launches a capacity of8T
groups, and inactive groups return. Q4_K/Q5_K GU has32G→64G active CTAs, while
Q5_K/Q6_K down has64G→128G. These grids already have at least256 and512 active
CTAs, respectively, in TP4. Broader rows alone cannot be described as fixing
their CU underfill. The IQ4_XS mode7 GU path has4G→8G CTAs, so its possible
active range is32–64→64–128 forT2 and32–96→64–192 forT3. Actual retained
group counts, compiled resource use and device timings are still needed.

Full K loops, each lane's accumulation order, warp reduction, first-seen expert
grouping, original `dst=token*8+slot`, and top8-then-shared combination remain
unchanged in the proposal. A half-row API and actual native bank/row oracle
must be implemented; the existing quarter API does not provide it automatically.

## Capacity without a uniform-quant assumption

The measured full40 extra expert banks are
`[3854565376,3821010944,3821010944,3615490048]` bytes. Source0ea sums exactly
`256*shard.bytes` for every foreign layer, with no added packing padding, and
requires four quarter extents to equal each original native expert blob.
Therefore, if these totals are F and the sum of all40 layer quarters is S,
`S=sum(F)/3`; each original ten-layer stage quarter is `S-F[rank]`.

That independently reviewed inversion yields stage quarter sizes
`[1182793728,1216348160,1216348160,1421869056]` bytes. A permanent pair borrows
its own original ten-layer full bank and packs only the other owner's ten
half-row layers. Its additional bytes are `2*(S-F[rank xor1])`:
**[2,432,696,320;2,365,587,456;2,843,738,112;2,432,696,320]**.
This respects the heterogeneous quantization and saves0.977–1.455GB per GPU
relative to the full40 foreign banks. It does not prove a new pack/runtime.

Per-rank HC banks become171,704,320 bytes (163.75MiB), shared banks33,505,280,
router20,971,520, and aligned packed GDN270,351,168. Canonical QSA retains
393216 cells across10 layers, 4,152,360,960 bytes globally, with no added QSA
replication. Head, drafter, original expert banks and canonical state remain.
Scratch/graph use and350K execution must still leave the actual768MiB reserve;
the model deliberately does not convert bank savings into a capacity PASS.

## Absolute predeclared screen

For a15ms window, T2 needs3.566ms saving and T3 needs7.409ms. An explicitly
optimistic planning model that halves **every** measured baseline cost leaves
5.717ms atT2 and3.795ms atT3 for new transport/island/boundary costs. Actual
QSA, head, commit and serial work do not halve. Conversely, removing old launch
overhead can change the decomposition, so this is not a mathematical lower
bound. For a10ms target, that allowance is0.717ms atT2 and already negative
atT3. An ordinary two-way row split is not, on its own, a convincing10ms plan.

Choose a full unchanged-phase TP2 implementation only if the clean synthetic
T3 envelope fits the3.795ms planning allowance and the accompanying TP4 arms
show a stable comparison. A result above it directs the next work toward
eliminating phase/barrier cost before rewriting the model; it does not prove
all possible TP2 architectures impossible. A synthetic pass earns only a
bounded real-model implementation and measurement, never a speedup claim.

The first actual runtime discriminator must include T1/original-output and
full-state witnesses, then matched clean T2/T3 and the best e12 control.
Keep the cold request, window distribution, boundary time and wall drain.
Reject a candidate that merely moves required state work outside TG. A
candidate with a material complete-window gain proceeds through accepted
prefixes/odd widths/EOS/STOP/reset,350K/all10240 resident, the full adaptive28,
then fresh live AgentOps. This is an outcome sequence, not authorization for a
new lease; the current selected identity must be frozen after promotion.

## If phase cost dominates: a genuinely persistent compute candidate

A credible alternative must remove launches while keeping useful compute and
transport parallelism. A per-window cooperative kernel would retain the complete
HC→GDN→HC→MoE chain and exact native row math across the rank grid, then exit
before canonical QSA/PLE islands. Exiting releases all resources for the owner
island and avoids a persistent spin kernel starving the next kernel on the
same GPU. Resuming after each island can keep all40 HC/MoE layers distributed,
rather than moving whole QSA layers back to one GPU. The resulting declared
schedule has12 rank compute segments: one PLE break, ten QSA mixer breaks and
the final segment before the canonical head. Graph launch once per window is
not itself the novel mechanism; device work continues across operator boundaries.

This design has a concrete barrier risk. HC alone requires norm→down,
down→publish, receive→up, up→publish and receive→next-consumer ordering, at
least five global grid ordering points per HC half in a straightforward
implementation, or400 per window. MoE and GDN add more. Hundreds of software
grid barriers can consume the saved launch time. The copy stage must preserve
parallelism, for example16 participating CTAs within the resident compute grid;
the slower single-CTA transport must not silently return under a new name.

Before a model rewrite, demonstrate a bounded resident-grid barrier oracle
with the proposed live registers/LDS, device cooperative-launch capability or
an independently justified all-resident grid bound using actual device CU count
and compiled resource use, cross-rank epoch/cancel
handling, and external-island progress. A block waiting on a global barrier
while another required block cannot become resident is a deadlock, not a
performance tuning issue. Native logical32 versus wave64 reductions and all
per-lane K terms must remain exact. The initial prototype must be a closed
real layer chain with measured compute plus every barrier, then integrate its
segments into the full model. Neither a barrier-only speed nor fewer graph
nodes qualifies an inference gain.

Finally, optimizing T2/T3 alone at the fixed recorded schedule/work cannot
meet the current200t/s goal. Their
rounded logged segments sum47,766.443ms out of115,218.7ms TG for12993 tokens.
Even replacing only those segments by zero gives about192.6t/s in that
counterfactual accounting exercise. An adaptive policy can redistribute
widths/work after cost changes, so this is not a bound on a newly measured
adaptive schedule. The complete runtime must also improve other recorded
costs or produce such a verified redistribution. This is why the next decision remains
about a full-model dataflow, not a narrow helper benchmark.

## Reproduce the CPU model

```sh
python3 bench/qwen4_decode/validate_pair_ownership_budget.py
python3 bench/qwen4_decode/pair_ownership_budget.py --width 2 --target-ms 15
python3 bench/qwen4_decode/pair_ownership_budget.py --width 3 --target-ms 15
```

The optional `--pair-floor-ms` accepts a measured zero-compute host duration
only to evaluate the declared planning allowance. It does not turn the model
into a measured runtime result. Source/layout provenance is the full40 runtime
commit0ea, its retained byte proofs, and the independent phase planner commitdd0.
