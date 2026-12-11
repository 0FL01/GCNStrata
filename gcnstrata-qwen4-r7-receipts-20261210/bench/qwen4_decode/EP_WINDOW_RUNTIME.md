# Qwen4 EP4 routed window runtime

`STRATA_Q4_EP_WINDOW=1` is an opt-in integration candidate. It is not a selected
profile or a qualified throughput gain. The first revision applies to verifier
widths T2..8; T1 uses the original local expert path.

## Measured mechanism

The persistent component at native source
`2b4765cfb4d04efb0b830efd7c11e234dc8d0852` passed forty actual routed operators,
original contribution slots and A-to-B-to-A changes within the same graphs and
allocations. The original MTP T4 matrix favored EP4 compact scatter: paired
14.865629 -> 8.372795ms. A separate bridge used actual adaptive DFlash B8/T0
captures from source `64fd1568a70aad4d1dc1c1f59babbb9eec2f2843`, ELF SHA256
`a87abb1daae7b2a4fca51114566e5bf56ad2d0fe2a530583e8ceba0a7071649d`:

- Actual T4: 14.57831049 -> 8.80867505ms, component ratio 1.654995.
- Actual T3: 10.40131354 -> 7.19139624ms, component ratio 1.446355.

Both bridges passed all actual outputs, contribution bits, epoch changes,
guards and owned cleanup. They omit dense, HC, attention, shared computation,
head and commit. They establish an integration hypothesis, not model TG.

## Runtime ownership

Each GPU retains its original ten complete expert banks. Prefill keeps its
existing cache and native MMQ path. For decode, expert `e` belongs to rank
`e % 4` across all forty layers. A rank borrows its local-quarter pointers and
copies only foreign-layer quarters into a private immutable bank. Startup
compares every copied byte with its resident source, using device reads.

The actual typed foreign-bank sizes are 3,854,565,376 / 3,821,010,944 /
3,821,010,944 / 3,615,490,048 bytes on GPUs 0/1/2/3. This adds 75% to aggregate
expert storage while retaining all 10240 logical resident experts. It avoids
prefill redistribution for this first candidate. Admission reserves at least
768MiB after allocations and graph capture; a fresh context350000 run remains
necessary. The component's duplicate-bank memory does not qualify that limit.

Three persistent foreign peer graphs accompany each ten-layer owner stage.
The owner's GPU has no EP peer graph in flight. After the owner graph finishes,
its three peer tails drain before the next PP4 owner starts. The four existing
owner graphs keep their dense/HC/GDN/QSA/head operations and target state.
This uses sixteen graph launches per window and no host expert scheduling per
layer. All twelve peer graphs are captured before the window begins.

The first c716 runtime attempt, with a full-forty-layer peer graph alongside
each owner's separate graph, failed at its first T4 window with device wait
timeout code1 after bank proof and graph construction passed. That schedule
could place a waiting future-stage peer ahead of its own producer in a shared
HIP hardware queue. The retained gfx906 queue tests in the November20 head
journal show why stream priority/CU masks are not a sufficient guarantee on
this stack. Stage-local scheduling removes that dependency cycle structurally;
the actual native device gate must establish the result. The five-second
timeout is unchanged. Failure-only records identify rank, ready/done wait,
owner, layer, peer, expected/observed epoch and elapsed clock ticks.

After router and shared-expert work, the owner packs its actual Q8_1 input and
top-k IDs. Captured ordinary D2D copies publish the small packet to the three
peers. PeerAsync is used only at startup, never inside these graph captures.
The owner graph must contain all thirty peer-input memcpy nodes, with matching
source/destination addresses and actual-width extents, before instantiation.

Every rank groups only its experts. Local contributions write directly to
original top-k slots; peers scatter their compact results into those same
uncached owner slots. Completion flags precede the unchanged canonical native
combine. No rank-local FP32 reduction is introduced.

One input packet, peer plan, scratch and compact output per rank are reused
across layers. This is ordered by the global layer chain: the owner cannot
advance to the next layer until every peer has finished reading the packet and
published completion after its scatter. A stage peer graph covers exactly the
current owner's ten layers. Owner and peer plans/scratch are separate. The
same epoch covers all four stages, and cannot advance until all twelve peer
tails have finished. Stage entry/completion requires owner order0,1,2,3 with
no overlapping stage. The root verifier guard covers recursive stage calls and
signals/drains every peer on error. The watchdog uses an atomic publication after setup.
Its drain only signals the coherent cancellation word and queries immutable
stream handles; serving launch/finish alone update the host epoch lifecycle.
Cancellation is terminal. A capacity check after every newly captured full
owner/commit chain includes the final owner's allocations, without per-window
memory queries on warmed graph shapes.

## Admission and device gates

The candidate requires Qwen4 width2048, forty layers, top8 of256, four gfx906
devices, split10/20/30, PW0, no verifier group split, no batch slots, no prompt
borrowing, no adaptive expert replacement and PCIe fraction0. It rejects the
retained paired helper, dense peers and split overlap. All source cache bases,
slots and offsets must remain unchanged before each window.

CPU tests cover EP2/EP4, T1..8, all four owner ranks, empty/skewed ranks, actual
route fixtures and exact canonical reduction. They do not discharge device
qualification. Required native gates include actual T2/T3/T4/T8 transitions,
local T1 transitions, full emitted IDs and committed state, forced rejection,
hot restore, STOP/reset, capacity350000, matched prefill and actual AgentOps.
The initial runtime retains the original grouped kernel inside EP; the faster
local Kquant policy requires a separately measured composition decision.

The initial CPU checkpoint passed 135655 planner/reduction cases covering
9952295 output words, including the retained actual layer32 route fixture
SHA256 `5f0ebc25a393317d2fe08b31b28e52252394487dc26cb98b1336fbc7873c7b4a`.
The exact HIP SDK compiled the new host/gfx906 translation unit and the
affected verifier/generation host translation units. The private checkpoint
receipt SHA256 is
`29a7d7b8a444b47fd08f0aa8523d48242d6c859ed09d387c32c4be3fcb98613c`.
This establishes compilation and ordered-slot closure, not a linked engine
or runtime parity. The Verifier layout changed: a complete dependency-aware
engine build must recompile every consumer of its header.

## EP2 adjacent-pair experiment

`STRATA_Q4_EP_WINDOW=1 STRATA_Q4_EP_RANKS=2` selects a separate transport
experiment. Missing `STRATA_Q4_EP_RANKS` or exact `4` retains EP4; every other
value is refused, and an explicit rank selection requires the enable flag.
Owners 0/1 use devices 0/1 and owners 2/3 use devices 2/3. Device parity selects
the expert shard (`expert_id % 2`). A stage launches only its adjacent partner
(`owner ^ 1`), alongside its existing owner graph. The window has four helper
launches plus four owner launches, still no host scheduling inside a layer.

Each GPU retains its full original ten-layer banks and copies 128 experts from
each of its partner's ten layers. Unrelated stages have no pointers in that
device's shard map. Startup proves every copied byte against the resident
source; capacity checks include the actual typed bank sizes and the same
768 MiB reserve. The owner graph must contain exactly ten input DMA nodes to
its partner and none to the other two devices. The same epoch, stage order,
five-second wait bound, original top-k slots, canonical combine and terminal
cancellation protocol apply. The public verifier/window class layout is
unchanged.

This tests a cost mechanism exposed by the stage-local EP4 engine screens:
the foreign contribution payload is one-half of the total instead of
three-quarters, one input/ready/done exchange replaces three per layer, and
each participating GPU receives a larger expert batch. It sacrifices ideal
four-way weight parallelism. The paired mechanism therefore needs actual
same-ELF T4/T8/adaptive measurements; component speed ratios are insufficient.
It has no throughput or deployment claim before those gates.

The CPU placement test independently checks all 20480 expert bindings across
both rank counts, every physical owner, foreign packed offsets, inactive
devices, empty/skewed routing, and unique original slots. The retained actual
route planner test separately verifies canonical FP32 reduction. These tests
do not replace device bank proofs, changing-window outputs, state/rollback,
hot/reset/STOP, or the 350000-token capacity gate.
