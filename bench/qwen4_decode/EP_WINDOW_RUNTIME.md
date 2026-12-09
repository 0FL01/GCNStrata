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

Four persistent peer graphs cover the foreign phases of the full forty-layer
window, one graph per physical GPU. The four existing PP4 owner graphs keep
their dense/HC/GDN/QSA/head operations and target state. The host launches the
peer graphs once, then follows the existing four-stage owner schedule: eight
graph launches per window, no host expert scheduling per layer. This differs
from the isolated component's four total launches and must be measured.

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
published completion after its scatter. A peer graph skips its own ten layers;
it waits on the next foreign-layer flag while its ordinary owner graph runs.
Owner and peer plans/scratch are separate. Epochs cannot advance until all four
peer tails finish. The root verifier guard covers recursive stage calls and
signals/drains every peer on error; intermediate owners never wait for future
peer phases on the host. The watchdog uses an atomic publication after setup.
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
