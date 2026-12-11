# Paired EP2 with a replicated dense body

This is a CPU planning contract for a new default-off full-model runtime. It
does not qualify an executable, numerical target, capacity or speed. The base
is `79cce20`; the installed control remains the qualified `e12e899` runtime.

## The dataflow change

Ranks 0/1 permanently own layers 0–19; ranks 2/3 own layers 20–39. Each pair
member executes the complete dense, HC, GDN, shared-expert and router body of
its twenty layers. Whole routed experts are assigned by the fixed rule
`expert_id & 1`. An expert keeps its original format, complete K dimension and
all output rows. There is no GU allgather, narrow quarter-row projection or
per-operator return to a third owner. The next local body consumes the combined
MoE output directly.

The original PP4 canonical sessions remain on their physical devices. QSA
keeps its original owner, KV pools, indexer and commit path. Both members
already have the same QSA input, so the owner sends only the resulting 2048
floats to its peer. PLE stays on its original owner. The boundary after layer
19 must transmit **R8192 + BO2048 + inject4** to both members of the next pair;
the pending FFN write is applied by layer 20 in its original arithmetic order.
Sending R alone is incorrect.

The resulting schedule has 40 MoE exchanges, ten QSA returns, one seed, one
PLE return and one pair handoff: **53 logical phases**. A row-TP variant with
the same replicated body would retain forty additional GU exchanges: 93
phases. The measured 353-phase pair schedule and the slower cooperative
transport are not reused unchanged.

## Two explicitly different reduction contracts

The first control transmits only each rank's owned original route outputs.
Both ranks reconstruct all eight slots, then execute the existing reduction:
slot 0 multiply; slot 1 through 7 in original order with `fmaf`; final shared
addition. The first implementation must establish this exact control before
attributing a gain to a changed arithmetic target.

An independent opt-in target computes a local partial over owned slots in
ascending original-slot order. Its first term uses multiplication, subsequent
terms use `fmaf`, and an empty group is positive zero. The final function adds
rank-0 partial to rank-1 partial, then adds the shared output. These last two
operations are ordinary rounded binary32 additions. The same function must
be selected in canonical prefill, T1 decode and speculative verification.
Changing only the speculative path is not a coherent numerical target.

The exact control sends eight complete route vectors in aggregate; each slot
has exactly one sender. The partial target sends two vectors. Thus its MoE
payload is four times smaller, not eight times smaller. Sending eight padded
slots from each rank would waste the ownership information and double the
control payload.

An independent CPU `fmaf` replay of retained original outputs from three real
T2 frames (layers 0, 10 and 32) matches all 12,288 canonical output words
bit-for-bit. The proposed grouping changes 1,582/1,824/1,815 words out of 4,096
per frame; normalized RMS error is approximately 5.07e-8/6.10e-8/6.55e-8.
These are local arithmetic observations, not token, model-quality or live-task
qualification. Exact evidence is retained in the private reduction oracle
`ca78d9b9a7cb78285b52bb576f05aea16c9deee8bb2319f606ae8546405a6d53`.

## Payload and allocation budget

The executable CPU plan is `bench/qwen4_decode/ep2_body_plan.hpp`. It counts
aggregate remote payload bytes, each sender/receiver edge once. It excludes
protocol flags and local copies and assumes no link bandwidth:

- Exact owned-slot EP2: **2,850,848 bytes per token**, 53 phases.
- Weighted-partial EP2: **884,768 bytes per token**, 53 phases.
- Replicated-body row TP2 reference: **741,408 bytes per token**, 93 phases.

All three include 229,408 broadcast bytes per token and the complete pending
pair handoff. The partial target trades forty GU exchanges for 143,360 more
bytes per token relative to row TP2. A phase count is not a latency result.

The native all-resident owner bank is borrowed. Only the other owner's ten
layers need 128 additional whole experts. Exact original-format payloads are
2,432,696,320 / 2,365,587,456 / 2,843,738,112 / 2,432,696,320 bytes for ranks
0–3. Full foreign HC, shared, router and GDN weights raise additional payloads
to 2,898,703,616 / 2,867,640,320 / 3,309,745,408 / 2,934,749,184 bytes. These
figures exclude alignment, scratch, graphs and state. No canonical prefill
allocation is assumed freed; the head and drafter remain on GPU3. Actual
349K+decode capacity with the required reserve remains a mandatory gate.

Fixed parity splits the three retained frames into 8/8 route entries each.
Their distinct expert-group counts are 7/8, 6/6 and 7/5. This is a small
real-routing discriminator; it does not establish full-corpus balance.
The assignment is fixed independently of those three frames.

## Persistent state and request lifecycle

Each pair has fifteen GDN layers. An owner's complete canonical GDN state is
borrowed directly; the peer holds a full clone for the foreign layers. The
additional clone state is 15,368,192 / 17,563,648 / 15,368,192 / 17,563,648 bytes.
The proposed boundary imports only the foreign clones: 65,863,680 bytes per
request. Export is unnecessary only if the owner borrowed state and both
replicas commit exactly the same accepted path. That is a design obligation,
not an established optimization.

Request start drains all prior ranks before any cache park, restore or reset,
and invalidates the replica generation regardless of token position. Prefill
uses the canonical backend. After prefill and the initial canonical T1 step,
the runtime imports foreign state, then admits the paired graphs. Rejected
draft rows never modify committed canonical state. Every accepted-prefix
commit updates both copies; STOP/EOS drains precede state hash and cache
checkpointing. Import, final drain and any required materialization remain
inside the reported request cost. Split-profile disk SAVE/RESTORE refusal is
preserved.

## Early falsifiers and evidence required

The new source must first prove owned-route coverage, compact/original expert
mapping, identical local body inputs and owner/clone commit equality. A clean
same-ELF OFF/T1 control and the exact-slot paired path must retain actual target
IDs and all canonical owner/GDN state witnesses. Pair graphs launch once per
window; unique phase receive planes, epoch checks and cancellation prevent
unconsumed payload reuse. No hidden helper graph may reintroduce a per-layer
host join or cyclic owner/peer queue.

Before a long campaign, use bounded actual T2/T3 requests and report absolute
noninitial verifier-window latency, request boundary cost, all four resident
banks and actual allocated/free memory. Compare with the current e12 micro
runtime under matched geometry. A result that remains above 15 ms/window or
fails to save material latency cannot be called a solution to the 200 t/s
goal. The partial target additionally needs its own prefill/T1/spec consistency
and quality gates; tiny local floating-point error is insufficient.

The older 7.515 ms MoE profile was SDK-instrumented source64 at T4. It must not
be subtracted from the native e12 T3 window as a measured ceiling. No component
roof, phase count, old free-memory sample or conditional arithmetic model is
a substitute for this candidate's complete runtime measurement.
