# Full40 head-sharded EP4 runtime

This additive runtime is a distinct numerical target:
`qwen4-head-ep4-gdn4-qsa2-phase-experts-original-dense-head-v1`.
`STRATA_QWEN4_HEAD_EP4_RUNTIME` is off by default. The standalone executable
`qwen4_head_ep4_runtime_probe` does not select or modify a production profile.
Its first source revision passed coherent compilation; its own full-model
hardware gates remain outstanding. The qualified component receipts for
the original-weight complete layer and QSA2 retain their original scopes.

## Ownership and arithmetic

Every physical rank owns 64 whole experts in every layer: global ID modulo4
selects the rank, integer division by4 selects its bank slot. Layers8–31 replace
their original Q4_K/Q5_K device payload with the qualified midpoint W4 bank;
the same bank uses per16 activation scales for verifier/decode and per32 scales
for prompt execution. The unused original expert device payload is absent.
Other layers retain their original native expert formats. Expert outputs are
weighted in original top8 slot order within each owner and reduced by the fixed
FP32 tree `((p0+p1)+(p2+p3))`. Shared is added once after that reduction.

GDN uses four disjoint head/state producers with the modulo-preserving value
head mapping. QSA uses two producers, ranks1 and2, each owning Q8/KV1 and its
original local Q8_0 front/output projection bytes. Each QSA producer retains a
full indexer. HC, router and shared remain replicated with the original weights.
All original dense Q8_0 matrices and the original vocabulary head are retained;
the dense W4 experimental profile is not part of this identity.

Each layer has exactly two logical exchanges: mixer output, then routed expert
output. All four ranks signal/acquire every exchange, including the two inactive
QSA producers. All40 layers are captured in one graph per rank. The original
embedding table is one portable coherent mapped host allocation with four
device aliases. Every rank gathers identical rows. One host PLE table gathers
the n-gram rows; those rows are uploaded to each rank, which executes the same
original BF16 PLE before layer1. Replicated entry/PLE computation avoids adding
full8192-wide residual transport to the80-phase body schedule.

The original output HC mixer and original quantized vocabulary head run on
rank3. Verifier mode returns every row, prompt mode returns its last row. Five
original DFlash2 target taps are retained on rank3 at the declared block-input
boundaries, available to a caller only for the accepted prefix.

## Transaction lifetime

Each GDN layer owns separate producer scratch until global acceptance. Each
active QSA layer owns separate scratch/control/ticket, canonical KV/indexer
state and a monotone state-authoritative transaction serial. The common HC,
shared, routed-expert and transport scratch may be reused between layers only
after their consumer completes. PLE advances a private working history and
retains its normalized rows; canonical PLE history changes only at commit.

The full graph records all40 mixer/route/finite/protocol verdicts before its
shared buffers are reused. After the80 exchanges and original head complete,
the host admits every verdict on all four ranks before launching any canonical
commit. The separate captured commit graph applies the common accepted prefix
to every GDN, QSA and PLE state. Invalid producer output blocks the whole commit.
A fatal device/stream error poisons the runtime; no recovery claim is made for
partially failed device execution. A normal rejection with keep0 consumes all
QSA tickets and preserves the accepted logical state.

Every graph replay advances its transport epoch. Healthy RESET keeps captured
graphs and their monotone exchange epochs, resets logical state and increments
QSA/runtime generations. A poisoned or cancelled runtime first drains all four
streams. `abort()` consumes outstanding QSA tickets with keep0, restores the
accepted logical frontier, and destroys its dependent graphs/transport before
reuse. It refuses recovery after any failed canonical commit submission.
Destruction
globally drains all peer senders before freeing any peer-visible memory. If a
common join cannot be proved, the allocations remain until process exit.

## Explicit memory budget

`--plan` reads only model/native-pack metadata and executes no GPU operation.
It reports each rank's immutable weights, canonical state, per-layer pending
arenas, common workspace and maximum resident transport arena bytes. It also
reports the single host embedding allocation. The largest supported explicit
shape is350000 cells with512 prompt rows.

The first implementation intentionally retains full per-layer GDN and QSA
producer scratch. This is admitted only when each actual device has enough
free memory for that exact plan plus a768MiB reserve. BLAS workspace is included
explicitly; library/graph allocations consume the reserve and are checked after
shape warmup/capture. Each check emits the actual free/total device bytes and
required reserve on every rank. These checkpoint observations are not a sampled
peak-memory measurement; planned bytes remain a separate static inventory.
At most eight verifier widths and one prompt width are cached. A new prompt
width destroys the previous prompt graph after a common join.

## Functional gate and remaining qualifications

`--check` uses pinned real token IDs and tests all40 original-head logits against
the same runtime's sequential T1 arithmetic, canonical accepted prefixes for
T1/T2/T3/T8, discriminating keep0 A/B/A replay, an actually submitted graph's
cancellation/accepted-prefix recovery, a retained rank2/layer35 producer-verdict
failure that must preserve the complete accepted prefix after abort, and
deterministic RESET replay of a full prompt chunk. The fault hook requires an
explicit diagnostic option, is off by default, and changes only a retained
verdict after its producer; the original QSA ticket/control remains valid for
keep0 recovery. Normal runtime graphs omit the injection entirely. The probe
reports complete graph and host intervals separately. This initial
probe does not fill350K, run AgentOps, implement native SAVE/LOAD, or constitute
an HTTP frontend. Those are further full-runtime acceptance gates, along with
complete-layer matched cost, before promotion.

No speedup follows from graph phase counts or component correctness. Hardware
performance, actual maximum-rank memory, quality and supported context must be
measured on this new identity.

## R14 functional hardware closure

The frozen `a35dcd4` executable passed the complete forty-layer functional probe
on all four gfx906 devices in R14 job070. All 18 narrow accepted-prefix cases
(T1/T2/T3/T8, every keep from zero through T) matched its own sequential T1
full original-head logits and canonical GDN/QSA/PLE state. Distinct A/B/A,
in-flight cancellation followed by accepted-prefix recovery, a rejected
rank2/layer35 producer before any canonical commit, and two T512 reset/replay
passes also passed. The worker exited zero with clean KFD ownership before
and after execution. The probe used 350000-capacity allocations; it did not
fill a 350000-token context.

All 165 owned weight allocations were read back in full. The 160 rank/layer
expert banks contain exactly 10240 unique experts, with no duplicate original
PP4 expert device banks. Nineteen memory checkpoints per rank retained at least
3,179,282,432 free bytes on the most occupied rank, above the 768 MiB reserve.
This is an observed allocation checkpoint result, not continuous peak sampling.

The diagnostic body averages were approximately 20.30 ms (T1), 26.01 ms (T2),
30.42 ms (T3), and 48.01 ms (T8); T512 was about 1.698 s. These measurements
include the full producer/exchange/consumer body and original head, while
canonical commit is performed separately. They do not establish a performance
improvement, and the T2/T3 costs require further phase measurement and revision
before broad qualification. First-width host timings include graph construction.
The paired selected-layer cost discriminator remains separate. No AgentOps,
native/HTTP session, filled-capacity, or production qualification is inherited
from this functional pass.

The compact receipt is
`bench/qwen4_decode/receipts/20261210-head-ep4-full40-r14-functional.json`; it pins
the raw log, worker result, complete receipt and independent source reviews.
The common-device code provenance names the historical phase96d artifact;
the actual R14 selected baseline is explicitly the restored e12 artifact.
