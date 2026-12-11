# Qwen4 selective TP with local cached consumers

Default-off full-runtime dataflow candidate: `STRATA_Q4_TP_SELECTIVE=1` plus
`STRATA_Q4_TP_LOCAL_CACHE=1`. All forty layers retain their exact Q8 row
partitions and canonical owner histories. State, HC, attention, recurrence and
output projections remain on their PP4 owners; this is not full-model TP.

## Measured reason for the experiment

The original selective TP native screens were exact but negative. Warm T4
request latency increased from1567.6 to1686.6ms; T8 increased from2412.5 to2448.4ms.
The implementation used uncached buffers for both peer Q8 inputs and all owner
QKV/history/logits consumers. Thus the local operators after TP repeatedly read
uncached storage. An uncached PCIe transport buffer need not be the downstream
compute buffer. No win from changing that dataflow is assumed.

## Dataflow and ownership

The new mode preserves the verifier's original cached output arenas and their
full-history strides. Peer writes still go into private uncached mirrors for
PCIe visibility. After the existing epoch join, the owner copies the three
foreign row quarters into its original cached arena. Its own cached quarter is
never overwritten. The copy is a32-bit word copy, without arithmetic or regrouping.
Each peer also copies its received Q8 input into a private cached buffer before
running the unchanged exact Q8 row kernel. This adds at most36KiB per peer/stage
at capacity8; owner mirrors were already allocated by the original TP path.

All persistent addresses are range-checked and mapped by byte offset. The
original graph memcpy inventory, byte-proved weight copies, cancellation,
watchdog/drain and768MiB reserve remain enforced. T1 uses the ordinary target
path. No graph, source, weight or state identity is shared with a different ELF.

## Acceptance

The explicit `qwen4-dflash2-selective-tp-cached-kernel-v1` policy compares the
selected Q8 runtime with exactly the two controls above on the same rebuilt ELF.
Other distributed schedules and tree mode are excluded. The bounded first
screen uses real AgentOps indices2/18, fixed T4/T8, exact output IDs and work
against both the same-ELF off arm and the historical target. Record cold and
warm absolute verifier-window latency separately. A losing screen parks the
candidate; a useful screen must continue through actual T1 state, STOP/reset,
hot append/remount,350K capacity, full native and live AgentOps qualification
before any production use. CPU build and policy checks are not device evidence.

## Independent Q8 row-dispatch discriminator

Source inspection found that the original peer row helper always launches the
older R1/global kernel, while selected full Qwen4 front/head shapes use R2/LDS
at T4/T8. The earlier TP comparisons therefore changed both distribution and
kernel geometry. An additional strict `STRATA_Q4_TP_Q8_SHAPE=1` control, requiring
selective TP, local cache and selected Q8 policy, chooses the existing exact row
variant from the original full-matrix shape. It leaves R1/global available as a
same-ELF arm. It does not claim that a full-matrix timing win transfers to a
quarter matrix. The explicit `qwen4-dflash2-selective-tp-cached-q8-shape-kernel-v1`
profile admits only all three controls. A bounded three-arm T4 discriminator
will compare selected local execution, cached TP with R1/global, and cached TP
with the original full-shape policy. Output IDs/work and historical target
checks remain mandatory, followed by wider/state gates only if justified.
