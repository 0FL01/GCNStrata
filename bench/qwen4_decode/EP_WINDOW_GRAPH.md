# Device-coordinated routed expert window

`qwen4_decode_ep_window_graph` replays forty sequential MoE phases from one
actual AgentOps verifier window. It requires a separate captured activation,
route, route coefficient, shared output and expected result for every layer.
All 10240 expert blobs retain their original native quantized bytes. This is a
routed-operator chain, not a full verifier or a model throughput benchmark.
Router, shared-expert computation, dense projections, HC, attention, head and
commit work are deliberately omitted and are named in the output receipt.

The earlier `ep_probe` launched each layer's peer transfers and graphs through
host APIs; all measured arms lost to local execution. The new mechanism builds
and uploads one whole-window graph per GPU. The host launches four graphs per
window and issues no per-layer scheduling calls. Device flags order input
broadcast, useful expert work on each rank, original-slot return, canonical
reduction and the next layer. Every buffer and expert bank stays resident.

## Placement and transport controls

The reference places ten whole expert banks on each original PP4 owner. EP2
stripes each adjacent twenty-layer region across its two GPUs; `ep2pp4` retains
the original dense-layer owner, while `ep2pp2` uses one coordinator per pair.
EP4 stripes every layer across all four devices, retaining the original PP4
coordinator. Different coordinators change neither original top-k slots nor
the canonical sum order. No dense, KV or GDN state is relocated by this tool.

Two implementable device-only return mechanisms are compared independently:

- `scatter`: each rank writes only its computed contributions directly to the
  owner's uncached original slots, then publishes completion.
- `dma`: each rank returns a fixed worst-case buffer containing its device-built
  plan and compact outputs through a captured DMA node. The owner scatters only
  the valid entries. Transfer size cannot silently use a CPU-known route count;
  all counts stay on the device. The receipt reports useful and transferred
  bytes separately, so this padding cost remains visible.

Input and result DMA use ordinary `cudaMemcpyAsync(...DeviceToDevice)` on the
source GPU's stream. The verified HIP7.14 path records graph memcpy nodes;
`cudaMemcpyPeerAsync` is forbidden inside these captures because it previously
bypassed capture. Every graph's actual memcpy-node inventory must equal the
expected number before launch. Flags live in uncached device memory; a mapped
coherent host block supplies epoch, cancellation and sticky error state.
Waits are bounded, and all graphs exist before any window starts.

## Correctness and measurement

Every layer must match the actual runtime capture bitwise. Candidate per-expert
contributions must additionally match the local reference in all original
slots. The benchmark validates per-rank route coverage, token associations,
input immutability and allocation canaries before and after paired ABBA timing.
An obligatory second actual window changes activations and outputs in all forty
layers. Both chains upload this window into their existing buffers, verify it,
then restore and verify the first window without recreating any graph, bank or
flag. This catches stale payload across epochs; repeating one unchanged input
alone would not. Every repeated window uses a new epoch. GPU0's final device
flag joins the last coordinator, and peer graph tails complete before the host
changes the epoch.

The warm timing scope includes quantization, route grouping, all inter-GPU input
and result transport, flags, grouped kernels and canonical combination across
all forty layers. It excludes loading, graph construction and validation.
Reference and candidate are resident simultaneously during ABBA timing. Each
allocation preserves a 768MiB device reserve. Expert bank byte counts and the
communication payload are reported by physical GPU/whole window.

These allocations do not prove that a future engine placement preserves
context350000. EP2 with PP2 additionally needs a placement decision for dense,
HC and attention state; it cannot assume twice the original owner state fits.
EP2 with PP4 and EP4 keep those owners fixed in this component experiment.
Any integration still requires full-engine capacity, state/STOP/rollback,
actual AgentOps and clean timing qualification.

## Invocation

The initial campaign captures come from the earlier AgentOps P0 binary at fixed
MTP widths, with no drafter for T1. They are not selected-DFlash routing captures.
The index records that drafter, speculative width, source and exact config.
If the architecture wins, selected-DFlash actual routes are the next integration
gate before drawing conclusions about its observed adaptive-window workload.

Each capture list contains exactly forty absolute paths, one actual layer each,
with matching width, window, position and token rows. The two lists have the
same width and capture-time combine flags, but different positions, activations
and results. They are created from a hash-checked all-layer capture receipt,
never by repeating layer0 or32.

```
qwen4_decode_ep_window_graph MODEL FIRST_LIST SECOND_LIST ep2pp4 dma 30
qwen4_decode_ep_window_graph MODEL FIRST_LIST SECOND_LIST ep4 scatter 30
```

`run_ep_window.py index` binds both complete windows to the successful native
capture receipt and checks every file hash, request marker, layer and token row.
Its model reports the rank load, useful versus padded return bytes, and device
wait/signal count. The generated captures in `test_ep_window.py` test admission
failures only; they are not benchmark inputs or performance evidence.

The campaign owner runs `run_ep_window.py run` under the installed lease. The
wrapper requires inherited exclusive descriptors8/9, checks installed lock
inodes, uses the lease's container name and validates exact cleanup ownership.
Its plan names the current campaign base and selected source/ELF/config identity;
the working directory, lease script hash and selected release binding must match.
Release paths and compose pins come from the campaign owner's fresh binding,
whose complete hash is retained and checked throughout the matrix.
The installed KFD sysfs process observer must be empty before each launch.
After exact-owned cleanup, it waits at most45s for KFD to drain and refuses any
next arm if holders remain. It never terminates a foreign process.
It pins the benchmark ELF, actual captures and runtime image. A separate
`pin-target` command hashes the current full target once before clean device
measurements; later matrix arms check the same lease name/plan/binding and the
regular non-symlink target's device, inode, size, mtime and ctime.
That fresh hash is not asserted to be a historical upstream hash. The native
process receives only read-only binds and exits after its bounded matrix arm.

Both native and Python receipts require the actual A→B→A epoch transition,
all original contribution slots, ABBA order and the 768MiB component reserve.
Context350000 remains explicitly unqualified by this isolated component.
A source or compile pass alone is not a device result.

## First measured component and DFlash bridge

The first actual T4 device matrix used native source
`2b4765cfb4d04efb0b830efd7c11e234dc8d0852`, ELF SHA256
`7721827a2962db3413b3398bb7e9ef308e766e8bba8f1c1908365945e990310e`,
and the bounded P0 MTP captures described above. All six placement/transport
arms passed the actual full-output, contribution, A-to-B-to-A and guard checks.
The EP4 compact-scatter chain took 8.372795ms versus its paired local-reference
14.865629ms, a 1.775468x component ratio. Wall medians were 8.446930ms versus
15.071591ms. EP4 DMA took 12.062872ms; its fixed return payload was 30.205MiB
against 7.320MiB of useful contributions. EP2/PP4 scatter took 10.531314ms;
changing only its coordinators to PP2 took 10.453515ms. These measurements favor
EP4 compact return while retaining PP4 dense, attention and KV owners.

This is a routed-chain result, not a whole-verifier or decode-throughput gain.
The next bridge captures two complete actual windows from the adaptive DFlash
profile, with the drafter still using B8 and `STRATA_DFLASH2_T=0`. Capture filters
observe widths without forcing them. All native widths 1..8, including T3/T5/T6/T7,
are admitted; the benchmark C++ already supports them. The initial DFlash bridge
compares only EP4 scatter with its paired local reference at actual T4 and T3.
Full-engine state, capacity and AgentOps qualification remain separate gates.
