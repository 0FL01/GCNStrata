# Persistent signed-byte Q6 down discriminator

Status: **CPU qualified; HIP/ISA/device parity/performance pending**. This is
a second, separate explicit benchmark target. The compressed-plane source in
commit `23407feedfa9318500f630fa09e589f4d62241a2` is frozen and pinned by the
new generator. No runtime path, serving control, canonical weight or decode
implementation changes.

## Mechanism

The [compressed-plane probe](NATIVE_Q6_PLANAR.md) asks whether aligned native
code loads help. This variant removes the original Q6 `ql/qh` bit unpack and
packed subtract from the repeated kernel altogether. It losslessly decodes
each original Q6 code into one signed byte at layer upload, preserving scales
and half `d` bits. The device loader writes the same native signed code words
to the same LDS addresses and calls the untouched native dot/fold routine.
There is no requantization, no rescaling and no FP16 weight matrix.

Each K512 row stores 512 signed codes, 32 native scale bytes and four native
`d` bytes. The code-plane row stride is 528 bytes, preserving the 16-byte pad
choice of the compressed experiment. The auxiliary is **282 MiB per layer**,
64 MiB more than compressed planes. Eight Q6 down layers require 2256 MiB
(2.203125 GiB) on their current owner, while all original experts remain
resident. This is a capacity calculation. The old warm cache0 free-memory
sample does not establish current R2 350K/cache4 peak admission.

For one native 256-value block the original loader has 192 unique code bytes
but requests 256 code bytes: the high-plane words are read by two lane groups.
The signed-byte consumer requests 256 unique code bytes once. Thus unique code
payload rises by 33.3%, while the source-requested code-byte count remains the
same. Including duplicate `d` reads and native scales, both source loaders
request 560 bytes per K512 row. These counts do not measure cache hits,
transactions, coalescing or achieved bandwidth.

The expected discriminator is reduced integer/addressing instructions at the
cost of a larger unique memory footprint. The actual compiler may trade
instruction savings for register pressure or load behavior. Only the compiled
ISA and measured consumer/full-chain timings can decide. R16 repeated Q4 GU
expansion is a different mechanism: it paid expansion on every chain and
increased the requested consumer stream. Its rejection does not answer this
persistent Q6 down experiment.

## Source and numerical closure

`prepare_native_q6_bytes_headers.py` verifies the native MMQ dependency pins
and the frozen compressed probe's host/device source pins before generating
its bundle. It changes only the Q6 loader's source reads; configuration, LDS
destinations, process-tile loops, dot helpers, FP32 reduction and writeback
remain the original bytes. The independent stock bucket object is shared
with the compressed benchmark and never sees the candidate include directory.

The packer and unpacker roundtrip every native byte, including high bits and
metadata. The unpacker rejects any signed code outside -32 through 31 before
writing its destination. On the separately pinned actual native Q6 samples:

- 256 blocks and 65,536 per-element values matched the independent literal
  GGML scalar dequantizer, with a separate direct signed-byte parser.
- 448 original/candidate loader cases matched 2,011,520 LDS words across all
  seven actual J widths, both K blocks and boundary rows.
- 288 negative cases rejected shortened/overlapping buffers, altered
  codes/scales, invalid signed values and invalid tile coordinates.
- A changed frozen guarded-host source is rejected by the generator.

The independent scalar source is pinned to
[GGML 3cf03257](https://github.com/ggml-org/llama.cpp/blob/3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-quants.c).
These CPU results establish representation and source mapping. They do not
establish actual HIP numerical parity or performance.

The actual generated host adapter is also compiled and executed with mock
CUDA/MMQ. Its controls test the complete native byte extents, auxiliary
readback, all allocation canaries and the unchanged gathered fullword oracle.
Fault cases must reject auxiliary mutation, guard damage, an isolated GU
error, an omitted down write and competing controls. A separate consumer
negative changes hidden Q8 input while the mock output remains equal, proving
the new intermediate-input check is not inferred from output equality.

## Measurement scopes

Build the explicit target `qwen4_mmq_native_bytes_probe`. Its interface is:

```sh
STRATA_MMQ_KQ=1 STRATA_MMQ_QWEN4_RESIDENT=1 STRATA_MMQ_QWEN4_COMPACT=0 \
  ./qwen4_mmq_native_bytes_probe fixture.meta capture.bin 12 0 control
STRATA_MMQ_KQ=1 STRATA_MMQ_QWEN4_RESIDENT=1 STRATA_MMQ_QWEN4_COMPACT=0 \
  ./qwen4_mmq_native_bytes_probe fixture.meta capture.bin 12 0 bytes
```

The existing owned hardware lease and source/ELF/input binding are required.
These commands describe the executable interface, not a standalone operational
workflow.

Both arms allocate and upload the same auxiliary. The control runs the original
bucket GU/down. The candidate retains GU and changes only Q6 down weight reads.
Separate receipts report three scopes:

1. **Initialization:** CPU lossless conversion, host/device allocation, H2D
   upload and total initialization wall time. Conversion happens once per
   layer lifetime. It is not assigned a zero cost.
2. **Full chain:** clean event timings for quantize-scatter, original GU,
   SwiGLU, hidden quantization and down. There are no per-chain repack launches.
3. **Down consumer:** a second, separate event bracket using the already
   validated hidden Q8 input. It contains down dispatch/product only. The
   entire hidden Q8 payload is copied before and after these samples and
   compared byte-for-byte. A fresh poisoned down-output replay and all normal
   input/canary checks follow. Consumer timings are never added to full-chain
   timings.

Primary full-chain samples finish before the consumer probe starts. Readback,
hashes, poisoning and numerical comparisons are outside all event brackets.
All GU/down words and all original inputs plus auxiliary bytes remain strict.
The top-level `exact` requires the consumer output and intermediate-input
checks as well as the original full-chain oracle.

The eventual device packet should run actual numerical prefixes 1/33/257,
then a bounded same-ELF control/bytes/bytes/control full-capture sequence,
bracketed by the independently qualified bucket executable. Verify actual J
distribution, launch/CTA counts and nonzero byte-consumer down launches. Inspect
every Q6 specialization in the compiled ISA/resource report. The candidate
must demonstrate that native unpack instructions disappeared; a requested
arm name is not dispatch proof.

Report the startup penalty and sustained savings separately. For a cold model
reload, any break-even estimate must charge the additional measured auxiliary
initialization and label how many reused chains amortize it. A layer microbench
is not a native PP result. Current ALL does not yet supply an isolated Q6 down
GPU phase duration, so no numerical E2E gain forecast is attached. A positive
component result still requires current peak-memory admission, full native
state/STOP/reuse, matching workloads and the existing release qualification.
