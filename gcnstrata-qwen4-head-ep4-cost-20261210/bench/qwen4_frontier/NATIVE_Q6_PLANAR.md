# Native compressed Q6 down planes

Status: **CPU qualified, HIP build/device parity/performance pending**. This is
an explicit `EXCLUDE_FROM_ALL` benchmark, with no production call site. It uses
actual Qwen4 Q5_K GU/Q6_K down geometry. Q5 layout support is only a CPU
representation proof; its device consumer is outside this experiment.

## Why this experiment follows R16

The actual R16b full-chain experiment rejected both Q4 GU alternatives. Global
expansion took 18.807440 ms versus 15.438400 ms for its stock control and
13.939039 ms for the current bucket bracket. The LDS alternative took
16.644321 ms versus 15.445041 ms stock and the same bucket bracket. Those are
component times, not native PP. All 19 processes passed their numerical and
integrity checks; the bucket bracket drifted by only -0.00228%.

The negative result does not isolate one cause. Global J64 removed the original
spills but still lost. Its actual routing implies 1,221,591,040 additional
source-counted code bytes per full chain: expansion read/write plus the larger
consumer stream. That is a logical access calculation, not measured HBM
transactions. The LDS arm also lost without global staging. It retained a
different cooperative loader and resource schedule, so its aggregate timing
does not prove that any one instruction family was the cause.

This experiment avoids repeated expansion and keeps Q6 codes compressed.
Native blocks stay resident for the canonical path. A second, persistent
representation separates native `ql`, `qh`, scales and `d` without changing
their bits. Each expert has 2048 rows, two 256-value blocks per row. Its plane
row strides are 272, 128, 32 and 4 bytes. The low-code stride includes 16 zero
padding bytes. The auxiliary costs 892,928 bytes per expert, **218 MiB per
layer**, or 1744 MiB for the eight Q6 layers on the current last owner.

The falsifiable mechanism is alignment/addressing cost. Native Q6 blocks are
210 bytes; the second block of each K512 row is only two-byte aligned. The
original loader uses `get_int_b2`; the planes permit aligned `get_int_b4`.
The compiler may already combine loads or offset a reduction with register
cost. Therefore the source transformation alone does not establish an ISA or
performance improvement. The 16-byte pad also has no presumed cache benefit.

The original loader requests 280 bytes per block per row: 128 low-code bytes,
128 high-code bytes including duplicate reads, 16 scale bytes and four copies
of the two-byte `d`. There are 210 unique native payload bytes. The compressed
candidate retains those source-requested counts; it changes alignment, not
the logical amount read. Cache lines and physical memory traffic require
measurement.

## Numerical contract and independent evidence

The primary layout donor is
[mx-llama.cpp q8_repack at 557a6068](https://github.com/mxxm-t/mx-llama.cpp/tree/557a6068f4c5c8fb0ba9982d2a912eeeb2dcaa08/ggml/src/ggml-cuda/q8_repack).
Its per-32-code permutation and float accumulation are not transplanted.
Native Q6 combines scaled integer subdots before multiplying by an activation
scale; the donor forms separate float terms. These are not bitwise equivalent.

One legal counterexample uses half `d=0x1800` (0.001953125), float activation
scale 0.03724699839949608, scales 127 and -127, and 16-value integer dots 7874
and 7873. Native integer combination gives 127 and a resulting float
0.00923900119960308. Separate float terms give 0.00923919677734375; a
contracted variant also differs. The dots can be formed from legal signed Q6
codes and Q8 values. Algebraic equality is insufficient for this engine's
numeric contract.

`prepare_native_planar_headers.py` pins the complete native MMQ dependency
cycle and changes only Q6 loader source addresses and aligned reads. It leaves
the original bit unpack, LDS destinations, configuration, process-tile loops,
vector-dot helpers, FP32 fold and writeback untouched. The ordinary bucket
object compiles separately without the candidate include directory, so the
control cannot accidentally pick up the modified loader.

The actual bounded weight packet contains 256 Q5_K blocks and 256 Q6_K blocks,
from eight expert IDs and four row locations per format, with eight blocks per
read. Its 98,816 payload bytes have independently checked leaf pins. Public
tests and receipts contain no operational paths or input token IDs.

The CPU gate executes literal scalar dequant functions from the separately
pinned [GGML source at 3cf03257](https://github.com/ggml-org/llama.cpp/blob/3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-quants.c),
then compares an independent per-element parser of the planes. It also executes
the literal original and generated loader functions through a CPU shim with
the checked native gfx906 config, and compares every LDS word to independently
decoded values. Actual results:

- 512 native blocks and 131,072 scalar values matched.
- 448 loader cases covered J8/16/24/32/40/48/64, both K blocks and boundary
  rows; 2,011,520 LDS words matched, including untouched padding.
- 416 per-sample negative checks rejected shortened/overlapping buffers,
  wrong format, altered code/scales and invalid tile coordinates.
- Altered sample bytes and altered numerical-source dependencies were refused.

These checks establish representation and source mapping. The CPU scalar
oracle deliberately disables contraction; it is not a HIP accumulation oracle.
Actual activation/routing fullword comparison and compiled device evidence
remain mandatory.

The new host adapter includes the existing guarded reader, original gathered
oracle and canonical output mapping. CPU execution of the actual adapter with
mock CUDA/MMQ passed both arms and rejected mutated auxiliary bytes, a damaged
auxiliary canary, an isolated GU error, an omitted down write and competing
controls. Those mock tests establish control flow only.

## Benchmark and cost scope

The target is `qwen4_mmq_native_planar_probe`. Both arms allocate and upload the
same 218 MiB auxiliary to equalize memory pressure. The control uses the
unchanged bucket GU/down. The candidate uses the same bucket GU, SwiGLU and
hidden quantization, then the same bucket mapping with the Q6 plane loader.
Only the candidate reads planes in its product path.

The auxiliary is converted once from the retained canonical bytes and freed
with the owning benchmark device allocations. The receipt reports conversion,
allocation, upload and total initialization wall time. It also reports an
explicitly labelled first-use serial estimate; it does not conceal startup
cost inside an amortized number. Clean event timings cover the complete
quantize-scatter → GU → SwiGLU → hidden-quantize → down chain. There are no
per-chain repack launches. Readback, full-byte immutable-input comparison,
output poisoning and canary checks occur outside event brackets.

The command contract is:

```sh
STRATA_MMQ_KQ=1 STRATA_MMQ_QWEN4_RESIDENT=1 STRATA_MMQ_QWEN4_COMPACT=0 \
  ./qwen4_mmq_native_planar_probe fixture.meta capture.bin 12 0 control
STRATA_MMQ_KQ=1 STRATA_MMQ_QWEN4_RESIDENT=1 STRATA_MMQ_QWEN4_COMPACT=0 \
  ./qwen4_mmq_native_planar_probe fixture.meta capture.bin 12 0 planar
```

Those examples are a component interface, not authorization to bypass the
existing hardware lease. The eventual packet must pin actual source, ELF,
metadata, capture and resolved controls; run numerical prefixes 1/33/257 before
the full capture; alternate control/planar/planar/control; and bracket with
the already qualified bucket ELF. Dispatch receipts must show the same I/J
choices, launches and CTAs, and nonzero planar down launches only in the
candidate. Every GU/down word, poison check, outer canary, Q8 guard and complete
input payload must pass. Both initialization and sustained chain cost must be
reported.

Before the device run, inspect all instantiated Q6 kernels, not just J64.
Record actual code-object identities, memory-load instruction changes, VGPR,
SGPR, private/spill bytes and LDS. The unchanged original bucket object must
remain an independent control. A source-level aligned load is not sufficient
evidence to pass this gate.

## Current ceiling and next discriminator

Current R12 ALL clean native medians are 2479.61 PP at 32K and 2787.09 PP at
64K. Its diagnostic 64K host path has 23.475 s wall and 18.542 s last-owner
service. Removing fill/callback/gaps alone cannot reach 4000 PP under that
decomposition; the service cost must fall as well. The host trace does not
provide isolated Q6 down GPU time, so this experiment has **no numerical E2E
gain forecast**. The old routed-MMQ phase share is not substituted for the
current one.

The current 64K trace submits 2,705,920 Q6 down CTAs in 791 launches; issued
tile work is 1.1484 times useful work. Useful Q6 down work is 8.796 trillion
integer operations. At the separately measured single-GPU SDOT4 probe rate
37.6 TOP/s, useful/issued arithmetic alone would take approximately
234/269 ms. These are conditional ideal arithmetic times, not achievable
GEMM times, not measured phases, and not a model roofline. They exclude the
observed addressing/unpack/metadata/LDS/launch/activation costs.

The eight Q6 down layers account for 1/15 of whole-model routed-MoE useful
arithmetic, or 8/30 of last-owner routed arithmetic. Their fraction of elapsed
service is unknown. Measure it before translating a component gain to PP.

If alignment alone is insufficient, persistent **signed-byte Q6 down codes**
are a distinct next mechanism. They remove unpack/subtract while preserving
the exact native LDS values, scales and fold. Unique code bytes rise from
192 to 256 per block, but source-requested code bytes remain 256 because the
native loader duplicates the high-plane reads. This differs from repeated Q4
GU expansion in R16. A minimal unpadded byte-code layout costs 274 MiB/layer;
a dealiased 528-byte code row would cost 282 MiB/layer. Conversion/upload must
still be paid and amortization reported. Admission requires current R2 peak
allocation evidence with 350K/cache4; the older warm cache0 free-memory sample
does not prove that budget.
