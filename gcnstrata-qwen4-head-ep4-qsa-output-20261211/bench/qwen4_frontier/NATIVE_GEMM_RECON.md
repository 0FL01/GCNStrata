# Qwen4 native GEMM reconnaissance

Source inspected: GCNStrata `2a8a0972c1e86223309b088d11ec6aef7b48ec1f`.
This document records mechanisms and a reproducible **MICRO** probe; it does
not itself qualify a binary or claim an end-to-end gain.
Round03 below adds measured evidence for the resident component patch
`4a03077011ecc187817a4dcda5666e51701c4007`; later compact and runtime full-sort
policies require their own measurements.

## Actual path and candidate boundary

The retained build compiles `STRATA_PREFILL_MMQ=1`; the production environment
enables K-quants with `STRATA_MMQ_KQ=1`. All three routed pairs
Q4_K/Q5_K, IQ4_XS/Q5_K, Q5_K/Q6_K enter the pinned GGML MMQ products.
There are 16 experts per launch. The host groups in expert-ID order and chooses
each launch's width against its largest expert, not its average row count.
The native bytes are gathered from the resident cache into contiguous GU/down
buffers on every group, even when every expert is already resident.

The existing direct/ring path only admits the historical FF640 B3 and opt-in
IQ3_XXS subset. Enabling those switches does not admit Qwen4 FF512 K-quants.
The exact full-group sorting guard requires identical I, K and SRAM layouts
for every selectable J. The pinned Q4_K, Q5_K and IQ4_XS configurations vary I
between 64 and 128, so that conservative guard does not admit these pairs.

The new resident prototype uses a separate default-off switch:
`STRATA_MMQ_QWEN4_RESIDENT=1`. It admits the actual three quant pairs, GU
1024x2048 and down 2048x512, the literal native blob offsets, and gfx906
wave64 configurations with 256-element K tiles. Neither matrix requires a
K over-read, cache-slot guard, shadow copy or cache layout change. The kernel
calls the same pinned `mul_mat_q_process_tile<T,J,false,false>` and chooses J
with the same first-minimum loop. Group ordering remains unchanged. This
isolates resident reads from tile-policy and sorting experiments.

The existing `STRATA_MMQ_DIRECT_LOG=1` counters report eligible/direct experts
and bytes; the new admission line records the number of admitted layers.
Source admission alone is insufficient: qualification must confirm nonzero
runtime counters and exact output/state behavior.

## Probe

Capture a normal prefill with `STRATA_DUMP_MOE_INPUT=/path/layer0.bin` and
`STRATA_DUMP_MOE_LAYER=0`. The existing capture records T/N/K as three int64s,
then the real FP32 routed input and all T*K expert IDs. Use separate engine
processes for layers 0, 8 and 32 to cover the three pairs in these weights.
The capture is diagnostic and excluded from clean E2E timing.

Build the explicit CMake target `qwen4_mmq_probe`. It links the retained MMQ
library and applies the same optional sqrtf compatibility wrapper as strata.

```sh
python3 bench/qwen4_frontier/prepare_mmq_probe.py /path/trunk40.gguf
python3 bench/qwen4_frontier/prepare_mmq_probe.py /path/trunk40.gguf --layer 0 --output /path/layer0.meta
STRATA_MMQ_KQ=1 ./build-q4lite/qwen4_mmq_probe /path/layer0.meta /path/layer0.bin 12
STRATA_MMQ_KQ=1 STRATA_MMQ_QWEN4_RESIDENT=1 ./build-q4lite/qwen4_mmq_probe /path/layer0.meta /path/layer0.bin 12
```

Run only inside the admitted hardware lease, with matching runtime libraries.
The metadata stores GGUF offsets; it does not duplicate or requantize weights.
The probe loads all 256 actual experts and recreates the complete chain:
activation scatter/quantize, group gather (reference), GU, SwiGLU, hidden
quantize and down. Timed sections exclude host grouping and initial uploads.
It prints medians after three warmups; they are kernel-chain timing, not PP.

Each process compares all down-product float bits to an unchanged
gather/ID-order/default-J reference after remapping rows to original route
order. It sweeps ID/full/sorted grouping and J-selection hints 0,8,16,24,32,40,48,64.
The hint controls selection, while the actual grid still covers max_rows.
Compare `order=id,hint=0` between processes to isolate resident reads. Changes
to sorting or hint are separate experiments. A component win still needs
same-token-ID E2E controls, lifecycle tests and real workload qualification.

The current `full` arm calls the runtime's actual ascending row-count sort,
keeps the final partial group unchanged, and preserves within-expert token/rank
order. The historical `sorted` arm sorts all active experts in descending
count order. Round03 predates the `full` arm: its sorted numbers must not be
attributed to the new full-group runtime policy. To probe real short inputs
without changing the original routing, append a token prefix length after
the iteration count. `STRATA_MMQ_PROBE_DEFAULT_ONLY=1` limits the sweep to
hint0. Useful boundaries are 1,7,31,32,33,127,128,255,256,512,1024 and the
original capture length; all three original captures also have partial groups.

### Independent GU/down hint screen

The probe can now sweep hints independently for the two native products:

```sh
STRATA_MMQ_KQ=1 STRATA_MMQ_QWEN4_RESIDENT=1 STRATA_MMQ_QWEN4_COMPACT=0 \
STRATA_MMQ_PROBE_GU_HINTS=0,16,32,40,64 STRATA_MMQ_PROBE_DOWN_HINTS=0,16,32,40,64 \
STRATA_MMQ_PROBE_ORDERS=id,full \
./build-q4lite/qwen4_mmq_probe /path/layer8.meta /path/layer8.bin 6
```

Either product list enables the Cartesian screen; an unspecified other list
defaults to hint0. Explicit lists take precedence over DEFAULT_ONLY. With both
lists absent the historical paired-hint sweep is unchanged. ORDERS accepts
`id`, `full`, `sorted` or their comma-separated subset; the default is all three.
Only the measured supported hints 0,8,16,24,32,40,48,64 are accepted.

Each JSON arm includes `gu_hint` and `down_hint`; the legacy `hint` is their
common value or -1 for a mixed pair. In independent mode, resident arms also
record per-product selected-J group histograms from the actual launch wrapper
during the first excluded warmup. Gather arms leave these histograms empty.
Timed samples have no receipt collection. Every arm still compares the whole
canonical down output to the unchanged gathered ID/hint0 oracle. Repeat the
best candidates with reversed lists before interpreting a small difference.
This changes no runtime tile policy and does not qualify independent hints.

## Round03 measured result

Receipts: [raw arms and summaries](receipts/round03-mmq-results.json),
[ELF resources](receipts/round03-mmq-resources.json), and
[static ISA counts](receipts/round03-mmq-isa.json). They retain raw log hashes,
capture hashes, inspected symbols and pinned GGML source hashes. The probe ELF
SHA-256 is `9ec554ab7cdf3629014f76e8f9424dc49b5960ae51be1a6c82a17578f6e41c4a`.
Each arm is the median of six timed samples after three warmups. Whole-process
order was not reversed; follow-up E2E measurements must use matched controls.

- Layer0, IQ4_XS/Q5_K, T4096, 247 active experts: gathered ID/default 25.740284 ms;
  resident ID/default 24.257889 ms, a 5.759% chain-time reduction. Resident
  descending-sort/default is 23.767969 ms, a 7.662% combined reduction.
- Layer8, Q4_K/Q5_K, T2560, 230 active experts: 20.002375 -> 18.691175 ms for
  resident ID/default, a 6.555% reduction. Resident descending-sort/default
  is 15.367341 ms, a 23.172% combined reduction.
- Layer32, Q5_K/Q6_K, T4096, 242 active experts: 29.257404 -> 27.824604 ms for
  resident ID/default, a 4.897% reduction. Resident descending-sort/default
  is 25.747969 ms, an 11.995% combined reduction.

All 96 arms reported zero differing down-product float bits and zero nonfinite
values against the gathered ID/default reference. This is coverage of three
actual captures, not 96 independent workloads or complete model-state parity.

Default J is fastest in all six descending-sorted arms. A global smaller-J
policy is unsupported, but unsorted routing does have a material tile effect:
layer8 resident hint16 is 15.764939 ms versus 18.691175 ms at hint0 (-15.656%);
the gathered arm likewise improves by 14.374%. Resident descending-sort/default
is still faster. Layer32 resident ID/hint16 improves by 2.061%; layer0 gather
ID/hint64 differs by only 0.150%, too small to interpret without stronger
repeat controls. Tile policy and group distribution must be measured together.

Weight-copy attribution matters: the runtime marks native group gathers under
`kPfDequant`. `kPfGather` covers activation routing/setup. The latter phase's
small share cannot establish the ceiling on removing weight gathers.

## Corrected resource and ISA evidence

Correction to the initial resource hypothesis: gfx906 has
`use_mma_data_layout=false`. Its dynamic LDS footprint uses
`mmq_get_dp4a_tile_x_sizes(type,I)`, not the MMA SRAM-stride formula. In the
actual round03 ELF, selected J64 resources are:

- Q4_K: I128, 256 threads, 28,992 LDS bytes, 128 VGPRs and 44 private bytes.
  LDS alone permits two workgroups in 64 KiB.
- Q5_K: I128, 512 threads, 46,416 LDS bytes, 115 VGPRs and zero private bytes.
  LDS alone permits one workgroup.
- IQ4_XS: I128, 512 threads, 48,000 LDS bytes, 86 VGPRs and zero private bytes.
  LDS alone permits one workgroup.
- Q6_K: I64, 256 threads, 27,432 LDS bytes, 82 VGPRs and zero private bytes.
  LDS alone permits two workgroups.

These are static resources, not measured achieved occupancy or runtime spill
traffic. Q4_K/J48 also has 20 private bytes; Q5_K/J40 has 20 private bytes.
The compiled Q4_K/J64 body contains buffer loads/stores through a scratch
descriptor, consistent with the private-storage metadata. Eliminating private
storage or reducing LDS alone is insufficient: several smaller-J arms lose
because they change reuse and traversal of the same routed work.

The gathered baseline already contains native `v_dot4_i32_i8`: its J64 static
counts are 1024 for Q4_K, 512 each for Q5_K/Q6_K, and 256 for IQ4_XS. The resident
body retains those counts and the same VGPR/private/LDS footprint at J64. It
has five static `s_barrier` instructions instead of six and about 40 fewer
static instructions in each inspected J64 body. The mechanism is resident
addressing and simpler setup/empty-CTA handling; it does not introduce SDOT4
where the baseline lacked it. Static instruction counts are not dynamic work.

Read-only inspection used `llvm-readobj --offloading` to identify embedded
gfx906 object ranges, `llvm-readobj --notes -` on those ranges for metadata,
and `llvm-objdump -d --mcpu=gfx906 --disassemble-symbols=<symbol> -` for ISA.
Code objects were piped from the ELF in memory; no GPU jobs were run for this
inspection. The resource receipt covers 56 gathered/resident variants; the ISA
receipt covers J64 for all four types plus Q4_K/J48 and Q5_K/J40 in both arms.

## Runtime gates and dispatch receipts

All candidate switches remain default-off and separate:

- `STRATA_MMQ_QWEN4_RESIDENT=1` requires Q4Lite geometry, the actual three native
  pairs and literal blob offsets, gfx906/wave64, supported non-stream-K tiles,
  divisible K dimensions and aligned local resident pointers. Fallback entries
  still gather unchanged native bytes. Existing direct counters distinguish
  eligible experts, actual direct reads, fallback entries and omitted bytes.
- `STRATA_MMQ_QWEN4_COMPACT=1` requires the resident switch. It keeps J and the
  numerical tile unchanged, replacing the rectangular expert/column grid with
  a prefix map of useful per-expert tiles. Host-bound validation admits 1..16
  experts, nonnegative counts bounded by max_rows, and at least one tile.
- `STRATA_MMQ_QWEN4_GROUP_SORT=1` is independent of resident mode. It admits
  Q4Lite/native pairs only when every expected J has the measured I/thread/
  occupancy/layout/K configuration. It applies at T32..4096, with at least one
  complete group and full layer residency, no peer work or streamed miss.
  It sorts full groups with the existing helper and leaves the partial group
  unchanged. `STRATA_MMQ_RESIDENT_SORT_NE=1` takes precedence; qualification must
  leave that wider experimental switch disabled. The generic `whole_tiles`
  admission and default J selector remain unchanged.

`STRATA_PREFILL_PIPE_TRACE=1` now records the actual sort decision on each
existing route line: `sort_mode` is 0 for no admission, 1 for full groups and
2 for all experts; `sort_applied` means the residency/placement gate passed and
the helper executed. `sort_span`, `full_groups`, `tail_experts` and
`sort_tail_kept` describe the actual prefix and preserved tail. Application
does not imply the sort changed an already ordered permutation.

The same diagnostic records `PFTRACE mmq` receipts, aggregated by owner chunk,
type, product shape, I/J and compact mode. The launch wrapper supplies actual
selected J, shared bytes, full/tail group counts and submitted CTA counts.
`rectangular_ctas` is the counterfactual max-row grid at that same J;
`useful_ctas` excludes empty expert/column tiles. A compact arm should report
`ctas == useful_ctas`, while the noncompact arm reports
`ctas == rectangular_ctas`. The receipt is filled only by the actual resident
wrapper after kernel submission. It does not claim GPU-active duration.

No device reads, events or synchronization are added. Clean runs pass no
receipt pointer and emit no per-group diagnostics. Trace runs aggregate in
host memory and print once per owner chunk/configuration. The existing
`bench/prefill_pipe_trace.py` includes dispatch and sort summaries while
remaining compatible with earlier logs. Clean PP qualification must keep
diagnostic flags off; startup admission text alone never proves dispatch.

Host validation compiled the actual trace header under C++20 with
`-Wall -Wextra -Werror`, checked that the default-off run emitted zero bytes,
and checked aggregation of one full and one tail product plus the preserved
sort tail. The Python parser accepted the new records and legacy records;
counter records were excluded from Perfetto duration events. This validation
does not replace compiling the HIP wrapper and observing a real diagnostic arm.

## Donors and applicability

- [webzone pinned donor](https://github.com/webzone/strata-gfx906/blob/57471502fcea7db6c958c67e86915ee92ab50b7d/engine/src/kernels/cuda/i8_expert.cuh):
  tile-8 native I8 fuses SwiGLU/hidden quantization and reads expert pointers.
  Its native activation image uses FP32 scales. Current MMQ uses a type-specific
  image (Q4_K/Q5_K DS4 includes FP16 scales/sums, IQ4_XS/Q6_K D4 FP32 scales).
  The donor's own internal parity is not parity against this baseline. Its
  deployed bulk backend was built with `STRATA_PREFILL_MMQ=OFF`.
- [pinned GGML GCN table](https://github.com/ggml-org/llama.cpp/blob/3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-cuda/mmq-config-gcn.cuh)
  and [MMQ body](https://github.com/ggml-org/llama.cpp/blob/3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-cuda/mmq.cuh)
  are the arithmetic/dispatch oracle, not a floating-point dequantized reference.
- [mxxm native source](https://github.com/mxxm-t/mx-llama.cpp/blob/557a6068f4c5c8fb0ba9982d2a912eeeb2dcaa08/ggml/src/ggml-cuda/mmq.cu):
  its occupancy gate suppresses J>64 for gfx906 MoE. These Qwen4 types already
  have J<=64 in the retained table; copying that gate alone changes nothing.
- [Code-of-the-Geeks patch](https://github.com/Code-of-the-Geeks/gfx906-llama-kernels/blob/bec5e50bbecc317c8775d065d04b669ca04e751f/patches/0009-HIP-TQ2_0-MMQ-ternary-unpack-to-Q8_0-tile-reuse-q8_0.patch):
  GCN TQ2_0 chooses J against tokens/expert. Its format and tiny average group
  differ from Qwen4, but it supports testing routing-aware J selection here.
- [hipfire redesign record](https://github.com/warpfront/hipfire/blob/c1061ff001f24d0fd42f575525bee5adc14256c9/docs/perf-checkpoints/2026-05-05-gfx906-mmq-redesign-final.md):
  useful mechanisms are larger LDS windows to reduce barriers, alignment for
  ds_read_b128, and measuring VGPR/LDS limits. Its HFQ4 representation and
  numerical screening differ; it is not a native K-quant drop-in kernel.

No external benchmark is used as evidence for the current model or deployment.
