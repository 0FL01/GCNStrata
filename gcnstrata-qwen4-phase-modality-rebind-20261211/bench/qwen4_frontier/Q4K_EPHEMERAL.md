# Q4_K GU: ephemeral byte-code staging

The first checkpoint is `0fb9d4462c6fd95f85a7b99e96363bc4249d705a`.
The additive [LDS-only control](Q4K_LDS_CONTROL.md) now uses the same proven
consumer without global expansion. This document retains the first
checkpoint's evidence and scope.

## Decision and scope

This is a CPU-qualified, default-off standalone prototype. It is ready for an
isolated gfx906 compile and an actual-input discriminator. No HIP compilation,
device parity, performance improvement or production admission is established
by this checkpoint. The original runtime, model bytes, quantization formats
and expert placement are unchanged.

The concrete mechanism is Q4_K nibble extraction in
`vec_dot_q4_K_q8_1_impl_mmq`. The original tile loader copies packed Q4 codes
into LDS; the dot helper extracts low/high nibbles before integer dot4. An
ephemeral buffer supplies those exact unsigned 0..15 byte codes directly.
Original scales, minima and FP16 d/dmin metadata stay in the native Q4 block.
There is no floating weight conversion, new quantization or scale folding.

The original Q5_K direct-code dot helper is byte-for-byte identical to the
original Q4_K helper after replacing its nibble expression with a direct code
load and substituting the equal QR/VDR constants. The prototype uses that
existing helper with Q4 metadata. Integer accumulator order, the two FP32
partial folds, d/dmin application and the outer 32 full-K fold additions per
output retain their original order. CPU proof does not discharge the actual
HIP compiler/numerical gate.

## Layout and lifetime

The scratch layout is `[expert][1024 GU rows][8 native K256 blocks][64 uint32
code words]`. A packed native word supplies four low and four high codes.
Words are arranged as the native low32/high32 groups in natural K order.
The capacity is exactly **536870912 bytes (512 MiB)**. Only active experts are
expanded; the full layer-8 capture has 230 active experts and writes 460 MiB.

The native GU/down resident weight blob remains present. Metadata continues
to load from its original offsets. The scratch belongs to the probe's device
allocation list, with a 256-byte canary region on each side. It is allocated
equally in same-ELF control and candidate. The candidate overwrites every
active code word on every warmup, measured invocation and poisoned replay.
It never treats a previous staging pass as free preprocessing.

The one expansion kernel has a 256-by-256 CTA grid with 256 threads. Each
thread handles four packed words; inactive expert CTAs return before reading
or writing payloads. The original source extent and expert stride, scratch
capacity/alignment, native expert pointers, mask membership and GU dimensions
are checked before product launch. There is no CPU spill, cross-owner buffer
or full-model auxiliary.

A future runtime admission must prove actual peak VRAM with all experts,
350000 INT8 KV capacity and the qualified cache workload. The microbenchmark
alone cannot do that. Scratch reuse across layers/chunks requires the previous
GU consumers to finish on the owning stream. This prototype uses one stream
and retains the allocation until synchronized completion and destruction;
it introduces no runtime allocator or asynchronous lifetime policy.

## LDS tradeoff

Putting a full expanded A256 tile into LDS would increase Q4 I128/J64 shared
memory from 28992 to 45376 bytes. Its LDS-only maximum would fall from two
workgroups per 64-KiB CU allocation to one. This is an allocation bound,
not a claim about measured occupancy.

The selected prototype retains the original 28992-byte J64 allocation. It
loads expanded A128 before the first original Y128 phase, then overwrites
the code portion with the second A128 before the second original Y128 phase.
The existing barriers already separate those phases. Original metadata stays
resident in its original LDS region. The number/order of barriers, Y copies,
I/J selection, 256-thread partition and rectangular CTA coordinates remain
unchanged. All seven original Q4 widths are supported; there is no tile sweep.

The cost is doubled code loads and doubled LDS code writes relative to packed
Q4. Compiler common-subexpression elimination or hoisting may already avoid
many apparent source-level unpack operations. The source count of 512 masks
and 256 nonzero shifts per full-K output is therefore **not** a dynamic ISA
saving claim. The actual compile must inspect instructions, VGPRs, spills,
LDS load/store instructions and resource limits before interpreting timing.

## Actual-data cost evidence

The retained layer-8 capture has 2560 tokens, hidden 2048, top-8 and Q4_K GU /
Q5_K down. The recorded route tail is SHA-256
`e28e9e636e6dbfe13ddfc170c315fa0c39d8b9cc79855d8e88a9b7ceec0956c7`.
Full order contains six J64 groups and 4312 live GU CTAs.

For that exact routing, the packed GU code-load source extent is 475 MiB;
expanded consumption is 950 MiB. Expansion reads 230 MiB of native packed
codes and writes 460 MiB. The extra source extent is consequently 1165 MiB.
Serially servicing that volume at the independently measured 760 GB/s anchor
would take about 1.607 ms. This is a no-cache service scenario: it is neither
a measured HBM traffic value nor a wall-time lower bound. Cache reuse, cache
line amplification, overlap and instruction scheduling remain unknown.

The retained single-process full-order grouped and bucket chain samples were
15.390392 and 13.890873 ms. Those historical samples motivate a discriminator;
they are not the current guarded baseline, a median across launches or a
performance prediction. The new measurement must include expansion and use
the same actual inputs and source/ELF/configuration identities.

The retained R1 trace also prevents a misleading extrapolation from startup
pipe512. Its Q4 calls used rows512/511 for the 2K request, rows2560/2047 for
32K, and rows4096/4095 for 64K. The source-cost receipt uses actual active
expert instances and live CTA counts. Owner service scenarios must not be
summed into a PP wall-time claim. Owner3 has only two Q4 GU layers; its other
eight GU layers are Q5 and remain outside this probe.

## CPU proof

Seven new tests pass, with no skipped actual-input witness:

- Extracted candidate expansion/load/dot functions execute alongside the
  actual pinned original functions in an ordinary C++ harness.
- One complete synthetic expert checks 524288 staged words against an independent
  scalar native-code decoder, with original-input immutability and guards.
- All seven I/J configurations and eight K blocks check 393216 LDS code words,
  metadata byte equality and 442368 intermediate ordered-fold output words.
- All 32768 packed-byte/lane/position cases pass. Changed-code and lost-min
  negative witnesses produce different numerical results.
- Shadow generation retains all five original header hashes and rejects each
  independently mutated dependency before writing output.
- Actual routing/cost counters and expansion placement inside the timed chain
  are checked. The expanded host macro passes C++ syntax checking with mock
  CUDA headers, without allocating staging or executing a device.

Fifteen existing/extended host oracle tests also pass. They cover the original,
bucket, I64 and wave8 targets plus rejection of the expansion flag in those
targets. They do not simulate a full 512-MiB expanded GPU chain. Temporary
CPU fixtures, generated headers and executables are removed by the tests.

See [CPU receipt](receipts/q4k-expanded-cpu.json) and
[actual source-cost receipt](receipts/q4k-expanded-cost.json).

## Build and hardware gate

The explicit CMake target is `qwen4_mmq_expanded_probe`; it is excluded from
ordinary builds and never links into `strata` or `strata_mmq`. Root owns the
build/lease and must record actual source commit, source archive, executable,
generated-header manifest and compiled code objects. The current source base
is `5c23dd4cd0268a639a48a4f81e25bed8bd0d91da`.

Use the existing actual layer-8 offset manifest and capture. After binding
their hashes and the built ELF, run same-ELF control/candidate A/B/B/A with:

```sh
STRATA_MMQ_KQ=1
STRATA_MMQ_QWEN4_RESIDENT=1
STRATA_MMQ_QWEN4_COMPACT=0
STRATA_MMQ_QWEN4_BUCKET=0
STRATA_MMQ_PROBE_DEFAULT_ONLY=1
STRATA_MMQ_PROBE_GU_HINTS=0
STRATA_MMQ_PROBE_DOWN_HINTS=0
STRATA_MMQ_PROBE_ORDERS=full
STRATA_MMQ_PROBE_SCHEDULES=grouped
STRATA_MMQ_PROBE_Q4K_I64=0
STRATA_MMQ_PROBE_Q4K_WAVE8=0
STRATA_MMQ_PROBE_Q4K_EXPAND=0  # control; use 1 for candidate
```

These are resolved environment values, not a standalone shell launcher. The
invocation is `qwen4_mmq_expanded_probe META CAPTURE ITERATIONS PREFIX_TOKENS`.
Start with actual short prefixes for oracle/guard admission, then the full
2560-token capture. Do not accept standalone GU timing with preprocessing
excluded. The full event chain is expansion, activation quantize/scatter,
GU, original SwiGLU, original hidden quantization and original Q5_K down.

The original full-word GU/down and immutable-input gates remain mandatory.
The expanded target adds a fourteenth guarded allocation, so every integrity
check must cover 1792 outer guard words plus the original 36864 Q8 guard bytes.
`q4k_ephemeral_codes_v1` checks all 134217728 scratch words, including expected
poison in inactive experts, after timing and again after the poisoned replay.
Candidate dispatch must report one expansion launch, all actual GU groups
applied and matching original J/CTA counters. Control reports zero expansion
launches/applied groups and retains the same scratch allocation. Any damage
or missing word fails the arm. Readback/poison/hash work stays outside events.

The wave8 trial driver's fixed thirteen-allocation validator is deliberately
not a validator for this new target. A hardware packet must use this new
fourteen-allocation/staging schema. Native state and clean E2E qualification
remain later gates, only after an actual full-chain improvement.

## Next discriminator if global expansion loses

The strongest follow-up is unpacking the native packed bytes cooperatively
into the same A128 LDS halves at each CTA. It can retain the proven consumer
and fold order while avoiding the 512-MiB global scratch and expand pass.
Its cost is per-CTA unpack plus the same doubled LDS writes/reads. That control
would distinguish expensive global materialization from the direct-code
consumer itself. It is not included in this first executable prototype.
