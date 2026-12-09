# Qwen4 HC weights-only HPA runtime prototype

This path is **default off**. The selected PP4/pipe512 SMALL+HPA profile is now
[production-qualified](receipts/hc-production.json), with its complete
[native](receipts/hc-native85.json) and [AgentOps](receipts/hc-agentops.json)
evidence. Other profiles retain their own admission and qualification gates.
The implementation integrates the
weights-only operand contract from [HC_HPA_ACTUAL.md](HC_HPA_ACTUAL.md) into
ordinary owned main prefill. The earlier standalone probe passed static W
metadata through a device pointer; this prototype passes a 48-byte descriptor
by value. That change creates a new kernel identity. Earlier component timings
are motivation, not measurements of this executable or a model PP claim.

## Admission and arithmetic

`STRATA_Q4_HC_HPA_WEIGHTS` accepts only unset, literal `0`, or literal `1`.
Enabling it requires the gfx906 Qwen4 HC build and `STRATA_Q4_HC=1`. It does not
extend the fused mode or any small-row experiment. Active calls require
T2560/T4096, N256, K8192, packed BF16, the ordinary Qwen4 40-layer geometry,
resident original down weights, an owner-local stream, and the existing main
HC guards. Loans, helpers, peer execution, CPU share, loop visits, alternate
weight representations, FP16 activation mode and extended layouts decline.
Decode, MTP and generic GEMM have no new call site.

Each original down matrix is divided into four complete 64x8192 slabs. A slab
admits HPA only when every nonzero value is a normal BF16 number with exponent
between -14 and 15, and there is at least one such value. Subnormals,
nonfinite values, unknown metadata flags and all-zero slabs decline. Signed
zeros inside an otherwise admitted slab are preserved.

BF16 has seven fraction bits. The unscaled integer conversion places them
exactly in the ten-bit normal-half mantissa; widening that half recreates the
original FP32 operand. X is still the original BF16 word expanded to FP32.
There is **no X scan, X conversion to half, dynamic scaling, paired DOT, or
accumulator rescaling**. The K16 cyclic origins, output mapping, initial +0,
operand reversal at j1/i0..2, scalar FMA fold and final alpha-one instruction
are retained. The kernel checks FP32 RN-even MODE bits on every CTA and uses
the complete original BF16 fold when its W slab or mode declines.

The [original proof and counterexamples](BF16_HPA_EXACT.md) remain applicable
to distinguishing weights-only operand identity from the stronger theorem
needed to scale both inputs. CPU checks include tiny X and partial values,
but do not establish gfx906 nonfinite or denormal-mode behavior. New device
fullword parity, mode and ISA checks are required. No range assumption about
all possible activations is substituted for those checks.

## Ownership and preparation cost

Each `Prefill::Impl` owns bounded host metadata keyed by original BF16 pointer,
extent, dimensions, global layer, half, device and compute stream. Preparation
runs once after mandatory serving and existing optional HC initialization,
before native READY. It reads each owned matrix into one reusable 4 MiB host
buffer and scans **all** weight words. Every D2H copy is drained before that
buffer is inspected, reused or freed. Device queries, switches, copy errors
and failed drains terminate the candidate; they do not become a healthy
optional fallback. Failure to allocate the host buffer before any transfer
leaves the original path active.

For ten layers, the live descriptor payload is 20x48 = 960 bytes per owner;
the fixed host binding storage is separately bounded for at most 80 matrices.
The temporary buffer is 4 MiB per sequential owner preparation. There are no
new device allocations, converted W copies, carve changes, expert evictions,
or context-sizing decisions. All 80 matrices require 320 MiB total D2H at
startup, independent of the layer partition. That transfer and CPU scan are
part of the cost of the prototype.

`QWEN4_HC_HPA_PREPARE` records owner/range, matrices, total/admitted slabs,
descriptor bytes, completed D2H bytes, temporary host extent and complete
preparation wall time. For the equal four-owner layout, qualification must
observe four complete records, 80 matrices, 320 scanned slabs, and 335544320
completed D2H bytes. Missing or refused owner preparation is not a full-HPA
performance experiment.

The original BF16 allocation remains immutable and owned by the existing
weight table. Runtime lookup repeats its identity checks; changed bindings
decline. The descriptor is copied into each kernel launch, so no GPU operation
retains a pointer to the host cache. Reset/destruction adds no device lifetime
or drain obligation. The original compute-stream ownership still applies to
weights, X and output buffers.

With existing `STRATA_Q4_HC_REPORT=1`, the additional per-request receipt counts
HPA wrapper launches and W-admitted slabs. Those are **host dispatch counts**;
they do not assert which FP MODE branch executed on the GPU. Clean timings
exclude these observer logs and profiler overhead.

## Reproducible CPU checks

```sh
python3 bench/qwen4_frontier/test_hpa_runtime.py
```

This suite compiles host code with warnings as errors and UBSan. It checks all
65536 BF16 words, all 7682 admissible normal-half/signed-zero representations,
the complete synthetic 80-matrix/320-slab ownership map, last-word faults,
stale bindings, owner/stream changes, refusal before enqueue and hard transfer
failure. It also compiles the **actual extracted host launch wrapper** against
recording HIP stubs to test shapes, modes, pointer bounds, device admission,
by-value descriptor copying and fatal post-enqueue errors. No HIP library or
kernel is loaded by the CPU suite.

The previous seven underflow, overflow, order, half-denormal and naive
conversion counterexamples are rerun. Source-closure checks bind unchanged
original kernel bodies and the native preparation location. CPU evidence is
recorded in [the CPU receipt](receipts/hpa-runtime-cpu.json).

## Required device and native gates

The existing `qwen4_hc_parity` target accepts the additional explicit
`--hpa 1 --mode 1` arm, with actual down/inject/X fixtures and T2560 or T4096.
It calls the production by-value kernel and preserves its fullword library
comparison, immutable-input/canary checks, graph replay and changed-X replay.
The extra metadata record identifies the arm. Omitting `--hpa` retains the
previous component path and output protocol. This entry point has not been
built or run as part of the CPU receipt.

Before acceptance, bind a new source snapshot, ELF and resolved configuration;
inspect its actual code-object MODE, resources and opcode selectors; complete
component parity including rejected W slabs and adverse FP32 inputs; and
compare all 80 actual W metadata against the retained inventory. Qualification
must also cover native token/state/STOP/reset, append/reuse, exact MTP state,
the complete allocation and residency profile, and clean short/medium/long
prefill. Measure the full request path and startup preparation separately,
including first-process cost; do not exclude an unmeasured preparation phase
from an alleged cold improvement. Live AgentOps and production qualification
remain the existing promotion gates. No device or production pass is claimed
by this prototype.
