# HC down: exact BF16 scaling into FP16 HPA

This is the retained initial proof snapshot. The subsequent actual coverage,
weights-only alternative and standalone discriminator are documented in
[HC_HPA_ACTUAL.md](HC_HPA_ACTUAL.md).

Status: **CPU/source feasibility PASS; actual operand coverage and GPU benefit
unknown.** There is a sufficient exact transformation for the narrow HC-down
fold. It justifies one bounded component discriminator, not a runtime switch or
production promotion. No HIP build, GPU/API operation, model conversion or engine
change was made for this receipt.

Source base: `26cb6cba585b05044cf8cf2e5a74f234865db0c1`. The helper and tests
are not included by the engine. A retained private CPU receipt binds their
SHA-256 values, compiler, CPU executable and primary-source identities. The
public [admission helper](bf16_hpa_exact.hpp) and
[numerical discriminator](bf16_hpa_exact_cpu.cpp), with the reproduction command
below, preserve the proof checks. The historical raw receipt is not published.
This work belongs to the active
[Qwen4 frontier](../../docs/goals/2026-12-08-qwen4-prefill-frontier-public.md).

## Scope and finding

The qualified Qwen4 HC down is BF16 W/X, FP32 ordered accumulation, N256/K8192,
T2560 or4096. The runtime source is `src/prefill/hc_qwen4.cu`, not the older
320/10240 HC clone. Its 64x32/K16 tile has four output-column origins: K begins
at 0,128,256,384, wraps once, and advances in the original scalar FMA order.
The per-output operand reversal and final explicit alpha-one multiply are also
part of that reference. This proposal preserves them. It does not use DOT2,
split-K, a new reduction, global prompt F16, HC-up, or fused injection.

The older `Gemm::try_hc_f16_exact` already applies W*2^12 and X*2^9, verifies
input round trips, synchronizes a host guard, then calls a different BLAS GEMM.
It admits different shapes. Exact operand round trips alone do not prove its
FP32 reduction equal to Qwen4's reference. Its guard and scale constants must
not simply be transplanted.

For this proposal, a W64x8192 slab has one static shift; an X32x8192 slab has
one per-call shift. Their sum is constant throughout each output tile's K-fold.
The original BF16 bytes stay authoritative. Exact scaled FP16 is an execution
representation, with no additional rounding or changed effective weights.

## Sufficient conditions

Let all nonzero operands be finite **normal BF16**. Preserve +0 and -0 and
reject BF16 subnormals, infinities and NaNs before selecting the candidate.
Use the existing FP32 RN-even FMA semantics, initial +0, and the unchanged
K/operand order. Let K be at most8192.

A normal BF16 value is

```
v = sign * m * 2^(e-7), 128 <= m <= 255.
```

For all values in one slab, a shift `s` gives exact **normal** FP16 operands if

```
-14 - emin <= s <= 15 - emax.
```

The interval exists precisely when `emax-emin <=29`. This uses the seven BF16
fraction bits within the ten FP16 fraction bits. It does not depend on FP16
subnormal support. The helper selects the admissible shift nearest zero; another
fixed admissible shift satisfies the same proof.

With `S = sw+sx`, define

```
q = minEW + minEX - 14
B = maxEW + maxEX + ceil(log2(K)) + 3.
```

Require `q >= -126` and `B <=127`. These are conservative sufficient bounds
for every original partial accumulator, including cancellation. Metadata must
cover every operand actually used by that tile. Sampling exponents is not an
admission test. Empty or all-zero slabs conservatively use the reference path.

### Why every partial remains safe

Every original product is an integer multiple of `Q=2^q`. Addition of the
previous accumulator preserves that lattice. Rounding to FP32 preserves it:
when FP32 spacing is finer than Q, an integer multiple of Q is already exactly
representable; when spacing is coarser, the neighboring FP32 values themselves
are integer multiples of Q. Consequently a nonzero rounded partial cannot be
smaller than Q. `q>=-126` excludes all nonzero FP32 subnormals even after severe
cancellation.

Put `P=2^(maxEW+maxEX+2)` and `u=2^-24`. Each product magnitude is strictly less
than P. Inductively, the exact argument of the next FMA is bounded by the
previous rounded-partial bound plus P; it stays below the following normal,
finite bound before applying the RN-even relative-error inequality:

```
|a_n| <= n*P*(1+u)^n < 2*K*P <= 2^B <= 2^127.
```

Here `(1+u)^8192 <2`. The spare exponent below the upper finite FP32 boundary
avoids overflow without relying on the eventual sum being small. This order of
the induction avoids assuming a no-overflow error bound to prove itself.

The scaled fold is safer automatically. Its normal FP16 operand exponents lie
in [-14,15], hence `q+S>=-42` and `B+S<=46`. Both paths therefore have only
normal nonzero partials or exact zeros. Positive power-of-two scaling preserves
their floating-point rounding grids, distances and tie-even mantissa parity.
Induction over the unchanged FMA sequence gives

```
scaled_partial[n] = 2^S * reference_partial[n]
```

at every step, as a bit-exact relationship. Exact cancellation and the signs of
zero products/zero accumulators follow the same RN-even signed-zero rules in
both paths. The proof assumes equal FMA semantics; CPU arithmetic cannot certify
the gfx906 opcode or its runtime FP modes.

### Exact conversion and restoration

No floating multiply or FP16 rounding is needed for the admitted conversion.
For a nonzero BF16 word, `E=(b>>7)&255` and `M=b&127`:

```
h = sign | ((E+s-112)<<10) | (M<<3)
```

with the guarded half exponent in [1,30]. Zero uses its original sign bit.
After the fold, the inverse scale can change only the FP32 exponent field:
subtract S from its biased exponent, preserving mantissa and sign. A zero word
is returned unchanged. The proved original/scaled normal bounds make this
exact, without a potentially overflowing/underflowing scale constant. The
existing explicit multiply by1 remains after restoration.

If reciprocal shifts with `S=0` happen to fit both slabs, the products already
match and restoration is free. Such coverage has not been measured; the helper
does not assume it or require it.

## Counterexamples and CPU evidence

The CPU discriminator is deliberately adversarial. It tests every normal BF16
word at each of the30 target normal FP16 exponents, compares the integer encoding
with compiler FP16 conversion, and verifies every intermediate FP32 word of
the accepted K8192 folds. Boundary q=-126 and B=127, exponent spread29, ties,
signed zeros, four HC origins and both operand orders are covered.

Actual results with GCC14.2.0, `-O2 -fno-fast-math -ffp-contract=off`:

- 1,951,286 exact half conversion/zero checks.
- 516,128 inverse-scale checks across FP32 normal exponents.
- 4,587,528 ordered intermediate full-word checks; 70 accepted vectors.
- 10 rejected cases: special values, insufficient range/bounds, empty inputs
  and out-of-scope K.
- Seven negative controls discriminate the unsafe shortcuts below.

Two products `2^-150` separately round to zero in the original FP32 fold;
after scaling they can accumulate before the inverse scale. Adding a final
`2^-126` product makes **both final results normal**, yet the reference is
`0x00800000` and the restored candidate is `0x00800001`. Thus a final-only
finite/normal check is insufficient.

Likewise, the sequence `2^127,2^127,-2^127,-2^127` overflows the original partial
to infinity, while exact normal-half scaling can finish at zero. Operand
round-trip checks do not prevent this. Arbitrary unguarded scaling can instead
overflow the scaled path. Other controls reproduce changed K order, simulated
half-subnormal FTZ, and naive unscaled FP16 rounding.

The FTZ control is a model of a forbidden mode dependency, not a measurement
that the installed gfx906 flushes half subnormals. No synthetic-vector pass is
reported as actual-weight or activation coverage. The proof covers K<=8192;
the long-vector positive CPU matrix is deliberately concentrated on K8192.

A separate read-only review found no mandatory numerical/source correction to
the guard, conversion or induction. It requested the normal-final underflow
negative control, which was added and passed in the retained final run.

Reproduce from the repository root:

```sh
g++ -std=c++17 -O2 -fno-fast-math -ffp-contract=off \
  -Wall -Wextra -pedantic bench/qwen4_frontier/bf16_hpa_exact_cpu.cpp \
  -o /tmp/bf16_hpa_exact_cpu
/tmp/bf16_hpa_exact_cpu
```

## gfx906 instruction and denormal evidence

AMD's [Vega7nm ISA](https://gpuopen.com/download/Vega_7nm_Shader_ISA_26November2019.pdf)
describes the mixed operation as a single operation with independently selected
16/32-bit sources, despite its VOP3P encoding. Its opcode table retains the
`MAD_MIX` mnemonic. The mode tables distinguish FP32 and half/double rounding
and denormal controls. Those tables alone are insufficient to infer a mixed
instruction's half-input handling under every runtime mode.

The pinned primary
[LLVM instruction definitions](https://github.com/llvm/llvm-project/blob/2fabd041d0016f464df51661ba680df8de4db8cb/llvm/lib/Target/AMDGPU/VOP3PInstructions.td)
separately map `V_FMA_MIX_F32` to FMA and the older `V_MAD_MIX_F32` to MAD. The
[gfx906 codegen tests](https://github.com/llvm/llvm-project/blob/2fabd041d0016f464df51661ba680df8de4db8cb/llvm/test/CodeGen/AMDGPU/mad-mix.ll)
emit `v_fma_mix_f32`, including for explicit IEEE-denormal cases. LLVM's
[dot2 lowering analysis](https://github.com/llvm/llvm-project/blob/2fabd041d0016f464df51661ba680df8de4db8cb/llvm/lib/Target/AMDGPU/SIISelLowering.cpp)
also explicitly treats half-subnormal preservation by FMA_MIX as mode dependent
when deciding whether to replace it with DOT2. It is not safe to extrapolate
one chip/mode's half behavior to another.

Accordingly, this first admission excludes all half subnormals and proves away
FP32 subnormal intermediates. It still requires actual gfx906 opcode, operand
selection, no clamp/output modifier, RN-even mode and fullword checks. No
unmeasured ISA-mode assertion is needed to admit a half subnormal.

The source hashes and document hash are retained in the CPU receipt. Downloaded
documents, temporary Python parser and CPU executable are temporary RECON
artifacts, not vendored sources or production artifacts.

## Mechanism, costs and lifetime

The retained private HC ISA audit records128 `v_fmac_f32` instructions
and54 shift/54 and instructions in the K16 down kernel. This is a static
instruction census, not a dynamic cycle attribution. Its resource audit gives
30VGPR,30SGPR,3072B LDS, wave64 and zero private bytes for that component. The
public [resource-audit tool](audit_hc_resources.py) supports the same class of
inspection; a new build requires its own ELF-bound report.

HPA still computes one product plus one accumulator per instruction. It is not
a doubled-FLOP operation. The hypothesis is to remove BF16 expansion in the
inner loop and keep pairs packed for mixed half operand selection. The existing
eight FP32 accumulators/thread,64x32 tile,K16 and3072B LDS can remain. Added
conversion instructions,64-bit instruction encoding, VGPR growth and register
allocation can erase the benefit. No speed is inferred from static counts.

Prefer an initial **on-load integer conversion**: the global BF16 operands are
converted while staging the existing LDS tile, with no whole FP16 W/X image.
There are1024 weight and512 input BF16 values per K16 CTA iteration, six values
per thread on average. Packing and zero handling must be inspected in the
compiled ISA. The output inverse scale is once per output, outside the K loop.

The required metadata is small: four static weight-slab summaries per HC-down
matrix, and80/128 input-slab summaries at T2560/T4096. A dynamic range pass must
read all40/64MiB of the current X tensor unless fused into a proven producer.
That pass and any metadata initialization/selection belong in component chain
timing. There must be no host readback/synchronization to select each tile.

Static weight metadata must bind the exact effective BF16 tensor and owner.
Per-call input metadata must be produced after X is ready on the same owner
stream and remain live through all consumers. A failed tile must take the
existing complete BF16 down fold, never a partly accumulated candidate.
Uniform per-tile admission can avoid within-wave divergent arithmetic; the
actual register cost of a combined or two-launch fallback remains unmeasured.
Conservative fallback counters are needed before later coverage/performance
claims. A new global scale learned from a previous request is not safe.

An auxiliary preconverted FP16 down-weight cache is optional later work, not
required by this mechanism. The geometry alone would charge4MiB/matrix,320MiB
for80 main-trunk down matrices, distributed by actual owners. A separate
converted X image costs40/64MiB per active instance. Neither charge is admitted
here, and neither may consume350K KV headroom or shorten original BF16 lifetime.
The metadata and on-load approach avoids those large allocations. MTP tensors
and any nontrunk consumers need their own inventory; the80 count excludes them.

## Actual coverage and the one next GPU discriminator

No current actual HC operand payload was found in the bounded NC campaign
directories searched. Historical receipts identify actual-weight/activation
micro runs, but their hashes and timings cannot reveal exponent ranges. No
amude scan or capture was attempted during the parent's clean GPU window.

The minimal next input is one retained **actual HC-down** W256x8192 BF16 and
its XTx8192 BF16 at T2560 and4096, with source/ELF/config/token and file hashes.
Dense mixed XTx2048 is the wrong fixture. Prefer copying an already captured
HC pair after the window; otherwise use a bounded diagnostic capture after X's
producer. A single pair can qualify a component experiment, not global coverage.
Later range-only metadata over all80 matrices and all relevant cold/append
chunks would establish coverage without exporting full activations.

The single proposed component experiment is:

1. Read-only CPU range admission on the pinned actual payloads. If no useful
   tiles pass, explain the violated range/bound and stop this prototype.
2. Build one standalone probe with the qualified BF16 K16 reference and one
   HPA K16 candidate. Preserve64x32 mapping, all four cyclic origins, each
   operand order, eight accumulators, scalar K-fold and final alpha-one. Inspect
   actual ISA/resources and record the code-object FP modes. No DOT2 or BLAS
   substitution is permitted.
3. Compare every output word for both actual shapes, and compare intermediate
   selected folds against the boundary/cancellation/zero CPU witnesses. Include
   a small one-instruction half-denormal/mode witness for diagnosis; those
   values still fail candidate admission. Poison outputs before independent
   replays so a skipped tile cannot appear equal.
4. Measure same-ELF A/B/B/A with the actual W/X bytes, no profiler. Report kernel
   time and complete dynamic range-pass/admission/staging/GEMM/restore chain
   time separately, plus fallback coverage and actual VGPR/spills/LDS. Static
   weight preparation is a distinct startup cost; dynamic X preparation is
   included. Keep the original injection and downstream chain unchanged.

Continue only after fullword equality and a repeatable complete-chain gain.
A successful component can then justify a narrowly guarded, default-off runtime
path and the repository's clean E2E/lifecycle/AgentOps/decode/capacity gates.
Neither current CPU evidence nor a future single HC micro gain selects a
production binary or establishes cumulative PP improvement.
