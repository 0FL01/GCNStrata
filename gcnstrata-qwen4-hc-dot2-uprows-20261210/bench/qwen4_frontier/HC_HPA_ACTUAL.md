# Actual HC coverage and the exact HPA component discriminator

Follow-up: [full HC-down inventory and deeper-input acquisition](HC_HPA_INVENTORY.md)
prepares an 80-matrix CPU admission scan and an eight-X diagnostic plan. It
contains no additional hardware or runtime result.

Status: **actual CPU coverage measured; standalone device prototype, not an
engine change or a performance result.** This follows the sufficient-condition
proof in [BF16_HPA_EXACT.md](BF16_HPA_EXACT.md), retained in commit
`0764e8ee962ffa2c0628a4fdb12f549d82bd8a50`.

The retained private CPU contract receipt records GCC 14.2.0
PASS: 1,950,720 exact conversions, 1,000,000 admission pairs, 8,192 original
output coordinates and 7,682 unscaled W identity checks, including both zero
signs. It binds the source files and CPU executable by SHA-256. The public
[contract test](test_hc_hpa_contract.cpp) and reproduction command below retain
the executable checks; the historical raw receipt is not published. A separate
source review found no concrete blocker in mapping, selectors, scan, fallback,
lifetime or timing. HIP compilation and all device/performance gates are pending.

Two narrow candidates preserve the original HC K16 fold. The full arm converts
W and X to exact normal FP16 at fixed power-of-two shifts, then restores the
FP32 result. The weights-only arm converts W at shift zero and keeps the
original expanded FP32 X. Refused tiles execute the complete original BF16
fold. Neither arm is dispatched by the engine.

## Actual full-slab coverage

The retained private coverage receipt, produced by
[the full-payload scanner](scan_hc_hpa_coverage.py), scans every word
of W64x8192 slabs in attn/FFN down matrices at trunk layers 0, 3, 20, 39, and every
word of X32x8192 slabs in retained **layer 0, initial chunk** attn/FFN inputs at
T2560 and4096. It establishes no deep-layer or later-append activation coverage.

All 32 sampled W slabs contain only normal BF16 and zero; their nonzero exponents
lie in [-13,1]. Every slab fits **unscaled normal FP16**. This supports static
weights-only admission on all tiles of these eight matrices, not a claim about
all 80 trunk down matrices or MTP tensors.

For the full scaled W/X arm:

- Layer 0 attn T2560: 320/320 tiles admitted. T4096: 512/512. X exponents span
  [-21,5], with maximum slab spread 26. Accepted bounds reach q=-48 and B=21.
- Layer 0 FFN T2560: 40/320 admitted (12.5%). T4096: 76/512 (14.84375%). All
  refusals are empty normal-FP16 X intervals. X exponents span [-81,4], and
  maximum slab spread 84. Partial-accumulator bounds cause no refusal.
- No scanned X contains BF16 subnormals or nonfinite values. Small **normal**
  BF16 values cannot be discarded to improve admission.

FFN failure is sparse by row but widespread by slab. At T2560, 179/2560 rows
have spread greater than 29; 172 rows contain 3071 values below exponent -40,
distributed 1020/937/1114/0 across contiguous 2048-column blocks. At T4096,
277/4096 rows have spread greater than 29; 268 contain 5125 such values, distributed
1705/1562/1858/0. Roughly 7% bad rows contaminate 70/80 and 109/128 slab32 groups.
This is an observed range mechanism, not a diagnosed model/runtime fault.

The weights-only arm avoids this X range restriction without approximating X.
Its observed admission is 320/320 and 512/512 for both captured branches, because
all sampled W slabs fit at shift 0.

### Provenance and its limit

The reader validates every received file size and SHA-256 before scanning.
Each of eight W digests matches the extraction manifest and retained round04
pins. Each X matches those historical pins. Complete-payload FNV identities
match round03 HC-down receipts for attn and round04 fused-HC receipts for FFN.
Their historical offset basis `1469598103934665603` is preserved exactly.

The retained round03 capture has these executable identities. Its operational
configuration and frozen input-token bindings remain in private evidence:

```text
ELF    56439760e917c02a7ed25e6355498dae8e2ef7b054719ce3ebd32477db3946e2
image  sha 256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646
```

The capture's source commit is absent from the retained identity and remains
**unestablished**; the new receipt records null. This is CPU coverage, not
production qualification. Public output omits transport routes, private paths
and pack offsets. Original payloads remain private research fixtures.

## Why one half operand is a concrete candidate

For admitted W, BF16's seven fraction bits fit exactly into normal FP16's ten.
At shift 0, half-to-FP32 widening recreates the original BF16-expanded FP32 word.
X remains its original BF16 word shifted left 16 bits. The accumulator stays
unchanged FP32. No accumulator-scale theorem, X scan or restoration is needed.

Pinned primary LLVM
[VOP3P definitions](https://github.com/llvm/llvm-project/blob/2fabd041d0016f464df51661ba680df8de4db8cb/llvm/lib/Target/AMDGPU/VOP3PInstructions.td)
define `MadFmaMixFP32Pats`: at least one source is an f16-to-f32 extension and
others may remain f32. `HasFmaMixInsts` maps its FMA pattern to
`V_FMA_MIX_F32`. The pinned
[gfx906 codegen test](https://github.com/llvm/llvm-project/blob/2fabd041d0016f464df51661ba680df8de4db8cb/llvm/test/CodeGen/AMDGPU/mad-mix.ll)
also emits a one-half multiply with `op_sel_hi:[1,0,0]`. Source hashes are in
the initial proof receipt. This is instruction legality evidence, not measured
device semantics or speed.

The candidate uses `op_sel_hi:[1,0,0]` for W-first and `[0,1,0]` for the
original X-first FMAs. The corresponding `op_sel` bit selects low/high W half.
Source2 remains FP32. No clamp, DOT2, alternative reduction or changed operand
order is introduced.

Normal-half W avoids half-denormal dependencies. Identical effective FP32
operands remove the full-scaled arm's partial-underflow objection, but actual
gfx906 FMA/mode equivalence remains a hardware gate. This report does not claim
unmeasured nonfinite or FP32-subnormal behavior. Captured inputs and the
dedicated tiny-X witness are finite; their product/partial lattices stay normal
FP32. The probe records MODE and requires FP32 RN-even. ISA/code-object mode
inspection and fullword parity are still required.

## Standalone hardware discriminator

[hc_hpa_probe.cu](hc_hpa_probe.cu) and [hc_hpa_probe.hpp](hc_hpa_probe.hpp) target
one gfx906 wave64 device and one stream under the campaign owner's measurement
lease. The retained BF16 kernel in `hc_tile_probe.hpp` is the output oracle.
The dimensions are N256/K8192, T2560 or4096.

All arms retain 64x32 output tiles, K16 staging, cyclic K origins 0/128/256/384,
original per-output operand reversal, eight FP32 accumulators/thread, both LDS
barriers and final explicit multiply by 1. Conversion occurs during existing
LDS staging. There is no complete half W/X allocation.

The full arm launches a 256-thread scan CTA per X32x8192 slab, then uniformly
chooses a proved full-HPA fold or original BF16 fold per output CTA. The complete
dynamic chain re-scans **all current X words on every timed repetition**, on
the same stream, without host readback or a host selection synchronization.

The weights-only kernel receives static W metadata and no X metadata pointer.
It performs no X scan or inverse scale. W admission at shift 0 is uniform per
CTA; refused W slabs retain the full original fold. Static W metadata is
calculated/uploaded before timing and is a startup cost, not a per-call scan.

Three ABBA scopes compare original BF16 against full-HPA GEMM alone, complete
dynamic scan-to-HPA, and the complete static-weight call. Each record uses two
warmups and default eight repetitions. HIP event elapsed and host wall time are
separate one-stream component measurements, not sums of overlapping GPU spans
or model PP estimates.

Before a passing timing is printed, every final timed FP32 DWORD must match
the reference and be finite. A fresh poisoned replay then repeats actual
metadata/output validation. Prefix/suffix guards cover W/X, outputs and
metadata. GPU slab summaries and actual admission bitmaps must match the CPU.
A changed first X word requires full-HPA refusal for its slab, verifies current
output, then restores the input and verifies rescan. The weights-only arm must
remain exact across the same mutation without an X scan.

Four untimed matrices cover q=-126 cancellation, B=127, normal-half W with tiny
FP32 X beyond the full-slab half interval, and signed zeros. For each, 32 folds
expose all 8192 intermediate FP32 words from original BF16/full HPA/weights-only
to an independent CPU `std::fma` oracle. Full final matrices are also compared;
witnesses vary rows/columns so packing mistakes cannot hide behind a uniform
result. Actual reference outputs additionally have 32 CPU sample folds checked.

Final readback compares complete W/X payloads and static W metadata, outside
timing. Inputs and metadata remain live through all consumers. Local drain guards
synchronize before device allocations are released, including exceptions.
Validation synchronization, poison and readbacks stay outside timed chains.
Standalone instrumentation allocations are not a proposed runtime arena.

## Reproduction and falsifiers

CPU guard/mapping test and actual coverage replay:

```sh
g++ -std=c++17 -O2 -fno-fast-math -ffp-contract=off \
  -Wall -Wextra -Werror -pedantic \
  bench/qwen4_frontier/test_hc_hpa_contract.cpp -o /tmp/test_hc_hpa_contract
/tmp/test_hc_hpa_contract
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic \
  bench/qwen4_frontier/bf16_hpa_ranges.cpp -o /tmp/bf16_hpa_ranges
python3 bench/qwen4_frontier/scan_hc_hpa_coverage.py \
  --fixtures "$HC_FIXTURES" --scanner /tmp/bf16_hpa_ranges \
  --out /tmp/hc_hpa_actual_coverage.json
```

The campaign owner separately builds/runs the HIP probe and binds source commit,
ELF, compiler, command and effective device configuration in its outer receipt:

```sh
hipcc -std=c++17 -O2 -fno-fast-math -ffp-contract=off --offload-arch=gfx906 \
  bench/qwen4_frontier/hc_hpa_probe.cu -o /tmp/hc_hpa_probe
/tmp/hc_hpa_probe --device 0 --reps 8 --t 2560 \
  --w "$HC_FIXTURES/hc-fixtures/blk.0.hc_attn_down.weight.bf16" \
  --x "$HC_FIXTURES/round03-profile-micro/hc2560/hc_l0_attn_down_inject_t2560_k8192.bf16" \
  --w-fnv ad06d24583ff41f0 --x-fnv 2acfe1c7c7b36b39
```

Repeat attn 4096 with X FNV `3e0a78fcabec8a2b`. FFN W FNV is
`4d42e16fe95a7a7a`; FFN X is `e18fd4d98896450c` at 2560 and
`4375d0340a52c361` at 4096. Corresponding SHA-256 identities are in the coverage
receipt. FNV is a historical cross-check, not a replacement for SHA/source/ELF.

Any fullword/intermediate mismatch, nonfinite/unwritten output, guard change,
stale metadata, wrong admission, unexpected mode/half selector or changed fold
falsifies the candidate. Inspect compiled gfx906 ISA and floating modes before
accepting semantic claims. Conversion/register/spill cost may remove the gain.
A faster full-HPA kernel whose dynamic scan erases the advantage has failed the
complete-chain hypothesis. Inconsistent ABBA records require resolving noise.

A positive component still needs actual layer 3/20/39 activations and the full
effective-W inventory before broad claims. A runtime proposal must bind static
metadata to immutable effective W/owner, preserve BF16 authority and 350K KV
capacity, then pass clean cold/append/AgentOps and decode regression gates.
No model-level gain is asserted here.

Only after a complete-chain win, consider per-row X shifts plus stable
compaction of admissible rows. Roughly 7% bad rows versus 85–88% bad slabs motivate
it, but staging/gather/scatter traffic and lifetime may erase the benefit.
Original output/thread mapping determines cyclic K origin and must be preserved
explicitly under gathering. No compaction, row-specific shifts, wider sweep or
runtime integration is implemented in this discriminator.
