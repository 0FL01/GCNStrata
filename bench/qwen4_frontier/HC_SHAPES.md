# Smaller HC chunks: bounded exact-shape discriminator

Status: 12 host/UBSan test groups passed; no new device timing or runtime admission.
The target is to remove the HC fallback penalty from a later pipeline-policy
experiment. This file does not claim that smaller initial chunks eliminate
pipeline fill, or that a faster HC pair makes a smaller chunk faster end to end.

## Mechanism and open arithmetic condition

`src/prefill/hc_qwen4.cu::measured_rows` admits only T2560/T4096. Mode 1 dispatches
the BF16 K16 64x32 down kernel and the K16 GSU3 narrow injection plus ordered
three-way merge. The public runtime gate remains unchanged in this patch.

The kernels already have explicit final-token bounds. Down stages inactive
rows from the last valid token and only stores valid rows. Its K8192 order is
cyclic at origins 0/128/256/384 for the four output-column tiles; T does not
enter that order. Injection assigns each K16 block to split `(k/16)%3`, folds
each split in increasing K order, then adds the three partials in fixed order.
Its partial/output stores use the absolute token row and a T guard. Therefore
the source permits the requested tails without an indexing rewrite.

The remaining condition is the installed hipBLAS selection at each shape.
`Gemm::bf16` calls transposed-W/nontransposed-X `GemmEx`: N256 or N4, T,
K8192, packed BF16 operands, FP32 output/compute, alpha1/beta0, default
algorithm, leading dimensions K/K/N. The gfx906 compatibility header maps
this call directly to hipBLAS; math/workspace compatibility setters are no-ops.
The probe repeats these arguments with the pinned runtime libraries.

The retained BF16 catalog contains both a GSU1 64x32x8 family and a GSU3
128x32x16 family. This is a catalog observation, not evidence of selection at
the new T. Smaller T or a final row can select another family or edge path.
For every accepted shape, require the actual solution-name/argument receipt,
full-word down and injection parity, and later runtime state qualification.
A different kernel name requires checking its K order and merge against the
candidate; a matching name alone is insufficient numerical evidence.

The falsifier is immediate: any changed FP32 word rejects the shape. A slow
pair with exact output rejects the performance hypothesis for that shape.
The probe does not search alternative split counts or substitute FP16/HPA.

## Standalone implementation

`hc_shape_probe.cu` directly includes the unchanged production
`src/prefill/hc_qwen4.cu` into its own executable. It invokes the two internal
launchers only within the bench, allowing unqualified shapes without changing
the engine's public gate. No benchmark kernel copy can drift from production.

Only eight T values are accepted: 512, 1024, 1792, 2047, 2048, 2560, 4095 and
4096. The latter measured points are controls. Inputs are exact W256x8192,
Wi4x8192 and a full captured X4096x8192, all packed BF16. Their full-file
legacy FNV pins are required, and the program records both full-source and
selected-prefix identity. The outer packet must also retain SHA256, pack and
capture provenance; FNV is an existing fixture identity check, not a substitute
for that stronger binding.

The first T rows are uploaded to an exact-sized guarded allocation. This is
an actual captured-prefix replay, not a newly captured small-chunk trajectory.
Attention and FFN must use their own corresponding W/Wi/X fixtures.

Validation includes:

- NaN poison before reference/candidate and fresh replays; every down and
  injection output word is compared and must be finite. A missing write cannot
  pass by retaining a previous output.
- Prefix/suffix guards and full readback equality of W, Wi and the uploaded X.
  Injection partials must be finite and bounded.
- An untimed lifetime witness copies completed down on the same stream before
  injection reuses its first `12*T` FP32 words. The remainder of down must be
  unchanged, modeling the existing separate `lo16` consumer seam.
- Forward/reverse ABBA pair timing, with validation and input checks outside
  event and host intervals. Each timing record is emitted only after its last
  timed output and a fresh poisoned replay pass. Any failure exits nonzero and
  cannot emit the terminal PASS summary.

Timing uses private partial storage and covers down plus injection kernels and
merge only. It does not include HC up, normalization, `gr_silu`, PP transport,
or an artificial down-output copy. The separate untimed dead-lo witness proves
its bounded reuse; it is not included in the speed number. One stream's event
duration and enqueue-to-completion host duration are reported separately.
No GPU interval sum is presented as request wall time.

## Owner's build and first hardware matrix

Build in the next allowed CPU window, using the same compiler, headers,
libraries and gfx906 flags as the native binary. Record source/ELF and dynamic
library identities in the private packet; this bench has no CMake/runtime edit.

```sh
hipcc -std=c++17 -O2 -fno-fast-math --offload-arch=gfx906 \
  bench/qwen4_frontier/hc_shape_probe.cu -lhipblas -o hc_shape_probe
```

CPU fixture validation uses `--check-only 1` and returns `CPU_INPUTS_ONLY` before
any HIP call. A no-argument invocation returns 77 before any HIP call.

```sh
./hc_shape_probe --t 2048 --device 0 \
  --w DOWN_BF16 --wi INJECT_BF16 --x4096 CAPTURE_X4096_BF16 \
  --w-fnv DOWN_FNV16 --wi-fnv INJECT_FNV16 --x-fnv FULL_X4096_FNV16 \
  --check-only 1
```

Under the owner's existing hardware lease, first obtain selection diagnostics
for each T with the same arguments and `--dispatch-only 1`. Only two library
GEMMs run, and the terminal status is `BLAS_DISPATCH_ONLY`, not candidate PASS.
`TENSILE_DB=0x8000 ROCBLAS_LAYER=2` records selected names and replayable BLAS
arguments. AMD documents these in the
[Tensile environment reference](https://rocm.docs.amd.com/projects/Tensile/en/latest/src/reference/environment-variables.html)
and [rocBLAS logging reference](https://rocm.docs.amd.com/projects/rocBLAS/en/docs-7.0.2/how-to/logging-in-rocblas.html).
Keep these logs private. No skip-launch or solution-override option is needed.

For clean pair measurements, remove observers/debug environment and use
`--reps 6 --rounds 2` with neither diagnostic option. The driver refuses common
logging/serialization observers during timing. The outer packet still owns the
full resolved environment, deadline, device lease and recovery.

Bound the first matrix as follows:

1. Both attention and FFN controls at T4096 and T2560. A failed control stops
   the campaign pending source/library/input identity reconciliation.
2. Both halves at T2048 and T1792, which address the observed smaller-pipe HC
   fallback directly. Each shape is independently accepted or rejected.
3. Both halves at T1024/T512 and tails T2047/T4095. Retain negative results;
   do not reinterpret a failed shape using a different reference or split-K.

This is sixteen bounded pair invocations and eight solution-name diagnostics;
solution selection depends on the shared geometry, while both actual operand
sets still receive full parity/timing. Reverse execution order on a confirmatory
run only for a promising point; this is not a variant sweep.

## Pipeline interpretation and next gate

For identical stages with per-chunk service `p(C)=a*C+b`, an ideal S-stage
flowshop has makespan `sum(p(C_i)) + (S-1)*max(p(C_i))`. Its fill term depends
on the largest chunk, not just the first one. A small ramp followed by the same
maximum chunk does not remove that term. The real engine also has unequal
owners, callbacks, queue gaps and shape-dependent kernels, so the formula is
a hypothesis model rather than measured utilization.

Removing HC fallback may change `p(C)` enough to make a uniformly smaller
chunk worthwhile. More chunks still pay fixed expert/launch overhead more
often. The parent-reported pipe192/128 regression is therefore a confounded
screen while those sizes lose HC fastpath, not proof that either pipe will win
after this change. Do not estimate recoverable wall time by summing overlapping
HC owner intervals.

Only after actual-prefix device parity and repeatable pair gain should a
separate runtime patch admit the exact successful T values. That patch needs
the actual production component/lifetime oracle, corresponding small-chunk
captures, full owner/raw-MTP/state/STOP and clean cold/append qualification at
the same policy. Then compare pipe policy in its own matched experiment,
retaining model/quantization, all experts, 350000 capacity and a decode guard.
Neither runtime admission nor policy selection is changed here.

## CPU closure

`python3 bench/qwen4_frontier/test_hc_shapes.py` compiles the actual host driver
against a memory-only backend with UBSan. Fault injections cover missing down
and injection writes, bit changes, reference NaN, payload/guard corruption,
late timed corruption and observer contamination. Independent finite mapping
checks cover all output owners, K origins, GSU3 sequence and both tails. This
tests protocol/address closure, not HIP compilation or numerical GPU behavior.
Source hashes and scope are recorded in `receipts/hc-shapes-cpu.json`.
