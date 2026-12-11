# Qwen4 HC staging frontier probe

Research inputs: main `2a8a0972c1e86223309b088d11ec6aef7b48ec1f`; retained
`src/prefill/hc_bf16_clone_kernel.hpp`, `hc_bf16_n4.cu`, and `Gemm::bf16`.
No runtime code, weights, quantization or default dispatch is changed here.

## Hypotheses

1. The default BF16→FP32 hipBLAS fallback may spend material time on a K=8
   staging/barrier loop. A deeper LDS tile can keep the same output mapping,
   cyclic K order, FP32 accumulator and individual `v_fmac_f32` operand order.
2. A four-row injection product can waste work in a generic output tile. Its
   library split-K order must first be established: the old N4 experiment was
   specific to K=10240 and does not qualify Qwen4 K=8192.
3. Neither the old exact clone nor a global FP16 switch establishes exactness
   for current Qwen4 shapes. The installed library is the numerical oracle.

## Reproduction

Run only within the installed operational lease. Build with the same ROCm
headers/libraries as the engine, targeting gfx906 without fast math:

```sh
hipcc -std=c++17 -O2 -fno-fast-math --offload-arch=gfx906 \
  hc_probe.cu -lhipblas -o hc_probe
python3 extract_hc.py /path/to/pack-trunk40 /path/to/fixtures --layers 0,3,20,39
./hc_probe --t 4096 --n 256 --k 8192 \
  --w /path/to/fixtures/blk.0.hc_attn_down.weight.bf16 --reps 6 --rounds 2
./hc_probe --t 4096 --n 8192 --k 256 \
  --w /path/to/fixtures/blk.0.hc_attn_up.weight.bf16 --reps 6 --rounds 2
./hc_probe --t 4096 --n 4 --k 8192 \
  --w /path/to/fixtures/blk.0.hc_attn_inject.weight.bf16 --reps 6 --rounds 2
```

Record executable SHA256, compiler/library identity and all JSONL. The fixture
manifest binds original pack offset, type, shape and exact extracted SHA256.
`--x` accepts captured runtime BF16 activations of exact `T*K*2` bytes. Otherwise
activations are deterministic synthetic finite BF16, explicitly labelled in
output; `--pattern 0..4` changes scale/sparsity/zero patterns. Synthetic results
are not real-activation qualification.

Each arm first compares every FP32 output word to `hipblasGemmEx` and checks a
128-byte output-tail canary. Fast mismatching arms are rejected. Research
mismatches are recorded rather than aborting later arms, so process exit 0 does
**not** mean all arms passed numerical parity. Timing uses two warmups, multiple
calls and forward/reverse order. It is a hot component measurement, not E2E.

Cover real T=2048/2560/4096 and tails (including 1,31,33,255,4095) before any
engine integration. The retained library may choose a different arithmetic
schedule at small T. For accepted dispatch, also require real-activation shadow
comparison, deterministic raw output/state comparison, STOP/reset/restore and
clean matched cold/append E2E, with no decode or residency regression.

The larger tiles use 96*KT entries in LDS: BF16 KT128 =24576 bytes, FP32 KT128
=49152 bytes. Compiler resource/spill reports and measured timing must decide
whether reduced barriers offset lower occupancy. No roofline gain is inferred
from source-level operation counts.

## Actual activation capture

`STRATA_HC_CAPTURE_DIR=/existing/empty/directory` enables a diagnostic-only copy
of layer 0's first cold chunk, for attention and FFN HC. `STRATA_HC_CAPTURE_T`
optionally selects the required actual chunk size (for example 2560); other
chunks are ignored. Four files contain packed BF16 inputs: down/injection share
`K=8192`, up uses `K=256`. File names and stderr receipts encode shape, half,
role and device. Exclusive creation preserves any earlier evidence. The option
refuses F16, extended BF16 and padded input modes; it changes no default math.
Captures synchronize the owner's compute stream and are **not** clean timing
runs. Use a fresh process/directory for a new prompt/shape.

The `xor_*` arms permute LDS row addresses as a reversible function of K. This
keeps global coalescing while reducing staging bank conflicts, without changing
any operand, output mapping, or accumulator sequence. `n4_lds_*` arms compute
only the four useful injection columns with activation/weight LDS reuse; their
split16 arithmetic order is the same as the corresponding direct N4 probe.

## Down + injection fusion probe

For the down shape, `--wi /path/to/blk.0.hc_attn_inject.weight.bf16` compares
joint down+inject computation. The reference and all unfused arms launch their
down kernel then the installed injection GEMM. Fused arms compute injection
only alongside the first 64-column down tile, reusing its staged activations.
Three independent accumulators preserve the observed injection GSU3 sequence;
the final ordered add/add/add/multiply matches the retained injection oracle.
Both output matrices and their tail canaries are checked. Fusion uses no global
partial buffer and does not change the stored model.

## Narrow runtime candidate

Build `-DSTRATA_GFX906_QWEN4_HC=ON` to include the independent production
component `src/prefill/hc_qwen4.cu`. Runtime remains off unless `STRATA_Q4_HC`
is set to `1` (separate down + narrow GSU3 injection) or `2` (fused candidate).
The component is independent of benchmark headers and is compiled HIP C++17,
`-O2 -fno-fast-math`. Only measured T2560/T4096 are admitted; tails retain BLAS.
`STRATA_Q4_HC_REPORT=1` emits per-owner dispatch counts during diagnostic runs.

The call-site binds only main-prefill Qwen4 HC with the admitted actual BF16
weights, shape, contiguous input representation and owned stage storage. It
never intercepts global GEMM, up projection, decode or the MTP drafter. Mode 1
lends the dead FP32 `lo` carve after `gr_silu` consumed it; up consumes separate
`lo16`. This uses 3*T*4 float words without allocation or retaining pointers.
Mode 2 requires no partial storage. Both paths use the existing compute stream
and existing owner lifetime/drain. Launch failure cannot fall back after enqueue.

Runtime implementation is a candidate: the component micro does not discharge
its matched E2E and lifecycle qualification. Only a mode with those gates passed
may become a selected production setting.

### Production component parity

The `qwen4_hc_parity` target links the exact same `strata_qwen4_hc` object as
`strata`, rather than the research header. With an admitted lease and fixtures:

```sh
STRATA_Q4_HC=1 ./build/qwen4_hc_parity --mode 1 --device 0 --t 4096 \
  --down /path/to/fixtures/blk.0.hc_attn_down.weight.bf16 \
  --inject /path/to/fixtures/blk.0.hc_attn_inject.weight.bf16 \
  --x /path/to/capture/hc_l0_attn_down_inject_t4096_k8192.bf16
```

Repeat with mode 2, T2560 and the FFN fixtures/captures. It checks every down and
injection FP32 word against the original hipBLAS calls, immutable inputs,
boundary canaries and the bounded dead-lo scratch prefix. A same-stream copy
consumes down before injection lends its scratch, mirroring the production
`gr_silu`/separate-`lo16` lifetime. It also checks captured-graph replay, a
separately labelled changed-input graph case, and no-write refusals for
unqualified T, misaligned weights and overlapping/undersized scratch. Any bit
mismatch fails; no-argument CTest skips before a GPU operation because these
actual captured inputs are supplied by the qualification harness.

Source lifetime audit: `carve` allocates `lo` and `lo16` separately;
`gr_silu_kernel` reads const FP32 lo and writes lo16; the HC up projection reads
lo16; no other callback or later consumer reads FP32 lo. The call-site explicitly
checks that Gemm's stream is `m.cs` and excludes the optional HC upmix route.
The existing public-run owner drain remains responsible for scratch lifetime.
Actual generated `build-frontier/build.ninja` on amude, inspected after root's
configuration, has `-O3 -DNDEBUG -std=c++17 --offload-arch=gfx906 -O2
-fno-fast-math` for this object: final `-O2` overrides global Release `-O3`, and
no fast-math flag remains enabled. `CMAKE_HIP_FLAGS` is empty.

## One bounded fusion follow-up: LDS injection state

Initial fused BF16 K16 is exact on captured attention/FFN inputs, but component
measurements favor separate down + narrow N4. The retained ELF metadata explains
a concrete regression mechanism. Down has 30 VGPR / 30 SGPR / 3072 bytes LDS;
fused has 38 VGPR / 40 SGPR / 3200 bytes LDS. Both have zero spills/private
scratch. With gfx906 wave64 VGPR allocation rounded to four, the VGPR-only
ceiling changes from eight to six waves per SIMD (32 to 24 waves per CU). This
is a theoretical resource bound, not a measured occupancy counter.

Static ISA also expands from 547 instructions / 128 FMAC / 9 execz branches for
down to 1301 / 203 / 81 for fused: selecting a GSU accumulator and multiplicand
order inside every unrolled FMA duplicates control flow. Every down CTA pays
the register footprint although only the first output-column tile injects.
Compact original metadata and ISA counts are in `receipts/initial_hc_*`.

The single new `fused16_lds_state` research kernel keeps all three injection
states in 1536 bytes of LDS, loads/stores one active state per K16 tile, and
executes injection's ordered loop after the independent down loop. Two operand
selects precede one FMAC, preserving even operand ordering. Down/injection
sequences and final GSU3 sum are unchanged. Expected LDS is 4736 bytes; compiler
resource output and actual-input parity must confirm the new compiled kernel.
No runtime code is changed by this experiment.

After CPU compilation outside a clean E2E timing window, audit the resulting
binary before GPU execution:

```sh
python3 audit_hc_resources.py ./hc_probe ./hc-resource-followup.json \
  --keep 'fused16_lds_state|tile_fused<16, unsigned short, false>|tile<16, unsigned short, false>|n4_lds<3, 16>'
```

Then use the same actual `--w`, `--wi`, `--x`, T and two reversed timing rounds
as above, adding `--focus 1`. This retains only four arms: library pair, initial
fusion, current separate down+N4, and the one LDS-state prototype. No larger
fusion sweep is needed to falsify this mechanism. Resource auditing uses only
CPU ELF tools, copies bundles into a private temporary directory and removes
that directory after saving the compact JSON receipt.
