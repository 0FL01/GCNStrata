# Fused original-weight neuron tile discriminator

This is an actual layer 10 component, not a model or AgentOps result. The current
production runtime and its arithmetic/session identities are unchanged.

## Question and budget

The measured P1 chain left a recurring compute/transport penalty even after the
serial route planner was removed. Original Q4_K GU in the native mode7 dispatch
uses the R2 global fallback (`iq_kernels.cu`), not the IQ-only LDS mode7 path.
This experiment keeps original weights and the native Q8_1 group boundary while
moving the complete local neuron tile into one CTA:

1. Quantize the already replicated actual input to Q8_1.
2. One CTA per routed entry and 32/64-neuron slice stages the input once in LDS,
   computes original Q4_K gate/up, SiLU, Q8_1 hidden, and original Q5_K down. Only
   down output slices are materialized globally.
3. One deterministic kernel reduces local slices and routed top8 slots.

Each rank still owns 128 original neurons of every expert. At actual T3,
24 entries produce 96 tile32 CTAs or 48 tile64 CTAs per rank on 60 CUs. There is no
route-planner kernel and no cross-CTA synchronization. The existing one-output
current/push8 exchange and shared-once add complete each component step.

The intended win is recurring operator service, not merely four fewer launches.
The principal risks are lost same-expert weight reuse, long serial down row
loops inside each CTA, VGPR pressure, and extra down-slice stores/loads. Tile32
uses 4 output slices per entry; tile64 uses 2. Their complete clean component
cost, local cost and K16 slope decide whether either is useful.

## Numerical contract

GU uses the same per-row logical32 Q4_K terms and reduction as the native R2
fallback. Input Q8_1, SiLU and each 32-value hidden quantization group are retained.
The probe requires all materialized GU/SiLU/Q8 bytes to match the independent
native graph after mapping the grouped plan back into original route slots.
This is an isolation choice for the first fusion screen, not a product requirement
to preserve historical arithmetic.

Q5_K symbols/scales remain the reviewed lossless Down128 representation. Within
a tile, each eight-lane output group accumulates its 32/64 original neurons in
FP32. Tile32 reduces the four resulting slices as `(s0+s1)+(s2+s3)`; tile64 uses
`s0+s1`. Top8 slots use first multiply then ordered FMA. The inter-GPU rank tree
is `(r0+r1)+(r2+r3)` followed by the already gated shared result exactly once.
Tile32 and tile64 are separate deterministic numerical targets.

Acceptance checks include:

- All original GU/SiLU/Q8 bytes; clean/debug output exactness.
- Independent scalar decode of original 256-value Q5_K blocks against the actual
  hidden Q8 image, including original scale/min fields and symbols.
- Exact CPU local slice tree and ordered weighted slots; finite original oracle.
- Same local graph A/B/A; every actual row compared against a separate T1 graph.
- Separate local-graph + CPU-rank-tree full-output oracle, all K1/K16 output slices,
  all ranks, fresh epochs, same graph A/B/A, exact clean/stage outputs.
- Immutable input/bank bytes and allocation canaries after timing.

The original-capture numerical tolerance is the existing P1 component tolerance:
NRMSE≤2e-5 and max absolute error≤2e-4×max(1,max reference). It is not a real-task
quality gate. No canonical KV/session state is represented by this component.

## Build and run

The existing `STRATA_QWEN4_NEURON_SHARD_PROBE=ON` option now also builds
`qwen4_fused_neuron_probe` for q4_lite/gfx906. It links the same maintained libraries
and reviewed P1 probe-only exchange admission. No new benchmark framework.

Full four-rank matched comparison:

```sh
qwen4_fused_neuron_probe GGUF_CSV ACTUAL_CAPTURE_CSV 5 push8 clean
qwen4_fused_neuron_probe GGUF_CSV ACTUAL_CAPTURE_CSV 5 current clean 0,1,2,3
```

Inputs must be actual layer 10 T2/T3/T8 captures, not width prefixes. Each process
compares best moduloEP4(plan64_grid8), best neuron128(plan64), fused tile32 and
fused tile64 in symmetric order. K order alternates per cycle. K1/K16 use one
captured graph/rank and retain every final step output; recurring steps repeat
the same input/routing and do **not** feed output into the next step. The source
prints one-time host costs and launch offsets independently of per-rank GPU time.

`stages` clones add HIP event nodes. Prior P1 measurements showed substantial
instrumentation perturbation, including winner reversal. Clean results are the
performance gate; stage events are diagnostic and must not be subtracted from
clean results to claim isolated transfer time.

Local-only diagnostic for ROCprof, with no exchange or peer-spin kernels:

```sh
qwen4_fused_neuron_probe GGUF_CSV ACTUAL_T3_CAPTURE 32 local tile32 0
qwen4_fused_neuron_probe GGUF_CSV ACTUAL_T3_CAPTURE 32 local tile64 0
qwen4_fused_neuron_probe GGUF_CSV ACTUAL_T3_CAPTURE 32 local neuron 0
qwen4_fused_neuron_probe GGUF_CSV ACTUAL_T3_CAPTURE 32 local ep 0
```

Only the selected visible GPU receives allocations/work. Initial native/debug
oracle kernels precede the explicitly marked clean timing loop; counter analysis
must select the intended clean kernel specialization. Native targets use seven
local kernels, fused targets use three. Report actual register allocation,
occupancy, CU/VALU activity, LDS conflicts and HBM traffic before attributing a
result to memory or arithmetic. No clocks are locked by this executable.

## Lifecycle

The reviewed Chain owns exchange arenas and retained outputs, while borrowing
stable Arm streams/banks. A bounded custom-compute callback replaces only the
seven-node local body with the three-node fused body; strict graph census still
checks every repeated kernel/geometry and prohibits hidden copies/children.
All chain execs die before their FusedRig operands, and all FusedRig objects die
before the Arm streams. Failed joins retain graph/operand ownership until process
teardown. The single-GPU diagnostic applies the same quarantine rule.

## amude handoff: CPU verification only

The gfx906 ELF built and linked on `amude` against the existing chain exchange
object and observation-build libraries. SHA-256:
`e8d153d380fa794e2d5e7c96678cbd49cc2755429e0cc2a86261ee6867e5a451`.
The host-only check parsed the exact original-weight bank (486,539,264 bytes,
hash `4f69ee4b65498d92`) and all three capture widths. The T3 capture has
capacity 8; the probe uses the actual width 3.

```sh
probe=/home/radneon/strata-rd/architectural-frontier-20261211/p1-neuron-fused/qwen4_fused_neuron_probe
weights=/mnt/data-hdd/models/qwen4-35b-a3b-derived-20261208/trunk40.gguf
fixtures=/home/radneon/strata-rd/qwen4-decode-frontier-20261209
t2="$fixtures/moe-w8a8-recon-r8-v1/data/layer10-capture.bin"
t3="$fixtures/ep-window-dflash-bridge-64fd1568/capture-t3/capture/moe-p7-d1-v1-l10-w1-t3.bin"
t8="$fixtures/selected-final-p0/capture-t8/capture/moe-p7-d1-v1-l10-w1-t8.bin"
"$probe" --check-fixtures "$weights" "$t2,$t3,$t8"

# GPU commands for the coordinating agent in its owned GPU window.
"$probe" "$weights" "$t3" 1 push8 clean 0,1,2,3
"$probe" "$weights" "$t2,$t3,$t8" 5 push8 clean 0,1,2,3
"$probe" "$weights" "$t2,$t3,$t8" 5 current clean 0,1,2,3
```

Static gfx906 code-object metadata (all wave64, zero scratch and zero register
spills):

| Kernel | VGPRs | SGPRs | Static LDS bytes |
| --- | ---: | ---: | ---: |
| Tile32 clean | 89 | 34 | 2596 |
| Tile64 clean | 91 | 34 | 2888 |
| Tile32 diagnostic | 81 | 43 | 2596 |
| Tile64 diagnostic | 85 | 43 | 2888 |
| Tile32 reducer | 36 | 12 | 0 |
| Tile64 reducer | 39 | 11 | 0 |

Static resources do not demonstrate attained occupancy or throughput. With
4 waves per CTA, the clean tile's VGPR count permits at most 2 CTAs per Vega20 CU
from the VGPR budget; tile64 at T3 has only 48 CTAs for 60 CUs before considering
any other resource. The down loop iterates 64 times per CTA for both tile sizes.
GPU arithmetic, performance and service lifecycle were not exercised here.
