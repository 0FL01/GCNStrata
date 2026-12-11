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

## r1 hardware result: monolithic fusion rejected

The coordinating agent's actual-weight `e8d153d3…` runs completed all local
and K1/K16 gates for both transports and all three widths. Raw receipts on
`amude` are in `/home/radneon/strata-rd/architectural-frontier-20261211/evidence/`:
`fused-{push8,current}-r1.jsonl`, their execution JSON, and the isolated rank-0
`fused-{ep,neuron,tile32,tile64}-pmc{0,1,2}-r1/amude/*_counter_collection.csv`.
Clean recurring GPU slopes, µs per component, 10 samples per K:

| Transport / width | Modulo EP4 | Neuron128 | Tile32 | Tile64 |
| --- | ---: | ---: | ---: | ---: |
| Push8 / T2 | 92.37 | 85.69 | 124.97 | 156.43 |
| Push8 / T3 | 112.51 | 106.82 | 139.53 | 167.10 |
| Push8 / T8 | 216.31 | 210.21 | 329.29 | 335.16 |
| Current / T2 | 106.33 | 93.81 | 131.15 | 163.33 |
| Current / T3 | 133.17 | 127.24 | 151.67 | 185.01 |
| Current / T8 | 256.30 | 264.99 | 380.87 | 385.13 |

Push8 T3 Tile32/Tile64 lost 31%/56% against Neuron128. Separate max-rank
local medians were 84.88/73.68/106.72/155.76 µs (same column order), versus
85.12/73.36/106.72/156.08 in the Current run. The deficit exists without
transport; subtraction from the full chain is not a transfer measurement.

Isolated rank-0 T3 clean dispatches (median of the last 16 matching timed
full-grid replays; `pmc0` timing/waves/VALU, `pmc1` LDS, `pmc2` external reads):

| Kernel | µs | CTAs | SQ waves | VALU instructions | LDS instructions / conflicts | External reads (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EP4 native GU | 24.40 | 1024 | 4096 | 1,134,592 | 103,936 / 0 | 2.983 |
| EP4 native Down | 24.48 | 2048 | 8192 | 1,050,624 | 93,184 / 0 | 1.807 |
| Neuron128 native GU | 21.76 | 768 | 3072 | 960,512 | 89,088 / 0 | 2.374 |
| Neuron128 native Down | 15.68 | 1536 | 6144 | 833,536 | 34,816 / 0 | 1.574 |
| Tile32 fused | 93.52 | 96 | 384 | 2,137,344 | 111,936 / 49,152 | 3.943 |
| Tile32 reducer | 4.80 | 24 | 96 | 11,520 | 0 / 0 | 0.394 |
| Tile64 fused | 144.16 | 48 | 192 | 1,941,024 | 73,632 / 49,152 | 3.949 |
| Tile64 reducer | 3.20 | 24 | 96 | 6,912 | 0 / 0 | 0.198 |

- **Parallelism:** 60 CUs × 40 wave slots is 2400 waves. The profiler reports
  92 allocated VGPRs per wave for each fused kernel; HIP reports 2 active
  256-thread CTAs/CU for both. That is at most 8 waves/CU (20%), with tighter
  T3 grid-wide instantaneous ceilings of 384/2400 = 16% and 192/2400 = 8%.
  Tile64 can populate at most 48/60 CUs. These are bounds, not attained
  occupancy or utilization. Native GU/Down have 48/36 allocated VGPRs in
  Neuron128 (VGPR-only caps of 20/28 waves per CU). Native wave counts include
  empty group-grid rows: T3 had 24 routed slots but only 16 unique experts on
  each Neuron128 rank; rank-0 EP4 had 7 slots in 5 groups. The native grid still
  distributes output rows independently; the fused grid serializes 64 Down
  row groups per CTA.
- **Memory:** 32/64-byte `TCC_EA_RDREQ` transactions give an external-read
  estimate (`64×RDREQ − 32×RDREQ_32B`; the 32-byte counter was zero in these
  samples). `TCC_EA1` independently gave nearly the same estimates; do not
  add the two. Reads for just the profiled major kernels were ~3.95 MB for
  Neuron128 GU+Down vs ~4.34/~4.15 MB for Tile32/64 including the reducer.
  This is ~105/~44/~28 GB/s read traffic per corresponding dispatch time,
  not aggregate HBM bandwidth (writes not included; not an overlap model).
  Tile64 moves less than Tile32 yet takes much longer. Fused core TCC
  hits+misses were ~496k/~290k; native Neuron128 GU+Down ~187k: many more
  requests, not a comparable rise in external bytes.
- **VALU/LDS:** fused VALU work per wave was 5566/10110 vs 313 for native
  Neuron128 GU and 136 for Down (native denominators include empty waves).
  Tile64 issued ~9% fewer total fused VALU instructions than Tile32 but ran
  ~54% longer. Fused LDS conflicts were identical; LDS wait events were
  ~21.3k for Tile32 vs ~8.5k for Tile64. Conflicts may cost time but do not
  explain the ranking. Measured counts and grid shape support serialized
  work with too few waves to hide latency, not greater HBM volume alone.
  Native Neuron128's route plan alone took 12.08 µs in this profile, leaving
  a plausible target for plan bypass without giving up output parallelism.

## r2 Split32: separate the two grids

`split32` removes the route plan and the global FP32 GU/SiLU planes, but stores
one Q8_1 image (144 bytes per routed entry). A separate CTA grid reads the image
and performs one group of 32 original output rows per entry. Down issues two
packed low words and one packed high word per lane using existing lossless
Down128, not a new layout. It folds groups with the native FP32 order, then uses
the native ordered top8 reduction. At T3, each rank launches 96 GU32 CTAs and
1536 Down CTAs; no Down CTA loops over the other 63 row groups. Four kernels
replace the native seven. The split path gives up native grouping reuse whenever
an expert is shared across tokens, and the 96-CTA GU grid is still limited at T3;
this is a discriminator, not a speed claim.

Existing diagnostic gates require GU/SiLU/Q8 parity with native, exact Down128
per-entry outputs and weighted local partials, exact A/B rank-tree references,
T1/batched parity, canaries and K1/K16 repeatability. A GPU run is needed to
execute those gates. The new ELF compiled/linked on `amude` reusing r1's chain
object and libraries and parsed all three fixtures bit-for-bit identically to
r1 without touching `/dev/kfd` or `/dev/dri` under `strace`. Static gfx906
wave64 resources: GU32 clean 86 VGPRs / 22 SGPRs / 2560 B LDS; GU32 debug
84 / 32 / 2560 B; Down 20 / 20 / 0 B. All have zero scratch and spills. Down
is no longer VGPR-limited below the 10 waves/SIMD hardware cap from 20 VGPRs
alone; attained occupancy and timing are unmeasured.

Use the same `weights`, `t2`, `t3` and `t8` definitions above. Run only in the
coordinating agent's owned GPU window; omit `split32` to keep the r1 comparison
arms. With `split32`, the chain compares modulo EP4, native Neuron128 and the
split variant in the same process, excluding the monolithic variants.

```sh
probe=/home/radneon/strata-rd/architectural-frontier-20261211/p1-neuron-split/qwen4_fused_neuron_probe
# SHA-256: 8bdaf7831c75a132fbbfeefc771529a61cb853521092bc4a68e7806384b620e1
"$probe" --check-fixtures "$weights" "$t2,$t3,$t8"
"$probe" "$weights" "$t3" 1 push8 clean 0,1,2,3 split32
"$probe" "$weights" "$t2,$t3,$t8" 5 push8 clean 0,1,2,3 split32
"$probe" "$weights" "$t2,$t3,$t8" 5 current clean 0,1,2,3 split32
"$probe" "$weights" "$t3" 16 local split32 0
```
