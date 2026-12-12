# Paired HC body discriminator (research only)

`hc_native_pair` is an excluded HIP test target. It builds FLOW3 and both
candidates into one ELF; it does not select a new arithmetic in the server.
The reusable `launch_pair` in `src/kernels/cuda/qwen4_hc_native_pair.cuh`
uses the private HC5 primitives, not an external HIP ABI. In a runtime TU,
include it after the primitives, outside their enclosing namespace. Admit the
specific kernel once on each device **before** capture as in `admit()`. Keep
separate sync words and workspace for each concurrently live read.

- T2 only. Down/Inject codes are contiguous `[260][256][32]` int8 with
  parallel FP16 scales `[260][256]`, Up `[8192][8][32]` / `[8192][8]`.
  Preserve codes exactly. XN is caller-owned FP32 `[2][8192]`; additional
  workspace is two aligned signed-byte planes `[2][8192]` and 8 floats
  (32,800 bytes). Do not use partial residual overlap. Exact `R_out == R`
  and disjoint output are tested. With no pending injection R is retained.
- Existing FLOW3 norm and residual publication. Quantize **rounded XN** at
  maxabs/32639 per channel, not pre-RMS gamma products. One physical wave per
  Down/Inject row shares weights across tokens. Apply each G32 weight scale
  before FP32 FMA with its channel activation scale and wave64 reduction.
  `paired_down` retains the FLOW3 BF16 Up. `paired_both` instead packs the
  hidden vector locally per CTA, reduces eight scaled G32 dots and applies
  the common G256 activation scale. Each arm writes mixed FP32 and Q8_1.
- 65 producer CTAs (first eight publish norms), then 128 consumers. Reuse
  `one_signal`, `one_wait`, `one_reset` in their original order, one Down
  completion count for both tokens. No new polling loop, grid barrier,
  last-arrival work distributor, or backwards dependency. As with HC5 the
  hierarchy relies on lower-index producer dispatch on this target, not a
  general forward-progress guarantee. Require 60-CU gfx906 wave64, nominal
  residency for the full native grid and >=3 CTAs/CU for the hybrid.
- CPU preflight checks actual Swift BF16 weights against rounded GGUF,
  integer decomposition, every fixture G32 dot and finite own outputs. It
  starts from captured R_after and rs. The untimed GPU oracle independently
  quantizes activations, uses scalar signed products, staged reductions,
  shared existing norm/BF16 Up and a separate native quantizer. Require
  exact residual, XN, rs, lo, inject, mixed and Q8 bytes, independent MoE
  quantizer agreement, eager/graph, alias A/B/A and replay after timing.
  Compare FLOW3 to the recorded outputs. GGUF FP32 error is diagnostic only.

## Isolated amude lab

From `~/strata-rd/swift19-hc`, `source` is the research source, `llama` is
an existing local llama.cpp checkout. `build.sh` configures Release Ninja,
ROCm 7.14, gfx906, `STRATA_HIP_GFX906=ON`, `STRATA_GFX906_QWEN4_HC=ON`,
`STRATA_GEOMETRY=q4_lite`, `STRATA_BUILD_TESTS=ON`, with the same project
options as the Swift19 Down lab. It only builds `hc_native_pair`.

```bash
set -eu
frames=../architectural-frontier-20261211/evidence/e12-hc-capture-t2-r0/01-hc-capture/hc-capture
pack=~/models-nvme/swift-qwen4-derived-r12-20261212/pack-trunk40
# trunk40.gguf is a symlink to the Swift GGUF beside this pack.
nice -n 10 python3 -B source/bench/qwen4_decode/hc_q8_offsets.py trunk40.gguf --frames "$frames" >q8.offsets
nice -n 10 ninja -C build -j 2 hc_native_pair
for a in "$frames"/*w5-t2.bin; do
    HC_CPU_ONLY=1 HIP_VISIBLE_DEVICES=-1 nice -n 10 build/hc_native_pair "$pack" "$a" "${a/w5/w6}" 3
done
```

The T2 A/B windows are archived E12 body inputs, **not a fresh R18 GPU
capture**. Both layer-0 attention windows match Swift GGUF embeddings in all
four streams. All 16 norms match Swift and all 320 body HC tensors matched
between the E12 and Swift trunk GGUFs. Later layer inputs exercise real
pending injection but are not claimed to be new Swift trajectories.

For a separately authorized GPU lab only, from the same directory with the
same shell variables, start with one pair. No GPU run is part of the build.

```bash
a=$frames/hc-p7-d0-v3-l3-h1-w5-t2.bin
STRATA_HC5_Q8=1 STRATA_HC_ONE_UPT=1 STRATA_HC_FORWARD_DIRECT=1 HC_PAIR_GPU=1 \
    build/hc_native_pair "$pack" "$a" "${a/w5/w6}" 9 0 32
```

Cycles are bounded to 3–64, graph repetitions to 1–80. Time repeated
same-frame graph reads in rotating forward/reverse order, with oracle and
readbacks outside event intervals. This is a cache-warm component screen,
not a model throughput estimate. Seek <=28 us on both halves before a clean
model comparison. Do not select this for serving without a coherent own
T1/Tn, rollback, state, task and capacity qualification.

## R1: move Up reads off the post-Down chain

`~/strata-rd/swift19-hc/timing.log` (R0, `e75cf5e2`): eight actual paired
body fixtures, nine forward/reverse cycles each, 32 graph nodes per replay.
Median of fixture p50s: FLOW3 40.210, paired_down 36.122, paired_both 32.397
us (31.205–32.485). All eight passed the own gates. Reaching 28 us requires
another 4.397 us (13.57%). The 3.725 us hybrid-to-native difference includes
occupancy, packing and the Up implementation; it is **not** an Up stage time.
R0 contains no measured per-stage breakdown.

The R0 disassembly has four sequential weight/scale loads, each followed by
a divergent XN read and wait. No Up weights are requested before the Down
acquire. The hidden image is read 64 times per token (128 KiB total), but
it's two cache-hot 1 KiB rows. A single shared pack would need cross-CTA
publication after all 256 hidden values exist. Keep the existing synchronization
hierarchy and test overlap instead. The extra 4,456,448 logical Up weight bytes
for two tokens are now issued before acquire; not a claim of DRAM traffic or
of latency saved. Step through these additional arms against `paired_both`:

1. `early_up`: prefetch all four G32 groups/lane into registers; load XN
   coalesced after acquire into 512 B LDS using the existing peak barrier.
   Explicit separate multiply/add preserves R0's rounded gate product.
2. `local_norm`: keep the same two ordered float4s per thread across RMS,
   store XN and pack directly from registers. Removes one CTA barrier and
   64 KiB of global XN rereads across the eight norm items.
3. `down2`: also unroll Down by two channels without changing FMA order.

HIP 7.14 gfx906 Release: all three 64 VGPR, 0 scratch/spills, four waves per
SIMD, 1,588 B LDS/CTA. First prototype held XN in four registers and spilled
8 VGPR (20 B scratch/lane); not selected. Device ISA confirms eight
`global_load_dwordx4` and four `global_load_ushort` before the first wait in
all three arms, vs zero on R0. Require exact R0 A and B including both Q8
components, the independent oracle, alias and occupancy checks. Hardware
execution remains a separate gate.

`HC_PAIR_TRACE=1` also runs five **untimed** `paired_both` diagnostic launches
on frame A and validates outputs. `r0_landmarks_us` gives the last thread-zero
marks from the earliest CTA entry at 40 ns/tick; norm/Down precede publication,
Up marks acquire, packed hidden, and Q8 before reset. These are not globally
synchronized phases. The per-CTA pack interval includes hidden load and both
barriers. A max below 4.397 us argues against pack elimination alone under a
fixed schedule, even before adding a publisher. Marked loads/stores can skew
results. Use unmarked event timings for the decision.

R0 measured mixed relative L2 vs GGUF FP32 (32 rows): median/max 0.00523%/
0.01866%, vs FLOW3 0.05470%/0.12921%. XN and visible arrays must be finite,
including hidden and residual; Q8 scales and sums must also be finite. A lone
NaN hidden value could be ignored by maxabs and encoded to zero in R0. R1
propagates an invalid hidden group through a nonfinite scale rather than
silently dropping the bad code. Do not treat this as comprehensive input
validation. The finite CPU fixture diagnostic found max |mixed| 12.95 and
max |G32 sum| 18.37, far below FP16 saturation. Its FLOW3 comparison changed
1,205/65,536 rounded Q8 codes; `native_vs_FLOW3` reports actual GPU deltas
on a future run. No assertion of trajectory parity or task qualification.

On an authorized idle GPU lab only, from `~/strata-rd/swift19-hc-r1`:
`bash bench19r1.sh` checks the ELF, runs a traced gate and then all eight
unmarked comparisons into a new `run.*` directory. No lifecycle commands.
