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

## Swift21: W8 + W4 against high A8 (component only)

Mode 6 `comp_high8` starts from R1 `local_norm` (4). Both retain early
immutable Up Q8 loads and the same XN, activation pack, LDS and publication
order. The extra Up correction is read in the projection, not held across
acquire. No new wait, barrier, CTA, or activation plane. Retain all six
original arms for the same-ELF comparison including `FLOW3` (0).

For each original GGUF G32 compute `e = BF16_RNE(s*q) - s*q`, verify the
BF16 words against the real pack, and store `d = half(4096*maxabs(e)/7)`
with signed `r = clamp(rne(e*4096/d), -7, 7)` (zero for zero residual).
Reject nonzero scale underflow and nonfinite scale. Low/high nibbles of byte
j encode r[j] and r[j+16]. Total 52 B/group, versus 34 native or 64 BF16.
For `A=256H+L` the new group value before activation scaling is
`fma(dot(r,H), d/16, s*dot(q,A))`. Ignore r×L. Left-aligning each nibble
produces signed byte 16r, so eight extra dot4 use unchanged H with scale
d/256. An independent staged scalar oracle sign-extends each nibble and
extracts H from the full quantized activation instead. The W4 approximation
is **not** exact BF16 arithmetic.

`bf16_weight_error` reports squared norms against the verified BF16 values;
aggregate before taking the square root. `cpu_*_vs_FLOW3` compares host lo,
inject and mixed to captured BF16 outputs using captured R_after and rs;
host Q8 sensitivity is not a GPU byte gate. On device, `*_vs_FLOW3` uses
same-ELF FLOW3, itself checked against capture. Unqualified arm names in
`error` still refer to the original GGUF FP32 reference. Admission requires
at least 193 resident CTAs for mode 6. Retain the staged, alias, replay,
standalone Q8 and post-timing exact checks; compare XN, rs and residual to
FLOW3 but do not require corrected projections to equal uncorrected ones.

### CPU screen, amude `~/strata-rd/swift21-comp`

ROCm 7.14 Release gfx906, HIP disabled at execution. The fourth early Q8
record in mode 6 cost one VGPR spill (8 B scratch/lane), so prefetch only
three and fetch the fourth after acquire. Final modes 4/6: SGPR 26/30,
VGPR 64/64, no scratch or spills, four waves/SIMD, LDS 1588 B/CTA. Static
ISA dot4 sites 96/144, s_barrier sites 10/10. Nominal 240 CTAs across 60
CUs; not a runtime occupancy check. ELF SHA256
`cfa44771bf1c6dc513c6bad8f24c1566a4a6e3bcf5112b14f2a942f714f68ee8`.
Two independent eight-pair host passes produced identical logs, SHA256
`f1257f5ccbbf223b7d0bdafd172fd7f896c4013215c363205e9fe1db3502247a`.
24 tensors, 33,816,576 weights: pooled BF16-relative L2 0.141802% raw,
0.017797% corrected. 32 rows, host relative L2 vs captured BF16 FLOW3:

| output | local_norm median / max % | comp_high8 median / max % |
|---|---:|---:|
| lo | 0.062340 / 0.105691 | 0.008018 / 0.020530 |
| inject | 0.033678 / 0.183659 | 0.003075 / 0.031047 |
| mixed | 0.055786 / 0.129825 | 0.012291 / 0.030381 |

Host changed rounded codes 1205 vs 274 of 65536. No GPU execution,
latency measurement, task qualification or deployment. Historical R19
`201ba02a` paired medians FLOW3/local_norm 40.255/30.640 us are context,
not timings of this ELF. Use the same-ELF controls below.

```bash
# Bash, from ~/strata-rd/swift21-comp, existing configured tree
set -eu
frames=../architectural-frontier-20261211/evidence/e12-hc-capture-t2-r0/01-hc-capture/hc-capture
pack=~/models-nvme/swift-qwen4-derived-r12-20261212/pack-trunk40
HIP_VISIBLE_DEVICES=-1 CCACHE_DISABLE=1 nice -n 10 ninja -C build -j2 hc_native_pair
for a in "$frames"/*w5-t2.bin; do
  HIP_VISIBLE_DEVICES=-1 HC_CPU_ONLY=1 nice -n 10 build/hc_native_pair "$pack" "$a" "${a/w5/w6}" 3
done
```

```bash
# ONLY in a separately authorized idle GPU lab, same Bash variables
set -eu
echo 'cfa44771bf1c6dc513c6bad8f24c1566a4a6e3bcf5112b14f2a942f714f68ee8  build/hc_native_pair' | sha256sum -c -
unset HC_CPU_ONLY HC_PAIR_TRACE
export STRATA_HC5_Q8=1 STRATA_HC_ONE_UPT=1 STRATA_HC_FORWARD_DIRECT=1 HC_PAIR_GPU=1
out=$(mktemp -d ./run.XXXXXX)
a=$frames/hc-p7-d0-v3-l3-h1-w5-t2.bin
build/hc_native_pair "$pack" "$a" "${a/w5/w6}" 3 0 8 >"$out/gate.log"
for a in "$frames"/*w5-t2.bin; do
  build/hc_native_pair "$pack" "$a" "${a/w5/w6}" 12 0 32 >>"$out/timing.log"
done
grep -E '"kind":"(admission|cost|closure|native_vs_FLOW3)"' "$out/timing.log"
```

### Swift21 R1 — preserve the first XOR4 rounding edge

`swift21-comp/run01/gate.log` stopped after `paired_both` A/B statistics,
before its staged oracle passed, **not** in `comp_high8`. Both earlier arms
passed in-place. The eight mixed error summaries (rel/max for four rows) match
R19's passing L3 half1 gate. The failed log lacked a first mismatch, so the
following discrepancy is identified statically, not a device rerun.

For the first Up reduction on native controls, R19 and Swift21 device ISA
shuffle a rounded product and use `v_fma_mix_f32` to accumulate it with
the local product. R19's oracle also fused the low lane into the rounded
high lane. Adding optional compensation inside `oracle_block` prevented
that contraction: Swift21's oracle added **two rounded products**. Pin the
intended `fma(dot[j], scale[j], rn(dot[j+4]*scale[j+4]))` explicitly on both
sides. W4 instead adds two independently corrected groups, each already
rounded by its residual FMA. Keep scalar independent dots and exact byte
checks. `first_mismatch` gives arm/window for the staged gate, first array,
flat index, values and bits on stderr (lhs staged, rhs paired).

CPU-only Release build `~/strata-rd/swift21-comp-r1` on amude, HIP 7.14
and gfx906. The changed rounding alone affects 230495/1048576 first pairs
and 52616/262144 scaled Up outputs on host, including 4222/32768 Up outputs
on L3 half1. Host activations and exp are not a GPU oracle. Both complete
passes matched SHA256 `82279de426b4af2a20e7c7014d2235a2aa4f9c8be17e8112bce2f15feb575620`;
1205 vs 274 changed Q8 codes. Mode 6 disassembly unchanged vs Swift21;
modes 2–5 differ only by swapping the two multiply operands and half selector
on four mixed FMAs per kernel. Modes 4/6 still 64 VGPR, 1588 B LDS, zero
scratch/spills and four waves/SIMD. No device replay in this revision.

```bash
# Bash, ONLY in a separately authorized idle GPU lab
set -eu
cd ~/strata-rd/swift21-comp-r1
echo '75f739f60ed381a86aeaaa145097365c97e3a48f5bbb3b45483747192b8d5772  build/hc_native_pair' | sha256sum -c -
frames=../architectural-frontier-20261211/evidence/e12-hc-capture-t2-r0/01-hc-capture/hc-capture
pack=~/models-nvme/swift-qwen4-derived-r12-20261212/pack-trunk40
unset HC_CPU_ONLY HC_PAIR_TRACE
export STRATA_HC5_Q8=1 STRATA_HC_ONE_UPT=1 STRATA_HC_FORWARD_DIRECT=1 HC_PAIR_GPU=1
out=$(mktemp -d ./run.XXXXXX)
echo "$out"
a=$frames/hc-p7-d0-v3-l3-h1-w5-t2.bin
build/hc_native_pair "$pack" "$a" "${a/w5/w6}" 3 0 8 >"$out/gate.log" 2>&1
grep PASS_OWN_REPLAY "$out/gate.log"
for a in "$frames"/*w5-t2.bin; do
  build/hc_native_pair "$pack" "$a" "${a/w5/w6}" 12 0 32 >>"$out/timing.log" 2>&1
done
```

### Swift21 R2 — isolate Down + Inject vs Up

R1 coordinator results, eight real T2 fixture pairs on gfx906, all gates
passed: FLOW3 40.36, local_norm 30.87, comp_high8 37.35 us. Seek <34 us
including Q8, i.e. spend <3.13 of the observed 6.48 us correction penalty.
R2 is CPU-built, **not device-timed**. Compare these extra modes in the
same rotating forward/reverse graph measurement:

- 7 `comp_down`: share one G32 code and W4 decode across T2, use the same
  high activation word for base and correction; include all Inject rows.
  Restore native four-channel early Up. Require bit-exact lo and Inject vs 6.
- 8 `comp_up`: native Down/Inject, R1 corrected Up. Require exact lo and
  Inject vs paired_both. This is the stronger partial for mixed and Q8.
- 9 `comp_up2`: same arithmetic as 8, but load **two complete** Q8+W4 groups
  before acquire, not three Q8 groups without their residuals. Reuse high
  bytes for both dot chains. Keep one activation pack across all channels.
  Require exact mode 8 snapshots on both windows, plus the same independent
  staged oracle, alias, Q8 and replay checks as all other native arms.

Up still issues separate weight reads per token. Logical weight bytes per
T2 body (not HBM measurements) 6.72 MB for 4, 7.92 MB for 7, 9.08 MB for
8/9, 10.28 MB for 6. New modes 64 VGPR, 1588 B LDS, 4 waves/SIMD, no
scratch/spills. Static dot4 sites 112/128/128, ten barriers each, no new
synchronization. Modes 8/9 issue six dwordx4 and 3/4 ushort loads before
the wait. Existing staged Up oracle and mode 4 ISA match R1; mode 6 is
recompiled, so use same-ELF timings and all gates, not historical ratios.

Host relative L2 vs captured BF16 FLOW3 in %, median / max over 32 rows.
Q8 is host rounded code changes out of 65536, not a GPU image comparison.

| mode | hidden | Inject | mixed | changed codes |
|---|---:|---:|---:|---:|
| 4 | 0.062340 / 0.105691 | 0.033678 / 0.183659 | 0.055786 / 0.129825 | 1205 |
| 6 | 0.008018 / 0.020530 | 0.003075 / 0.031047 | 0.012291 / 0.030381 | 274 |
| 7 | 0.008018 / 0.020530 | 0.003075 / 0.031047 | 0.046253 / 0.118008 | 1059 |
| 8 (also target for 9) | 0.062340 / 0.105691 | 0.033678 / 0.183659 | 0.031169 / 0.052367 | 599 |

Up-only beats Down-only on changed codes for all eight pairs but leaves
Inject uncorrected; this does not establish task quality. Two host passes
`final-cpu-{1,2}.log` SHA256 `3d04b9c0438167f0dec1d5b8f6aa7326a8baea12701b330fb71d588b3ee7929d`.

```bash
# Bash, ONLY in a separately authorized idle GPU lab
set -eu
cd ~/strata-rd/swift21-comp-r2
echo '44ee98793630b0984b374bd09c7c270ccafd9de2c29998c83ff42ae65a4a950f  build/hc_native_pair' | sha256sum -c -
frames=../architectural-frontier-20261211/evidence/e12-hc-capture-t2-r0/01-hc-capture/hc-capture
pack=~/models-nvme/swift-qwen4-derived-r12-20261212/pack-trunk40
unset HC_CPU_ONLY HC_PAIR_TRACE
export STRATA_HC5_Q8=1 STRATA_HC_ONE_UPT=1 STRATA_HC_FORWARD_DIRECT=1 HC_PAIR_GPU=1
out=$(mktemp -d ./run.XXXXXX)
echo "$out"
a=$frames/hc-p7-d0-v3-l3-h1-w5-t2.bin
build/hc_native_pair "$pack" "$a" "${a/w5/w6}" 3 0 8 >"$out/gate.log" 2>&1
grep PASS_OWN_REPLAY "$out/gate.log"
for a in "$frames"/*w5-t2.bin; do
  build/hc_native_pair "$pack" "$a" "${a/w5/w6}" 12 0 32 >>"$out/timing.log" 2>&1
done
grep -E '"kind":"(cost|native_vs_FLOW3|closure)"' "$out/timing.log"
```
