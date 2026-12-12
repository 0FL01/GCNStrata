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
