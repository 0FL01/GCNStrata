# Exact HC5 down-grid experiment (research only)

`hc_map_probe.cu` uses the real private bodies from `980e7b6d` in one TU and the capture/pack and graph comparator adapted from `87cc59f4`. No runtime dispatch changes. The Q4 geometry is **33** down CTAs/token (32 × 8 rows plus injection), **128** up CTAs/token, not the larger geometry in old kernel comments.

1. `selected`: after `fused_gr_check` requires variant 5, launch its exact `gr_one_kernel<T,true,1,true>` specialization directly in the same TU. No fallback or environment-dependent split in timed graphs.
2. `down-col`: only permute down ownership from `(b % 33,b / 33)` to `(b / T,b % T)`. Adjacent CTAs now request the same 128 KiB of down rows rather than revisiting them after streaming a 4 MiB matrix. This tests L2 locality, not a reduction in issued weight loads. Norm producers and the global barrier are unchanged.
3. `down-col-token-norm`: give the first four groups of T CTAs matching norm ownership and publish each token independently. Compare to arm 2 to isolate readiness. All four channels are still required before reading that token's XN. No channel partial sums, changed reduction, new spin loops or late producers. Retains selected's gfx906 producer-prefix dispatch assumption, not a portable grid barrier. The first 4T CTAs publish before waiting; all 33T down CTAs precede up. Last up arrival resets extra words before the next stream node. The same token's norm readers finish before any up stores to its aliased residual.

## CPU-only build on amude

In `/home/radneon/strata-rd/hc-map-980` (base `include`, `src/kernels/cuda`, `third_party/ggml` plus probe):

```bash
/opt/rocm/bin/hipcc --offload-arch=gfx906 -std=c++20 -O3 -DNDEBUG \
  -DSTRATA_GEOMETRY_Q4_LITE=1 -DSTRATA_HIP_GFX906=1 -DSTRATA_Q6K_EXPERTS=1 \
  -Ithird_party/ggml -Iinclude -isystem include/strata/platform/hip_compat \
  -Rpass-analysis=kernel-resource-usage -save-temps bench/qwen4_decode/hc_map_probe.cu \
  -o hc_map_probe >build.log 2>&1
re='gr_down_col|gr_one_kernelILi[23]ELb1ELi1ELb1'
grep -EA8 "Function Name:.*($re)" build.log
/opt/rocm/llvm/bin/llvm-readelf -n hc_map_probe-*gfx906.out | grep -EA8 "name:.*($re)"
```

AMD clang 23.0.0git, gfx906. All six T2/T3 specializations: 73 VGPR, 30 SGPR, both spill counts 0, private segment 0 bytes; compiler reports 3 waves/SIMD and 48 static LDS bytes (+8192 dynamic per CTA). Compiler figures, not measured occupancy. SHA256:

- Probe source `fadc0c73df39adcb5610711ee9e1f62c98e53fe1dc1c3c17de8dda5b5f57a890`
- ELF `10facb6dcd6bdcb44f277cdea811adc0317078cdfd023fe66c6735951bff58af`
- gfx906 `.out` `b589b68e731500f34be2b1c309d537f70add56b3f5a0891c8d31c32c22d8f08e`

## Later GPU run (not executed)

Only inside an authorized idle lab window with the lab GPU lock held and no competing GPU owners. Bash, from the build directory, fresh output directory:

```bash
set -eu
out=$(mktemp -d "$PWD/results.XXXXXX")
pack=/mnt/data-hdd/models/qwen4-35b-a3b-derived-20261208/pack-trunk40
for t in 2 3; do
  dir=../architectural-frontier-20261211/evidence/e12-hc-capture-t${t}-r0/01-hc-capture/hc-capture
  for h in 1 0; do
    prefix=$dir/hc-p7-d0-v3-l0-h${h}
    ./hc_map_probe "$pack" "$prefix-w5-t$t.bin" "$prefix-w6-t$t.bin" 8 0 32 \
      >"$out/t$t-h$h.jsonl" 2>"$out/t$t-h$h.stderr"
    grep '"kind":"cost"' "$out/t$t-h$h.jsonl"
  done
done
```

Host-checked eight frame headers and extents: T2/T3 half1 apply masks 3/7, half0 masks 0, injection enabled. Require both captures bitwise on R_after, lo, rs, inject and mixed, same-graph A/B/A rebind, in-place candidate replay, eager agreement and reset counters. HIP events time 32 independent complete HC calls on A per graph; 16 samples/arm alternating ABC-CBA and ACB-BCA. Compare within each width/half only. Repeated weights, not full-model cache behavior. No speed or GPU correctness claim yet.
