# PP8 exact mixed HC5 — research only

Base `d09ad95a`. Operator reports `3ab62782` actual T2 HC+consumer passed both halves, half0 40.650→39.515 µs, half1 43.145→41.885 µs. This is component evidence only, not a result for the integrated executable.

Use the unchanged R7 PP4 MICRO launch/config with **only** `STRATA_Q4_HC_MIX7=1` added to the engine environment. Absent or `0` is the matched BF16 control. No model file, weight table, prefill, startup HC check, default or deployment change. Only the standard verifier's checked HC5 T2 graph can substitute the sidecar. Other widths (including chunk tails), final mixer, MTP, unsupported dispatch and fused-consumer paths retain their existing weights. The two-row kernel has the same 322 × 256 geometry, sync protocol, chunk/warp reductions and separate consumer as selected. No conversion, validation or extra launch on graph replay.

Expected stderr for a qualifying run:

- `strata hc-mix7: GPU0 validated=60 layers=0..9 bytes=169082880 BF16 retained` and corresponding GPU1/2/3 ranges 10..19, 20..29, 30..39.
- `strata hc-mix7: launch HC5 T2 mix-all 322x256` once per process at first enqueue/capture (not a replay count).
- `BF16 fallback` or `unsupported, retaining selected read` means the run is not a full Mix7 comparison. Require all four validations and the launch marker. Check hardware parity, measured widths, warm workload, replay/commit, filled capacity and task oracles before any promotion.

At verifier initialization, stage the actual resident Down, Up and Inject bytes via 4 MiB pageable host scratch. Check kind, shape, extents and exact binary16 representation including subnormals. Publish only after all 60 owner matrices succeed. Sidecar is owned by that verifier through graph destruction. Per ten-layer owner: **161.25 MiB** additional VRAM and 161.25 MiB each direction in startup transfers (645 MiB additional VRAM across PP4). Not included in the verifier arena counter. No device scratch increase per read. HBM weight read size unchanged. Confirm free margin at full context; allocation failure falls back.

## CPU checks, amude

`~/strata-rd/pp8-mix/source` contains the base plus integration. `build.sh` uses the existing PP7 llama checkout, Release, gfx906, q4_lite, `STRATA_GFX906_QWEN4_HC=ON`, phase trace off, `ninja -j12 strata strata-poly`. `resources.sh` recompiles only the HC TU with Ninja's flags plus saved temps and resource remarks.

```bash
cd ~/strata-rd/pp8-mix
sh build.sh > configure.log 2>&1
sha256sum build/strata build/strata-poly
g++ -std=c++20 -O2 -Isource/include source/tests/hip/hc_mix7_host.cpp -o hc_mix7_host
./hc_mix7_host
sh resources.sh > resources.log 2>&1
grep -EA8 'Function Name:.*gr_one_kernelILi2ELb1ELi1ELb1' resources.log
```

Exhaustive CPU reference round trip: `PASS hc_mix7 patterns=65536 exact=8704 subnormal=1022 rejected=56832`. Additional host-only `./audit /mnt/data-hdd/models/qwen4-35b-a3b-derived-20261208/pack-trunk40` using the integration converter: 240 matrices, 338165760 weights, 153 FP16 subnormals, no rejection. Selected → mixed 73→72 VGPR, 30 SGPR, 3 waves/SIMD, zero spills/scratch, 48 static + 8192 dynamic LDS. Mixed specialization has 96 static `v_fma_mix_f32`, both denorm modes 3, 49 FP32 adds and 52 multiplies as selected. No GPU execution of the integrated build.

SHA256 `strata` `a23402f8c28275b10c90238abf7c53a237acbfa78bb7f8d365c2f2d614a7b605`; `strata-poly` `e872838455743dec4340877945728b72d3d55948169077368d4e53cf8d68d83b`.
