# R7 HC5: exact FP16 weight storage and native mixed FMA

Research branch from `6c27b019`. PP7 T2 results reported by the hardware operator for [that pair trial](HC_EXACT7.md): pair-up neutral, pair-both half0/1 40.60/43.00 → 51.88/54.51 µs. Do not carry the ownership changes forward. No hardware run for Mix7 yet.

## Premise and implementation

`hc_mix7.py --audit` read all 40 layers × both halves × Down/Inject/Up of `pack-trunk40`. It checks BF16 kind and shape and counts actual bit patterns, then compares FP32 bits before and after FP16 conversion, including signed zero. **338,165,760 weights, 4,226 distinct patterns, 3,918,572 zeros, 0 negative zeros, 0 nonexact, 153 FP16 subnormals**. Layer 0 attention alone contains 45 subnormals in Inject and 49 in Up; run half0 even if half1 is faster. This is specific to the audited pack. Norm weights and all activations stay FP32. Upload rechecks every converted value independently with `_Float16` and rejects a mismatch. Neither original files nor the production loader change.

`-DHC_MIX7` reuses the actual-frame comparator; without it the old experiment is unchanged. The generator extracts the actual Down, Up and one-kernel templates from `fused_gr.cu`. Only dispatch to the packed weight dot changes. The selected arm is still the actual `gr_one_kernel<2,true,1,true>`. All arms use 322 × 256, token-major Down, column-major Up, original norm, first 8 producers, 33 Down arrivals per token, 256 Up arrivals, same resets, 8192 dynamic + 48 static LDS and same Q8_1 consumer. `mix-down-inject` leaves Up BF16; `mix-all` changes all three. No paired ownership, change in matrix bandwidth (16.125 MiB issued) or conversion in timed graphs. The comparator retains both weight images for A/B; one image per projection would suffice in deployment.

The packed `_Float16` pair is bit-cast, widened separately, and used in two dependent `fmaf`s. AMD clang folds widening into `v_fma_mix_f32`, `op_sel_hi:[1,0,0]`, low then high half of the same weight VGPR. No FP16 activation, no FDOT2. `--isa` checks zero-start eight-step accumulator chains despite instruction interleaving, paired selectors, no explicit FP16 conversion or dot2, and both denorm modes 3. Source retains the original chunk accumulation and reduction trees. ISA checks do not prove GPU numerical parity.

| arm | VGPR | static mixed FMA / dot8 chains | v_and_b32 | v_lshlrev_b32 | v_mov_b32 |
|---|---:|---:|---:|---:|---:|
| selected | 73 | 0 / 0 | 57 | 79 | 125 |
| mix-down-inject | 73 | 32 / 4 | 41 | 63 | 97 |
| mix-all | 72 | 96 / 12 | 9 | 31 | 97 |

Static counts include the Down loop body once. All arms 30 SGPR, 3 waves/SIMD, zero scratch and spills, 49 `v_add_f32` and 52 `v_mul_f32`. Consumer 14 VGPR / 13 SGPR. Explicit inline mix assembly (tied and untied) took 76 VGPR for mix-all, discarded. Main benefit is removing unpack instructions, **not** a new occupancy tier. No latency prediction.

## CPU-only build and checks on amude

`~/strata-rd/hc-mix7` contains the same base `include`, `src/kernels/cuda`, `third_party/ggml` as Exact7, plus `hc_exact7.cu`, `r7_mix.cuh`, `hc_mix7.py` in `bench/qwen4_decode`. `sh build.sh` there runs the generator and hipcc below. The generated header belongs in the build directory.

```bash
cd ~/strata-rd/hc-mix7
pack=/mnt/data-hdd/models/qwen4-35b-a3b-derived-20261208/pack-trunk40
python3 bench/qwen4_decode/hc_mix7.py --audit "$pack"
python3 bench/qwen4_decode/hc_mix7.py > mix7_generated.cuh
/opt/rocm/bin/hipcc --offload-arch=gfx906 -std=c++20 -O3 -DNDEBUG \
  -DSTRATA_GEOMETRY_Q4_LITE=1 -DSTRATA_HIP_GFX906=1 -DSTRATA_Q6K_EXPERTS=1 \
  -Ithird_party/ggml -Iinclude -isystem include/strata/platform/hip_compat \
  -Rpass-analysis=kernel-resource-usage -save-temps -I. -DHC_MIX7 \
  bench/qwen4_decode/hc_exact7.cu -o hc_mix7 >build.log 2>&1
python3 bench/qwen4_decode/hc_mix7.py --isa *gfx906.s
grep -EA8 'Function Name:.*(gr_mix7|gr_one_kernelILi2ELb1ELi1ELb1|hc_consume)' build.log
```

ELF SHA256 `4660a67a1b2039d4273deaa74c0ac4e7df0fba67a932931e369a7c4cc7b9499f`; gfx906 `.out` `20323e057d08d17d31f52a40c74a17fcf417a4e4df1fa37d8d8ae120a27c5be3`.

## Pending authorized GPU window only

With lab lock and free devices:

```bash
set -eu
cd ~/strata-rd/hc-mix7
out=$(mktemp -d "$PWD/results.XXXXXX")
pack=/mnt/data-hdd/models/qwen4-35b-a3b-derived-20261208/pack-trunk40
dir=../architectural-frontier-20261211/evidence/e12-hc-capture-t2-r0/01-hc-capture/hc-capture
for h in 0 1; do
  p=$dir/hc-p7-d0-v3-l0-h$h
  ./hc_mix7 "$pack" "$p-w5-t2.bin" "$p-w6-t2.bin" 8 0 32 >"$out/half$h.log" 2>"$out/half$h.stderr"
  grep -E '"kind":"(mix7_upload|cost|in_place_gate|mix7_gate)"' "$out/half$h.log"
  grep -q PASS_MIX7_T2 "$out/half$h.log"
done
```

Require `PASS_MIX7_T2` on **both** halves, not just the inherited generic closure. Gates cover R_after/lo/rs/inject/mixed vs both captures, XN and entire Q8_1 image vs selected, poisoned producer buffers, counter resets, graph rebind A/B/A, in-place and eager replay, and final timed outputs. Cost includes HC and consumer. Compare within-half selected and candidate p50/p95 only. These repeated weights cannot substitute for end-to-end testing.
