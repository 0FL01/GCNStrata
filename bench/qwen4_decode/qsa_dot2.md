# QSA prefill: isolated DOT2 arm of qsa_select_bench

Research only, base `2af1ed9d`. No engine changes. Compile this TU alone to reuse the actual FP32 thread scorer, tail and selector in one build (not a reimplementation of the reference):

```sh
nice -n 19 hipcc -DSTRATA_BENCH_QSA_DOT2=1 -O3 -std=c++20 --offload-arch=gfx906 \
  -DSTRATA_HIP_GFX906=1 -Iinclude/strata/platform/hip_compat -Iinclude -x hip \
  src/kernels/qsa_select_bench.cpp -o dot2
```

On amude `~/strata-rd/qsa23-dot2` contains `Makefile` (`nice -n 19 make -j2`), `build2.log`, `dot2` SHA256 `73d795dae16d8d8e4a4f24a7b5974d55c631d50a19ed1ed34fe3d27fe9ab9dcd` and `dot2.s` SHA256 `a00b94e00d1aa663a79741c14322fbb3229454bb97bb4d50e91a2d885f83cc9b` (same options plus `--offload-device-only -S`). AMD clang 23.0.0git `46fcb339fb61119b337f973c7ca9e710a319fdd0+PATCHED:440716f8b87be9d8e20ed910e10e5b6d14d57cf6`. `src/kernels/cuda/qsa_select.cu` SHA256 `df5ef07d350b64e209fe7275448d3d475779451460c8459b97d0ec3a444a0a35`.

## Invocation

`./dot2 FRAME [reps|--check] [pitch] [coop]`. One frame/process. `--check` only loads the frame and checks file lengths, consecutive step records and captured cell shape/order, **no GPU calls or numerical tests**. Frame on amude: `~/strata-rd/qsa23-capture/data/<actual_start>.<physical_layer>`; no payload leaves the host. Expected raw little-endian `steps.i32` [256,4], `q_idx.f32` [256,4,128], `pooled.f32` [active,128], `idx_dead.f32` [128], `ids.i32` [256,2051]. Synthetic names: `:iid :ties :zero :near :small :nan :inf :range :tail` (last case poisons the dead key; the stock tail is always exact). All use all four causal tail lengths.

GPU coordinator only, on one isolated gfx906 (record visible device and PCI address, no clock changes):

```sh
./dot2 ../qsa23-capture/data/65280.3 5 87502 coop
./dot2 ../qsa23-capture/data/65280.3 5 87502
./dot2 :ties 2 0 coop
```

Cover starts 65280, 199680, 348672, layers 3,7,...,39. Default pitch 87502, `0` for tight active (odd), also try odd padded `87503`. Both arms enable `STRATA_GFX906_SCORES_LONG=1`, `STRATA_SCORES_THREAD=1` and request the cooperative selector. **Stock cooperative admission** requires pitch 87502 and 7168–16385 active blocks. Without final `coop`, outside admission both use the same normal `qsa_block_topk` fallback (`selector=stock`). With `coop`, outside admission both launch the *same* `block_topk_wide_scan_kernel<false,false>` directly (`selector=coop-lab`), not production dispatch. No admission changes in the runtime. Compare only matched selector/pitch/frame pairs.

Four alternating uninterrupted event batches after warmup give `baseline_us` and `dot2_us` per 256 queries; not a sum of stages. Separate ordered event pass: exact + tail → weighted select; metadata clear + full K/Q pack → DOT2 → threshold → FP32 refine → stock tail → weighted select. Includes repacking all complete keys every batch, no persistent mirror. Upload/download, allocation and exhaustive verification outside timing. This ends at ordered cells, **not** attention or model throughput.

Require `PASS` and exit 0. Checks include exact capture IDs, ordered output, bit equality of retained/tail FP32 scores, interval coverage on every safe pair, strict rejection vs lower edge, no rejected winners, untouched pitch gaps, repeated cuts, scores and cells. Compare digest across pitches/processes. A single unsafe pooled/query input (nonfinite or magnitude >65504) forces full exact refinement of the batch. Zero, exact ties and near ties must also refine all on their synthetic fixtures. `unsafe=1` means interval checks are intentionally inapplicable; no elimination allowed.

## Arithmetic and resource evidence (CPU compilation only)

Full block index `b < n_bid` only. `kh,qh` use binary16, explicitly zeroing values below half normal before calculating residuals. Global maxima `K,Ke` of FP32 key norms and residual norms, per-query sums `Q,Qe` of four corresponding head norms. ReLU is nonexpansive. Cauchy gives conversion error ≤ `Ke Q + (K + Ke) Qe`. Add `2e-4` times the sum of original and rounded norm-product bounds, inflate 1%, and add `1e-9` (see kernel comments). This assumes ordinary FP32 roundoff including DOT2 accumulation; not a formal ISA proof. The 513th-largest positive coarse score's bin floor T has at least 2052 complete cells scoring ≥ T−E exactly. If T−2.001E ≤ 0, keep all. Otherwise replacing scores strictly below that coarse cut by zero cannot remove a winner or change boundary ties. Always score `n_bid` separately with the stock dead-key/+1e9 rule. Refinement uses the stock `ts_part` and 16,8,4,2,1 reduction, not serial FP32 GEMM.

|Kernel|VGPR|SGPR|LDS bytes|private bytes|
|---|---:|---:|---:|---:|
|stock thread|179|28|25344|0|
|pack K / Q|18|23 / 20|8320|0|
|screen|112|20|8448|0|
|threshold|18|30|17408|0|
|refine|35|25|4100|0|
|stock tail|19|20|0|0|
|cooperative selector|43|68|33032|0|

Screen static loop body: 256 `v_dot2_f32_f16`, 16 `ds_read_b128`. Four-way rather than full eight-way unroll (138 VGPR in the latter). Refine: 4 `v_mul_f32`, 12 `v_fmac_f32`; reference thread: 33 and 96 respectively. Additional candidate scratch above the shared score/ID contract at those starts: 4,467,724 / 13,085,708 / 22,621,196 bytes, including metadata and cuts. Audit needs separate baseline and host copies. No GPU results claimed by the build.
