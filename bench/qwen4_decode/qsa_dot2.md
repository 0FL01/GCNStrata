# QSA prefill: isolated compact DOT2 arm of qsa_select_bench

Research only, base `721d0250`. No engine changes. Compile this TU alone to reuse the actual FP32 thread scorer, tail and selector in one build (not a reimplementation of the reference):

```sh
nice -n 19 hipcc -DSTRATA_BENCH_QSA_DOT2=1 -O3 -std=c++20 --offload-arch=gfx906 \
  -DSTRATA_HIP_GFX906=1 -Iinclude/strata/platform/hip_compat -Iinclude -x hip \
  src/kernels/qsa_select_bench.cpp -o compact
```

On amude `~/strata-rd/qsa23-compact` contains `Makefile` (`nice -n 19 make -j2`), `build.log`, `compact` SHA256 `4812a966d98868d6faa2c4148c7aa77b6af5f0d8ac7bd2869f1706254c3f018d` and `compact.s` SHA256 `bc648c1394eec5334de6a37aa34a453c89bb26a9ca0db4a5a8ca126d5a3ddd04` (same options plus `--offload-device-only -S`). AMD clang 23.0.0git `46fcb339fb61119b337f973c7ca9e710a319fdd0+PATCHED:440716f8b87be9d8e20ed910e10e5b6d14d57cf6`. `src/kernels/cuda/qsa_select.cu` SHA256 `df5ef07d350b64e209fe7275448d3d475779451460c8459b97d0ec3a444a0a35`.

## Invocation

`./compact FRAME [reps|--check] [pitch] [coop]`. One frame/process. `--check` only loads the frame and checks file lengths, consecutive step records and captured cell shape/order, **no GPU calls or numerical tests**. Frame on amude: `~/strata-rd/qsa23-capture/data/<actual_start>.<physical_layer>`; no payload leaves the host. Expected raw little-endian `steps.i32` [256,4], `q_idx.f32` [256,4,128], `pooled.f32` [active,128], `idx_dead.f32` [128], `ids.i32` [256,2051]. Synthetic names: `:split :iid :ties :zero :near :small :nan :inf :range :tail` (last case poisons the dead key; the stock tail is always exact). All use all four causal tail lengths.

GPU coordinator only, on one isolated gfx906 (record visible device and PCI address, no clock changes):

```sh
./compact ../qsa23-capture/data/65280.3 5 87502 coop
./compact ../qsa23-capture/data/65280.3 5 87502
./compact :split 2 0 coop
./compact :ties 2 87503
```

Cover starts 65280, 199680, 348672, layers 3,7,...,39. Default pitch 87502, `0` for tight active (odd), also try odd padded `87503`. The reference enables `STRATA_GFX906_SCORES_LONG=1`, `STRATA_SCORES_THREAD=1` and requests the cooperative selector. **Stock cooperative admission** requires pitch 87502 and 7168–16385 active blocks. Without final `coop`, outside admission the reference uses the normal `qsa_block_topk` fallback (`baseline_selector=stock`), matching the original actual/*.log runs. With `coop`, outside admission it launches `block_topk_wide_scan_kernel<false,false>` directly (`baseline_selector=coop-lab`), not production dispatch. No admission changes in the runtime.

The candidate always uses ballots over full blocks and an exclusive prefix over 96-bit groups, in increasing original block order. Each compact row holds up to 2047 full blocks plus a reserved tail. Refine in the first slots of the dead coarse score row. Stock exact tail writes `sc[n_bid]`; copy this to the final compact slot. Pass `4*count + n_kv%4` cells to `topk_short_row<2>` and remap emitted cells through the increasing block map. Thus the original low-index tie rule holds even at the last partial selection. At ≥2048 survivors or an invalid input (forces all blocks), refine **every** full block of the affected row at its original index and run stock `block_topk_wide_scan_kernel<true,false>` only on flagged rows. Both launches and all fallback work are charged, no host readback. The existing `g_tk_fail` is safe only in this isolated single-stream bench; a runtime port needs per-call storage. `:split` alternates four rows with 2047 tied noncontiguous survivors and four with 2048, exercising every tail length and both paths in one call. Expect 128 fallback rows.

Four alternating uninterrupted event batches after warmup give `baseline_us` and `compact_us` per 256 queries; not a sum of stages. Separate ordered event pass: exact + tail → weighted select; metadata clear + full K/Q pack → DOT2 → threshold → masks → prefix/map → FP32 refine → stock tail → compact weighted select → flagged wide fallback. Includes repacking all complete keys every batch, no persistent mirror. Upload/download, allocation and exhaustive verification outside timing. This ends at ordered cells, **not** attention or model throughput.

Require `PASS` and exit 0. Checks include exact capture IDs, ordered output, bit equality of retained/tail FP32 scores, interval coverage on every safe pair, strict rejection vs lower edge, no rejected winners, untouched pitch gaps, repeated counts, original block maps, cuts, scores and cells. Compare digest across pitches/processes. A single unsafe pooled/query input (nonfinite or magnitude >65504) forces full exact refinement of the batch. Zero, exact ties and near ties must also refine all on their synthetic fixtures. `unsafe=1` means interval checks are intentionally inapplicable; no elimination allowed.

## Arithmetic and resource evidence (CPU compilation only)

Full block index `b < n_bid` only. `kh,qh` use binary16, explicitly zeroing values below half normal before calculating residuals. Global maxima `K,Ke` of FP32 key norms and residual norms, per-query sums `Q,Qe` of four corresponding head norms. ReLU is nonexpansive. Cauchy gives conversion error ≤ `Ke Q + (K + Ke) Qe`. Add `2e-4` times the sum of original and rounded norm-product bounds, inflate 1%, and add `1e-9` (see kernel comments). This assumes ordinary FP32 roundoff including DOT2 accumulation; not a formal ISA proof. The 513th-largest positive coarse score's bin floor T has at least 2052 complete cells scoring ≥ T−E exactly. If T−2.001E ≤ 0, keep all. Otherwise omitting blocks strictly below that coarse cut cannot remove a winner or change boundary ties. Always score `n_bid` separately with the stock dead-key/+1e9 rule. Refinement uses the stock `ts_part` and 16,8,4,2,1 reduction, not serial FP32 GEMM.

|Kernel|VGPR|SGPR|LDS bytes|private bytes|
|---|---:|---:|---:|---:|
|stock thread|179|28|25344|0|
|pack K / Q|18|23 / 20|8320|0|
|screen|112|20|8448|0|
|threshold|18|30|17408|0|
|masks|7|24|0|0|
|ordered gather|21|22|128|0|
|refine|31|26|0|0|
|compact selector|26|32|12440|0|
|stock tail|19|20|0|0|
|cooperative selector|43|68|33032|0|

Screen static loop body: 256 `v_dot2_f32_f16`, 16 `ds_read_b128`. Four-way rather than full eight-way unroll (138 VGPR in the latter). Refine: 4 `v_mul_f32`, 12 `v_fmac_f32`; reference thread: 33 and 96 respectively. Additional candidate scratch above the shared score/ID contract at those starts: 7,090,192 / 16,789,520 / 27,537,424 bytes, including metadata and cuts. Audit needs separate baseline and host copies. No GPU results claimed by the build.

## CPU checks, not hardware qualification

The prior wide output pass cost about 2.4 ms at 348672; the ten frames in `~/strata-rd/qsa23-dot2/actual/*.log` averaged 666–780 survivors/query per frame, motivating the 2048-slot cap. All 30 private frames and ten synthetic cases loaded with `--check`. In `~/strata-rd/qsa23-compact`, `audit.py` adapts the sibling CPU screen on-host for an independent host replay (`audit.cpp`, SHA256 `bada46e047184b3e39eff6cd491528e7eb80a1e79f294cb486c5be6c2b047028`, `g++ -O3 -march=haswell -ffp-contract=off -std=c++20`). Half operands with AVX2 FP32 accumulation, norm bounds and histogram cut, ascending mask enumeration, fused FP32 reference tree, compact weighted radix and remap matched all captured 2051-cell rows (30 × 256). Maximum host survivors 944/964/1262 by start, no host overflow. `audit.log` SHA256 `0a8e24e7466d0253e12ce9fa3e31b54423991a4349d95091cdc1421912638a60`. Host rounding and reductions are not the device DOT2 or parallel prefix/scatter. GPU results for this arm pending.
