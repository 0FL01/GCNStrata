# W8A16 actual HC screen (research, base 1784e524)

Standalone single TU, no dispatch change. R6 `fused_gr.cu` is unchanged from ff97c7db. `selected` requires the HC5 self-test and uses `gr_one_kernel<T,true,1,true>` directly with the native BF16 pack. Only this control checks agreement with captured outputs. All four arms consume the same actual residual, pending injection, norm and bo. Native arms read original G32 Q8_0 from the GGUF via validated offsets, splitting signed bytes and FP16 scales once outside timing. No re-quantization of weights.

`A8_A8` → `A8_A16` adds a second plane on Up only; → `A16_A16` adds it on Down and Inject too. All use one scale per 2048-channel or 256-hidden vector, not A8 G32. Finite captures only. Scale = peak/127 or peak/32639, zero scale gives zero codes, nearbyint (nearest even), clamp to symmetric range, high = floor((q+128)/256), low = q−256 high. Signed DOT4 group result = 256 high dot + low dot before FP32 weight scale. Fixed XOR trees (64 lanes Down, 8 Up), then activation scaling. Native kernels:

1. Update residual, RMS, store normalized X and pack. One CTA per token/channel.
2. One CTA per Down/Inject row across T, including SiLU on Down only.
3. Pack hidden, one CTA per token.
4. Up, sigmoid and mix eight columns/CTA, across T.
5. Same first consumer for every arm: materialize the Q8_1 image of mixed with the native quantizer arithmetic. No downstream GEMV. Control has two launches including Q8_1.

Graphs use 32 independent invocations of A, rotating balanced forward/reverse order, 16 samples/arm. Compare within each width, layer and half; repeated weights are not model traffic. Separate A/B/A rebind, eager, in-place candidate and post-timing replay checks compare each arm **to itself** including Q8 bytes. `error` rows report per-token relative L2 (fraction) and max abs vs captured R_after/rs and independent FP32 GGUF projections starting from those factors. Require finite values; inspect magnitude even on PASS. No T1, prefix, STOP, rollback, quality or model speed claim.

## amude

`~/strata-rd/hc-w8a16-r0` contains base include, src/kernels/cuda, third_party/ggml, these probe files and the built ELF. CPU-only rebuild from that directory: `bash bench/qwen4_decode/hc_w8a16_build.sh`. `q8.offsets` validates all 240 tensors. Host-only extraction of Frame/Source/reference against 32 captures (80 rows) gave captured vs reference mixed median/max relative L2 0.00054567/0.00129214; Inject 0.00028014/0.00184171. This does not test GPU arithmetic.

Only in an authorized idle GPU window under the caller's lab lock, with default HC environment:

```bash
cd ~/strata-rd/hc-w8a16-r0
bash bench/qwen4_decode/hc_w8a16_run.sh 0
```

This runs all 16 pairs (T2/T3, layers 0/3/20/39, both halves, windows 5/6) on logical device 0, writing a fresh results directory. A single smoke run instead:

```bash
cd ~/strata-rd/hc-w8a16-r0
p=../architectural-frontier-20261211/evidence/e12-hc-capture-t3-r0/01-hc-capture/hc-capture/hc-p7-d0-v3-l0-h1
./hc_w8a16_probe /mnt/data-hdd/models/qwen4-35b-a3b-derived-20261208/pack-trunk40 "$p-w5-t3.bin" "$p-w6-t3.bin" 8 0 32
```

ELF SHA256 `0e4cff765fb1683067d53d9fa6ba4089737b1e1b52b38dcc2dda54bd5f0b6642`. gfx906 `build.log` compiler estimates (T2/T3), zero scratch and zero SGPR/VGPR spills throughout:

|Kernel|VGPR|waves/SIMD|static LDS B|static v_dot4|
|---|---:|---:|---:|---:|
|HC5 (+8192 dynamic LDS)|73|3|48|0|
|Prepare either|31|8|32|0|
|Down A8|20|10|32/48|16/24|
|Down A16|21/38|10/6|32/48|32/48|
|Hidden either|11|10|16|0|
|Up A8|21/23|10|256/384|16/24|
|Up A16|22/24|10|256/384|32/48|
|Q8 consumer|14|10|0|0|

Watch T3 Down register pressure and tiny prepare/hidden grids; only full-chain hardware timings decide.
