# Phase affine coefficient-only screen

This research branch changes only the **stored FP32 `a,b` coefficients** of the
same Phase expert target to one packed IEEE binary16 pair per group32. Host
conversion is deterministic finite RNE, including signed zero and subnormals.
Nonfinite or rounding-overflow inputs reject the whole candidate expert before
publication. Both coefficients are promoted to FP32 before use. The existing
W4 code planes, A4 quantization/scale/sum, midpoint Q5 reduction, native DOT8,
FP32 FMA/XOR trees, SwiGLU, routing and ordered combine are unchanged. The new
component math identity is `qwen4-expert-affine-w4a4-phase-coeff16-rne-v1`.

| Storage | FP32 Phase | FP16-pair Phase |
|---|---:|---:|
| GU | 1,572,864 B | 1,310,720 B |
| Down | 786,432 B | 655,360 B |
| Expert | 2,359,296 B | 1,966,080 B |

This saves **393,216 B (16.67%)** per transformed expert. If a later runtime
were to apply it to all 6,144 Phase experts across 24 layers, the resident
payload reduction would be 2.25 GiB (192/960/960/192 MiB by PP4 owner). That is
arithmetic, not a 350K admission or measurement. Smaller loads may help narrow
HBM-bound decode; the extra FP16-to-FP32 conversions may offset the gain,
particularly when G32 bulk4 amortizes weight loads. Measure both before wiring
any session identity, resident cache, or runtime dispatch. The candidate
kernels are unavailable without the probe-only compile definition.

## Component protocol

- `071-phase-coeff16-narrow`: native Phase G16, actual retained T2 layer-10
  capture and T3 cyclic replay of its two rows. T3 is **not** a fresh capture.
- `072-phase-coeff16-prefill`: actual R11 T512 layer-10 activations and top-8 IDs
  with 198 unique experts. Its fixture does not capture routing weights or
  shared output; use common uniform combine weights and zero shared output.
  Both arms execute the Phase G32 bulk4 kernels on exactly the same route plan.
- Three FP32/FP16/FP16/FP32 rounds per width, serial on one physical MI50 for
  each case. Complete GPU event timing includes A4 prep, the same narrow plan
  build (bulk uses the same fixed captured plan), GU, SwiGLU+A4, down, combine.
  Output error and observed work changes are retained, not used as inherited
  thresholds or equality to old MMQ. The FP16 and FP32 arms each have separate
  original-GGUF CPU references; the FP16 reference uses host `_Float16`, not
  the bit packer. The unfused SwiGLU reference uses the same device exp primitive
  but independent CPU hidden A4 prep. Stable banks/guards, eager/graph outputs,
  changed input, empty/reset, and spare narrow capacity are explicitly checked.
- Timing gate is exploratory: report all paired round ratios and per-width
  median. A maximum paired ratio over 1.05 fails that width's regression screen,
  not its arithmetic check. No prefill, decode-rate, placement, state or task
  quality inference from the component alone.

Run the CPU pack test locally without Docker/GPU:

```sh
g++ -std=c++20 -O3 -Wall -Wextra -Werror -frounding-math -Iinclude \
  bench/qwen4_decode/w4a4_coeff16_pack_test.cpp -o "$FRESH_CPU_TEST"
"$FRESH_CPU_TEST"
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s bench/qwen4_decode \
  -p test_w4a4_coeff16_component.py
```

On amude `build_w4a4_coeff16.py` verifies an exact Git blob/mode archive and
compiles the two Phase objects, probe and packer in the pinned CPU-only ROCm
image, with the read-only immutable seed libs. It refuses overlapping campaign
work and does not enqueue, launch a GPU process, or touch production. Only
`w4a4_coeff16_component.py stage` should create a job packet. It pins the real
probe and R11 input closure and validates the inherited worker schema. The
operator may publish those exact jobs only inside the admitted all-four lease;
GPU jobs independently verify the same-owner `001-target-pin`, per-job
reservation, and empty KFD before/after. `072` additionally needs the fresh
narrow arithmetic and lifecycle component result; it is not blocked by a
negative narrow timing ratio. CPU-only build/preflight is not a GPU pass.
