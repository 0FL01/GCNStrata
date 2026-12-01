# Qwen3.8 Flash Next B3: opt-in GDN QKV+z on V8

Four 16 GiB AMD gfx906 GPUs, B3 Abliterated Q4_0, V8 at `2dcd45be`, configured context 393,216. Fixed expert placement (`adapt0`), sampled instruct, unchanged penalties and two verifier windows. Four identical fixtures per leg (217–241 and 16,384 input tokens, 512 new tokens each); exclude warm-up. Stock ELF first, prototype on twice, same prototype off last.

| Leg | Native TG ms | Tokens/s |
| --- | ---: | ---: |
| Stock V8 | 23,231.7 | 88.16 |
| Fusion on | 23,038.4 | 88.90 |
| Fusion on | 23,127.3 | 88.55 |
| Fusion off | 23,202.7 | 88.27 |

Pooled **88.21 → 88.72 tokens/s (+0.58%)**. The two directional comparisons were +0.84% and +0.33%. At 16K: **84.22 → 84.91 tokens/s (+0.81%)**. Pooled native request wall 82.490 → 82.230 s (-0.32%, includes prefill, not HTTP). C04 is effectively flat (+0.11% pooled and negative in one pair).

All 2,048 emitted IDs per leg, request bytes, finish, reuse, accepted drafts, window and rollback counters matched. Enabled paths showed one admission per GPU; disabled paths had none. The fusion uses the existing segmented Q4_0 kernel at B3 T2 only. No production adapt4, HTTP, longer decode context, or general workload qualification is implied. Keep the option disabled by default; no production change.

## External Q8_0 donor screen

We tested the two-rows/two-strides idea from [VlDubr/strata-mi50](https://github.com/VlDubr/strata-mi50/blob/a95a9095b2c499a94d3979593b9c7aa67be6fcb2/engine/src/kernels/cuda/native_mmvq.cu#L2447-L2457) (MIT). This is a standalone HIP-event microbenchmark on one gfx906, with synthetic deterministic weights and B3 matrix shapes. All 30 shape/width parity cases passed bitwise; medians from six rotated-order rounds of 40 events per arm. These are projection times, not decode throughput.

- B3 T2: K/V 2560→512 regressed 7.22→8.83 µs; shared GU 2560→640 7.38→8.90 µs; shared down 640→2560 9.20→11.83 µs. The already enabled wide-output R2 path 6144→2560 was 33.78→34.68 µs with U2.
- Wide 6144→2560 at T3/T4 improved 56.42→38.31 / 77.90→44.21 µs against R1U1. Against R2U1 only, the incremental U2 effect was 39.59→38.31 / 48.39→44.21 µs. A general Q8 dispatch change is not justified on the current predominantly T1/T2 configuration.

See `q8-r2u2-b3.hip` and `q8-screen.json`. No Q8 engine change is enabled on this branch.
