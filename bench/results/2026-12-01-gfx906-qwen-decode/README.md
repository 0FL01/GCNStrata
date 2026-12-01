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
