# Qwen4 narrow HC: occupancy experiment

This component experiment changes down-projection row/block and activation-tile
geometry. It retains the production FP32 norm, every ordered BF16 dot8/FMA,
the lane's global K traversal, XOR32 reduction, SiLU and the original up
epilogue. No production dispatch changes. `fused_gr_qwen4_narrow` is an
explicit BF16-only gfx906/Qwen4 T1–8 API; unadmitted inputs return false.

The existing T8 staged down projection has 33 blocks and 64 KiB dynamic LDS.
Variant 1 uses four logical rows per 128-thread block, two 512-float activation
tiles per token, 65 blocks and 32 KiB LDS at T8. Variant 2 uses two rows per
64-thread block, two 256-float tiles, 130 blocks and 16 KiB LDS. Both keep the
complete K dot on one logical warp. This is distinct from splitting a window
into multiple T4 HC reads; it does not split or regroup the FP32 reduction.
Additional staging barriers and activation traffic can outweigh occupancy.
Only full-chain measurements decide the result.

Capture the ordinary engine's actual R, pending write/injection and output
using `HC_CAPTURE.md`. The baseline and candidate then read exact BF16 native
pack tensors; F32 pack records are admitted only when every value is already
BF16 exact. There is no re-quantization or approximate clone.

Build target: `qwen4_decode_hc_narrow_probe`.

```
qwen4_decode_hc_narrow_probe PACK FIRST_LIST SECOND_LIST DEVICE REPEATS
```

The paired lists normally contain both HC halves from layers 0, 3, 20 and 39,
from two distinct actual T8 windows. All outputs are compared with the
recorded engine values. T1–7 tests use prefixes of those real T8 inputs;
they are not actual trajectories captured at narrower verifier widths.

The probe runs the checked current full HC path and both full-chain candidates
eagerly and as retained graphs. It uploads A, then changed actual B, then A
again without replacing graphs or buffers. It checks original/update R,
low-rank activation, inverse RMS, injection and mixed output bit for bit,
compares normalized scratch against the independent baseline, verifies inactive
tails/canaries/immutable inputs/weights, and shares the same HC sync words
across every read and graph epoch. Sync words are zeroed once at construction.

Timed graphs rotate through the distinct selected HC matrices. Restoration of
in-place R and output poisoning are ordered before the starting event, outside
the measured interval. Four ABBA rounds report the complete norm/down/up
chain and per-read latency, plus absolute saved microseconds. This is a
component chain with captured inputs, not an end-to-end model TG measurement.
Both the eager and A→B→A exactness gates must pass before timing is reported.

The actual capture engine uses a separate pinned source snapshot. Adding its
capture member changes `sizeof(Verifier)`, so every translation unit depending
on `verify_moe_capture.hpp` must be rebuilt. The retained frozen406 Ninja
dependency closure contains `verify.cpp`, `generate.cpp`, and
`qwen4_ep_helper.cu`. Replacing only `verify.cpp.o` is insufficient.
