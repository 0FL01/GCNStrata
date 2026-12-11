# Routed-expert W8A8 discriminator

This is an isolated numerical experiment. It does not change ordinary runtime
dispatch, the selected model, or any production qualification rule.

The hypothesis is specific: replacing mixed routed-expert matrices with native
Q8_0 can remove packed-code decoding and affine minimum correction from the
critical expert path. It increases HBM traffic and resident memory. Hardware
timing must decide that tradeoff. The first experiment uses the existing native
Q8 kernels, so format conversion is the sole treatment; no additional kernel
tuning is bundled with it.

## Actual inputs and independent arithmetic

`export_w8_fixture.py` reads one hash-pinned Q4MOCAP1 frame per layer and only the
original gate/up/down tensor slices used by its complete top-eight routes. The
bounded private bank format preserves original numeric type IDs and expert
ordering. Header geometry, complete ranges and post-read file identity are
checked. The exporter never downloads or hashes the entire model. The enclosing
hardware owner must separately bind the target model to its retained identity.
It rejects more than100MiB of original weight slices.

`qwen4_decode_moe_w8a8_probe` reconstructs the original resident-plan mapping,
requires the original output to match the real capture exactly, then compares
the following two paths in the same process and graph context:

1. Original native mixed-format routed weights.
2. The same decoded weights converted with the pinned ggml Q8_0 reference
   quantizer; native Q8_1 activation quantization, native SwiGLU/down and the
   original ordered top-eight/shared combine remain in use.

The Q8 arithmetic has its own scalar signed-byte reference. It sums each
32-element integer dot exactly and applies the two encoded half scales in
FP64. Gate/up and down are checked independently against the actual native A8
blocks. The down reference deliberately uses the candidate's actual native
SwiGLU A8 output; it is a stage oracle, not a fully independent model rollout.
SwiGLU is checked against FP64 evaluation of the candidate's gate/up values;
the ordered combine is independently evaluated on the host. The fixed
roundoff tolerances are NRMSE≤5e-6 and maximum absolute error/RMS≤5e-5.

Error against the original mixed-format model is reported separately. It is
not expected to be bit-identical and does not establish language/task quality.
The first hardware packet screens combined-output NRMSE≤0.02 and cosine≥0.9995
on each captured frame only. These local screens never substitute for a new
same-target T1 oracle, speculative/state checks, held-out live task quality,
sampled/code/tool behavior, prefill and350K context qualification.

All inputs and both banks have guards and byte readback. Captured runs are
poisoned before replay and checked against their own eager snapshots. Full
pipeline, gate/up+SwiGLU and down have separate ABBA event timings. The full
pipeline includes input quantization, resident planning and ordered combine.
Per-phase timings are explanatory and are not added into a fictitious full
runtime speedup.

## First frozen screen

The initial packet uses the three existing T2 captures from layers0,10,32 with
SHA-256 prefixes `351730b1`, `5886dbb6`, `e21694ea`. Every one of their48 routed
entries is included:15/12/12 distinct experts,39 banks total. This differs from
the earlier owner CPU proxy, which inspected12 routes and10 distinct experts.
The new bounded extraction reads77,955,072 original bytes. It is not a new
measurement of the earlier NumPy proxy.

The advancement rule is fixed before device results: independent numerical
oracles, original-capture parity and all integrity checks must pass; each local
output must meet the stated numerical screen; summed full-pipeline ABBA time
must improve by at least15%, mean saving must be at least15µs per selected
layer, and no selected layer may regress by more than2%. A positive component
result permits broader investigation only. It cannot authorize installation or
an automatic full-model numerical-profile admission.

The retained source64 diagnostic trace priced routed gate/up/down at7.514744ms
per T4 window. That trace includes diagnostic overhead and predates the
installed micro-pipeline. It identifies an absolute operator budget, not the
time this component will save in a concurrent installed verifier. The new
probe reports measured microseconds; whole-window savings require a fresh
matched runtime measurement.

## Memory and ISA budget

At2048×512, each Q8_0 matrix is1,114,112 bytes and a complete routed expert is
3,342,336 bytes.256 experts across ten owned layers require8,556,380,160 bytes
per GPU. Header-derived original banks are4,731,174,912 /4,865,392,640 /
4,865,392,640 /5,687,476,224 bytes, so replacement adds3,825,205,248 /
3,690,987,520 /3,690,987,520 /2,868,903,936 bytes respectively. This budget
assumes replacement, not retention of two complete device banks. It excludes
the unchanged dense, KV, GDN, PLE, drafter, graph and scratch allocations;
there is no full-residency or350K capacity claim for W8A8.

The exact retained e12 device object confirms `v_dot4_i32_i8`. Its Q8 GU/down
kernels use38/39 VGPRs,39 SGPRs, zero fixed LDS and zero scratch. Original Q4_K
GU uses47 VGPRs/42 SGPRs; Q5_K GU/down50/51 VGPRs and44 SGPRs; Q6_K down44/44.
These are compiler metadata, not measured occupancy. The selected IQ4_XS GU
has dynamic LDS and a different hoisted implementation, so its static
instruction listing is not directly comparable.

Q8 performs64 main DOT4 instructions per256 weight/activation products.
The native Q4_K/Q5_K arithmetic additionally recomputes integer activation
sums for affine correction, giving64 main plus64 correction DOT4 operations
at this source-level work granularity. Q8 avoids those minimum corrections
and packed scale/nibble extraction, while paying1.0625 bytes/value instead of
0.5625/0.6875. Static instruction counts from different kernel bodies are not
dynamic issue counts or a predicted throughput ratio.

## Build and use

Build the optional `qwen4_decode_moe_w8a8_probe` CMake target with the pinned
gfx906 SDK. For a minimal component build, the new host probe may link the
exact already-built native libraries, provided their source/object identities
and the unchanged public layout declarations are recorded. This is not a new
coherent runtime ELF.

The CPU mode converts and records the actual banks and runs a signed-dot
reference self-check without device execution:

```sh
qwen4_decode_moe_w8a8_probe cpu 1 new-cpu-output bank.bin capture.bin
```

The device mode takes a physical device index, repetitions, a new output
directory and bank/capture pairs. Run it only through the current owner worker
with immutable source/ELF/fixture pins. Raw matrices, activations, routing,
captures and generated artifacts stay private. Ordinary native numeric IDs,
tokenizer, target head and production profile are unchanged by this tool.
