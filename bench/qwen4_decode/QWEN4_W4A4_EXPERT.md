# Complete native W4A4 expert discriminator

The explicit numerical target is `qwen4-expert-affine-w4a4-midpoint-v1`.
This component is not selected by the engine. It changes both GU and down
execution for original Q4_K GU / Q5_K down layers8..31, N2048/FF512.
Prompt, actual T1 and speculative consumers must eventually use the same
target; an old MMQ prefill fallback would be a different target and is excluded.

The first motivation is absolute complete-operator cost. Retained R10/030
synthetic T4096 has55.75ms of original native Q5_K down, whereas the complete
selected bucket MMQ control takes18.37ms. GU-only tiling did not pass its
narrow or complete-operator gates. R10/050 is a separate actual T512/198-expert
distribution diagnostic; it does not rewrite030 or itself advance a runtime.

## Numerical and memory contract

GU keeps original Q4 codes and precomputes the FP32 affine coefficients.
Down groups adjacent original Q5 codes into midpoint pairs: the represented
integer is `2*floor(q5/2)+0.5`. This is a declared weight quantization change.
For `a=RN(d*scale)` and `m=RN(dmin*min)`, the packed signed code is
`c=floor(q5/2)-8`, with `a4=RN(2*a)` and `b4=RN(RN(16.5*a)-m)`.
No tensor-error threshold selects or rejects this arithmetic.

Both input and hidden activations use per32 symmetric signed A4, with FP32
scale `d=RN(max(abs(x))/7)`, round-to-nearest-even integer conversion and
clamping to[-7,7]. An underflowed/all-zero scale emits zero codes and scale.
The input contract is finite FP32. The scale remains FP32; it is not the old
Q8_1 half scale or the scale used by the earlier CPU A4 proxy.

One packed expert is2,359,296B:1,572,864B GU and786,432B down, a458,752B
increase over the original1,900,544B. Across6144 affected experts this is
2,818,572,288B (2.625GiB), distributed224/1120/1120/224MiB by original PP4
owners. These are storage calculations, not a350K capacity qualification.
Original host/GGUF bytes and quantization IDs remain unchanged; a future
runtime must explicitly identify the transformed device layout.

The prepared activation is1408B perN2048 row or352B perFF512 row, plus final
allocation alignment. It stores four signed-nibble words, one FP32 scale and
one int16 sum per32-value group. All vector-load pointers require16B alignment.

## Complete execution and evidence

Direct DOT8 handles the integer products. GU uses logical32-lane output rows,
down logical16-lane rows. Weights and affine metadata are loaded once before
the expert's entry loop; the initial implementation uses no LDS. Each group
computes `RN(d*FMA(a,dot,RN(b*sum)))`; the header fixes the addition trees.
SwiGLU, hidden quantization, routing plan and ordered combine belong inside
complete-operator timings. The original selected MMQ is a separate control.

Required component evidence includes original-byte pack proofs, independent
integer/FP32 references for the new target, actual captured narrow and bulk
inputs, graph A/B/A and empty/reset handling, tails/capacity and guards,
paired complete timing and actual ISA/resource counts. Component error and
speed do not establish model quality, state, context350K or live AgentOps
TTCR. Any engine integration needs its own numerical-profile qualification.

## R11 first hardware result

The [R11/010 receipt](receipts/native-w4a4-r11-component.json) closes all four
component shards against this profile's independent image/GU/down/combine
oracles. Complete T2 is120.400→64.464µs, T3 is160.504→76.824µs; actual
T512/198 is4.47765→4.23840ms against production bucket MMQ. T1 is77.605→
78.891µs. These are paired component measurements, not generated tokens/s.

The frozen all-width screen is **false**: repeated-capture T64 is0.60110→
0.68411ms and T4096 is18.4043→39.9237ms. The hot-expert synthetic bulk
regression remains a concrete dataflow limitation. It does not erase the
actual bulk result or close the arithmetic candidate. The next discriminator
is a coherent own-target runtime with measured full prefill, state/lifecycle
and real AgentOps quality/TTCR. Numerical differences from original MMQ
remain diagnostic. Production and350K qualification are unchanged.
