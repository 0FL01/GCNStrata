# Native Q4_K affine GU on gfx906

This is the numerical profile `qwen4-q4k-affine-w4a8-v1`. It replaces the
gate/up arithmetic of the original Q4_K expert layers 8–31 in the admitted
Qwen4 N2048/FF512 model. Original IQ, Q5 and Q6 GU banks retain their own
formats. The default profile remains unchanged. This source is an implementation
and a component oracle, not a model-quality or 350K-capacity qualification.

## Representation and ownership

One runtime expert is `[packed GU | original Q5_K down]`: 1,703,936 + 720,896
bytes, an increase of exactly 524,288 bytes over the original blob. The host
source remains the original artifact. The cache owner replaces its resident
blob; keeping a duplicate original GU bank is not required. The CPU packer
checks the complete original geometry, exact source/destination extents,
nonoverlap and finite block scales. The original down bytes are copied by the
owner without conversion.

For each 32-value group, the packed weight stores signed nibble codes `c=q-8`,
FP32 `a=d*scale`, FP32 `b=round(round(8*a)-round(dmin*min))`, and exact integer
`sum_c`. Gate rows precede up rows. Codes, a, b and sums are separate planes;
their offsets and sizes are constants in `qwen4_affine_gu.hpp`.

Prepared activations occupy 2,432 bytes per token, with the allocation rounded
to 256 bytes. The view's capacity determines the offsets of the scale and sum
planes; active row count may be smaller. The F32 preparation kernel retains the
native finite Q8_1 quantization, including the fp16 scale. The exact integer sum
of A8 codes replaces the rounded native half-sum field. The Q8_1 import API
allows the verifier to reuse its existing quantization. It does not requantize.

Dot4 keeps eight signed-byte activation words. Dot8 stores four words each of
signed nibble `h=floor(x/16)` and `l=(x&15)-8`. Then
`dot(c,x) = 16*dot(c,h) + dot(c,l) + 8*sum_c`. Dot4 computes positive-byte
`q=c+8` and subtracts `8*sum_x`. Both paths have the same exact integer dot.

The new FP32 contract is explicit: `affine=fma(a,float(dot),round(b*sum_x))`,
then `term=round(dx*affine)`. Logical lane i adds groups i and i+32; logical
32-lane XOR reduction follows offsets 16,8,4,2,1. Legacy intermediate FP32 bits
are not an admission criterion. Dot4 and Dot8 must reproduce the same new
target. The native SwiGLU expression, finite hidden Q8_1 quantizer, Q5_K down
format and ordered top8/shared combine remain explicit subsequent stages.

## Narrow and bulk APIs

Group pointers, starts and counts remain device resident. Each output row is a
grouped entry; `ent_tok` maps it back to the original activation row. The launch
supports 1–256 group slots and 1–65,535 entry capacity, including a 4,096-token
prefill's 32,768 routes. Input plans must already be validated by their owner;
kernel bounds guards are not a substitute for the runtime's sticky plan-error
gate before committing output or state.

Separate gate/up planes use stride 512. Native MMQ prefill's destination has
`[gate512 | up512]` per entry and stride 1,024; element-interleaved output is
also supported and independently checked. The public down-only wrapper consumes
the supplied original or runtime down offset and has no decode-width limit. It
does not mutate the legacy benchmark phase selector.

## Component evidence contract

`q4_affine_pack_test` checks every code and affine metadata against the existing
independent scalar GGUF decoder, original-byte immutability, complete destination
coverage, guards and rejected geometry. It can read a retained `Q4W8PK01` bank.

`qwen4_decode_q4_affine_probe DEVICE ITERATIONS WIDTHS_CSV BANK CAPTURE` checks:

- A scalar CPU GU reference reading the **original** Q4_K codes and actual native
  Q8_1 activations, with the new reduction order and exact FP32 comparisons.
- Dot4/Dot8 equality through full GU, hidden Q8_1, down and combined outputs.
- Fused preparation versus native quantization plus scalar packing, including
  all signed A8 codes, finite clamp/zero inputs, smaller active row count and a
  deliberately poisoned native half-sum field.
- Separate, block-plane and element-interleaved GU layouts; original-bank native
  down with identical hidden Q8_1; inactive groups and changed-input A/B/A graph
  reuse; guarded allocations and full input/weight readback.

The exact captured T2 case uses its real weights, activations and routing. Other
widths repeat those two captured rows and routes and are explicitly labeled as
component expansions. They do not represent independent real prefill traces.
Timing uses `legacy,dot4,dot8,dot8,dot4,legacy`, first for the complete operator
and then for GU/SwiGLU and down controls. Complete narrow timing includes native
resident-plan construction; bulk uses a precomputed group plan in both arms.
The bulk legacy component is native grouped execution, **not the production MMQ
prefill**. End-to-end prefill/TTCR must therefore be measured separately.

Old-target output error is reported without an arbitrary rejection threshold.
Task-quality, deterministic own-target T1/speculation, state lifecycle, actual
350K residency and live AgentOps speed remain separate runtime gates.

Guard initialization completes on the default stream before the probe publishes
buffers to its nonblocking operator stream. Optional `import-diagnostic` mode
retains the original unsynchronized initialization as a bounded control: 16
ABBA import trials report mismatch locations and actual/expected words. A
synchronized import must still satisfy the unchanged scalar oracle. A failure
reproduced as initialization poison only in the unsynchronized arm supports that
specific ordering diagnosis; absence of a reproduced failure does not establish
its cause. No model or kernel arithmetic changes in this harness diagnostic.
