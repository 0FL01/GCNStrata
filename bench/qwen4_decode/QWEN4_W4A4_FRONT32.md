# Front32: direct text Phase packing of IQ4_XS experts

Status: bounded component source, not a runtime target. No inherited quality,
state, capacity or speed result. This profile is `qwen4-expert-phase-front32-iq4xs-affine16-v1`:
front 0–7 use the new IQ4_XS/Q5_K conversion, middle 8–31 use the existing
Q4_K/Q5_K pack, coda 32–39 stays original. It is not a claim of all-40 enablement.
No runtime configuration accepts it. This follows the sequential PP4 placement
0:0–9, 1:10–19, 2:20–29, 3:30–39 and does not change it.

## Evidence and budget

Tensor inventory was read from the selected trunk GGUF on amude, not inferred
from its filename. `gate/up` shape `[2048,512,256]`, down `[512,2048,256]`.

| Physical layers | GGUF gate/up then down | Bytes gate, up, down per expert | Total per expert |
|---|---|---|---:|
| 0–7 | IQ4_XS (23), Q5_K (13) | 557,056 / 557,056 / 720,896 | 1,835,008 |
| 8–31 | Q4_K (12), Q5_K (13) | 589,824 / 589,824 / 720,896 | 1,900,544 |
| 32–39 | Q5_K (13), Q6_K (14) | 720,896 / 720,896 / 860,160 | 2,301,952 |

- **Actual retained layer 0:** R14/062 selected e12 full GPU body T2 **425.759 µs**,
  T3 **521.440 µs**; R15/073 clean selected repeats **425.679 / 528.560 µs**
  (conventional median). The R14 separate event diagnostic's `routed_complete`
  span, the only closely relevant interval, is **107.520 / 155.840 µs**
  (T512 **5.321 ms**). It excludes the separate plan and combine intervals
  and is not clean ABBA. Do not subtract these from clean whole-body measurements.
- **Retained middle layer 10:** R11 corrected raw G16 full operator means
  selected original **119.608 / 161.347 µs** → Phase G16 **67.205 / 81.701 µs**.
  T2 was actual, T3 repeated the T2 rows; original samples shared the fixture
  and the timing included A4/Q8 prep, plan, and combine. The original wrapper
  failed its image-length check; the raw arithmetic reparse did not change it.
  R14 outer routed-only is ~90% / ~97% of the R11 middle *complete original*
  time; that cross-run comparison shows scale, not a cost delta attributable
  to format. There is no matched clean class-by-class T3 sweep in R11–R15.
  Earlier direct T2 complete original arms on one corpus: layer 0 **115.846**,
  layer 10 **119.452**, layer 32 **132.058 µs**; the tested W8A8 replacement
  was parked, not retested here. Coda has no identified T3 component match.
- G16 middle R11 T512 was **4.723 vs 4.510 ms** for selected MMQ; do not carry
  this wide G16 loss/gain to G32. In R12/R13 complete Phase G32/selected cold
  64K PP was **1.0298×**; R13 live emitted different token work. Neither is
  evidence of outer-layer throughput or quality.
- At the observed L0 span, `8×span` is **0.860 / 1.247 ms** at T2/T3. It is
  an eight-layer scale estimate, not the measured sum or theoretical ceiling
  for the whole model. A replicated 15% component saving would be about
  **0.129 / 0.187 ms** at that scale; actual gains are unknown. This is worth a
  bounded discriminator, not a wide model campaign yet.
- Front packed **2,359,296 B**, +524,288 B/expert, exactly **+1,024 MiB** on
  owner 0 if all front experts are resident, before scratch/fragmentation.
  Combined replacement premium versus original by sequential owner is
  `[1248,1120,1120,224] MiB` including the unchanged middle Phase premium.
  A coda expansion would be only +56 KiB/expert but needs an independent Q6_K
  down policy and quality decision; it is deliberately not in this run.

Evidence: [R11 G16 raw reparse](receipts/w4a4-g16-r11-component.json),
[R12 Phase](receipts/w4a4-phase-r12-early.json), [R13 Phase](receipts/w4a4-phase-r13-qualification.json),
[R14 paired layer cost](receipts/20261210-r14-head-ep4-paired-cost.json),
[R15 selected layer repeat](receipts/head-ep4-gdn-layer-r15.json),
[earlier W8A8 negative](receipts/20261210-moe-w8a8-actual-component.json).

## Arithmetic and discriminator

For each IQ4_XS group32 decode `ls` from the 16-bit high scale field and
low nibble, `dl=d*(ls-32)`. Map the actual IQ4_NL codebook value `v` to
`q = RNE((v+127)/16)` (`0..15`), directly from the raw code. Store signed
`c=q-8`, `a=16*dl`, `b=dl`; then `a*c+b=dl*(-127+16*q)` up to FP32 rounding.
The normalized per-weight absolute error is ≤8 in codebook units, not an
end-to-end tolerance. There is no dense intermediate or second quantized
source. Q5_K down uses both nibbles and high bit plane and the existing Phase
midpoint representative `2*floor(q5/2)+0.5`, with the original scale and min.
Bad layer, geometry, overlapping memory, and nonfinite scale reject before any
Front32 image writes. The CPU oracle uses independent lattice search and
canonical raw GGUF dequantization, including source/extent/canary checks.

**081**: real independent L0 T2 (15 experts) and T3 (22 experts) frames,
No rows are cycled; exact capture SHA, owner 0, [0,10) and captured
native output are gates. Same-ELF Original IQ4_XS/Q5_K vs G16 decode Phase.
**082**: same new L0 weights vs original L0 selected bucket MMQ, G32 bulk4,
matched complete schedules with one plan per arm and prefill combine. The
retained T512 trace is real **layer 10** activations and top-8 IDs (198 experts)
used as a proxy on L0, with common uniform weights/zero shared output. No
retained native bulk L0 activation/route dump was found. Report only a proxy
result until a true L0 prefill capture is collected. Actual packed/reference
switches and control residency are read back outside timing. The bulk payloads
request 445.5 MiB candidate plus 448 MiB control before scratch, not a model
capacity claim. Both jobs use physical GPU 0 through an exclusive all-four
lease, not concurrent measurements. The experiment retains all original
routed inputs and compares separate raw-weight CPU A4/GU/down/combine oracles
and changed, empty, poison/guard, replay/reset. The unfused SwiGLU oracle uses
the same device exp primitive. Candidate outputs are *not* expected equal to
original. Require all three complete ABBA ratios ≤0.85 at both narrow widths
before advancing; separately require ≤1.05 in bulk. An unfavorable ratio is
not a numerical failure. No unchanged middle rerun.

The host builder `build_w4a4_front.py` uses a hash-pinned exact Git export
(`target.tgz`) and the immutable `ec76ae28` libs; compiled sources are read-only.
It produces a CPU executable and the gfx906 probe, not a serving ELF. The
pack executable checks only one expert in memory at a time; the stage reads
411.25 MiB total bounded original slices (15+22+198 experts), host local.
The `w4a4_front_packet.py stage` command validates the actual pack CPU oracle
before producing private job/plan JSONs. Neither command starts an inference
container, requests GPU devices, enqueues, or changes production. The guard
refuses if a worker has active/pending work or any foreign container is present;
never bypass it. A fresh same-owner `001-target-pin` is required at GPU time.
