# HC DOT2 packed runtime candidate

This opt-in candidate connects the measured `up_rows8` component dataflow to
every existing typed HC model consumer. It changes no default BF16 dispatch and
has no production qualification by itself. Source `28e9d675` and the R9 060–063
component receipt establish the component evidence; a fresh complete runtime
build and hardware gates bind this integration separately.

The arithmetic identity remains `qwen4-hc-w16a16-dot2-f32-v1`. The measured
normalized FP16 image, R/RMS, bottleneck, injection and mixed output match that
explicit corrected new-target reference. The three HC matrix kinds remain the
distinct runtime-only `Qwen4HcF16` kind. Existing process/session identity and
unsupported-mode admission continue to separate this target from BF16. Original
token and float equality remain diagnostics, not the new arithmetic quality gate.

## Scratch ownership

- Verifier groups borrow their existing `xn_ + tb*HC*N` F32 slice. The packed
  image needs `n*8192*2` bytes, half the slice's capacity. Groups retain disjoint
  original row offsets; no packed slice crosses a group boundary. The owner
  stream orders norm/pack, down, up, optional Q8_1, and downstream consumers.
- Scalar block execution borrows `bb.gr.xq`, the existing aligned HC image
  carve, for each of the two sequential half reads.
- Owned contiguous prefill borrows `m.xn16`, already allocated at two bytes per
  HC input element. Strict existing profile guards exclude borrowed, helper,
  internal pipeline, alternate image and unfused modes. The residual/norm tail
  can overwrite this image only later on the same stream. No image is shared
  with a parallel expert stream.

No arena size, class layout, allocation or graph pointer changes are introduced.
The complete runtime API reuses the measured validation and flow2 launch path;
the retained component/control entry points stay available and unchanged.
Kernel bodies and descriptors must be compared to the measured code object in
the coherent build evidence, not assumed equal from source similarity.

## Resident arithmetic witness

Every converted HC matrix is copied back from its actual resident arena after
upload and compared byte-for-byte with the expected FP16 image. The loader
reuses its dead source staging buffer; no extra persistent host or GPU buffer
is allocated. Contiguous coverage and the complete matrix extent are required.
Each matrix emits its current device, canonical tensor name, distinct kind 6,
byte extent, rounded-word count and FNV of the verified payload. One completion
record per loaded owner summarizes those bytes. A qualifier must validate all
240 matrices across 80 halves on the four expected ten-layer owners, not accept
an environment variable or one count alone. This startup check is outside model
prefill/decode timing. Original pack files remain unchanged.

## Required hardware discriminator

A short same-new-target actual-T1 versus speculative comparison must first
establish that full-model prefill and decode use the intended typed arithmetic.
All 80 HC halves must be accounted for by loader/runtime identity. Early 64K
prefill performance is required before spending a full AgentOps qualification:
the component's materialized contiguous layout uses only T8 prefixes and does
not establish wide-prefill reuse or latency.

Further qualification requires own-target state/rollback and STOP/remount,
all canonical owners, 350K capacity, actual complete native AgentOps and live
task quality/acceptance plus TTCR. Existing PP4 file SAVE/RESTORE refusal remains
an explicit limitation; no unsupported disk-state proof is claimed. The matched
reference stays original selected BF16 for performance/quality diagnostics,
while same-target state equivalence uses this candidate's actual T1.

The R9 component's 57–66 microsecond saving per eight HC halves implies only a
conditional 0.57–0.66 millisecond estimate over 80 similar critical-path halves.
It is not a measured model speedup or a path to the 200 t/s goal by itself.
