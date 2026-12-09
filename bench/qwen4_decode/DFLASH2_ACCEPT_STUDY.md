# Actual-tap DFlash2 acceptance study

This bounded experiment separates candidate recall, selector decisions and
precision effects on an existing AgentOps trajectory. It does not train or tune
weights and does not establish full-corpus acceptance or end-to-end throughput.

## What `HEAD=q8` does

The Qwen4 target's `output.weight` is native Q8_0. `Impl::init` in
`src/core/dflash2_qwen.cu` copies/repackages those codes and scales without
requantizing them when `HEAD=q8`. FAST1 quantizes each 32-value block of the
drafter hidden activation. `packed_head` evaluates all 248320 vocabulary rows,
using 3880 CTAs of 64 rows. `local_top16` and `fast_top_merge` select the global
top16 with score descending / token ID ascending ties. The rank256 selector sees
only those 16 candidates. Q8 names the head weight format, not candidate count.

The reference head uses the same original target weights and float activations.
It materializes every logit before selecting top16. In both cases the selector
then adds its learned predecessor/hidden/successor score and walks the block
greedily; raw head top1 and the selected proposal need not coincide.

## Fixed experiment

The capture driver requires the retained actual block-input fixture with
layers20/24/28/32/36, width2048 and exactly one trimmed pending anchor. Every file
is checked against its original receipt. It evaluates 64 evenly spaced anchors
over the first available 120 B8 positions. Context is formed exclusively from
true committed target taps before each anchor; every block uses the true anchor.
The 64 positions are fixed before observing any result and shared by four arms:

- BF16 drafter, FAST0, reference head, native profile.
- Current mixedQ4 drafter, FAST1, Q8 head; Q8 sensitive weights and BF16 codebooks.
- NativeQ8 drafter, FAST1, Q8 head, Q8 codebooks.
- MixedQ4 with reference head. Hidden and selector projection must be bitwise
  identical to mixedQ4/Q8-head. This arm isolates head activation quantization
  and reduction arithmetic from changes in the drafter or selector projection.

Each anchor has two ordinary warmup asks and three timed ordinary asks. GPU
events separate layers, head and selector; wall timing includes synchronous
candidate readback and host embedding staging. Context encoding, the subsequent
export ask, diagnostic passes and CPU selector calculations are excluded.
Repeated ordinary asks and the export ask must produce identical results.

`STRATA_DFLASH2_INSPECT` is compiled only into the standalone benchmark. The
engine target has no inspection fields, kernels, host tracking or allocations.
`inspect_last` reuses reference logits or materializes Q8 logits with the same
L8/R2 packed-head arithmetic and a different epilogue. It computes full-vocabulary
gold rank and top64. Its first16 IDs must equal the ordinary head's IDs; their
logits must differ by at most1e-4. Every head score must be finite and gold rank
must agree with the exported shortlist. An invalid diagnostic aborts the arm.

## Independent selector analysis

The CPU driver decodes the actual arm's predecessor and successor codebooks and
uses the exported native rank256 hidden projection. Its serial FP32 FMA order is
tested against host `fmaf`; its top16 autoregressive walk must match every native
proposal. It then computes two observations for each shortlist width16/32/64:

- Teacher-forced selector: each position receives its true preceding token.
  This diagnoses error propagation after an earlier wrong proposal.
- Autoregressive selector: each position receives its preceding selected token.
  Only this walk gives a counterfactual accepted prefix for a wider shortlist.

Teacher forcing alone cannot improve the first accepted prefix: before the
first error its preceding token already agrees with the actual target. The
analysis enforces this invariant. It records first rejection with gold inside
top16, at ranks17–32,33–64, or above64, plus recall and correctness by depth.

The result includes actual ordinary ask timings, prefix histograms, candidate
recall, raw head top1, teacher-forced selector accuracy, native-walk agreement,
precision comparisons of hidden/projection vectors and the isolated head
control. Top32/64 remain CPU counterfactuals until measured evidence justifies a
runtime implementation and its additional latency is measured. A mean output
proxy of `1 + accepted_prefix` is not a production throughput measurement.

## Running under the campaign owner

`build_accept_study.py` builds only `dflash2_qwen_bench`, from a hashed packet
containing the committed headers and affected sources. It never runs a GPU and
does not touch a shared build tree. The standalone CMake target uses the same
gfx906 HIP compiler, Release mode and compatibility headers as the native
benchmark. The build receipt records the exact source, packet and ELF hashes.

`dflash2_accept_study.py capture` is run only by the current GPU lease owner. It
uses the pinned image, fixed precision environments, read-only model/fixture
binds, one owned output directory and bounded owned-container cleanup. The
driver requires the pinned installed qualification plan, inherited descriptors8/9
bound to its lock inodes with exclusive flock, and the current `QWEN4_LAB_NAME`.
Every arm uses that exact outer-lease container name and owned labels. Signal,
timeout and other exception paths all perform exact-owner cleanup in `finally`.
The target identity recorded here is path/stat; its full-file hash witness is
the separately retained campaign-owner qualification record.
The separate `analyze` subcommand is CPU-only and runs with two BLAS/OpenMP threads.
Both stages retain failure receipts. Raw IDs, taps, hidden vectors and per-anchor
cases remain private. Capture is under20MiB for all four64-anchor arms; it does
not copy the206MiB tap fixture over SSH.

Host gate: `python3 bench/qwen4_decode/test_dflash2_accept_study.py` checks valid
and malformed records, rank/shortlist identity, native FMA ordering and the
teacher-forced prefix invariant. GPU compile, diagnostic parity, actual recall
and timings remain required evidence; host checks do not stand in for them.
