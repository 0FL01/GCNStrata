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

## Measured acceptance study, 2026-12-09

Source `af71da17bc803d7cde08367af630163ae4364be1`, standalone ELF
`acf92f3d9034f696d151cf52cd8798c543041e2c039e0e2ca60908dd59339170` passed
four-arm native capture and independent CPU analysis. All 1792 native proposals
were reproduced by the independent selector. The compact aggregate receipt is
`receipts/dflash2-actual-acceptance-study.json`; raw IDs and vectors remain private.

On the 64 fixed row18 anchors, mixedQ4/Q8-head accepted a mean 2.015625 draft
tokens, BF16/reference and nativeQ8/Q8-head 2.0625, and mixedQ4/reference-head
2.078125. Complete ordinary ask wall means were 2.9698ms,20.3583ms,3.3291ms and
10.6595ms respectively. These measurements exclude context encoding and describe
overlapping windows on one trajectory, not full-corpus throughput.

The first mixedQ4 rejection still had its gold token inside top16 in 47 of 63
incomplete windows. Top32/64 improved candidate recall but left accepted-prefix
histograms unchanged in all four precision arms. NativeQ8 preserved every BF16
accepted prefix here, while the mixed drafter differed on seven anchors.
Changing only head arithmetic left hidden/projection vectors bitwise unchanged
and changed the accepted prefix on two anchors. These results do not justify a
larger runtime shortlist or a slow reference head as the next latency experiment.

The first launch of this study failed in container cleanup after one complete
arm: Docker reported lower-case `error: no such object`, which the wrapper did
not recognize. That failed receipt remains retained. Source af71 fixes case
handling and persists native logs before cleanup; the fresh four-arm run passed.

`ablate` is an additional fixed CPU control: replace the selector walk with raw
head top1 at every position. It fits no score multiplier or position rule. It
also counts per-anchor prefix changes under top32/64 to distinguish exact
prefix preservation from a coincidentally equal histogram. This control needs
no further model execution.

The fixed head-top1 control passed on the retained captures. It reduced mixedQ4
mean accepted prefix from2.015625 to1.984375 (two fewer accepted tokens across
64 windows); BF16 lost six, nativeQ8 seven, and the reference-head mixed arm four.
The selector costs only0.0738ms in the fast arms. Per-anchor checks also confirmed
zero prefix changes at K32/64 in all arms, so the equal histograms did not hide
cancelling wins and losses. See `receipts/dflash2-head-top1-control.json`.

## Own-prefix two-pass mechanism experiment

`capture --refinement` fixes three mixedQ4/Q8-head arms: ordinary B8, a second
pass after freezing the first ordinary proposal, and a second pass after freezing
the first two. All share the same precommitted 64 anchors and warmed timing plan.
This is an untrained input intervention; the checkpoint does not establish that
replacing mask inputs this way will improve its predictions.

The benchmark-only `ask_refined` API accepts an anchor, position, B8 and a fixed
prefix count. It generates its own first pass internally. The second pass uses
those proposed IDs in their input embedding positions and retains them in its
output. Remaining selector steps start from the last frozen ID even when that
ID is absent from the second pass's shortlist. No true continuation ID or
guessed context tap enters either pass, and neither pass appends to the cache.
All embedding, head and selector work for both passes is included in timing.

The native runner checks repeated outputs, frozen-prefix identity and a fresh
ordinary ask after each intervention. The CPU analysis independently reconstructs
the forced-prefix selector walk, requires each first pass to match the fresh
baseline, and can require all baseline observations to match the prior study.
It reports paired accepted-prefix changes and marginal latency. Its break-even
round calculation assumes unchanged verifier/other work and is only a proxy;
adaptive verifier width and the changed request trajectory need E2E measurement.
If the mechanism gains enough accepted length to pay for its extra pass, an
independent actual request is the next gate before any runtime promotion.

### Two-pass device result

Source `64a64b6e0ce7609c24bc7285598eadf7ba8c50c7` compiled with the exact
retained SDK and passed native capture plus independent analysis. The fresh
baseline matched every af71 observation except timing bitwise. Own-prefix1
accepted a mean1.96875 tokens at5.9588ms per complete ask, compared with baseline
2.015625 at2.9812ms. Own-prefix2 retained mean2.015625 at5.9481ms. Prefix1 had
six longer and nine shorter windows; prefix2 had four longer and five shorter
windows. Every frozen-prefix invariant, independent selector walk and restored
ordinary ask passed. The added pass therefore costs about2.97ms without a net
accepted-length gain. This untrained mechanism is PARK; no holdout, runtime
integration or production promotion is justified by these results. The compact
receipt is `receipts/dflash2-own-prefix-refinement.json`.
