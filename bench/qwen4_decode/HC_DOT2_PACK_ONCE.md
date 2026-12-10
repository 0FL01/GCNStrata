# HC DOT2 pack-once discriminator

This component-only prototype follows the rejected `688cf5a` dataflow. It does
not replace any runtime dispatch. The measured entry repeated a full residual
read, four RMS reductions and normalized FP16 packing in 65 down CTAs. Its
32,912-byte LDS allocation permits only one CTA per 64 KiB CU. Logical compiler
metadata reported 37/42 VGPRs, but the actual linked descriptors allocate 132.
Those resource facts do not isolate the cause of the threefold T2 regression.

The successor separates operand production from projection. One CTA per
original row/head performs the unchanged FP32 RMS reduction and writes the
normalized FP16 image once into caller-owned scratch. Projection CTAs consume
2,048-element K tiles using 8 KiB of LDS for two rows. A lane retains the exact
sixteen ascending eight-element chunks, four DOT2 instructions per chunk,
outer FP32 additions and wave64 reduction of the retained numerical profile.
The up/mix entry is unchanged. There is no K-split or reassociated partial sum.
Each read has three launches; the extra boundary is deliberately included in
the complete-chain gate. Any later persistent-grid fusion is another measured
change, not an assumed benefit of this prototype.

## Frozen controls before the next GPU campaign

The same ELF contains the original BF16 persistent read, retained FP16 read,
and pack-once read. The four retained Window/Batch norm/down and up kernel bodies
must be compared with the measured code object before hardware admission.
Actual allocated registers and LDS are read from linked descriptors, alongside
logical metadata; static limits are not reported as measured occupancy.

Two distinct actual T8 windows at layers 0/3/20/39, both HC halves, remain the
input fixture. Widths 1–7 are their prefixes, not independently captured narrow
trajectories. The original captured result must remain exact. The retained
numerical profile keeps its independent scalar FP64 arithmetic check. Pack-once
must reproduce that profile bit-for-bit for R, RMS, low rank, injection, mixed
output and both optional prefill/Q8 images at all widths. Its packed normalized
FP16 bytes and unused scratch are checked independently. Graph A/B/A changes
actual payloads while retaining allocations and graph arguments. Failure does
not silently create another numerical identity or relax this dataflow test.

Complete-chain timing uses two separately reported four-round ABBA pairs:
original BF16 versus pack-once, and retained FP16 versus pack-once. Each arm has
nine event samples per round, with all samples retained. Reset and readback are
outside events. Advancement still requires at least 10% lower complete-chain
latency versus original BF16 at both T2 and T3. Beating the rejected FP16 entry
alone is insufficient. Old-target tensor differences remain diagnostic;
language/task quality is a later full-model question.

Separate captured phase graphs measure retained norm/down and up, then new
norm/pack, tiled down and up. Inputs are prepared outside each event interval;
the remaining phases then run and verify the full canonical result. Every phase
sample is retained. These prepared-input measurements change cache order and
kernel boundaries relative to the complete read. Their sums are not an
additive verifier budget or an isolated causal decomposition of the old loss.
Only the complete-chain controls decide whether the new dataflow advances.

## Runtime follow-up remains conditional

A winner can borrow the existing per-read normalized-activation scratch, with
stream-ordered ownership and graph-stable addresses. It still needs supported
prefill/T1/spec/rollback consistency under its explicit numerical identity,
64K prefill performance, actual 350K capacity, and whole-model task/quality/TTCR
gates. The current two-row batch adapter remains a wide-prefill reuse risk.
Neither the old numerical profile nor this component alone qualifies production.

## Packed reference correction after R9 jobs010–013

The first frozen packet failed its CPU packed-image check before timing. Each
shard had already reproduced the retained GPU target's outputs, R and RMS for
its first width. The measured norm/down and norm/pack ISA both use a binary32
multiply for residual times norm, then `v_fma_mixlo_f16` for multiplication by
RMS plus positive zero directly into binary16. The original host check inserted
an extra binary32 rounding before conversion. It also preserved negative zero
where the fused positive-zero add produces positive zero.

The corrected independent reference computes the product of those two binary32
operands exactly in binary64, adds positive zero, then applies explicit software
nearest-even binary16 rounding. Boundary tests cover every finite adjacent
binary16 pair, signed zeros and the overflow boundary. Pinned actual operands
also demonstrate the double-round and zero-sign differences offline. Both the
packed-image check and the FP64 dot reference use this same documented operand
definition. GPU source, kernel bodies and arithmetic remain unchanged; fresh
hardware must pass the strict corrected check. The failed packet remains
immutable, and its partial parity evidence is not a timing or complete oracle
result.
