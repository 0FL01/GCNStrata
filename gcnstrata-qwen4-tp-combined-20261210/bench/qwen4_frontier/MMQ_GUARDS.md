# MMQ probe device integrity extension

This benchmark-only extension adds device allocation canaries, complete input
readback and raw clean event samples to the existing
[GU/down poisoned replay oracle](MMQ_ORACLE.md). It does not change MMQ device
code, quantization, routing, tile selection or the production runtime.

## What is checked

All thirteen allocations owned by the probe receive 64 uint32 canary words on
each side of the original payload. The payload pointer advances by 256 bytes,
retaining the existing alignment; original sizes and internal offsets are
unchanged. Checks compare all 1664 outer guard words. These guards detect
writes that reach the canary region; they are not a general GPU memory sanitizer.

The original XQ/HQ allocation already contains 128 complete 144-byte read-guard
blocks. Those blocks retain the original 0xff poison and are checked separately:
36864 bytes across XQ and HQ. They remain available to the pinned unmasked
Q8 loads. The new outer canary follows the full original allocation, including
this existing guard; it does not narrow the permitted reads.

Every original device input is read back and compared **byte for byte** against
the host input expected for that layout: the complete resident weight blob,
FP32 activations, slot permutation, source-row indices, live bounds and the
full initialized identity array, including its 128-entry read guard. Q8 inputs
and elementwise outputs are generated workspaces, so their logical payloads
are not classified as immutable original inputs.

Each input receipt records its complete byte count and expected/device FNV-1a
64-bit digest. The acceptance test remains exact byte comparison, so a hash
collision cannot substitute for full payload equality. File and ELF identity
in the hardware driver use SHA-256 independently.

The gathered reference must pass integrity before any timing. Each measured
arm then checks integrity twice: immediately after the final timed down
comparison, and after the fresh poisoned replay. The first check occurs before
poison can erase a change to the inner Q8 guard. Outer canaries are never reset
between these checks. All host comparisons, device readbacks, hashing and
poisoning remain outside the event brackets.

## Result schema and timing

The probe retains `oracle=poisoned_replay_gu_down_v1` and adds
`integrity_oracle=device_canary_inputs_v1`, `reference_integrity_pass=true`,
`timed_integrity` and `replay_integrity`. Both nested reports include actual
guard and input coverage, exact differences and per-input digests. An integrity
failure makes the arm's existing `exact` field false and the process exit2.
A damaged gathered reference exits1 before producing a timing result.

`samples_ms` contains every retained CUDA event sample in its original order;
the three warmups remain excluded. `chain_ms` is still the upper middle sample
after sorting, matching the original C++ median calculation. Host validation
cost is deliberately absent from the component chain timing. These are MoE
component measurements, not model PP or E2E throughput.

The numerical scope stays precise: final timed down is checked in full; GU
and down are checked in full during the separate poisoned replay. Timed GU is
not separately copied. Input and guard integrity are checked after both phases.

## CPU evidence and device-code binding

Fourteen host-flow tests pass for ordinary, bucket, I64 and wave8 target macros,
compiled with C++20 and `-Wall -Wextra -Werror`. Negative cases corrupt a GU
suffix canary, a down prefix canary, original weights or activations while the
mock leaves logical output unchanged. Another changes only the timed Q8 guard:
the replay passes after poison resets it, but the timed integrity check still
rejects the arm. A reference-input mutation is rejected before timing. The
mock prohibits all readbacks and memsets inside timed events.

The extension leaves `mmq_wave8_probe.cu`, the pinned shadow generator and all
MMQ numerical headers unchanged. The parent-owned first compile at source
`28122e0` produced unguarded probe ELF
`463bd9f29e96caaa5e0343db96a49dd65a93f9e1008ac236416738fc8747cfaf`, with wave8
code object `9163968bbe9c4855b45dbe5462a9734ed3b3b205679f8ab3e161363d33acab6a`.
That kernel has 111 VGPR, 26 SGPR, no private segment or reported spills and
512 threads. Its compiled resource result establishes neither device parity
nor an occupancy improvement. The guarded rebuild receives its own source/ELF
identity and must retain the device code-object identity, or obtain an explicit
instruction/body comparison if non-code metadata changes the object hash.

The retained private host receipt binds the changed host source, tests and
unchanged device sources. The public [probe source](mmq_real_probe.cpp) and
[host-flow tests](test_mmq_oracle.py) reproduce the control-flow checks. No
guarded HIP build or hardware validation is claimed by that receipt. Temporary
CPU fixtures and binaries are removed by the tests.
