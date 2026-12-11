# Qwen4 exact QSA value lane-width experiment

Status: standalone source and CPU checks ready. No HIP compilation, GPU parity,
occupancy or performance result is claimed. Production source and dispatch are
unchanged. The executable is an `EXCLUDE_FROM_ALL` target.

## Measured motivation and bounded hypothesis

The history-matched round10d actual layer39/owner3 fixtures measured the existing
wide-batch score/value pair at 4.303667 ms (Q396) and 4.3297865 ms (Q400).
Separate diagnostic events measured about 1.75584 ms in value and 2.56576 /
2.59392 ms in score. These are one-device component results, not model PP.
The compiled production value body had 114 VGPRs, 5768 LDS bytes, 64 threads,
no private segment and no reported spills.

The existing body keeps 4 dimensions times 8 heads both for the chunk fold and
for the final merge: 64 independent FP32 accumulator values per lane before
its other temporaries. The experiment distributes the same dimensions over
128 or 256 threads, keeping 2 or 1 dimensions per lane. A D4 clone provides a
control for effects of the template/code transformation itself.

Every output `(head, dimension)` still consumes cells in ascending order using
`fmaf`, skips masked rows, merges chunks in ascending order, and divides by the
same L. The common production score kernel and its reduction order are unchanged.
V code payload per CTA is still 256 bytes per selected cell. The scale-load
instruction fanout and transaction behavior can change; unchanged unique bytes
must not be described as a measured HBM result.

The intended mechanism is lower register pressure and more latency-hiding waves.
The principal falsifier is that inter-wave barriers and narrower loads cost more
than the additional scheduling capacity saves. Compilation must first establish
actual VGPR/LDS/private/spill counts for all three instantiations; source array
sizes alone do not establish occupancy. The Vega7nm ISA describes 64 KiB LDS per
CU and its bank organization; HIP defines `__syncthreads` as a whole-block barrier:

- https://docs.amd.com/api/khub/documents/QCer_iui4EP~tr~Xlf4VGA/content
- https://rocm.docs.amd.com/projects/HIP/en/docs-6.2.4/reference/cpp_language_extensions.html

Even halving the measured value time would lower the captured wide score/value
pair by only about 20%. The E2E effect requires a fresh measured critical path.
Head-splitting CTAs are deferred: they replicate V work and staging; dimension
splitting provides the first test without that replication. A separate possible
score hypothesis is G4 head groups with fewer resident Q registers, but that
requires its own reduce-scatter proof and is not part of this prototype.

## Build closure

Build from a separately frozen source tree, without modifying a running campaign
or its compiled inputs. The normal isolated CMake build provides:

```sh
cmake --build ISOLATED_BUILD --target qwen4_pattn_value_probe -j4
```

It requires the same q4_lite/gfx906 configuration as the existing probe. For a
small standalone build with no strata library dependency:

```sh
sh bench/qwen4_frontier/build_pattn_value_probe.sh FROZEN_SOURCE FRESH_BUILD_DIR /opt/rocm/core-7.14/bin/hipcc
```

That script compiles the unchanged production `qsa_pattn.cu`, the experimental
`pattn_value_kernels.cu`, the host probe, and the host-only sqrtf compatibility
shim. Flags `-O3 -DNDEBUG` match the observed runtime CMake Release flags; no
fast-math override is introduced. Bind the four sources, all included headers,
script, toolchain, resulting ELF and static resources before device execution.
This recipe has not yet been executed with HIP.

## Minimal actual-input hardware screen

Use the retained round10d layer39 fixtures, preserving their exact bytes and
history receipt. Run under the current admitted owner lease and immutable image
with read-only binary/fixture mounts. Each invocation is bounded externally to
300 seconds; retain stdout, stderr and actual exit status. Initial screen:

```sh
qwen4_pattn_value_probe --fixture ACTUAL_Q396_FIXTURE --queries 366 --device 3 --reps 8 --rounds 2
qwen4_pattn_value_probe --fixture ACTUAL_Q400_FIXTURE --queries 373 --device 3 --reps 8 --rounds 2
```

These prefixes match the new runtime's balanced full batches, and retain the
corresponding prefix of captured reference output. A positive result should
then be screened at complete Q396/Q400. The `--check-only 1` option validates
fixture/header/content and query extent without any device call.

Each process first compares every output DWORD against the captured production
output for production D4, clone D4, D2 and D1. It then compares separately against
fresh production outputs under mixed widths (0/1/31/32/63/64/65/127/128/2047/2048/
2051), mixed masked pages and all-masked pages. All-masked output must be positive
zero. It restores the exact inputs and repeats the captured-output comparison.

For each candidate, both pair and value-only scopes get independent A/B/B/A
measurements in the same ELF. A value-only measurement starts from the same
production score scratch. No poison, copies, or diagnostic events occur inside
the timing interval beyond the surrounding start/end events. Last timed output
is compared, then a poisoned replay is compared. All 8 input payloads are read
back byte-for-byte and all 10 allocation guards are checked after each replay,
including the explicitly mutated-input phases against their temporary expected
bytes. Mutated phases cannot hide corruption by restoring first.

Each candidate launch returns a receipt after successful enqueue, checked for
actual D, threads and CTA count. The production pair uses its existing enqueue
receipt. Submitted-work receipts do not replace stream-completion checks.

At the default 2 rounds, a successful log has exactly **138 records**: 64 fullword
oracles, 24 timing records, 43 integrity records, 4 dispatch records, fixture,
device and final result. Validate explicitly with the observed process exit:

```sh
python3 bench/qwen4_frontier/pattn_value_results.py SAVED_STDOUT --exit-code 0
```

The parser preserves separate reference medians for each candidate and timing
scope, retains raw samples and negative gains, and refuses missing, duplicate,
reordered, corrupt or incomplete records. Its PASS validates the log only; the
owner must separately bind source/ELF/fixture/configuration/exit/cleanup. No
production promotion or PP claim is implied by a component result.

## CPU evidence

```sh
python3 bench/qwen4_frontier/test_pattn_value_probe.py
python3 bench/qwen4_frontier/test_pattn_value_kernel.py
```

Nine protocol/fault groups pass, including 49,152 comparisons of the actual
extracted fold lambdas and complete dimension ownership. The full-body test
executes the unchanged production and experimental bodies as CPU lane threads
with real CTA barriers: 32 CTA invocations and 49,152 equal output DWORDs,
including empty width, a chunk tail, full2051, masked rows, dead chunks, both KV
heads, output guards and immutable inputs. Identical shared mask stores use an
atomic integer only for the CPU memory model. CPU math, memory model and mocked
runtime are not substitutes for HIP/device qualification.
