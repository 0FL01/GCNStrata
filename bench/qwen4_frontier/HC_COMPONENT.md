# Production HC component qualification

`qwen4_hc_parity` links the same `strata_qwen4_hc` object as the native runtime.
The protocol-3 extension qualifies the new by-value weights-only HPA path and
the explicit small-row admission. Hardware results remain **pending** until a
source/ELF/image/resource-bound run succeeds on the actual captured fixtures.
Earlier standalone HPA performance used another descriptor ABI and does not
qualify this kernel.

## Actual inputs and clean timing

Use the four retained layer-0 cases: attention/FFN at T2560 and T4096. Each uses
its actual BF16 down weight, injection weight and captured post-normalization X.
For these cases use `--mode 1 --hpa 1 --bench 1 --reps 8 --rounds 2`.
`--rounds 2` produces A/B/B/A, where A is the production BF16 component and B is
the production HPA component. Each interval contains the complete down plus
injection pair. W conversion, the per-CTA MODE guard and any BF16 fallback all
execute inside the timed production kernels. No X scan or converted-W cache is
introduced.

Injection has private partial storage in this component timing. A separate
untimed check models consumption of down output, then reuses the dead-lo prefix
through the production injection API. The diagnostic down-output copy is never
inside a clean timing interval. Neither the model's gr_silu consumer nor the
runtime metadata-cache lookup is part of this component timing. Startup W D2H
and CPU scanning are explicitly outside it; native qualification must record
their complete pre-READY cost and all 80 weight bindings.

Every actual run requires fullword equality of both outputs to hipBLAS, finite
inputs/results, all allocation boundaries, full input immutability, graph replay
and graph replay after changing X. The original captured X is restored and its
original output fingerprint is revalidated before ABBA. Each timing has a
completed-output check and a fresh poisoned replay outside its interval.
Source/configured shapes and their actual FNV witnesses are printed; the outer
packet additionally pins complete files with SHA-256.

The six new HC-small rows are 512, 1024, 1792, 2047, 2048 and 4095. They require
`--small 1 --mode 1 --hpa 0 --x-source-rows 4096`. The helper loads and checks the
complete X4096 file before taking the explicit prefix. This is captured-prefix
component replay, not evidence that a naturally occurring runtime small chunk
has that activation distribution. For small rows A is hipBLAS and B is the
production BF16 component. HPA remains restricted to T2560/T4096; negative
dispatch checks ensure the small-row flag does not widen it.

## Untimed adverse and MODE witnesses

Use `--witnesses 1` on one T2560 HPA case. Nine named synthetic cases cover
rounding ties, FP32 product subnormals, BF16 input subnormals, subnormal inputs
with normal results, underflow cancellation, large finite cancellation, partial
overflow, signed zero, and slab-level W refusal. All inputs are finite BF16.
The first eight cases have all four W slabs admitted. The refusal case mixes
one admitted slab with a BF16 subnormal, an exponent outside exact normal FP16,
and an all-zero slab. Both original production BF16 and production HPA outputs
must match every word of a fixed independent host bit oracle.

`overflow_partial` deliberately overflows a partial accumulation: its expected
result is signed infinity at every output. Only that named untimed synthetic
case permits exactly that nonfinite count and exact sign/word pattern. Actual
captures, clean timing, other synthetic cases and MODE witnesses reject every
nonfinite output. No tolerance or NaN wildcard is used.

MODE cannot be established for a later kernel by launching an earlier mode-set
kernel. A separate test-only HIP translation unit therefore includes the exact
production source under a different namespace. Two compile-time hooks bracket
the existing `tile_weights_hpa` body. They set only MODE bits 0..1 inside each
wave, retain the existing guard and by-value kernel signature, then restore and
read back the original complete MODE. Every wave emits a bounded guarded record.
The four directed-rounding cases have distinct known output fingerprints. A
forced-BF16 descriptor supplies a same-MODE reference, and the admitted-W case
must show HPA allowed only under RN. The guard witness describes the observed
predicate; it is not an independent instruction-retirement counter.

This test compilation is never linked into `strata` or `strata_prefill`; it is
not used for actual parity or timing. There is no serving diagnostic flag.
Removing the two test-hook preprocessor blocks makes the entire production CU
byte-identical to the integrated source at this change's base. Native and test
codeobjects still need their own build/resource identities. A checked local
stream drain keeps borrowed async symbol-copy sources alive before allocation
release on both success and failure. Device cleanup failure is fatal.

## Host and hardware gates

`python3 bench/qwen4_frontier/test_hc_component.py` uses no HIP library/device.
It compiles the complete helper against failing GPU stubs and executes the
actual MODE host wrapper with deferred-copy fault mocks. It checks independent
CPU FMA oracles, admission/prefix/observer negatives, missing or corrupted wave
records, drain-before-free and fatal drain failure. The source gate binds the
unmodified production CU after removal of test hooks. Existing HPA and HC-small
host suites remain additional gates.

No arguments return 77 before any device operation. `--check-only 1` verifies
fixture extents and prints `CPU_INPUTS_ONLY`; that status cannot qualify device
parity. Fresh owned containers, both installed hardware locks, exact image and
ELF pins, read-only input mounts, bounded timeout/output, zero process/container
exits, and recovery remain the outer packet's responsibility. The default
lifecycle accepts only exit 0. Any arithmetic, guard, input, mode, resource,
dispatch or runtime failure stops this qualification; there is no retry or
partial promotion.

After component success, native qualification must separately establish all80
metadata startup receipts, default-off neutrality, actual main-prefill dispatch,
short/32K/64K cold and append trajectories, full logical state/restore/STOP,
decode nonregression, long-context capacity, and matched live AgentOps TTCR plus
frozen replay. Component speedup is not a model PP or production claim.

## Protocol closure

`hc_component_results.py` validates the complete protocol-3 stdout after a
zero process exit and empty clean stderr. The caller supplies the exact shape,
flags, repetitions and full-file/prefix FNV witnesses. The parser requires the
ordered stream/graph/changed-X/restored-X checks, every adverse and MODE record
when requested, no-write admission checks, both fullword checks around every
ABBA sample, and a terminal record with exact counts. Missing, duplicate,
nonfinite, extra or incorrectly typed records fail closed. Only the named
untimed overflow oracle admits its exact expected nonfinite count.

The result reports GPU-event and host-wall medians separately, with each arm's
observed drift. It retains `runtime_qualified=false`. It does not use container
launch wall time as component timing or carry over the prior descriptor ABI's
performance. `python3 bench/qwen4_frontier/test_hc_component_results.py` checks
the framing and rejection boundaries using explicitly synthetic protocol
records; those CPU mocks are not device evidence.
