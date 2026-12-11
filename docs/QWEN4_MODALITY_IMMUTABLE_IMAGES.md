# Immutable host images for modality rebind

This changes the host dataflow of the explicit
`qwen4-expert-phase-image-original-v1` profile. Its Phase and Original payloads,
slot geometry, arithmetic, request policy and SAVE identity remain unchanged.
Other profiles retain their existing cache fill path. There is no added GPU
allocation, inference streaming or new device kernel.

The frozen c574 runtime passed the 26 native modality cases in R15/031, and its
unchanged fixed32 image request passed the semantic predicate in R15/032. It
still spent about 37 seconds switching to Original and about 64 seconds
switching back to Phase. Those timings include transfer, readback, CPU packing,
hashing and graph recapture; there are no per-subphase timestamps that would
assign a measured fraction to one of them.

## Source lifetime and byte budget

Before READY, the engine owns copies of all original expert payloads and the
different Phase payloads for layers 8 through 31. An ExpertSource may assemble
an expert in reusable storage, so no borrowed source pointer is retained. The
unchanged Phase images alias the corresponding owned Original image.

For the qualified weight inventory, the original bytes total 20,149,436,416
and the additional Phase copies total 14,495,514,624. The immutable host arena
therefore holds **34,644,951,040 bytes (32.265625 GiB)**. Metadata is bounded by
40 layers, 10,240 expert identities and four owner slot maps. The arena is
anonymous host memory, not CUDA-pinned storage; the existing per-owner bounce
buffer remains responsible for host-to-device transport.

Admission runs after the current model setup has established its live process
charge. A strict mode of the existing host-memory sampler chooses the restrictive
available capacity across MemAvailable, cgroup ancestors, memory.max, memory.high
and the operator memory cap. It refuses malformed or unreadable membership and
control files, partial limit/current sets and unresolved group directories;
there is no fallback to MemAvailable when a cgroup cap is unknown. Other callers
retain the general sampler's existing behavior. The arena must fit after reserving 2 GiB of setup slack
and any observed process peak RSS above current RSS. Missing RAM or RSS/peak
telemetry, arithmetic overflow, allocation failure or incomplete capture fails
before READY. This bound is not a reservation against unrelated concurrent
allocations; hardware qualification must report actual process RSS, peak RSS
and swap as well as the effective admission limit.

Initial loading still packs the exact Phase bytes once, writes every GPU bank
and performs full byte readback. Each owned CPU copy is checked against its
source. After all 10,240 identities and all owner slots are present, the Phase
digests must match the initial verified bank digests and the entire arena is
sealed with `mprotect(PROT_READ)`. It stays alive until engine destruction.

## Transition ordering and provenance

All owners first drain, all old expert graph handles are invalidated, and the
existing live/checkpoint/parked cache domain is cleared. Four host workers then
fill disjoint owner caches from the immutable target images. Each individual
write still uses the existing blocking H2D path, followed by full D2H readback
and `memcmp` against that exact image. A thread checks its actual CUDA device
before its first write.

The expected layer FNV binds the same ordered `(layer, expert, slot, bytes)`
identities and full payload bytes as the predecessor. Its generation-independent
value is prepared once. It is reused for a completed layer only after all 256
actual writes passed full equality against the sealed image. The cached digest
is an expected-image witness; **actual full-byte equality remains mandatory**.
It does not replace readback with a hash or omit untransformed experts.

The caller joins and validates owners in canonical order. Each owner emits its
ten BANK rows only after that owner has joined. Other workers may still be
finishing, so the first-owner BANK marker is preserved without interleaved row
order. The whole BANKS_COMPLETE footer and active-leaf publication occur only
after all four joined proofs. The existing checked graph recapture follows.
Every failure joins all launched workers and remains fatal; it cannot publish
a partially rebound leaf or continue generation under mixed bank formats.

STOP retains the observed ordering contract: the real first-owner marker,
complete-bank footer, recapture/transition footer and next request boundary.
Whether copies on another owner were still active at the precise STOP instant
is not asserted without hardware evidence. All transition work is still inside
request prefill timing, including new memory telemetry. Startup preparation is
reported separately rather than disguised as faster request work.

## CPU evidence and hardware gate

`bench/qwen4_decode/q4_modality_images_test.cpp` uses miniature payloads with
all 10,240 identities. It checks extent/budget refusal, exact chronological
digests, source-buffer reuse, fixed-slot uniqueness, unchanged-image aliases,
partial and duplicate seal refusal, and an actual child-process write fault on
the read-only arena. Its four-owner barrier and fault cases check canonical
early proof emission, successful joins and worker/validation exception cleanup.
These are host ownership tests, not GPU correctness or speed measurements.

The next hardware packet must bind its own source and ELF and retain the
unchanged 13 cases under both T1 and spec8. It must verify complete bank bytes,
repeated-leaf digests, own deterministic output/state, graph recapture, cache
domains, STOP ordering and ordinary cleanup. It must report startup and each
transition wall time, per-owner joined-fill times, effective RAM admission,
RSS/peak/swap and the fixed32 image request. Existing text quality, 350K capacity
and production gates remain necessary before promotion; this document claims
no hardware improvement or inherited qualification for the successor.

## R16 clean native cost

On four MI50s the [clean switch receipt](../bench/qwen4_decode/receipts/20261211-r16-immutable-clean-switch.json)
measures the recovered source `ec76ae28`, not the unavailable historical ELF.
The paired build's [device identity](../bench/qwen4_decode/receipts/20261211-r16-modality-build-witness.json)
is byte exact; the hardware test used the new `e35a81d0` ELF. With all 10,240
experts resident, cold text/image/text/image/text produced the same 32 tokens
on each revisit of its own leaf. Fresh Phase→Original transitions took 11.826
and 10.090 s; Original→Phase took 12.383 and 11.106 s. These are native totals,
not HTTP wall time. Individual owner fill/readback times account for most of
the wall; adding those overlapping times would overstate the cost.

The immutable arena was 32.266 GiB. READY took 118.750 s, peak process RSS
through the last sampled transition reached 67,113 MiB, and all sampled swap
readings were zero. There was no additional device weight allocation. The
partial-prompt timing test establishes neither actual 350K fill nor 8/8 task
quality. Replacing the whole bank is still a ten-second request-path cost.

## Installed qualification (R16 only)

The `qwen4-dflash2-immutable-modality-production-v1` owner in
`bench/qwen4_frontier/promote_decode.py` is distinct from the R13 phase and
R15 repacking paths. It requires the exact R16 runtime and restored e12
reference, the R16 text policy/validators from the qualified HTTP packet,
unchanged R15 red224 transport and wire bytes, and exact independent raw
review. The reviewed `modality-release-closure.json` and its `-root-review`
file bind the completed campaign and recovered e12, both native modality arms,
the separate fixed32 pair, actual text state/rollback, matched 64K and
349000+16 work, eight successful unchanged AgentOps tasks and own replay. The
closure's relative `files_sha256` map is also pinned by the installation plan;
see `agentops_modality_promotion.release_evidence` for the expected packet
paths. CPU staging receipts, R15 history and failed task windows cannot
substitute for any of these results.

For an admitted installation the same process must show only Phase generation
zero during own text replay, then Original generation one for the unchanged
fixed32 request, then Phase generation two for the first qualified cold text
request rerendered and replayed byte-for-byte. The owner retains each bank-log
snapshot, compares all active payloads to its own native hardware receipt,
reparses fixed32 SSE, and charges both switches to prefill and wall time.
Each stage must extend the previous log, with no unexpected native requests.
The original e12 ELF and MTP1207 profile stay paired in the retained alternate
Compose descriptor. Any failed installed gate follows the existing guarded
rollback. None of these source changes is an installation or hardware result.
