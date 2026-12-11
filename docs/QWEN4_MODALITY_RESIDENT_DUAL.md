# Resident-dual modality expert banks

Opt in with `STRATA_Q4_W4A4=g16-g32pp-image-original-resident-dual`.
The profile has a distinct runtime/session identity
`qwen4-expert-phase-image-original-resident-dual-v1`. Existing modes retain
their storage and selection policy. This is a source/CPU checkpoint, not a
measured runtime or a device admission result.
For the exact READY-or-refusal command and the CPU-only conditional fallback,
see [resident-dual with one host-rebound layer](QWEN4_MODALITY_RESIDENT_DUAL_HOST_ONE.md).

R16/020 measured the immutable-host switch timing: 10–12 s and a 32.27 GiB
extra host arena (about 65 GiB process peak). The separate R16/031 run is the
state gate. The resident successor removes that arena and all transition **expert
payload** transfers. Graph recapture, STOP ordering and application-level
cost remain to be measured; there is no assertion that recapture is free.

## Layout and admission

Layers 8–31 use one 4,260,096-byte sized slot per resident expert: 2,359,296
Phase bytes, exactly 1,900,544 Original bytes at offset 2,359,296, then a
256-byte zero guard. Both views are 256-byte aligned. The 16 unaffected layers
use a single shared original payload and their existing slot geometry.
Existing external MMQ guard and reservation rules are not reduced. No new GPU
buffer, CPU image arena, or transition worker is required. Startup keeps at
most one combined payload per existing staging buffer; it writes and compares
both payloads and the guard at the actual device address before residency.

| Owner | Added guarded bytes | Added GiB | Reported R16 READY free GiB | Subtraction only, GiB |
| --- | ---: | ---: | ---: | ---: |
| 0 | 973,209,600 | 0.9064 | 8.00 | 7.09 |
| 1 | 4,866,048,000 | 4.5319 | 6.63 | 2.10 |
| 2 | 4,866,048,000 | 4.5319 | 7.00 | 2.47 |
| 3 | 973,209,600 | 0.9064 | 5.26 | 4.35 |

READY projections are not health, setup admission, or filled 350K evidence.
The configured GPU reserve is 768 MiB; the runtime floor is 512 MiB. The
separate host-memory floor does not apply to GPU memory. The earlier setup
room is the tight bound:

| Owner | Exact R16/020 cache bytes | Exact dual cache bytes | R16/020 setup room |
| --- | ---: | ---: | ---: |
| 0 | 4,966,055,936 | 5,939,265,536 (5.53137 GiB) | 14.26 GiB before the unchanged primary reserves |
| 1 | 6,039,797,760 | 10,905,845,760 (10.15686 GiB) | 10.04 GiB after reserves |
| 2 | 6,039,797,760 | 10,905,845,760 (10.15686 GiB) | 10.41 GiB after reserves |
| 3 | 5,922,357,248 | 6,895,566,848 (6.42200 GiB) | 8.59 GiB after reserves |

The 10.04 GiB rounded receipt projects a CUDA1 shortfall of about 120 MiB
before allocations, despite adequate projected READY free space. CUDA2 has
roughly 259 MiB of setup margin; neither is an actual candidate measurement.
Do not lower an existing reserve or proceed on a partial owner. The exact
geometry is derived from all 40 generation-0 slot witnesses in the R16/020
native log (SHA-256 `b3233fca5578de9f73ef0c03e8ee15a97e5f2db64f1a337bfac66f63af3876be`).
The candidate reports its exact byte demand and available room if it refuses.

## Address and state proof

- Startup verifies every expert identity, physical slot address and payload.
  The combined readback verifies both affected images and the guard; a shared
  slot is read once. The verifier separately reads back every entry in its
  owner's actual device residency and sized-offset tables.
- The verifier's all-resident planner captures the per-layer cache base plus
  the immutable leaf offset. Layout and arithmetic agree under the same leaf.
  Nonresident, expert-loan, parity, helper, batch and alternative target paths
  are outside this profile's admission. The new control excludes MTP and
  accepts no-drafter actual T1 and DFlash2 in the existing PP4 geometry.
- Prefill uses the same layer view for the Phase plan, Original MMQ table,
  native gather/dequant and ordinary or streamed-walk resident lookups. The
  original bucket receives the exact remaining slot extent from its adjusted
  address; a generic direct-read guard probe is also relative to that address.
  Qwen4 resident pointer-table MMQ retains its zero-overread shape admission.
  The affected Original path refuses streamed or foreign expert inputs.
- A validated image request or incompatible cold text request uses the
  inherited sticky-modality policy. All owners drain and old graphs are
  invalidated; live, checkpoint, and parked state is cleared on a leaf change.
  Revalidate all 10,240 selected addresses against the startup proof (no
  transition readback), publish one leaf, and recapture before inference. A
  failure is fatal, never a mixed-leaf fallback. Disk sessions remain refused.

Use the new `QWEN4_MODALITY_DUAL_BANK`, `DUAL_COMPLETE`, `DUAL_DEVICE_TABLE`,
`DUAL_READY_MEMORY`, `DUAL_VIEW_OWNER` and `DUAL_VIEW_COMPLETE` markers (all
prefixed `QWEN4_MODALITY_`). Startup claims full readback; transition markers
claim only identity/address validation against that immutable proof. Do not
reinterpret legacy per-transition readback evidence as dual-resident evidence.
The existing transition footer still charges request prefill and wall time.

## Incremental build and next gate

Rebuild `strata` from the exact patch and the R16 `a4e30720` base with the same
pinned gfx906 build options; affected translation units are
`src/program/generate.cpp`, `src/core/verify.cpp`, and
`src/prefill/prefill.cpp` (plus dependents of the two changed headers). No new
`.cu` kernel or CMake target. Bind the new ELF and control in a separate
profile, not an edit to the current selection. The existing R16 readers pin
the host-rebind layout; they need a separate explicit reader for these markers
before any hardware verdict. Keep the existing unchanged state cases, STOP,
vision predicate, 64K performance, filled 350K and qualification floors. The
successor is ready for an incremental build, not for unguarded execution or
promotion.

CPU verification: compile `bench/qwen4_decode/q4_affine_cache_test.cpp` with
both CPU packers as in [the cache test instructions](../bench/qwen4_decode/Q4_AFFINE_CACHE.md)
and run `resident-dual`. The test checks exact owner deltas, boundary offsets,
both images and the guard, late corruption in each region, unselected sharing,
immutable leaf changes, and address/alias rejection in a complete synthetic
owner census. Legacy modes still pass. This does not substitute for GPU bytes,
actual VRAM margin, graphs, or numerical state.
