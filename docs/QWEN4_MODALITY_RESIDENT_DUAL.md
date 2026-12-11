# Resident-dual modality expert banks

Opt in with `STRATA_Q4_W4A4=g16-g32pp-image-original-resident-dual`.
The profile has a distinct runtime/session identity
`qwen4-expert-phase-image-original-resident-dual-v1`. Existing modes retain
their storage and selection policy. This is a source/CPU checkpoint, not a
measured runtime or a device admission result.

The reported R16/020 immutable-host run passed its state gate, but still spent
10–12 s switching and held a 32.27 GiB extra host arena (about 65 GiB process
peak). The resident successor removes that arena and all transition **expert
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

These are projections from a READY snapshot, not actual headroom or 350K
capacity. In particular a separate 2.50 GiB free floor, if required by the
release gate, is not met by the projections for owners 1 and 2. Never waive a
floor or lower the existing reserve to get this profile through admission.
The candidate prices exact full-owner slot extents instead of assuming every
primary slot is the largest one; it keeps the original reserve and owned
prefill budgets, refuses partial owner fits, and reports actual free bytes and
applicable runtime/configured reserve before READY on all four owners.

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
