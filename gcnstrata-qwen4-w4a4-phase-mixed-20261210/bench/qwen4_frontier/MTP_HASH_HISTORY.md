# MTP raw hash: request history and exact address scope

This is a helper/source qualification correction. It changes neither runtime
arithmetic nor reset, cache, MTP, allocation or model behavior. It is based on
runtime source `5c23dd4cd0268a639a48a4f81e25bed8bd0d91da` and the retained R13b
reference-arm failure. Actual GPU bytes at the differing cells were not
captured; the aggregate hash cannot identify those cells.

## What the native observation hashes

In `src/program/generate.cpp`, `kv_arrays(ms)` selects the MTP state's K codes,
V codes, K scales and V scales for INT8. `mL = min(L, ms.max_cells)` is hashed
using `hash_cells(pool, width, 0, mL, ...)`. These are logical token positions
beginning at zero, not a whole-allocation, rounded-page or active-window hash.
The helper uses the identity-layout host copy when streaming is enabled. The
retained diagnostic profile is fully resident (`kv_mode=0`).

The compiled Qwen4 geometry has two KV heads, head dimension256 and page size4
(`include/strata/core/geometry.hpp`, `include/strata/kernels/qsa.hpp`). For cell
`c` and head `h`, the code offset is:

```text
row = ((c / 4) * 2 + h) * 4 + c % 4
K/V byte offset = row * 256
K/V scale byte offset = row * 8
```

Four FP16 scale words cover the four 64-value groups of each head. The INT8
writer in `src/kernels/cuda/kv_q8.cu` writes all256 code bytes and all four
scale words per head at the absolute `step[kStepPos]`; there is no missing
scale padding within an otherwise written cell. Both K and V are written.

At `L=351`, the observation covers 370656 bytes across the four arrays. Cells
349 and350 are page87 offsets1 and2; cell351 at offset3 is excluded. Neither
page padding `[351,352)` nor any later capacity byte can cause this hash
difference. A cell contributes1056 bytes including both heads, K/V and scales.

## Why the target frontier is not an MTP write frontier

The ordinary serve cold path (`resume==0` in `src/program/generate.cpp`) calls
`session_zero` for the trunk owners. `src/core/session.cpp` clears only their
owned QSA states. The drafter owns a separate `QsaState`; its startup load
calls `qsa_state_zero(st_, ...)`, but ordinary cold requests do not repeat that
clear. `MtpDrafter::set_prompt_len` only updates a scalar. This is separate from
the special Loop diagnostic reset and from snapshot restores.

`MtpDrafter::prefill` writes absolute cells `cell0+i`. For short prompt320,
`first_needed = 320 - 32768 - 64` is negative, so no leading group is skipped.
Reading the first319 target tokens populates MTP cells `[0,319)`. Position0
is written normally; a missing position0 or unwritten scale region is not the
mechanism described here.

For the retained serial PW0/spec4/min_p0/no-suffix policy, consider a target
window starting at `q` with `a` accepted drafts. Its next target window starts
at `p = q+a+1`. In `src/core/mtp.cpp`:

1. `draft()` sets catch-up `T=a+1` and writes cells `q..q+a`.
2. The round's first draft is produced at cell `q+a`, without an extra append.
3. `max_steps=3`; chain steps `j=1,2` write `q+a+1` and `q+a+2`.

Thus the existing MTP writes reach `p+1`, while the next target window can
commit `p..p+3`. At a length/EOS completion the expression
`!use_mtp || eos || produced_n >= max_new || mtp.draft(...)` skips catch-up for
the final target window. If that window commits three or four rows, one or two
positions in the target's `[0,L)` remain from the preceding request history.
Some other final rows may contain this request's speculative MTP values rather
than the canonical target-residual catch-up values; they are still a raw
observation, not a canonical MTP prefix witness.

For a final `L=351`, the potentially untouched positions are cell350 or
cells349–350. This is a bound from the source and resolved policy. The exact
last-window acceptance ordering was not recorded, so it is not a claim that
these exact device bytes have been localized in R13b.

## Why those positions are outside the completed drafter's reads

Every MTP record sets `step[1]=cell+1`. `window_ids_kernel` in
`src/kernels/cuda/verify_kernels.cu` selects `[max(0,cell+1-window),cell+1)` and
stores its exact width. `qsa_decode_attn.cu` bounds active cell loads by that
width before using the page-table row. `record_front` appends the current cell
before `record_rest` reads it on the same stream. Consequently the last draft
query at `p+1` reads through `p+1`, never `p+2` or `p+3`. The skipped final
catch-up introduces no later drafter read in that completed request.

A subsequent cold request overwrites its own prefix before reading it. A
checkpoint/live continuation has a different catch-up/restore protocol and
must keep its own strict same-history and snapshot gates; this argument does
not authorize dropping a suffix from runtime hashes or bypassing those gates.

Long prompts add another boundary: `first_needed` can be positive and prefill
skips complete old groups that the attention window cannot reach. The raw
hash still starts at zero. Do not generalize the short-prompt two-cell bound
to long contexts, ring storage, different draft depths, catch-up-all, suffix
chains or pipelined decode. Those change the write/read analysis.

## Retained failure and corrected helper contract

In R13b, the same reference executable completed17 requests. The reset/control
and reset/after-decode observations at `L=319` were identical. The later
follow/control and follow/after-decode observations at `L=351` differed only in
owner3's raw MTP hash; output IDs, counters and committed owner fields agreed.
These self comparisons deliberately crossed different preceding reset/STOP
histories. This is evidence that the old unconditional raw-hash self gate was
not an invariant of the reference runtime. It does not by itself prove the
specific differing byte addresses or qualify a candidate runtime.

The public `compare` function stays strict and has no ignore-MTP option.
`compare_reset_recovery` accepts only the four named cold completed self pairs
within one arm. It preserves all output, counters, committed GDN/QSA/PLE and
canonical GDN gates. Raw MTP values are observations with
`raw_mtp_compared=false`, including when their hashes agree.

`compare_histories` derives scope from ordered request sequences. Before STOP,
all raw MTP hashes remain strict; the matrix requires at least14 such cases.
After different asynchronous STOP frontiers, or prefill STOP without a complete
state witness, raw histories remain unproven. Only the fixed recovery suffix
may use observations, and the first unproven STOP boundary is retained. Equal
completed decode-STOP histories keep the strict raw gate afterwards. Missing,
reordered or changed requests cannot silently create an observation waiver.

## Reproducible CPU evidence and remaining gate

`test_mtp_hash_scope.py` binds the actual source expressions and exercises a
constructed serial acceptance tape matching the aggregate prompt/output/
accepted/offered counts. Two prior histories give identical values at every
MTP read but different final raw hashes when the tape leaves one or two cells
unwritten. This is an address/lifetime witness, not reconstruction of the
actual numerical model or the unrecorded native tape. Read-mask extension,
shifted stores and omitted scale writes are explicit negative witnesses.

`test_cross_split_state.py` covers strict matched-history raw faults before
and after an equal decode STOP, output/counter/committed-state faults in self
recovery, divergent STOP propagation, unknown prefill-STOP history, and matrix
coverage. Private replay uses the original17 retained rows and preserves the
raw difference. No actual input IDs or operational paths are embedded here.

The helper correction needs a fresh native matrix after its CPU closure. The
prior native/capture results remain bound to their own identities. No runtime
fix, actual per-cell localization, new native PASS or performance gain is
claimed by this source investigation.
