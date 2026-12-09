# Canonical Qwen4 PP4 state matrix

This is a diagnostic qualification driver, not a performance benchmark or a
production controller. It accepts one explicitly pinned runtime ELF and a
source/archive/ELF build receipt. The caller supplies an already admitted outer
lease. It neither stops nor selects production and cannot replace the outer
lease's identity, foreign-owner, recovery or health gates.

`cross_split_driver.py` adds a declared-map protocol without editing or replacing
`qualify.py`. It reuses that file's transport, per-stream line assembly, owned
container cleanup, zero-exit guard, SAVE/RESTORE refusal and argument formatting.
The original `check_states` also runs on every old-split request. A separate
strict validator handles the one admitted alternative map; no call disables
state validation.

## The two supported comparisons

Each matrix uses four fresh processes with the same ordered inputs. Raw-history
matching is checked explicitly because asynchronous STOP can diverge:

1. `REFERENCE_LEGACY`: reference policy, canonical observer absent.
2. `REFERENCE_CANONICAL`: reference policy, `STRATA_STATE_HASH_GDN_FULL=1`.
3. `CANDIDATE_LEGACY`: candidate policy, canonical observer absent.
4. `CANDIDATE_CANONICAL`: candidate policy, canonical observer enabled.

All four retain the legacy all-owner hashes, raw MTP token-prefix hash and all snapshot
readback controls. The first pair proves observer neutrality for the reference;
the second pair proves it for the candidate. The two canonical arms then compare
logical state. Both observer-neutrality checks preserve the legacy GDN aggregate
gate because each pair has the same partition.

`same_split` holds `10,20,30` in all arms and accepts a declared difference only
in these three literal `0`/`1` controls:

- `STRATA_MMQ_QWEN4_BUCKET`
- `STRATA_QWEN4_MTP_HIDDEN_BATCH`
- `STRATA_Q4_QSA_WIDE4`

It supports the current new-ELF OFF-to-ALL qualification. It does not establish
that the enabled kernels dispatched: actual dispatch needs its separate gate.
A flag whose admission failed cannot be counted as that kernel's state proof.

`split` admits only `10,20,30` to `10,20,31`, and requires all three controls to
be identical. It changes no kernel policy. The two physical-owner GDN aggregates
whose logical membership changed cannot be compared directly. Every canonical
GDN row must instead match by global layer/ordinal, committed length, full
payload byte counts and full 64-bit hash. Owner0/1 legacy GDN aggregates remain
exact gates. This matrix alone does not justify adopting the new split; the
accepted runtime must first be profiled, then receive matched clean measurements.

The old R1 executable lacks the canonical observer. Its existing matched
old-ELF-to-new-ELF gate remains separate. This matrix does not pretend that an
old executable emitted the new evidence.

## Exact state coverage

The runtime witness in `include/strata/program/gdn_state_witness.hpp` validates
the Qwen4 geometry and the physical owners before READY, then rechecks that
binding per request. `src/program/generate.cpp` emits 30 global GDN rows only
after synchronized reads, followed by one `STATE_HASH_GDN_COMPLETE` marker.
Each row covers 2,097,152 recurrent-state bytes plus 98,304 convolution-history
bytes, including the final convolution byte. A copy failure cannot produce a
complete witness. The driver requires all 30 ordered rows and exact owner,
device, interval, ordinal, frontier and size fields; truncated hashes fail.

The QSA sets are identical for the two admitted cuts:

- owner0: layers 3 and 7, QSA ordinals 0–1;
- owner1: layers 11, 15 and 19, ordinals 2–4;
- owner2: layers 23 and 27, ordinals 5–6;
- owner3: layers 31, 35 and 39, ordinals 7–9.

Only GDN layer30 moves. The existing ordered per-owner state loop in
`src/program/generate.cpp` hashes the full QSA tail and dead vectors, completed
pooled rows `[0, L/4)`, committed INT8 K and V `[0, L)`, and both scale arrays.
PLE and `ple_prev` remain exact gates. Because the ordered logical QSA payloads,
quantization and owner devices do not change, their legacy aggregates remain
comparable. No individual QSA-layer hash is claimed. No complete physical
allocation or page-table witness is claimed.

The following existing raw observations are retained and reported separately:

- `block_pos` is scratch/write-only state; the native indexer calculates the
  current rotation position locally (`include/strata/kernels/qsa.hpp` and
  `src/kernels/cuda/native_qsa_indexer.cu`).
- `pooled_full` includes the moving spare row. `src/core/conversation_state.cpp`
  restores that canonical spare from `dead`; an unused rejected verifier row
  need not have the same raw bytes.
- `stale` covers uncommitted page padding `[L, ceil_page(L))`.
- `residual` is a temporary boundary HC observation; moving a stage boundary
  changes the logical point represented by owner2's buffer.

These are not broadened logical equality claims. The existing raw MTP hash is
an exact gate when request histories match, not merely when final target
frontiers match. It covers the four MTP INT8 code/scale arrays at
`[0, min(L, max_cells))`; it does not hash full capacity or trailing page padding.
It must be empty on owners0–2 and nonempty on owner3. No MTP subset or reduced
window hash is substituted. See [MTP history scope](MTP_HASH_HISTORY.md) for the
source-index proof and the two narrowly scoped comparison entry points.

## Input, lifecycle and process gates

The minimum matrix is 20 requests in each arm, 80 total: short/32K/64K cold,
four or more selected real AgentOps requests in frozen per-task order, live
append, park/detour/remount, disk SAVE/RESTORE PP4 refusal, and STOP during
decode and prefill followed by deterministic reset and continuation. Optional
2K cold adds one request per arm. More selected AgentOps turns increase the
matrix correspondingly.

The plan must name at least two actual tasks with at least two turns each.
It uses previously rendered token IDs, verifies their digests, binds the
historical render configuration and renderer source, and rejects any change to
renderer-affecting settings. Derived continuation IDs are compared to the
reference before sending each GEN. There is no synthetic padding or
retokenization in this driver.

At an ordinary completion, output IDs, generated count, finish, prompt length,
reuse, read count, MTP accepted/offered counts, cache counters and dispatch tail
counters match exactly. Full residency additionally requires 10,240 actual
slots and filled pairs at startup, no cache miss, zero streamed RAM/file blobs,
zero expert offload and zero streamed experts per request. Startup requires
350,000 configured INT8 capacity, PP4, cap4096 and pipe512. These diagnostics
exercise up to 65,536 prompt tokens; they do not claim to have tested capacity.

The policy remains PW0, static adaptive placement, spec4 and the same model
mounts. The deliberate diagnostic cache overrides are the existing
`qualify.CACHE_ARGS`; all are recorded. The native request omits the `pipe`
key, so it uses the explicit startup pipe512. It never sends `pipe=-1`.

Completion requires both stdout DONE and the ordered stderr summary, whichever
cross-stream frame arrives first. Owner/state/canonical frames must precede
their stderr summary. A missing frame, wrong byte count, duplicate field,
premature COMPLETE, native error or nonzero process exit cannot produce PASS.

Asynchronous STOP can end at different frontiers. Its common output prefix is
always checked; state and raw MTP are compared only when the frontiers match,
completed state exists and the preceding raw histories match. A prefill STOP
must emit no completed state. Different STOP frontiers, or a prefill STOP
without a state witness, make subsequent raw history unproven. Target cold
reset does not clear the separate MTP allocation, so it cannot restore that
proof. Only the declared reset/follow suffix may then retain raw MTP as an
observation; all deterministic outputs, counters and committed GDN/QSA/PLE
state still compare exactly. The summary names the first unproven boundary.
The matrix separately requires at least fourteen strict raw comparisons before
`stop/decode`, covering cold, AgentOps append, park/remount and controls.

Within one arm, `reset/control` versus `reset/after-*`, and `follow/control`
versus `follow/after-*`, deliberately have different preceding histories.
`compare_reset_recovery` admits exactly these four cold, completed pairings.
It preserves every committed/output/counter gate and records raw MTP values
without a raw-MTP PASS, even when those values happen to agree. The default
`compare` remains strict and offers no ignore-MTP option. Matched-history
matrix comparisons, including observer neutrality, still reject an altered
raw MTP hash. Full hn/h2 capture parity remains a separate unchanged gate.

Remount requires four distinct owner readbacks with exact declared intervals,
restored token count and the owner3 draft role, plus the existing MTP snapshot
readback. The latter includes the aligned four-token page span and resident
storage. Its raw spare-page fingerprint is retained per arm. The postrequest
raw MTP hash remains strict in the matched-history pre-STOP park/remount cases.

## Plan and invocation

The plan has exactly these fields. Replace the example case names with IDs from
the pinned actual AgentOps bundle; this example is not a device-ready packet.

```json
{
  "schema": "qwen4.canonical-state-matrix.v1",
  "mode": "same_split",
  "cold": [256, 32768, 65536],
  "cap": 32,
  "agentops_cap": 32,
  "agentops": ["task-a/turn-0", "task-a/turn-1", "task-b/turn-0", "task-b/turn-1"],
  "reference_env": {
    "STRATA_MMQ_QWEN4_BUCKET": "0",
    "STRATA_QWEN4_MTP_HIDDEN_BATCH": "0",
    "STRATA_Q4_QSA_WIDE4": "0"
  },
  "candidate_env": {
    "STRATA_MMQ_QWEN4_BUCKET": "1",
    "STRATA_QWEN4_MTP_HIDDEN_BATCH": "1",
    "STRATA_Q4_QSA_WIDE4": "1"
  }
}
```

Run `python3 bench/qwen4_frontier/cross_split_driver.py --help` for the complete
CLI. `check` performs CPU preflight only and creates no output directory. Both
`check` and `run` require:

- `--config` and `--config-sha256`: actual native profile; required arguments
  are explicit and duplicate options are rejected;
- `--render-config` and its SHA: the historical rendering profile named by
  the already frozen AgentOps bundle;
- `--fixtures`, `--agentops`, `--plan`, `--binary`, `--build-receipt`, each
  paired with its explicit `-sha256` argument;
- `--source-commit` and `--elf-key`, checked against the build receipt's
  source/archive/tree and exact ELF bytes/hash;
- one or more `--mount` directories, mapped read-only at their original
  absolute locations; and `--out` naming a fresh private directory outside
  those mounts.

`run` additionally requires the existing outer lease's `QWEN4_LAB_NAME`.
It uses a fresh UUID per owned container and the pinned image from `qualify.py`.
The binary and model mounts are read-only; only the fresh arm evidence directory
is writable. All inputs and driver sources are rechecked before each arm and
before final acceptance. Each completed arm is written only after successful
process shutdown. Failed arms remain failures, even when earlier arms passed.

All generated identities, input IDs, full environment/arguments, logs, private
hashes and commands are operational evidence and must remain private. Review
only allowlisted numeric conclusions for any later public receipt. This driver
does not export or publish evidence.

## CPU qualification and remaining device gate

```sh
PYTHONDONTWRITEBYTECODE=1 python3 bench/qwen4_frontier/test_cross_split_state.py
```

Fourteen test groups cover both full four-arm mocked cycles, framing orders,
incomplete/duplicate/malformed witnesses, all 30 GDN rows and logical QSA fields,
raw MTP strictness, STOP conditionality, snapshot ownership, source/ELF/config
bindings, actual startup-residency parsing, immutable histories, and failure
after a completed request but before successful process exit. The mock runs no
subprocess or GPU and establishes no model parity or kernel speed claim.

Hardware still has to establish observer neutrality for the selected new ELF,
full canonical GDN parity across OFF/ALL at the current split, and—only if the
new measured timeline motivates it—parity and clean performance across the
alternative split. Existing native, actual-dispatch, long-context, HTTP, vision,
AgentOps and recovery gates remain separate requirements.
