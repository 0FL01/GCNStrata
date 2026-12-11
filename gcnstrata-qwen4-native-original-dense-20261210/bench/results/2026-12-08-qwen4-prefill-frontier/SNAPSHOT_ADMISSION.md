# Qwen4 PP4 snapshot diagnostic admission

## Defect and narrow fix

`split_snapshot_diagnostic` admitted only `n_layers == 48` with QSA interval 4.
Consequently `STRATA_PP4_SNAPSHOT_VERIFY=1` and the shared TRACE switch did not
execute their diagnostic branches on the actual 40-layer Qwen4-35B trunk. The
qualification driver correctly required four `readback=ok` records and must not
accept an unobserved restore as a verified one.

The predicate now also admits the actual Qwen4Exp shape: 40 layers, hidden 2048,
HC4/rank256, GDN S128/HK16/HV32/C8192/value4096/conv4, QSA H16/KV2/D256,
indexer H4/D128/block4, and 256 experts/top8/FF512/shared512. Interval 4, explicit
setting `1`, and a split layer range remain required. The previous 48-layer
admission is unchanged. No restore, transfer, equality check or failure path is
removed or relaxed; the sole execution change is making the existing diagnostic
reachable for Qwen4. The MTP prefill phase profiler is not part of this fix.

## Readback/layout audit

- `conversation_state_sizes` derives GDN bytes from the supplied model geometry;
  `conversation_session_sizes` scales whole-model rows to `ss.gdn_alloc` and
  validates the QSA ordinal/carve bounds. Qwen4 has 30 GDN rows and 10 QSA layers;
  the four ten-layer owners have GDN counts 8/7/8/7 and QSA counts 2/3/2/3.
- The Qwen4 GDN row is `(128*32*128 + 8192*3)*sizeof(float) = 2195456` bytes.
  The readback consumes the saved byte vector in full, without an assumed
  48-layer count, hidden width or per-owner uniform QSA count.
- PLE byte sizing uses `NG_N_EMBD = kCompiledGeometry.n_embd`; the q4_lite build
  therefore has `NG_HC_DIM = 8192`, despite an old `10240` comment. If PLE exists,
  its nine-row history is 294912 bytes; absent PLE has no payload.
- `verify_restored_state` uses the ordinary checkpoint-save path and compares
  complete GDN, PLE, indexer tail/dead/block-position vectors, plus `ple_prev`.
  It reads each owned QSA layer at `qsa_ord0 + j`. The reconstructed pooled spare
  is compared byte-for-byte with that layer's saved dead key, preserving the
  existing canonicalization of an uncommitted spare.
- KV layout derives data/scales from `g.n_head_kv`, `g.head_dim`, format and
  rounded cell extent. For this INT8 geometry each layer uses 512 bytes per cell
  for K and V separately, plus 16 bytes per cell for each scale array. Indexer
  pooled rows use `g.idx_key_dim`. Snapshot metadata and all payload lengths are
  validated before transfer or readback.
- `qsa_real_shapes()` retains page size 4 and index block 4 in both admitted
  families. Its head geometry follows `kCompiledGeometry`; ring refresh also
  explicitly assigns the supplied `g.n_head_kv` and `g.head_dim`.
- `conversation_kv_verify` first validates the image, then reads and `memcmp`s
  every byte in K, V, both scale arrays and pooled payload. For a draft ring it
  additionally verifies each resident page at the modulo-slot mapping. A failed
  transfer or comparison returns failure before reporting success.
- The restore still verifies authoritative/resident KV before reconstructing
  the moving spare, restores running state, and then performs the running-state
  and canonical-spare readback. Only after both stages pass does it emit
  `PP4_SNAPSHOT_VERIFY ... readback=ok`.

The audit found no additional 48-layer assumption in these readback/byte-count
paths. It is a source audit, not a hardware parity claim.

## CPU evidence and required hardware closure

The production predicate was extracted verbatim into a temporary CPU test using
the real `ModelGeometry` header and a two-field session stub. It passed **74
checks in each of the flash_next and q4_lite compilation modes**, with C++17,
`-O2 -Wall -Wextra -Werror`: every split owner, disabled/invalid switch values,
full-range exclusion, 21 independent geometry mutations, family mismatch and
preservation of the original 48-layer admission. Temporary test artifacts were
removed. This test exercises admission only, not GPU readback.

Rebuild the candidate, bind its new ELF/source identity, and repeat the existing
state qualification with the verification flag enabled. Require all four owner
readback records and the unchanged committed-state/MTP/STOP/reset/continuation
gates. Keep those diagnostic runs separate from clean long-context throughput
measurements and production promotion.
