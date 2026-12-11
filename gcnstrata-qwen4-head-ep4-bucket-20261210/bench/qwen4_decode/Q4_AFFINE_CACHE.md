# Affine Q4 GU resident storage

`STRATA_Q4_AFFINE_GU=dot4|dot8` selects the explicit numerical profile
`qwen4-q4k-affine-w4a8-v1`. The process freezes this choice before loading the
target. The source GGUF/pack files, their native format IDs, host arena offsets
and source model fingerprint remain unchanged. The session configuration adds
the numerical identity and execution variant only when enabled; the default
OFF configuration fingerprint keeps its existing field sequence.

Only target layers8..31 change resident GU storage. Each original Q4_K GU/Q5_K
down expert has1900544 source bytes:1179648 GU and720896 down. Its replacement
slot holds1703936 affine GU bytes followed by the same720896 down bytes,
total2424832. A single bounded host scratch buffer performs conversion at the
initial cache fill. There is no second original GU device allocation.

The additional524288 bytes for each of6144 experts total3221225472 bytes.
Canonical PP4 owners0..3 gain268435456,1342177280,1342177280 and268435456 bytes
respectively, before slot alignment/guards and other runtime allocations.
All cache budget/slot-size calculations use the runtime payload extent. Reads,
offsets and byte counts in the original host arena keep their original extent.
This arithmetic is not a350K capacity result.

Admission requires the fixed40-layer Qwen4 geometry, wave64 gfx906 owners0..3,
the canonical10/20/30 split, a complete static profile, owned prefill buffers
with fixed chunk1..4096, PW0 and verifier capacity2..8. Actual T1 uses that
verifier without requiring a drafter. CPU expert execution, peer/helper
execution, mutable placement, borrowed cache slots, alternate loop/tree/body
implementations and incomplete residency are refused. MTP is not excluded by
the numerical profile; it needs its own qualification. Existing MICRO4 and
the supported vision path remain compatible with this storage admission.

## Runtime byte witness

Every expert is copied with a blocking transfer and compared against the full
runtime image with `ExpertCache::verify_slot`. Selected banks include all four
GU planes and relocated down, including the bytes beyond the old source extent.
Each canonical owner must hold2560 unique identities, with enough slot room for
each complete payload. All10240 identities must exist before publishing the
device residency map; no missing-expert fallback is accepted.

Forty `AFFINE_GU_BANK` lines bind owner, layer, source format IDs, source/runtime
extents, packed GU extent, down offset, verified bytes and a compact full-payload
FNV digest. Its digest includes `(layer,expert,slot,payload_bytes)` and the full
compared runtime bytes in actual profile fill order. A
`AFFINE_GU_BANKS_COMPLETE` footer binds the numerical profile, DOT variant,
40layers/4owners/10240experts/6144transformed experts and3GiB addition. The digest
is a receipt of actual byte comparisons, not a replacement for them or a
cryptographic provenance claim. A consumer must require the complete inventory
and footer; an incomplete startup cannot supply a valid whole-model witness.

## CPU verification and hardware limits

`q4_affine_cache_test.cpp` compiles with the actual CPU packer and a mock
transport. It exercises default OFF, dot4 and dot8 storage, all40 layer extents,
all4 owner budgets, typed source rejection, unchanged source/down bytes,
duplicate identities, short slots, corruption specifically beyond the original
payload end, incomplete owner inventories and missing final identities.
These are storage and admission tests; they are not device/capacity evidence.

Example CPU invocation from the repository root:

```sh
g++ -std=c++20 -O2 -DSTRATA_HIP_GFX906=1 -DSTRATA_GEOMETRY_Q4_LITE=1 -Iinclude \
  bench/qwen4_decode/q4_affine_cache_test.cpp src/core/qwen4_affine_pack.cpp src/core/qwen4_w4a4_pack.cpp \
  -o /tmp/q4-affine-cache-test
/tmp/q4-affine-cache-test 0
/tmp/q4-affine-cache-test dot4
/tmp/q4-affine-cache-test dot8
/tmp/q4-affine-cache-test w4a4
```

This cache integration must link with the matching verifier/prefill numerical
dispatch. A source build or byte witness alone does not establish its arithmetic,
state/STOP correctness,350K capability, AgentOps quality or performance. Those
gates compare the coherent new profile with its own actual-T1 target while
retaining the selected e12/MICRO4 workload and task quality as the old-arithmetic
control.
