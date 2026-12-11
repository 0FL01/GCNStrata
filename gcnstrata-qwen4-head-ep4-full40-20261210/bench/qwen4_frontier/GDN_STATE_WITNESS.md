# Canonical GDN state witness

This additive diagnostic makes the committed recurrent state comparable when a
GDN layer moves between the four physical owners. It changes no layer split,
schedule, kernel, arithmetic, cache, allocation owner or model format. It is not
a performance measurement or a qualification result.

## Admission and payload

`STRATA_STATE_HASH_GDN_FULL=1` requires the existing `STRATA_STATE_HASH=1` and
`STRATA_STATE_HASH_ALL_OWNERS=1`, positive prompt-cache capacity, native serve,
four distinct physical owners numbered 0–3, pipeline-windows 0, and no LOOP or
batch path. Unset or `0` is off; other values fail. The admitted model is the
retained Qwen4-35B trunk: 40 layers, 30 GDN rows, 10 QSA layers and its exact GDN,
HC, indexer and routed geometry. An inline MTP block is not admitted.

The pre-READY plan checks complete, ordered, disjoint layer coverage, global
GDN/QSA ordinals, exact owned counts, no extra recurrent slots, equal context
capacity, pointer-span arithmetic and the actual checked conversation-state
byte count. Each completed request rechecks the current session arena and carve
against that plan before reading. Global layer IDs come from the geometry walk,
not an owner-local row number.

Each row contains **2,097,152 recurrence bytes plus 98,304 convolution-history
bytes**, all **2,195,456 bytes** in native order. The observer uses the existing
64 KiB host workspace and synchronous device copies after the existing owner's
device synchronization. It performs one additional read of each GDN row only
when enabled. There are no added device allocations, events or kernel launches.
The original aggregate GDN hash, other owner fields and raw MTP hash are computed
and emitted unchanged.

The per-row hash is full 64-bit FNV-1a with the legacy `STATE_HASH` seed
1469598103934665603. It is a non-cryptographic byte fingerprint, not a proof
against deliberate collisions. The previous four-hex-digit `STATE_HASH_GDN`
debug output remains unchanged and is not this oracle.

## Record and failure contract

After each existing owner/state pair, `STATE_HASH_GDN_LAYER` records carry
`version`, `owner`, `device`, `layers`, global `layer`, global GDN `ordinal`, `L`,
`recurrent_bytes`, `conv_bytes`, total `bytes` and a 16-hex-digit `hash`.
`STATE_HASH_GDN_COMPLETE version=1 owners=4 rows=30 L=…` follows all four owners.
No device addresses, input token IDs or model bytes are logged.

The reader publishes no partial owner result on a failed copy. Any legacy or
new copy failure takes the existing fatal state-read path before that owner's
records. A failed binding or write also fails the request/process. Records from
earlier owners do not constitute a complete observation. A consumer must require
the final marker, exactly the 30 distinct global GDN layer/ordinal pairs, all
four legacy owner/state frames, the normal request completion and ordered stderr
summary, and a successful process exit. STOP during prefill retains the existing
no-state-frame policy; subsequent reset/continuation still needs its gate.

This patch does not change the qualification driver's fixed partition or its
existing comparisons. It must not silently turn a new split into a pass.

## Required device qualification

1. Compare the actual qualified binary with the rebuilt binary, observer off,
   at the existing split. Keep every current exact owner, token, raw MTP and
   lifecycle comparison.
2. At that same split/binary, compare observer off/on. Require identical legacy
   frames, output IDs and raw MTP; the additional complete witness must bind to
   the same request. CPU success does not establish GPU-readback correctness.
3. For an explicitly declared split experiment, validate both physical maps
   independently. Match GDN by global layer/ordinal and full byte count. The
   existing owner aggregate remains required within each same-partition arm.
   For `10,20,30` versus `10,20,31`, QSA ordinal sets stay on the same owners, so
   retain exact PLE/tail/pooled/KV/dead/PLE-history comparisons owner by owner.
   Validate the changed GDN counts/ranges rather than ignoring owner metadata.
   Retain exact raw MTP at its validated drafter owner and preserve snapshot
   readback, park/restore, disk-session refusal and STOP/reset gates.
4. Clean matched timing has all state/profiler flags absent. Reprofile after
   any accepted kernel/MTP improvement before predicting a new balance.

Run `python3 bench/qwen4_frontier/test_gdn_state_witness.py` for the host tests.
They compile the actual dependency-free mapper/reader with UBSan, compare full
synthetic payloads across both partitions, mutate a convolution-tail byte, reject
invalid geometry/carves/scopes and inject copy failures at first/middle/final
row fragments. Temporary executables are removed automatically. They do not
build or launch the inference engine.
