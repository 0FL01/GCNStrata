# Qwen4 phase arithmetic with original experts for image sessions

This is a new, default-off numerical policy. It is not a qualification of the
unchanged phase profile, whose fixed32 image request failed in R14/036.
`STRATA_Q4_W4A4=g16-g32pp-image-original` declares
`qwen4-expert-phase-image-original-v1`. No original gate or token budget changes.

## Request policy

The engine starts with the phase expert bank. Text uses the unchanged G16
decode / G32 prompt leaf. A fully validated `GENI` payload with at least one
actual image chooses the original native expert leaf for the complete request,
including its full prompt, all target T1/speculative windows and commits.
The HTTP frontend sends every image in the supplied message history on later
turns too; an image marker written as ordinary text is not an image signal.

The cache has one active mathematical leaf. A compatible live, checkpoint or
parked prefix keeps that leaf for a subsequent request. A cold, unrelated text
prompt can return to phase arithmetic. The existing token, image-content/grid
and steering-mode checks remain in force. An image added after a text-only
prefix cannot reuse that prefix across the arithmetic change: the full prompt
is reconstructed under the original leaf. Removing history and providing no
compatible retained prefix defines a new cold request, not a restore.

## Resident transition and failure boundary

The profile retains the exact canonical PP4 / PW0 / resident-verifier admission
of the phase profile and additionally requires vision support. Batch, parity
pipeline, expert helpers and alternate graph owners remain excluded. Disk
SAVE/RESTORE continues to refuse `--layer-split`; this policy adds no PP4 disk
persistence or new serialized state format.

Storage geometry is always the phase-sized allocation. Original expert files
and native format descriptors remain unchanged on the host. At a leaf change,
the engine drains all four owners, destroys all ordinary/resident/nonresident
and commit/batch graph handles, then clears the complete cache domain: live
state metadata, checkpoints and their pool, parked stage images, retained KV
buffers and pending per-stage checkpoint parts. A partial bank replacement or
graph recapture failure terminates the engine. STOP never permits inference
with a partially rebound bank.

Every existing expert identity is filled in its existing slot from the host
source, with a full payload readback and byte comparison. No expert is admitted,
moved or streamed during inference. Original payloads use the beginning of the
larger slot; unused tail bytes are not part of that leaf and are not reported
as verified active weights. Returning to phase repacks the original source.
No second original bank or device staging sidecar is allocated. All owner and
whole-model witnesses must complete before publishing the leaf and recapturing
every supported verifier width. Existing cold-request reset then clears all
canonical target state before reading token zero. DFlash2 context already resets
on every request; its timing-based proposal history does not constitute target
KV/GDN state.

`QWEN4_MODALITY_BANK`, `QWEN4_MODALITY_BANKS_COMPLETE`,
`QWEN4_MODALITY_TRANSITION` and `QWEN4_MODALITY_REQUEST` bind each generation,
active leaf, resident byte inventory, cache flush and request decision. The
transition begins after the native request timer, so copy, readback, repacking
and recapture appear in prompt time and whole-request TTCR.

## Qualification boundary

CPU checks cover exact opt-in, old-profile immutability, request-mode decisions,
original payload readback, fixed slot extents and returning to the phase pack.
They do not prove GPU graph replacement or image quality. Required fresh
hardware gates include both leaves' own T1/speculation, all30 GDN layers,
text-to-image and image-to-text transitions, parked/checkpoint reuse, changed
image content, malformed-image refusal before rebind, STOP and subsequent reset,
actual350K capacity, actual64K prefill, unchanged fixed32 vision and real AgentOps.
Phase and original numerical leaves must be measured with their own explicit
identity; no standalone result is inherited as this policy's quality evidence.

## Executable first native gate

`bench/qwen4_decode/modality_native_gate.py` is a separate, default-off
qualification driver for this numerical policy. It uses the unchanged frozen
whole-line native reader and full 30-layer GDN observer for ordinary requests.
The actual-T1 and adaptive-spec8 arms execute the same candidate, configuration
and input sequence. An actual CPU-generated image fixture binds the selected
renderer, normalized red image, exact fixed32 request and encoder dependencies;
derived embedding and malformed-file cases are labeled diagnostics.

The first gate covers thirteen requests per arm and five whole-bank generations:
phase text, original image, original continuation and parked restore, image-free
compatible-prefix continuation, an embedding-byte cache-identity change, return
to unrelated phase text, malformed-image refusal, STOP during rebind, and fresh
phase continuation afterward. A diagnostic `pin=16` is before the first image
pad; implicit root checkpoints remain disabled. Supplied image keys and the
embedding-byte hash path each have their own unchanged-image reuse control.

The bank reader requires every generation's 40 layers, four owners and 10240
experts, exact fixed slot/source/active extents, full valid-payload readback, and
stable fingerprints when returning to a previous leaf. Each transition must
complete its bank footer and graph recapture before the policy request marker,
and its measured time must be contained in request prefill/wall time. No
inference-time expert streaming is allowed.

STOP is sent only after the first owner has emitted real replacement-bank
progress and before the whole-model footer arrives. Its separate receiver keeps
native token, DONE, owner-state and residency accounting, and admits a zero-read
prefill cancellation without fabricating a progress record. A fatal process is
retained as a failed first gate; this driver does not claim injected partial-
failure recovery. Existing PP4 disk SAVE/RESTORE refusal is checked explicitly.

CPU protocol tests are synthetic boundary tests, not hardware evidence. This
first native gate does not qualify fixed32 HTTP vision quality, AgentOps task
quality, clean throughput, bulk prefill, or 350K transition capacity. Those remain
separate gates, with no inheritance from the earlier uninstalled phase profile.


## R15 first native gate

Source `c574f6f` / ELF `c7309731` passed the frozen `8b9dafe` own-T1/spec8
first gate: 26 requests, 720 full GDN layer records and 400 per-layer bank
records. It covered image append, sticky image-free prefixes, all-owner parked
restore, embedding-byte cache invalidation, invalid image rejection, observed
STOP during resident rebind and exact return to the phase domain. The worker
finished in 612.301295201 seconds with no timeout or cleanup error.

The measured transition cost is material. Phase-to-original transitions took
36.633–37.453 seconds; original-to-phase transitions took 63.933–64.339 seconds.
The complete transition remains charged to native request prefill and wall
time. These are state/snapshot diagnostic measurements, not clean AgentOps
timing. The functional result does not qualify HTTP image quality, 350K
capacity or production. The original PP4 disk SAVE/RESTORE refusal remains.

`recompute_modality_native.py` independently reparses the original logs and
all 251 pinned inputs. A separate agent repeated it with byte-identical output.
Plain logs do not contain arrival clocks: the reader uses line ordinals only
for protocol parsing and separately checks the original captured STOP/footer/
transition/request ordering. It does not claim to rederive wall timestamps.

The sanitized receipt is
`bench/qwen4_decode/receipts/20261211-r15-modality-native-functional.json`.
The profile stays default-off. The next separate gates retain the unchanged
fixed32 image request/predicate and the full transition cost; a new rebind
dataflow requires a new frozen runtime and new hardware evidence.

## R15 unchanged fixed32 HTTP gate

The separate R15/032 fresh-process pair passed the original red-image predicate
for both selected e12 and source `c574f6f` / ELF `c7309731`. The request, image,
32-token ceiling and predicate were unchanged. Both requests read 91 fresh
tokens, reused none, and returned the same visible response text at the length
limit. The text identifies red inside its unfinished response; this result
does not claim one-word instruction adherence or token-ID equality. The earlier
phase-only fixed32 failure remains an immutable negative result.

The modality arm started in phase arithmetic and completed a whole-model
transition to original expert arithmetic before the image request. All 40
layers, four owners and 10240 experts matched the original-leaf payload
fingerprints established by the native gate, with full active-payload readback.
The transition took **37.903417832 seconds**, included in 38.7885 seconds of
request prefill and **40.486588761 seconds** of measured HTTP wall time. Selected
e12 took 0.9235 seconds of prefill and **3.533928688 seconds** of HTTP wall time.
These costs make the current rebind implementation unsuitable for deployment;
no transition work is subtracted or reported as uncharged setup.

`recompute_modality_vision.py` reparses the retained SSE, response, native
accounting, process bindings and bank witnesses. An independent agent repeated
the reader with byte-identical output after verifying all 356 input/raw files.
The worker completed in 172.633494609 seconds with both owned containers removed,
no timeout or cleanup error, and the campaign devices empty. Native timing and
work are reparsed; HTTP arrival timestamps remain captured measurements.

The sanitized receipt is
`bench/qwen4_decode/receipts/20261211-r15-modality-fixed32.json`. This is a bounded
vision result, not real AgentOps, 350K capacity or production qualification. A
new immutable-host-image/parallel-owner rebind implementation must use its own
frozen runtime and repeat the complete applicable gates before deployment.
