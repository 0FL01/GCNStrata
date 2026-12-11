# Qwen4 native MTP and multilingual head preparation

These tools prepare versioned artifacts for the Qwen4-35B-A3B decode frontier.
They do not select a profile, restart a service, modify a source GGUF, or establish
GPU/AgentOps qualification. Keep the existing abliterated trunk, embeddings,
PLE, expert pack, tokenizer and runtime settings unless their own gate changes.

## Native MTP1207

`tools/qwen4_mtp_rt.py` is the supported native Qwen4 converter. Its mapping is
adapted from
[`webzone/strata-gfx906@57471502`](https://github.com/webzone/strata-gfx906/blob/57471502fcea7db6c958c67e86915ee92ab50b7d/terminal/tools/qwen4_mtp_rt.py).
Unlike the older Qwen3.8 `tools/mtp_rt.py`, it accepts the native `blk.40`
layout, preserves norms that already contain the GGUF Gemma offset, splits
`nextn.eh_proj` and HC down/inject correctly, and keeps native expert bytes.
The selected Qwen4 runtime uses Q5_K experts, Q8_0 dense projections, BF16 HC
matrices/router and F32 norms. Unsupported dense formats fail explicitly.

Fetch only the pinned updated MTP component:

```sh
python tools/qwen4_weight_refresh.py fetch-mtp --out /weights/mtp1207-inputs
python tools/qwen4_mtp_rt.py \
  --gguf /weights/mtp1207-inputs/header.gguf \
  --payload /weights/mtp1207-inputs/mtp.payload \
  --draft-vocab /weights/qualified-mtp/draft_vocab.bin \
  --experts native --out /weights/mtp1207-runtime
```

The source is
[`unsloth/Qwen4-35B-A3B-GGUF@3260a77d`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad).
The tool requests the 11,006,560-byte header and only bytes
22,180,463,712–22,774,349,919 of the first Q4_K_M shard. It validates HTTP 206,
the complete Content-Range, response encoding and exact body extent. No full
donor model is fetched. The source comprises 30 tensors and 593,886,208 bytes.

The native MTP implementation uses dense window attention and does not read
indexer state (`src/core/mtp.cpp`). As in the pinned donor, the four indexer
tensors are omitted from this runtime. Their exact names, shapes, types and
payload hashes remain in its manifest; unknown extra MTP tensors are rejected.
The supplied vocabulary is copied exactly after checking unique in-range IDs.

The same converter accepts an existing full first shard without `--payload`.
`--reference-runtime DIR` requires byte equality of `dense.bin`, `dense.txt`,
`experts.bin`, `experts.txt` and `draft_vocab.bin`. This proves conversion
compatibility with an already qualified artifact; it does not run inference.
The 2026-12-10 preparation reproduced both the old selected MTP pack and the
previously measured MTP1207 pack byte for byte.

`qwen4.decode.mtp-weight-qualification.v1` is an explicit native gate schema
for this weight-only change. It requires the same source, ELF, target and
settings in both profiles; only the `--mtp` directory can differ. The plan
pins both runtime manifests and all five loaded files, requires the known
MTP1207 dense/expert hashes, and preserves descriptor/vocabulary bytes. Its
state arm uses actual-T1 target reference, natural MTP acceptance/rejection,
four-owner committed state, park/remount, STOP/reset and disk-session refusal.
It does not run or claim the DFlash2 forced-replay rejection fixture. Existing
DFlash and kernel transition schemas keep their separate admission contracts.

The engine loads the directory passed through `--mtp`. Changing unused
`blk.40` bytes in an original shard does not update the actual drafter. DFlash2
and `--mtp` remain mutually exclusive runtime choices. Preserve MTP1207 as the
supported MTP profile when a qualified DFlash2 profile is selected for speed.

## Global v3.2 output-head correction

This preparation uses the original BF16 head from
[`Qwen/Qwen4-35B-A3B@e45bb952`](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/e45bb9529f2e6c3f4c2c91984926a3e1619f296d)
and the BF16 adapter from
[`LPFchan Global v3.2@b34eb577`](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA/tree/b34eb577a3a488f593a992c8f7a2f82cbf940a67).
The adapter targets `lm_head` only, with rank=alpha=37, ordinary LoRA scaling,
no DoRA, no RS-LoRA, no bias and no modules-to-save replacement.

```sh
python tools/qwen4_weight_refresh.py fetch-head --out /weights/v32-inputs
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python tools/qwen4_weight_refresh.py merge-head \
  --inputs /weights/v32-inputs --target-header /weights/qualified/trunk40.gguf \
  --out /weights/v32-output.q8_0
python tools/qwen4_weight_refresh.py replace-head \
  --source /weights/qualified/trunk40.gguf --head /weights/v32-output.q8_0 \
  --out /weights/v32-target/trunk40.gguf
```

`--target-header` can be a complete target or its exact GGUF header prefix.
The fetcher checkpoints each completed HTTP range, so retrying the same output
directory resumes verified files after a network error. A completed directory
and unrecorded/modified files are refused. Tensor payload requests are:

- Official `model-00032-of-00033.safetensors`: bytes 59,192–1,017,177,911;
  `lm_head.weight`, BF16 `[248320,2048]`.
- Adapter `peft/adapter_model.safetensors`: bytes 222–151,773 for A `[37,2048]`
  and 151,774–18,527,453 for B `[248320,37]`.

The full Safetensors headers are checked against the pinned header hashes and
tensor descriptors. Small adapter configuration and
`tokenizer-compat/tokenizer.json` files are fetched separately with bounds.
All 248,077 real HF token strings must match the target's ordered GGUF rows.
The remaining 243 rows must be the exact `[PAD248077]`…`[PAD248319]` unused
tail, type 5. The inspected 35B artifact uses `tokenizer.ggml.pre=qwen4`;
preparation preserves it. Earlier compatible Qwen3.8 artifacts may use
`qwen35`; do not normalize one name into the other.

The merge is `W' = FP32(W) + FP32(B) @ FP32(A)`, with scale one, followed by
one Q8_0 quantization. It never adds a delta to a quantized or premerged head.
`tools/qwen4_native_pack.py` implements the pinned GGML reference Q8_0 row
encoding, including `roundf` ties away from zero. Its reference is
[`llama.cpp@3cf03257`](https://github.com/ggml-org/llama.cpp/blob/3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-quants.c).
The manifest records both the merged FP32 stream hash and the final Q8_0 hash,
NumPy/chunk parameters, input hashes and finite quantization-error statistics.

Before grafting, re-quantization of the entire original BF16 head must equal
the target's existing Q8_0 tensor. This catches an already merged or unrelated
head. The exact target header must also match the merge's metadata/tokenizer
binding. The new GGUF keeps its byte length and tensor directory; SHA-256
comparisons prove equality of every byte before and after `output.weight`.
The original is never opened writable. Output, manifest and intermediate
filenames are versioned, and existing outputs are refused.

## Bind every head consumer

Point both the native target/dense GGUF and any explicit head override to the
new artifact. Preserve the unchanged expert pack, profile and PLE. MTP binds
its shortlist rows from the loaded `NativeHead`, so the existing shortlist
IDs can remain while their matrix rows are rebuilt during startup.

DFlash2 reads `STRATA_DFLASH2_TARGET` when it is set; otherwise it uses the
native head override or first native shard. Its Q4/Q8 private head is packed
from that GGUF during startup. Update an explicit environment binding as well
as target arguments. Restart/reload the candidate so neither an old in-memory
MTP shortlist nor an old DFlash2 head pack survives. The independent trained
DFlash2 selector and transformer weights are unchanged; measure its acceptance
against the corrected target.

## Qualification

Run the host checks with:

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tools -p test_qwen4_weight_refresh.py -v
```

They cover rejected/truncated HTTP ranges, exact tensor extents, Q8_0 rounding,
BF16 rounding, Q5_K decoding, immutable head-only replacement, rejection of a
second delta and native MTP mapping without an external Python GGUF library.
Actual preparation additionally proves old/new MTP pack equality, the full
original Q8_0 head equality and a sample oracle linked to the pinned GGML build.

The corrected head intentionally changes logits and may change generation.
Establish its own non-speculative reference and compare speculative output,
state, rollback, STOP/reset and capacity against that reference. Qualify MTP1207
independently of the head change. Keep live AgentOps TTCR/task results, frozen
replay, prefill and the 350K-context gate tied to actual binaries and profiles.

`bench/qwen4_decode/multilingual_qol.py` supplies a matched 20-prompt HTTP screen
for unwanted Hanzi, mixed Cyrillic/Latin words, intentional Unicode, code/tool
JSON and legitimate Chinese/Japanese output. API credentials stay in an
environment variable. Run the same prompt/sampling settings for both heads
and inspect all text, truncation and failures. Mechanical flags are evidence
to review; they do not prove semantic quality or a broad leakage rate. A screen
with zero baseline leakage cannot establish an improvement by itself.

## HTTP admission for the corrected target

`agentops_head_policy.py` defines a separate head revision contract. It requires
the selected source/ELF, tokenizer, context, quantization and runtime policy to
stay fixed. Only the two target GGUF arguments and DFlash's target-head path
change. A complete CPU pass hashes the prefix, explicit Q8_0 head and suffix of
both versioned files; subsequent owner checks bind those proofs to the actual
regular file identities. The candidate Compose mounts the new GGUF read-only
and refuses missing host paths. Do not edit a verified artifact in place.

The HTTP owner runs two separately closed phases. The reference-only phase
uses the corrected head with verifier capacity `--spec 2` and no MTP/DFlash
environment or lookup proposals. The selected engine requires capacity>=2;
its ordinary decode loop actually executes T1 without a drafter. It records
actual raw responses to the admitted fixed input requests. Its comparison to
the old target may say `MISMATCH`; that receipt is retained unchanged. A new
canonical package freezes the measured T1 messages, usage, finishes and work,
with hashes of every raw response and the source package. That phase is never
a live-task or production qualification.

The corrected DFlash phase requires this independent T1 reference, eight live
AgentOps task outcomes, actual source/tokenizer input witnesses, the matched
20-case old/new-head quality screen and exact replay against the new canonical
package. Draft counters are measured but are not required to equal T1's zero
counts. The old selected DFlash window supplies only the separately labelled
performance/TTCR baseline. No old-head output equality is asserted.

Both phases retain the installed locks, owner labels, actual mounted renderer,
full resident 350K policy, cleanup and selected-service recovery checks. A
mechanical quality screen still requires review of all text before promotion.

`promote_decode.py` admits `qwen4-dflash2-head-production-v1` separately from
kernel speedup promotions. Its admission recomputes the new T1 exact replay,
all eight task results and matched quality checks, and requires a pinned review
of all 20 old/new outputs. The head-specific performance budget is explicit:
at most 10% aggregate live TTCR growth and at most 5% pooled live TG regression;
an operator can require stricter values before measurement. The immutable HTTP
packet records the chosen budget, and promotion requires those same values.
These thresholds do not assert equal
old/new token work or a quality improvement when the baseline already passed.
Installed replay still requires exact same-head work and at least 95% of the
qualified corrected-head replay speed. Selection, owned rollback, installed
renderer/readback, residency and vision gates stay with the existing owner.

Every corrected-head production packet also carries an explicit
`qwen4-mtp1207-release-alternate-v1` annex. `agentops_mtp_release.py` admits the
five supported runtime files, their original manifest, and the exact measured
corrected-head MTP4 profile. It requires the independent MTP state gate and the
actual corrected-head MTP capacity arm. Promotion copies the runtime into the
versioned release, records the alternate profile in both `profiles/mtp1207.json`
and the installed configuration directory, and binds the release runtime
read-only at the qualified `--mtp` path. Container readback and final installed
hash checks include the alternate files and profile. The release manifest
states that DFlash remains active and does not load MTP; the alternate profile
is available for an explicit later selection, without a new weight conversion.
It does not inherit the active DFlash live AgentOps qualification.

## R5 native evidence, 10 December 2026

The sanitized `bench/qwen4_decode/receipts/20261210-r5-weight-qualification.json`
binds the measurements to engine source `64fd1568`, ELF `a87abb1d…`, and the
separate preparation/qualification implementation `9beb348`. The active
production selection was not changed by these native gates.

MTP1207 passed independent same-head T1 target-state, hot append/remount and
reset controls with both the original and corrected heads. It also passed the
349,000-input plus 16-output capacity gate: the corrected-head MTP1207 arm is
the reference arm of job 064, not an unmeasured extrapolation from old-head
memory use. The MTP qualification deliberately reports that the DFlash-only
forced-reject fixture was not exercised. Cancellation can stop at different
frontiers; exact subsequent reset controls passed, while unequal stopped-state
diagnostics remain visible in the receipt.

Corrected-head DFlash passed the same-head target-state/hot/reset gate and 63
forced-rejected B8 windows (0 accepted / 441 offered), including exact committed
state and outputs. Its 349,000-input capacity run completed with 16 generated
tokens and no streamed experts. Two 64K prefill runs took 21,614.9 and 21,597.5 ms.
Capacity and clean prefill runs do not claim instrumented state-hash equality.

The 28-request corrected-head native diagnostic produced 12,103 tokens
at **99.41034 t/s**, with 7,649 accepted of 9,200 offered drafts (83.1413%).
It is a new target and generated different work from the old-head replay, so
this result is neither an old-target exact replay nor a live AgentOps result.
The diagnostic also caps each request at its **old-head frozen generated
count**, while HTTP replay preserves the original 4,096-token request budget.
Nine native requests hit that smaller cap. The independent corrected-head T1
HTTP reference subsequently generated 14,185 tokens; all 2,082 additional
tokens belong to those nine requests. All 28 actual input-ID hashes and
resolved sampling controls match. Equal lengths on the other requests do not
establish token equality; the separate same-head HTTP exact gate does that.
The independent reference completed at **66.16981 t/s** with no drafter,
actual width one and verifier capacity two; its selected old-head recovery
passed. `bench/qwen4_decode/receipts/20261210-head-http-reference.json` records
the new canonical package hash and cap audit without publishing task contents.
The subsequent corrected-head DFlash HTTP outcome is recorded below. A
reference freeze alone does not qualify the revised head for production.

Job 067 also completed the original-head MTP1207 fixed-width-4 diagnostic on
the same engine: 28 requests, 12,993 generated tokens, **98.47180 t/s**, with
8,655 accepted of 13,062 offered drafts. This is measured original-head MTP
performance, not corrected-head MTP live performance or an isolated weight-only
speedup comparison against the older MTP runtime.

## Corrected-head HTTP outcome: rejected for production

`bench/qwen4_decode/receipts/20261210-head-http-qualification.json` records the
completed candidate window and successful recovery of the original selected64
service. The corrected head was **not selected**.

The independent same-head T1 comparison passed all 28 requests: actual input
IDs, canonical messages, finish reasons, usage and target/cache work matched.
DFlash generated the same 14,185 tokens at **98.94312 t/s**, accepting 8,939 of
11,120 offered drafts (80.3867%). The raw harness verdict remains `MISMATCH`
because T1 has zero draft counters; the explicit head-aware comparison checks
and reports that difference without rewriting the raw evidence.

The unchanged live AgentOps gate passed only **4 of 8 tasks**. Both repetitions
exhausted the 12-turn budget on `cache-audit`. Both `retry-debug` repetitions
created an unauthorized `app.py.orig` backup and were rejected by the task
sandbox. The original-head baseline passed all eight tasks. This blocks
promotion independently of throughput and of the focused language screen;
failed tasks do not become an aggregate speed gain.

The matched 20-case language screen improved from 19 to 20 mechanical passes,
with every response ending normally. The single observed change in pass status
was the Traditional Chinese control: the old response contained simplified
`与`, and the revised response did not. The ordinary Russian and European
baseline answers already had no unwanted Han characters, so this screen does
not establish reduced leakage for them. All paired visible responses and
separately returned reasoning are retained privately for independent semantic
review. This focused result cannot override the live failures.

The independent review subsequently read all 20 paired final texts and prompts
and **did not confirm semantic nonregression**. It identified a Spanish answer
that conflates speed and quality, an unsupported named effect in French, and
an invented Russian expression presented as an established idiom. Both arms
also retain some factual and instruction-following errors, including Markdown
fences for a code-only request. Intentional Unicode was preserved. The review
did not inspect the separately returned reasoning and did not perform external
fact checking; its input hashes and sanitized decisions are bound in
the public HTTP receipt. Production rejection therefore has independent live
task and semantic grounds.

MTP1207 remains a separate supported weight delivery. Its original-head
state, capacity and native performance evidence (060, 062 and 067) does not
depend on promotion of the rejected multilingual head.

## Independent original-head MTP1207 release annex

`qwen4-mtp1207-original-head-production-v1` is an explicit path through the
existing production owner. It accepts only the recorded selected64 identity
and immutable installed qualification. The active configuration, target,
ELF and all three DFlash packs must remain byte-identical. A fresh versioned
release also contains the five supported MTP1207 runtime files, their manifest
and a separate original-head MTP profile. DFlash remains the selected drafter;
the alternate profile does not claim live AgentOps qualification.

The annex requires the exact original-head state, capacity and clean native
receipts 060, 062 and 067. In 062, the updated MTP is the **candidate** capacity
arm; corrected-head 064 is not accepted as a substitute. Its active DFlash
qualification comes from the unchanged, already successful eight-task window.
Installation still requires an independent fresh original-target replay,
container-visible file readback, 350K/full-residency/authentication checks,
functional vision, both owner locks and the existing recovery path. The annex
cannot admit the rejected multilingual head or a new active kernel.

The original-head version-2 packet completed the actual CPU `--admit-only`
path with `DECODE_PRODUCTION_ADMISSION_PASS`.
`bench/qwen4_decode/receipts/20261210-mtp1207-release-admission.json` binds
the owner source, immutable packet, active artifact closure and the five MTP
file hashes. No GPU execution, service action or selection change occurred
during this admission. The planned release is
`gfx906-qwen4-decode-q8-mtp1207-64fd1568-20261210-v2`; the packet hash is
`d00e632d92140b8b2bc4c5d9785228d01f0e0960c59f13caae84fb8c89801e31`.

Installation remains a separate owned operation after the active research
lease closes. It must complete the original-target 28-request replay, retain
at least 95% of the selected qualification's 101.84350 t/s replay, read back
all active and alternate runtime files through the actual container, and pass
loaded/idle/authentication, residency and vision gates. The owner restores the
original selection on an owned failure after stopping it, and refuses a
foreign selection, container or GPU holder. CPU admission alone is not an
installed-production result.
