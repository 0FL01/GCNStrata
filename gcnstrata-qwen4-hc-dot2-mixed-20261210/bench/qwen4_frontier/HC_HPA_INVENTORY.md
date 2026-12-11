# HC weights-only HPA: full inventory and deeper-input acquisition

Status: CPU-qualified preparation from source
`5c23dd4cd0268a639a48a4f81e25bed8bd0d91da`. No runtime edit, compiler invocation,
GPU operation, amude access, device qualification or performance result belongs
to this step. The existing standalone HPA hardware screen comes first; deeper
activation acquisition is conditional on a useful weights-only result.

## Established evidence and its boundary

The selected native index has SHA256
`b45023b64479b0f0f6f4fe425fc2f99eb2f97ee25b96fb5f1796406f4ce728a8`,
77,103 bytes and 901 tensor rows. It contains exactly 40 trunk layers times
attention/FFN HC down: 80 distinct 256-by-8192 matrices, 4 MiB each. All are
raw kind4 BF16 in `dense.bin`, with four complete 64-by-8192 slabs per matrix.
The selected payload totals 335,544,320 bytes (320 MiB). This is full metadata
coverage; the unseen 72 matrix payloads have **not** been read on NC.

`hc_hpa_inventory.py` freezes a plan from that complete index and the existing
eight-weight coverage receipt. Its later CPU `scan` reads every selected word,
records whole-matrix SHA256 and all four slab summaries, then rereads every
selected span. Eight retained W hashes remain mandatory anchors. It checks
index, extent, descriptor and path identity; rejects duplicate, missing,
overlapping source spans and wrong-layout targets; and requires a fresh output directory
outside the pack. Failure retains partial records. It never substitutes new
weight identities or writes model data.

Independent bounded source review found no blocker for this pinned inventory.
The generic parser does not prove disjoint destination arena extents; it checks
their alignment/pool bounds only. No runtime destination-liveness or arena
ownership proof is claimed by this source-payload scanner.

The new scanner was replayed against actual retained layers 0/3/20/39, both
halves. Their offsets match the complete index; SHA256 and full-slab statistics
match the preceding coverage receipt. All 32 sampled slabs pass. The actual
payload receipt is retained privately. The public
[scanner](hc_hpa_inventory.py) and [host tests](test_hc_hpa_inventory.py)
provide the reproducible validation contract. This remains an 8-of-80 actual
payload result; synthetic host tests do not reproduce the private payloads.

The normal-half policy is deliberately narrower than mathematical binary16
representability. Each nonzero W must be normal BF16 with exponent[-14,15];
each 64-row slab must contain a normal value. Signed zeros remain exact. A
value such as2^-24 has an exact binary16 *subnormal* representation but is
outside this policy; an all-zero slab also fails the existing metadata guard.
These refusals are not called rounding loss and are not silently admitted.

Sixteen host test groups pass. They include independent `struct` binary16 and
FP32 full-word round trips for all 65,536 BF16 encodings; complete slab scans
with an adversarial last word; all 80 metadata entries; anchor mutation;
missing/truncated inputs; symlink/output-location rejection; post-scan mutation
and path replacement. Synthetic 80-matrix I/O tests use sparse files and cache
identical histogram work; their reads, hashes and pre/post checks remain real.
The actual eight-matrix replay has no such cache. CPU evidence does not prove
gfx906 `v_fma_mix_f32` behavior.

## Full W scan after the active hardware window

Prepare from the selected index and retained coverage receipt:

```sh
python3 -B bench/qwen4_frontier/hc_hpa_inventory.py prepare \
  --index "$HC_SELECTED_INDEX" \
  --index-sha256 b45023b64479b0f0f6f4fe425fc2f99eb2f97ee25b96fb5f1796406f4ce728a8 \
  --anchors bench/qwen4_frontier/receipts/hc_hpa_actual_coverage.json \
  --anchors-sha256 7e2769d4d9e059dba52a7f27393a8fddfe45f143d811689737f8eb6b66ebbbd2 \
  --out "$HC_NEW_PLAN"
```

The private packet carries the resulting plan and exact scanner/guard hashes.
Under the owner's admitted operational window:

```sh
python3 -B ./hc_hpa_inventory.py scan \
  --pack "$HC_SELECTED_PHYSICAL_PACK" \
  --plan ./inventory-plan.private.json \
  --plan-sha256 bba95071fef3fe07cb5bd9b0a94b6e1680dd0b6a7a11f9819f03fcf3278ddb05 \
  --out "$HC_NEW_INVENTORY_OUTPUT"
```

Colocate the unchanged `bf16_hpa_meta.hpp` with the scanner. Use the admitted
physical pack directory; symlink leaves are refused. This command performs no
SSH, Docker, API, service, build or GPU action. It reads only HC down spans
twice: 640 MiB plus the small index. No expert or full-GGUF hash sweep occurs;
this does not establish the identity of unrelated model tensors.

Exit 0 and `PASS_CPU_ADMISSION` require all 80 matrices/320 slabs and both full
payload passes. Complete numerical refusal exits 2 with `FAIL_ADMISSION`;
structural/integrity failure exits nonzero with retained failure evidence.
Existing outputs are never overwritten. The inventory excludes the separately
loaded MTP pack; future runtime admission must retain that boundary.

## Minimum deeper/late X experiment

After a credible weights-only complete-chain gain, acquire eight complete X
tensors from one cold 65,536-token request:

- Layers20 and39: deep GDN on owner 2 and final QSA on owner 3.
- Attention and FFN HC down input for each layer.
- First full chunk at position 0 and last full chunk at position 57,344.
- T4096/K8192, ordinary packed BF16, exact original row order.

Each X is64 MiB:512 MiB total D2H/file output, one 64 MiB host staging vector at
a time, no additional device tensor. Existing layer 0 T2560/T4096 fixtures cover
the two principal launch shapes; repeating them adds little to this first
depth/history discriminator.

Native cold 65,536 prefill processes65,535 tokens before the final token step.
Historical actual spans are T4096 at 0 through 57,344, then T4095 at 61,440.
Position61,440/T4096 is not a real full chunk. The private plan binds the trace,
source/ELF and exact token-ID hash supporting this schedule. A future capture
missing the selected position/shape must fail; no nearest-chunk substitution.

### Diagnostic delta, deliberately not built yet

In `src/prefill/prefill.cpp`, the existing helper and callsites are hardcoded
to layer 0/position 0; `done[half][role]` cannot represent these eight captures.
Environment switches alone cannot acquire them. After a positive hardware
result, a separately reviewed diagnostic delta must:

- Preserve the legacy capture path and add one default-off fixed scope:
  layers 20/39, down input only, positions0/57344, T4096/K8192. Pass the actual
  layer into the helper and index completion by layer/half/position.
- Copy `m.xn16` at the existing HC down capture point after its actual norm
  producer, on the same owner stream. Require ordinary BF16 without FP16,
  low-part or padded layout. Log actual layer, owner, half, position, T, K,
  bytes and unique filename; preserve the original cyclic-K mapping.
- Use one existing0700 output directory and exclusive/no-follow files. Drain
  copies before freeing the host vector. Require exactly eight expected
  records/files, reject duplicates, and retain partial failure evidence.
- Change no kernel, weights, arena, scheduling or arithmetic. Freeze a new
  diagnostic source commit and ELF before an acquisition packet becomes
  executable. No such delta or build is part of this preparation.

### History and state binding

Use two fresh native processes with the **same diagnostic ELF**: capture OFF,
then ON. Each receives exactly one identical cold 65,536 request, greedy cap32,
no warmup/preceding32K request, no request pipe override and no prefix reuse.
Retain startup pipe512,350000 INT8 capacity, full residency and fixed placement.
Resolve the existing all-owner STATE profile explicitly in both arms:
prompt-cache4 plus snapshot/park overrides differ from production cache0.
Force bucket, hidden-MTP and wide-QSA controls OFF to isolate the diagnostic.

Bind ordered history, input IDs, both request receipts, source/ELF/image,
resolved env/arguments, selected index and complete W receipt. Require equal
output IDs, generation/MTP counts, residency and four committed owner states
through the ordered terminal stderr summary. Retain raw physical-state
differences for investigation. A different preceding request history cannot
reuse the reference. The retained fresh65K R1 reference is a historical anchor,
not a substitute for the new same-ELF capture-OFF control.

For each X validate exact size, complete SHA256 and historical-probe FNV64.
Scan all BF16 words for zero/normal/subnormal/nonfinite counts, exponent range
and slab distribution. No X scaling, clipping or half-range admission belongs
to weights-only HPA. Nonfinite X fails this first fixture gate; an observed
BF16 subnormal is retained as an explicit device-semantics discriminator.

Replay each accepted W/X pair using the standalone protocol: original BF16
K16 full-output oracle, poison/guards, mutation/restoration, RN MODE, final
payload integrity and independently paired timing scopes. Bind matching W/X
hashes. The existing hardware packet is fixed to four layer 0 cases; these eight
deeper pairs need a new manifest/schema revision and cannot be relabelled into
that packet. Capture timing is never clean PP evidence.

## Memory and conversion costs

The chosen weights-only prototype converts W in existing LDS staging, keeps
original BF16 global weights and original expanded FP32 X, and allocates no
half-weight/half-X image. There is no dynamic X scan or scale/restore pass.
LDS remains 3072 bytes/workgroup. The retained static build reports35 VGPR
versus 30 for original K16, private segment 0; this is not measured occupancy.

One `Meta` is12 bytes, four slabs48 bytes/matrix:3840 bytes for all 80 matrices,
or960 bytes/owner at the existing10/10/10/10 split, before allocation alignment.
Host-admitted flags may change metadata placement; they do not authorize
overwriting BF16 weights or changing decode dispatch.

The 64-channel by 32-row tile stages each W word once per32-token tile:
167,772,160 logical W conversions per matrix at T2560 or268,435,456 at T4096.
These are source-level counts, not ISA or HBM measurements. Global W/X word
traffic and LDS ownership match the reference tile. Saved inner-loop expansion
competes with staging instructions and VGPR pressure; complete timings decide.

A persistent half-weight cache would add 320 MiB globally,80 MiB/owner, while
retaining BF16 fallback. One-time conversion moves at least320 MiB read plus
320 MiB write and converts 167,772,160 words. It is not implemented or presumed
beneficial;350K capacity and full expert residency remain fixed.

## Falsifiers

- Any unseen W fails the normal-half/slab policy: whole-inventory admission
  is false. Preserve the exact per-slab refusal; no clipping, quant change or
  expanded denormal policy. A narrower fallback needs its own measured gain.
- Existing weights-only complete-chain timing does not beat independent BF16
  controls, or is inside A drift/B spread: stop the proposed diagnostic build
  and deeper capture for this hypothesis.
- Any gfx906 full-word/intermediate/guard/payload/RN failure rejects the
  instruction path. CPU representation equivalence cannot waive that gate.
- Capture changes output IDs, counters or committed state, or lacks one exact
  history: reject the fixture set before numerical/timing interpretation.
- Deeper/late parity passes but component speed regresses: retain that
  distribution-specific negative; do not extrapolate layer 0 timing globally.

A component pass still needs runtime admission/lifetime design, decode guard,
matched clean E2E cold/append measurements and production qualification.
None of those results is claimed by this preparation.
