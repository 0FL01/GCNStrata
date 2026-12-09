# Qwen4 DFlash2 native port

Status: CPU artifact and mapping checks passed. Device forward, acceptance,
latency, target-state parity and release qualification are still required.

## Source identities and geometry

The checkpoint is
`RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`.
Downloaded Safetensors SHA256:
`50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`.
Config SHA256:
`62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f`.

The 81 tensors contain 395158784 BF16 parameters. Geometry is hidden2048,
FF6144, five layers, Q16/KV2/D128, block8/window2048, selector rank256/top16,
RoPE theta10000000 and RMS epsilon1e-6. Qwen3.8 remains its own compile-time
geometry with width2560, Q32/KV8 and theta10000.

The donor is `webzone/strata-gfx906@57471502fcea7db6c958c67e86915ee92ab50b7d`:
`engine/include/strata/core/tap_plan.hpp`, verifier/prefill mixed-input capture,
and `terminal/tools/dflash2_pack.py`. This port retains GCNStrata's standalone
drafter, DP4A kernels, host tap sink and native speculative integration.

## Feature semantics

HF target IDs19/23/27/31/35 name the predecessors of the actual block-input
features20/24/28/32/36. The GGUF converter writes canonical next-layer IDs in
`dflash.target_layers` and explicit `dflash.tap_style=block-input`, matching the
existing native GGUF convention6/16/26/36/46 for Qwen3.8. The runtime validates
both fields. Internal tap routing retains predecessor IDs and assigns capture
ownership to ID+1, so PP4 split10/20/30 uses GPU2 slots0–2 and GPU3 slots3–4.

Qwen4 capture copies `mixed_` immediately after attention HC read; prefill
copies `m.mixed` after the attention HC mix. No extra RMSNorm and no residual
stream mean are applied. Qwen3.8 retains its existing residual-mean feature.
Verifier copies all rows asynchronously but tags only committed rows after the
copy event. Rejected rows are excluded from the drafter context.
Both sequential and `STRATA_SPLIT_OVERLAP=1` stage completion enqueue these
copies before recursing into later stages. The overlap path previously returned
before tap staging, leaving the early tap owner's context unpublished. The
shared staging path fixes that source-level omission; hardware parity remains
a gate before enabling this schedule in a qualified profile.

GQA uses four query heads per attention CTA. Qwen4 has four CTA groups and
`kv_head=group/2`; all sixteen queries retain their trained KV association.
This keeps the existing shared-memory and reduction shapes while each KV head
is read by two groups.

## Preparation and runtime

`tools/dflash2_qwen_pack.py SOURCE CONFIG OUTPUT --matrix Q4_0 --selector Q4_0`
creates the speed-oriented artifact. Also retain `--matrix Q8_0 --selector BF16`
and `--matrix BF16 --selector BF16` to distinguish quantization effects from a
checkpoint/target mismatch. Norms and conv bases are widened exactly to F32.
The converter bounds memory by processing 4096 rows at a time and writes a
SHA256 sidecar. Actual target embedding/head formats are independent: the
current target uses Q5_K embeddings and a Q8_0 head, both width2048/vocab248320.

Build with the qualified q4_lite/gfx906 options. Existing runtime admission
requires serve mode, no embedded MTP, PW0, no batching, and `--spec 2..8`.
Set `STRATA_DFLASH2` to the GGUF, `STRATA_DFLASH2_TARGET` to the target GGUF,
and `STRATA_DFLASH2_T=8` for a fixed first acceptance screen. The default
placement is the last stage; `STRATA_DFLASH2_DEV` selects another GPU.

The precision controls are independent:

- `STRATA_DFLASH2_QWEN_FAST=0` and `..._HEAD=reference`: FP32 activations,
  original target-head rows; use the BF16 artifact as the reference arm.
- `..._FAST=1` enables activation INT8/DP4A and packed matrices. Qwen4 defaults
  to `..._HEAD=q8`: original Q8_0 bytes are made planar without requantization.
- `..._HEAD=q4` creates a private Q4_0 draft head; target logits are unchanged.
- `..._PROFILE=mixed` uses Q8 matrices for the sensitive projections and BF16
  selector codebooks from sibling `Q8_0.gguf`/`BF16.gguf` artifacts.

Qwen4 uses the donor's per-query sliding cutoff in both arms: the first block
row can see2047 prefix keys, and each later row excludes one more old key.
The final partial tile can be the65th tile, so both partial storage and the
merge explicitly cover it. Qwen3.8 retains its existing common-block cutoff.

With `FAST=0`, Qwen4 stores its prefix KV in FP32 and evaluates attention with
FP32 inputs. The fast arm uses FP16 KV and FP16 dot-product attention in addition
to activation quantization. Those approximations require measured acceptance.
The target verifier remains authoritative for every emitted token.

## CPU evidence and limits

Five pack tests pass, covering the real tensor geometry, exact BF16 storage,
known Q4_0/Q8_0 blocks and rejection of incompatible metadata. The compiled tap
ownership test passes for both Qwen4 and Qwen3.8. The actual generated Q4_0
artifact's 81 payloads (222647296 bytes) compare byte-for-byte with the pinned
donor's quantizer. The runtime's metadata validator, compiled as a host-only
probe, admits all three generated artifacts.

The host sink resets on each request. A reused/parked prefix does not restore
its old drafter features; only the available contiguous suffix is fed. This
can reduce acceptance on hot AgentOps turns and must be measured separately
from cold full-context acceptance. The CPU bounce and per-tap copy overhead
remain; later direct-device transfer must preserve ownership and commit order.

No device correctness, acceleration, acceptance or deployment is claimed by
these CPU checks. Full AgentOps, exact replay and lifecycle gates belong to the
decode goal's hardware campaign.

## Independent CPU forward oracle

`tools/dflash2_qwen_reference.py` reads native GGUF or the original BF16
Safetensors with NumPy and the in-repository header reader. It checks Qwen4
geometry and block-input metadata, decodes only requested Q5_K embeddings and
streams the Q8_0 target head in4096-row chunks. The two selector codebooks stay
mapped in their original precision; the requested candidate rows are decoded.
Reference activations and KV are FP32, with per-query attention. It preserves
the donor Torch convolution equation's separate products, so GPU fused sums
are compared with a numerical tolerance.

The oracle checks all395158784 decoded BF16 coefficients exactly against the
pinned Safetensors checkpoint. An independent execution of the pinned donor
Torch equations on those weights, synthetic taps/embeddings and a512-row
synthetic head matched selector paths and head top1 in all8 tested blocks at
positions0/4/2048/6701, B2/B8. Maximum hidden relative L2 was1.47e-5. This is a
math check, not measured AgentOps acceptance. A separate p350000 probe exposed
0.00295 relative L2 between NumPy and Torch's independently computed FP32 RoPE
frequencies; preserve that long-position limitation rather than claiming
bitwise equivalence.

After a real `candidate_driver.py --mode taps` capture, export its oracle in
a serialized CPU job:

```sh
DF2_REF_THREADS=2 python3 tools/dflash2_qwen_reference.py DRAFT.gguf \
  --target TARGET.gguf --fixture OUTPUT/fixture/agentops \
  --out OUTPUT/oracle --anchors 4 --widths 2 4 8
```

Then run `dflash2_qwen_bench DRAFT.gguf TARGET.gguf validate
OUTPUT/fixture/agentops OUTPUT/oracle/agentops.oracle` under the hardware owner.
The benchmark's historical magic is retained; Qwen4 width comes from the build.
Keep the chosen reference pack/head settings identical between oracle and GPU.

## Actual AgentOps GPU oracle

The cold row18 capture has 4919 prompt tokens and 128 output tokens. All five
block-input taps exist for 5046 rows; exactly one final, unconsumed anchor is
absent. There are 25230 records, no duplicates and no missing interior/owner
rows. The independent NumPy FP32 reference ran with two BLAS threads and
exported positions 4919/4958/4998/5038 at B2/B4/B8.

`dflash2_validate.py` splits that oracle into 12 individual cases and invokes
the unchanged native benchmark once. This produces position-specific metrics
without recompiling the implementation being checked. With the original BF16
checkpoint, FAST0, reference head and native precision profile, all 12 blocks,
all 44 proposed token IDs and all 704 top16 candidate IDs match. Maximum hidden
relative L2 is 3.2226364e-6 and maximum matched logit absolute error is 4.9591064e-5.
Identical candidate sets and chosen tokens bound each unary-margin error by
twice that logit error, at most 9.9182128e-5.

The retained public receipt is `receipts/dflash2-actual-reference.json`; private
evidence also retains each oracle's token IDs, logits and margins. No private
prompt, token sequence or feature values are copied into the public receipt.
Benchmark ELF SHA256 is
`dceba726c5274bb722c94633678a28846abc53763556de0c3721ac98a0fb2f7c`,
from source `2a74573558b298533ee3c3210124e6c337338579`. This qualifies tap
mapping and forward math at actual positions near 5K. It does not extend the
long-position precision check or qualify hot-prefix context restoration.
