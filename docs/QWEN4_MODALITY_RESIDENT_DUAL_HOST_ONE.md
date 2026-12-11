# Original Phase: resident-dual, one host-rebound layer

**CPU-tested source only.** No new ELF has been linked or run on gfx906. The
full-dual `199d5e9793d6a8136f847f7b6c7b4f4e5f50e9a4` attempt was interrupted
by its CPU guard when R16/041 started; that is **not** a GPU rejection. Run
exact full-dual admission before spending a GPU slot on this fallback. The
055 router candidate failed two real r0 tasks and is not a promotion option.

## What the actual cache budget prices

- **CUDA0:** the resident-dual branch sums each profiled `ExpertCache::slot_stride`,
  then charges current device free memory after weights, sessions and drafter,
  less the configured reserve, owned prefill and any separately priced pipeline.
  The historical CUDA0 room printed before this gate is not an after-reserve figure.
- **CUDA1–3:** the cache fill calls `stage_room(dev, true, false)` with live
  `cudaMemGetInfo`. It subtracts the configured later reserve (768 MiB in the
  pinned profile), `split_pf_mib` for unborrowed prefill, 96 MiB for verifier
  windows and the pipeline term (zero in PW0). The head/drafter allocations
  are already reflected in free memory at this point, so this call does not
  charge a second drafter allowance. `split_pf_mib` includes the 96-slot ring
  provision when the pinned chunk reaches the stream-all threshold; this term
  uses the maximum payload, which is **identical** in full dual and host-one.
  None of these terms or the independent READY memory floors are changed.
- Every owner prices the **sum**, not `2560 × largest_slot`: `open_sized`
  allocates the real prefix sums of `round_up(payload + external_guard, 256)`.
  All measured payload extents are already 256-aligned. The pinned Qwen4
  geometry has no removable stride padding. CUDA1 and CUDA2 each own ten
  transformed layers, no unaffected donors; the unaffected slots on the
  other cards carry a full shared Original image, not a second empty bank.
  The intra-slot 256-byte dual Original guard and any configured external guard
  are not usable storage. Free bytes *on another owner* do not help the
  allocator without redesigning placement and consumers.
- The Phase pack is not an invertible container for the Original Q4_K/Q5_K
  input, notably the requantized down matrix. Lossless compression of the
  separate Original bytes might work given a measured compressed extent and a
  viable exact reader, but is not demonstrated and cannot be passed directly
  to today's native expert consumers. No compression ratio is assumed.

| Owner | Full-dual cache bytes | Host-one cache bytes | Historical R16/020 room |
| --- | ---: | ---: | ---: |
| CUDA0 | 5,939,265,536 | 5,939,265,536 | 14.26 GiB, **before** primary reserves |
| CUDA1 | 10,905,845,760 | 10,419,240,960 | 10.04 GiB after reserves |
| CUDA2 | 10,905,845,760 | 10,905,845,760 | 10.41 GiB after reserves |
| CUDA3 | 6,895,566,848 | 6,895,566,848 | 8.59 GiB after reserves |

CUDA1 is the projected limiting owner of full dual: about **120 MiB short**,
with ~344 MiB projected setup margin after rebinding L10; CUDA2 remains the
largest cache with ~259 MiB projected margin. These are subtractions against
rounded **legacy** measurements, not measured candidate allocation peaks. If
any profile-dependent reserve differs from the legacy run, it must come out
of that margin (e.g. the stream-all ring price if active). Actual setup
rejection, allocator peak, idle READY, and filled 350K are distinct questions.
See [the exact original census](QWEN4_MODALITY_RESIDENT_DUAL.md#layout-and-admission)
for the source of the byte counts. If the measured shortfall belongs to an
unmodified owner, or exceeds the L10 saving, this fallback is not the answer.

## Opt-in fallback

Use the unchanged pinned PP4 profile (`10/20/30`, owners `0/1/2/3`, owned
prefill, same context/reserves/weights/options) and bind a separate exact ELF
and candidate JSON. The only environment delta vs. the pinned full-dual JSON:

```text
STRATA_Q4_W4A4=g16-g32pp-image-original-resident-dual-host-one
```

This selects `qwen4-expert-phase-image-original-resident-dual-host-one-v1`.
The text leaf is the Original Phase `96d59d26` math: G32 prefill, G16 decode,
same Phase packer and layer mask, no new router behavior. Compatible
continuations of an existing image conversation retain its Original leaf as
in full dual; unrelated cold text goes back to Phase. No change to weights,
source encodings, placement or resident compute. Do not select this JSON in
production.

- 5,888 experts stay dual, and 4,096 share the unchanged Original image. Only
  the 256 experts in CUDA1 L10 have one Phase-sized slot each. Removing the
  Original complement **and its now-unused internal guard** from those slots
  saves **486,604,800 bytes (464.0625 MiB)**. The external guard policy is intact.
- The sole extra host mapping, under the inherited strict cgroup/peak/2 GiB
  slack admission, is **1,090,519,040 bytes** (1.016 GiB; 464 MiB Original +
  576 MiB Phase). Startup writes and reads back both images at every affected
  L10 slot, Original first and Phase last. Both host images are copied into a
  sealed read-only mapping tied to the exact expert/slot identities. Others use
  the unchanged combined/shared device readback. No checkpoint is inferred
  from a hash-only check.
- Each actual leaf switch drains all four owners, invalidates the old graphs,
  discards live/checkpoint/parked state, and revalidates the full address census.
  Only L10 writes and compares exact sealed payload bytes: 464 MiB each way to
  select Original, 576 MiB each way to restore Phase. No repack, no transport
  for the other 9,984 experts. L10's Original view starts at offset zero and
  uses the same local zero-overread MMQ contract. Any failure is fatal; leaf
  publication and graph recapture must finish before inference can resume.
- Runtime proof is distinct: `QWEN4_MODALITY_HOST_ONE_*` reports bank modes,
  both startup payload checks, read-only host size, device table readbacks,
  READY floors and exact per-switch copied/read bytes. The generic modality
  request and transition footers still report the leaf and transition time.
  Do not feed these logs to the full-dual or legacy immutable-host reader as
  proof of either profile. `READY` proves no filled-context or quality claim.

## Next lease: minimum full-dual discriminating command

Historically staged tools directory (not touched by this work):

```sh
tools=/home/radneon/strata-rd/qwen4-decode-frontier-20261209/resident-dual-199d5e97-cpu-v1
```

In an approved **quiet CPU window**, use the guarded `resume_cpu.py
--window-check` and then the original low-impact wrapper:

```sh
cd "$tools"
python3 -B resume_cpu.py --window-check
ionice -c3 nice -n 19 taskset -c 12,13 python3 -B resume_cpu.py
```

Review the resulting `PASS_CPU_BUILD_ONLY` receipt and pin its SHA. Before
sealing, copy the new [run_dual_admission.py](../bench/qwen4_decode/run_dual_admission.py)
into that tools directory next to `run_dual.py`; `seal_dual.py` pins all these
scripts. Run `python3 -B seal_dual.py --build-sha256 "$build_sha"` using the
reviewed receipt SHA, then use the command below with `--check-only` to check
its bindings without a device. No 055 source, new host-one source, or stale
ELF belongs in this packet.

Inside the **fresh**, already admitted four-GPU exclusive worker with the
existing `resident-dual-short` registry identity, selected-e12 binding, both
locks and the new target pin, run **only**:

```sh
python3 -B "$tools/run_dual_admission.py" \
  --plan "$tools/qualification.private.json" --plan-sha256 "$plan_sha" \
  --lease-plan "$lease_plan" --lease-sha256 "$lease_sha" --binding-sha256 "$binding_sha" \
  --out "$(dirname "$lease_plan")/resident-dual-admission"
```

This starts the sealed clean Spec8/DFlash2 350K-configured profile, waits for
verified startup or explicit refusal, and sends only `QUIT` on READY. No
`GEN`, HTTP or benchmark. The raw log and receipt are separate from short
qualification. `ADMITTED_STARTUP_ONLY` (0) means keep the full-dual candidate;
`REJECTED_EXACT_CACHE_ROOM` (3) means compare its measured deficit and owner
with the saving above before trying host-one. Timeouts, guard cancellations,
allocator errors without exact room evidence, or invalid cleanup are
`INCONCLUSIVE` (not grounds to benchmark the fallback automatically).

Only after genuine rejection should a separately bound fallback move on to
hardware checks. Require the exact state/STOP/vision replay matrix, all-owner
memory during filled 350K, matched 64K prefill/decode, and the unchanged
AgentOps task outcomes, per-task TTCR and replay. Charge the real modality
switch in request wall time. Neither layout projections nor prior Phase
results establish the new candidate's quality or latency.

## Local CPU tests

Compile both CPU packers with [the affine cache test command](../bench/qwen4_decode/Q4_AFFINE_CACHE.md#cpu-verification-and-hardware-limits).
Run `q4-affine-cache-test resident-dual-host-one` (needs ~1.1 GiB RAM).
It covers exact geometry and math flags, both real pack/source buffers,
readback corruption on either startup leaf, both 256-slot transition
transports, wrong owners/addresses, in-scope/out-of-scope image identity,
and a last-slot failure that does not publish the leaf. The other banks'
address census is synthetic; their transport is covered by the existing
`resident-dual` fixture. Neither fixture has GPU or graph execution.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s bench/qwen4_decode -p 'test_run_dual_admission.py'
```
