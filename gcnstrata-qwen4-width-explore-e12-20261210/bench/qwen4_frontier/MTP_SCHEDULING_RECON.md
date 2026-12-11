# MTP prefill scheduling: calibrated next experiment

Status: CPU/source RECON, not a device result. No runtime policy changes are in
this commit. The next experiment is a bounded, same-owner residual snapshot and
asynchronous callback; device relocation is a separate problem.

## Current evidence and its limits

The R12 ALL diagnostic is source
`5c23dd4cd0268a639a48a4f81e25bed8bd0d91da`, ELF
`64aa6dddcf11132beb965f6a5a9f67aab1e29f0f68fc705c7c1d5dd7cba77710`.
It uses four contiguous owners, split10/20/30, prefill cap4096, pipe512, PW0,
spec4, MTP group8/window32768, INT8 KV, configured capacity350000 and full
expert residency. Observer requests have cap32. Their timing is diagnostic;
the separately qualified clean PP results are not multiplied by any model gain.

At32K the trace has13 chunks, twelve2560 and one2047. Its13267.287ms wall
contains a1649.476ms last-owner callback sum. At64K it has16 chunks, fifteen4096
and one4095, with23475.174ms wall and1672.021ms callbacks. The four owner
service sums at64K are18236.774/18414.215/17584.046/18541.582ms. They overlap.
Only a partition on the final owner's critical path can be added to wall time.

`mtp_schedule_model.py` reconstructs the blocking-after-service host DAG. Its
baseline matches **every recorded owner chunk start/end with0us error**, and
matches the separately retained host summary, source/ELF arm and cold inputs.
Long successor waits expose future-return latency; immediate gets provide only
an upper bound, so the median inference remains explicit in the output.
This calibration establishes internal consistency, not independent predictive
validation. Actual service/host scheduling, power and copy behavior can change.

The new model preserves the non-callback prefix/suffix and requires the final
MTP completion. It does not add existing interstage DMA on top of inclusive
service. Only the newly proposed residual snapshot/transfer is charged.

## Counterfactuals

All numbers below are modeled elapsed times on the diagnostic input, never
measured PP gains:

- Erasing only callbacks gives11676.258ms at32K and22150.047ms at64K, inverse
  time ratios1.136262 and1.059825. The latter saving is1325.127ms, less than
  the1672.021ms callback sum because upstream limits become exposed.
- An independent MTP service resource, zero copy cost and a required final
  drain gives11778.229/22353.624ms, ratios1.126425/1.050173. The final drain is
  still101.971/203.577ms. Such an independent resource is an optimistic
  sensitivity; there is no unused fifth GPU in the actual machine.
- Assigning inclusive main-service and callback spans to the **same** exclusive
  owner3 resource gives13243.579/23462.952ms, ratios1.001790/1.000521. The copy
  cost assumes758GB/s logical read+write throughput and charges both directions.
  This is a serialization proxy, not a measurement of hardware concurrency or
  of GPU busy cycles. It says that removing the host wait alone proves little.
- A separate callback stream on physical owner0, still serialized against that
  owner's service and with new residual transfer at assumed5.7GiB/s, gives
 12714.148/23156.400ms, ratios1.043506/1.013766. Owner2 is a better scheduling
  proxy at12672.157/22994.448ms, ratios1.046964/1.020906; owner1 is worse.
  This does not establish a practical relocation path or shared-PCIe behavior.
- Varying owner0 transfer bandwidth3.4–10GiB/s gives modeled ratios
  1.042138–1.044377 at32K and1.013117–1.014179 at64K. Actual copy bandwidth
  under the four-owner workload remains to be measured.
- One input slot and two give identical results in these cases. There is no
  evidence here justifying a second slot or an unbounded callback queue.

The original4-row skip decision precedes the group8 widening. At64K,
`first_needed=32704`; the chunk starting28672 keeps64 rows, and the final eight
chunks keep32767 more. The required residual transfer is1075806208 bytes.
At32K it is1073709056 bytes. A maximum4096-row FP32 HC4/N2048 slot is128MiB;
the observed32K2560-row slot is80MiB. A runtime with cap4096 must reserve128MiB
even when a particular request selects2560. These are additional owned input
bytes, not a change to weights, KV format, context capacity or expert residency.

## Source dependency proof

Source RECON was pinned at`e35a2d94743b3509144becdfdc960181fcde6fdb`; the
corresponding files at the actual R12 commit are retained separately.

- `src/prefill/prefill.cpp`, `Prefill::run_impl`: the last owner synchronizes its
  stream, calls`on_stage_chunk`, then calls`on_chunk` synchronously. The source
  residual is valid only until the next chunk, as documented by
  `include/strata/prefill/prefill.hpp`. Earlier owners can already be ahead.
- `src/program/generate.cpp`, main serve`sp.on_chunk`: builds next-token IDs,
  invokes`mtp.prefill` with default`sync=true`, then advances`pp_reached`, emits
  progress and possibly combines per-owner checkpoint parts with MTP state.
- `src/core/mtp.cpp`, `MtpDrafter::prefill`: current E4 uploads records once,
  enqueues all8-row graphs on its nonblocking stream and synchronizes once at
  callback end. Each graph takes its own D2D slice of`R_rows`; therefore changing
  only`sync=false` races a later overwrite of the source residual.
- `mtp_prefill_group.hpp`: old cells outside the reachable window are already
  skipped. The remaining callback is not a forgotten per-group synchronization
  loop. A retained R09b phase profile predates the accepted hidden-batch change
  and is context only; it is not treated as current R12 kernel timing.
- `MtpDrafter::record_forward`: prefill executes only the front through KV
  append, including current exact FC-hidden batching and HC. No draft attention,
  routed MTP MoE or draft head is needed by this pass. Arithmetic and graph
  grouping can remain unchanged in an asynchronous implementation.
- `generate.cpp`, `mtp_first`: STAGE0 is gated by PW>=2. Setting its environment
  flag under PW0 has no effect. Enabling PW2 also changes max_t and decode policy;
  it is not a placement-only experiment. PW0 relocation would additionally need
  a local bound decode residual buffer, state/checkpoint ownership changes and
  a separate decode qualification.
- `Prefill::run/drain_pipeline`: its future drain currently covers synchronous
  callbacks. With asynchronous MTP it must also establish completed MTP state
  before any subsequent cache/park/state hash/native decode/STOP completion or
  input-buffer destruction. Success-only drain is insufficient.

## Smallest falsifier

Use an isolated default-off prototype with unchanged owner3 placement, PW0,
spec4/group8 and original graph bodies. Preallocate one128MiB FP32 input slot
and reserve/capture every needed MTP input shape before the measured read. The
slot has one pending completion obligation, not an independent unbounded queue.

Compare the original path, a snapshot-plus-synchronous control, and the same
snapshot with asynchronous prefill. Copy the exact live residual words before
allowing its source arena to be reused. A new use of the slot waits for the
previous consumer. Keep queued and completed frontiers distinct; only completed
MTP state may be checkpointed or published as a reusable frontier. Periodic
checkpoints require a local completion barrier. Drain on normal, STOP, failure
and exception paths before releasing owners or publishing state.

The first device discriminator is whether complete critical-path wall improves
relative to the snapshot-sync control while owner/MTP full-word state, trajectory
and counters remain exact. Observe actual enqueue/completion/wait/copy bytes in
a diagnostic run; then use observer-free mirrored32K/64K runs. If owner3 service
inflates by roughly the removed callback time and clean wall does not improve,
same-device overlap is rejected. Do not reinterpret a shorter host callback as
speedup. If promising, retain periodic checkpoint, append, STOP and decode gates
before expanding admission. Device relocation is not part of this experiment.

## Virtual pipeline context

[VPP primary paper](https://arxiv.org/abs/2608.26523) motivates a V-shaped layer
traversal and overlapped communication. Its experiments use TP8/PP2 on Ascend,
and its latency argument depends on attention-dominated, nearly linear chunk
cost; the authors explicitly discuss weaker behavior with sparse attention.
Cross-request packing does not remove the drain of an isolated single request.
These mechanisms justify research, not transferring its measured gains here.

The existing`LoopPlan` is specifically48-layer/N2560, has four-credit capacity,
and`run_loop_pipeline` requires first-pass L31 message and repeated-pass workspace
semantics. It cannot represent ordinary40-layer/N2048 VPP by a flag change.
Reusing`run_visit` would also reject current ordinary-only bucket and wide-QSA
fast paths. A neutral itinerary needs explicit per-layer state ownership,
unchanged fast-path admission and fresh exact state qualification.

A future VPP model should first measure layer/visit boundaries and exposed DMA
under the current binary. Router-to-router intervals are mixed layer proxies;
equal division of owner totals and adding copies to already inclusive service
are not adequate. The current18541.582ms final-owner service alone exceeds the
16384ms wall required by4000PP at64K, so compute work must also become cheaper.

## Reproduction

Run`test_mtp_schedule_model.py` for seven CPU graph/credit/skip/bandwidth checks.
Run`mtp_schedule_model.py --manifest INPUTS --out FRESH_OUTPUT` with the private
input manifest. It verifies every file before and after calculation, pins the
actual source/ELF arm and policy, checks complete four-owner/40-layer coverage,
replays both long requests and cross-checks a separately retained summary.
Raw paths, input/config/log hashes and operational receipts remain private.
