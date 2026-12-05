# Stock T1 / original UD Dynamic 3.1 on four gfx906

## Scope and status

This checkpoint adds an opt-in ordinary T1 CPU role-view transplant to the
current I15 codebase. It reuses existing immutable native GGUF role views and
the existing CPU kernels. No new quantization, kernel, adapter, precision or
clock policy is introduced. T1 means48 layers and four owner visits without
LOOP; it does not mean MTP width1. T2 remains parked as an optimization target.

The role-view implementation passed the original-I15/OFF/ON token screen,
same-ELF ABBA, four-owner state/STOP/reset/remount/256K checks and matched
HTTP nonregression. It is default OFF with narrow source/topology/offload guards.
The diagnostic all-owner state option is also opt-in.

**This is not a T1 production release.** I15 T2 remains the selected qualified
rollback service. One new heldout task is semantically incomplete in both the
original stock control and the optimized stock control, despite passing its
frozen tests. Preserve that limitation; output equality does not make the repair
correct. PW2 and borrowing are separate experiments, not promoted configurations.
The live goal records later results and current deployment state.

## Fixed model and hardware

Four MI50 gfx90616GiB, wave64; original UD-Q3_K_XL Dynamic3.1, HC194 BF16,
INT8 KV resident32768, configured393216/YaRN1.5, working262144. Initial static
split10/23/36, PP4096, native MTP W2, serial pw0/spec2, reserves1600/2300.
Suffix drafting and route-tail skipping are explicitly zero. The old B3 path
supplies compatible native MTP assets only; target weights remain current UD.
The old T2 placement is an explicitly temporary control, not an optimal T1 map.

## Measured initial baseline

Original I15 ELF `de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a`:
cold4K377.02,16K821.27,64K1142.48,128K1201.07,256K1194.83 prompt tok/s.
The4K/16K fixture emitted one EOS token and is not sustained decode evidence.
Native C04 cap512 measured37.22 decode tok/s; C01 cap256 measured40.13.
Long semantic fixtures emitted25 tokens, so their23–24 tok/s are short tails,
not sustained long-context throughput. Append32/97/141/405/512/4096, real
STOP/drain and later real parked remount have raw protocol receipts.

## Exact CPU role-view gain

The initial profile identified contiguous CPU-miss blob assembly on the critical
path. Existing three-span GGUF role views already support these UD types and
bounded row counts; the ordinary shared Drive previously did not enable them.
This change sets that existing policy only for the admitted static stock path.

Same-ELF OFF/ON/ON/OFF, two repeats per arm, same outputs/MTP/cache:

- C04 cap512:37.60→56.31 tok/s; decode duration−33.22%.
- C01 cap256:40.73→56.44 tok/s; duration−27.85%.
- C04 assembled decode bytes:24,904,755,200→0. CPU job preparation roughly
  16.98→0.03ms/window; CPU arithmetic itself6.68→6.60ms/window.
- Three original AgentOps tasks:588.602→466.217s until frozen tests pass,
  same15,726 completion tokens/31turns/41tools and the same two recoverable
  tool-argument errors. The stricter zero-tool-error filter still fails.
- Heldout pair:332.141→279.596s until frozen tests pass, same9,740tokens,
  21turns/27tools/zero argument errors. SAVE is correct; logit_bias misses
  dict/pairlist cache identity and unhashable validation in BOTH controls.

Source-range byte counters do not measure physical disk or HBM traffic.
Do not sum CPU waits and inclusive GPU times. Task timing is descriptive; two
native repeats and one HTTP sequence are not statistical confidence intervals.

Historical I15 T2 completed the original three tasks in333.920s with9,034
completion tokens/21turns/22tools. Optimized serial T1 took39.62% longer with a
different trajectory. This historical comparison is not a fresh causal A/B.

## Separate experiments and negative evidence

The experimental v4 patch only widens role-view admission to ordinary
PW2/spec6/maxT2 with last-owner native draft and captured verifier. Four static
libraries remain byte-identical to I15. Verifier capacity6 is not six drafts.

At identical PW2 allocations/placement, default IQ_MT_MIN2 produces different
PW0/PW2 trajectories;84.53/83.33 tok/s is therefore descriptive. Explicit
IQ_MT_MIN1 in both arms makes the measured C04/C01 sequences exact and gives
85.43/83.96 tok/s versus56.27/56.85 serial. This is an explicit CPU reduction
policy change from default2, without a precision change. The first unchanged heldout screen then failed SAVE at12turns: its final source
renamed a helper but retained an undefined old call. Logit passed12tests and
normalization probes; sort_keys=True reduced cache coverage for accepted mixed
int/str Python dicts. Full state qualification is running separately. There is
no successful total tests-pass time or production qualification for this policy.

Ordinary PP borrowing increased slots16166→20437. Its first diagnostic passed
target-state/reset-logit and residency-map checks, but the frozen whole-state
assertion failed on raw MTP after64K→fresh short prompt. Main owner states and
tokens matched. The source does not maintain a canonical MTP frontier and a
cold reset does not clear all draft bytes. Preserve the FAIL, then test actual
continuation and acceptance; do not label all differing draft bytes inactive.
Refill was about0.865s for1153slots and2.44s for3210slots, already included in
PP/TTFT. These are diagnostic observations, not clean paired performance.

The proposed natural-DONE transplant has no demonstrated gain: ordinary STOP
already retained8320 consumed tokens and the continuation read18 wrap tokens.
There was no3072-token reread to eliminate.

## Evidence and reproduction

`raw/` contains immutable collected archives, including negative runs. Each
archive contains its frozen `harness/` and actual `run/` receipts. Check their
SHA256 values against `summary.json` before extraction. `analysis/` contains
root replays and source correctness findings; `reviews/` contains independent
source audits. `runtime-identity/` pins experimental sources/ELFs/libraries and contains
the separate v4 admission patch. Never apply that patch to claim v3 identity.

The replay scripts accept `GCNSTRATA_T1_ARTIFACTS` for the established artifact
root. On nc-lab it is `/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203`.
For example, from this directory run:

```bash
GCNSTRATA_T1_ARTIFACTS=/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203 python3 replay/analyze_t1_roleview_abba_v1.py
GCNSTRATA_T1_ARTIFACTS=/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203 python3 replay/analyze_t1_roleview_state_v1.py
GCNSTRATA_T1_ARTIFACTS=/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203 python3 replay/analyze_t1_heldout_matched_v1.py
```

The root also holds referenced frozen fixtures, historical T2 task receipts and
CPU qualification. Those dependencies and model assets remain explicitly pinned
by the packet manifests; this directory does not redistribute model weights.
Offline replay makes no GPU or deployment changes. Hardware reruns must use a
new packet name and the current exclusive lease/recovery protocol, never edit
a frozen packet or run its inner command outside ownership control.

`config/lab-http-v3.json` is a lab configuration, not a deployment instruction.
Its paths refer to immutable stand assets. Production still requires the live
goal's quality, context, identity, authenticated HTTP and rollback gates.

## New PW2 budget-frontier observation

The serial natural-DONE negative above is specific to its measured path.
The PW2 heldout run emitted3074 native tokens before HTTP STOP at its3072-token
reasoning budget. Continuation reused5243/read3095 and spent9085.1ms in PP,
where serial reused8320/read18. This reopens a narrowly scoped stock-PW2
natural-cap hypothesis; no speedup is claimed before a matched measurement.
Native PP/TG already account for the request wall apart from about17ms.
Do not add an extra STOP wait or claim all9.085s necessarily removable.

## PW2 state gate V1: preserved failed control

`t1-pw2-iq1-state-v1` completed all 19 PW0 requests, including 256K, but stopped before PW2. The state oracle incorrectly compared checkpoint-enabled C04 (prefill234+6) with checkpoint-disabled reset (prefill240). Active GDN/KV/indexer fields differ, so no state fields were excluded to make this pass. Same-checkpoint C04 before/after64K and both live continuations were exact even across all raw hashes. V2 aligns checkpoint policy in the three reset/force requests and asserts actual prefill partitions before active-state equality. V1 job1/lease1 and its raw archive remain a failed experiment; actual I15 recovery passed.

V2 source review then caught checkpoint234 reuse after the forced request, before any GPU execution. V3 adds one C01 cap1 ckpt0 detour before reset and keeps the full active-state oracle (20 requests per mode). V3 is frozen, not yet measured in this checkpoint.

## Later default-PW2 checkpoint

See `PW2_BASELINE.md` and `PW2_BASELINE_CHECKPOINT.json` for the later v4/PW2 scoped runtime qualification, measured results and retained failures. Earlier entries above remain the historical serial/IQ1 record.


## Actual first T1 deployment

See [PRODUCTION_R1.md](PRODUCTION_R1.md) and [PRODUCTION_R1_CHECKPOINT.json](PRODUCTION_R1_CHECKPOINT.json) for qualified9b506394/ELF404b3d41, actual HTTP/identity receipts, explicit I15 rollback and versioned T1 recovery. Earlier checkpoint statuses are historical. R&D continues.


## Completed post-R1 native screens

See [rd-after-r1/README.md](rd-after-r1/README.md) for HC short gains, preserved strict accounting failure, numerical expert-profile tradeoffs and actual selected-T1 recovery. Both remain unpromoted pending their next gates.
