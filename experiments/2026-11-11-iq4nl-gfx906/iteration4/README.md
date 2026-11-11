# Iteration 4 - direct P/C: IQ4_NL down reuse on pinned 53e6c6a5

Status: **direct P/C measured: REJECT at the unchanged TG gate**. All four arms
(P16/C17/C17/P16) reproduced the exact 13,000 known P IDs with full 22,107-token prompt read,
finish=length and valid timings/placement. PP +0.228% within its spread PASS; TG mean +1.273%
(C 42.084 vs P 41.555 tok/s), positive in both pairs but below the max within-arm TG spread of
1.368% (P arms 41.271/41.840) => TG gate FAIL by 0.095 pp. No deployment; original P restored.
Long-run budget now 12/12 used. The historical executor median rule remains history, not a gate.
See the final result section and provenance/ntc-relevance.md.

## What was built

- C source is a detached worktree of pinned 53e6c6a5e9aa1d934469b499a881cef6c446905c with the
  clean nested vendor checkout 3cf03257f219afbe7334045ff7c6a06ac68c627d.
- Task patch artifacts/task-iq4nl-53e6.patch, SHA256
  19b30c658ada4b86b107b6b2a9d99292bd4e8e846184206f35011baef48a7362, two files only:
  - src/kernels/cuda/iq_kernels.cu: native_down_lds_kernel gains a default-false IQ4_REUSE
    template flag. requested_mode==17 normalizes to the mode16 dispatch (q2_mode=16, em0=7);
    reuse is selected only for d_type==20 in the em0d==7||8 branch. For NTC>1 it loads the
    two Split<20>::W values once per k and applies them across tokens; singleton NTC==1 falls
    through unchanged. The reuse launch is compiled only under STRATA_HIP_GFX906, so the CUDA
    branch keeps the previous native_down_lds_kernel<20> instantiation.
  - src/kernels/native_expert_bench.cpp: std::isfinite check on every active ref/got element,
    independent of memcmp; a non-finite output prints NONFINITE and exits nonzero.
- Build exits: configure 0, build 0 (pinned image, -j2, gfx906). Binaries: strata
  eb6cedb3fac06ff7811128792ff087bbf0c2fdfbb4bcf6dd28a1b0e00be63da3, native_expert_bench
  cf2565af9e139b182e8c3595c72f8aa1a6435c0ab84fc4464adee7416215d210, native_grouped_parity
  65dce7b1299c7da6b6bacdcdbc2c6ad7e62d42c9c9843210d2f91c6518ef44c4.
- Review-Sol-Global (session ses_e34cce391ffew2X7YS029woT3m) first blocked on an undeclared
  iq4_reuse in the non-gfx906 CUDA branch; after guarding the reuse launch, the current diff
  PASSed with only the two declared files modified.
- ISA/resource (pinned toolchain, -Rpass-analysis=kernel-resource-usage): both down
  specializations have SGPR 54, VGPR 60, 0 spills, occupancy 4 waves/SIMD, LDS 0, and identical
  instruction counts (v_dot4_i32_i8 80, ds_bpermute_b32 100, ds_read2_b32 20, ds_read_b32 10,
  s_waitcnt 143). The reuse body is 1546 vs 1558 asm lines. Static counts do not show a
  reduction; timing decided the question below.

## Historical executor micro rule (not a user-approved gate)

This numeric rule was introduced by the executor before the iteration-4 micro runs. It is not
present in the user-approved direct P/C method (section 1c), in R3, or in the question approval,
which contain no numeric median minimum and no equal weighting of T2/T3/T4. Its FAIL is retained
as history; it is not the authoritative acceptance gate. The rule was: all cells finite and
bitwise equal; proceed only if the median down-phase speedup over T2/T3/T4 cells on both GPUs is
>= 1.0% and exceeds the largest absolute T1 (singleton) down-phase delta.

Commands (per GPU sequentially, under the host-wide GPU lock; native_expert_bench <shard2> L 8 T
16 17 200, seed 17; shard2 = UD-Q2_K_XL shard 2):

- CTest ^native_grouped_parity$ with STRATA_EXP_MODE=17 (1/1 passed on each GPU).
- L in {0,2,16}, T in {1,2,3,4}; printed types iq2_xxs/iq4_nl, iq2_s/iq4_nl, iq3_xxs/iq4_nl.
- STRATA_BENCH_MIXED=1, T=8, same layers.

## Measured result

Down-phase microseconds and mode17-vs-16 speedup:

| GPU | layer | T | down16 us | down17 us | speedup |
|---|---|---|---|---|---|
| 0 | 0 | 1 | 34.6 | 34.7 | -0.29% |
| 0 | 0 | 2 | 42.9 | 42.6 | +0.70% |
| 0 | 0 | 3 | 51.6 | 50.8 | +1.55% |
| 0 | 0 | 4 | 67.5 | 67.1 | +0.59% |
| 0 | 2 | 1 | 34.5 | 34.7 | -0.58% |
| 0 | 2 | 2 | 42.9 | 42.7 | +0.47% |
| 0 | 2 | 3 | 51.2 | 50.4 | +1.56% |
| 0 | 2 | 4 | 66.8 | 66.4 | +0.60% |
| 0 | 16 | 1 | 34.5 | 34.7 | -0.58% |
| 0 | 16 | 2 | 42.8 | 42.6 | +0.47% |
| 0 | 16 | 3 | 51.2 | 50.4 | +1.56% |
| 0 | 16 | 4 | 66.8 | 66.4 | +0.60% |
| 1 | 0 | 1 | 34.5 | 34.6 | -0.29% |
| 1 | 0 | 2 | 42.8 | 42.5 | +0.70% |
| 1 | 0 | 3 | 51.5 | 50.7 | +1.55% |
| 1 | 0 | 4 | 67.3 | 67.0 | +0.45% |
| 1 | 2 | 1 | 34.6 | 34.7 | -0.29% |
| 1 | 2 | 2 | 42.8 | 42.7 | +0.23% |
| 1 | 2 | 3 | 51.1 | 50.4 | +1.37% |
| 1 | 2 | 4 | 66.7 | 66.4 | +0.45% |
| 1 | 16 | 1 | 34.6 | 34.8 | -0.58% |
| 1 | 16 | 2 | 42.9 | 42.7 | +0.47% |
| 1 | 16 | 3 | 51.0 | 50.3 | +1.37% |
| 1 | 16 | 4 | 66.7 | 66.4 | +0.45% |

Mixed T8 down-phase speedups:
- GPU 0: L0 +0.88%; L2 +0.89%; L16 +0.89%
- GPU 1: L0 +0.88%; L2 +0.76%; L16 +0.89%

| GPU | median T2/T3/T4 speedup | max abs T1 delta | 1.0% threshold | verdict |
|---|---|---|---|---|
| 0 | 0.5988% | 0.5797% | >=1.0% | FAIL |
| 1 | 0.4662% | 0.5780% | >=1.0% | FAIL |

All 24 T1-T4 cells and 6 mixed cells were bitwise equal and finite with bench exit 0; both
CTests passed. GPU1 median is also below its own T1 singleton delta, so that residual is
consistent with measurement noise rather than a usable reuse gain. The historical filter FAILs
as recorded on both GPUs; that alone is not the authoritative decision. The bounded runtime
check below determines whether the measured case is production-relevant.

## Bounded runtime relevance check

Read-only check against the actual 53e6c6a5 runtime and the existing DONE counts (full details
in provenance/ntc-relevance.md):

- At --spec 6 and --mtp-max-t 2, S_mtp = min(2, 6) = 2 and mtp.set_max_drafts(S_mtp - 1) = 1
  (generate.cpp:11289-11291, mtp.hpp:56). Both serve loops start at T = S_mtp and can only
  reduce it (generate.cpp:14623-14628, 15161-15165); the prompt-merge first window is disabled
  for max_new=13000 and --pipeline-windows 2; suffix and lookup-chain extensions are off.
- The down kernel's cn is min(LDS_NT=4, group entries), and group entries are the tokens of
  that window (iq_kernels.cu:3903, 4017-4018, 4069-4073). With at most 2 rows, cn is at most 2:
  the 3-entry case is unreachable in steady decode.
- The DONE counts agree: prefix 200 generated, 100 offered, 72 accepted (128 rounds); long
  13,000 generated, 7,079 offered, 5,631 accepted (7,369 rounds); offered < rounds in both,
  consistent with the 1-draft cap.
- Review-Sol-Global PASS (session ses_e34cce391ffew2X7YS029woT3m) on the bounded check: the
  steady-decode window is <=2 and cn<=2, and the T3/T4 cases are reachable in prefill windows
  (verify.cpp:1076 with the prefill window's T), not in decode.
- The T3 and mixed T8 cells are therefore synthetic for this setting. T2 is the closest
  reachable maximum, but the bench sets every group to 2 entries (a uniform model); the actual
  production group frequency was not measured. The T2 gain is small and not clearly above the
  T1 noise floor; the T3 gain is above it but is not a production case.

Consequence: the T3/T4 gain is a prefill signal; the steady decode TG case is T<=2, the
production group frequency is unmeasured, and the uniform-bench gain is small. This is a
workload fact, not a new percentage threshold. The final
P16/C17/C17/P16 comparison is the authoritative measurement and may still reject the version;
the gates are unchanged. The same C binary eb6cedb3... and the same review cover it without a
new patch.

## Final direct P/C result (P16 / C17 / C17 / P16)

| arm | mode | pp_tok_s | tg_tok_s | output IDs |
|---|---|---|---|---|
| P16-1 | 16 | 598.671 | 41.271 | exact 0ed356d9... |
| C17-1 | 17 | 604.656 | 42.032 | exact 0ed356d9... |
| C17-2 | 17 | 602.518 | 42.137 | exact 0ed356d9... |
| P16-2 | 16 | 605.758 | 41.840 | exact 0ed356d9... |

All four arms: generated 13,000, prompt_tokens/prompt_read 22,107, reused 0, finish=length,
MTP accepted/offered 5,631/7,079, and identical layer-split placement (CUDA0 0-26, CUDA1 27-47).

Gate arithmetic (frozen before the runs):

- TG: mean P 41.5553, mean C 42.0842, delta mean(C)/mean(P)-1 = +1.2726%; P within-arm spread
  1.3681%, C spread 0.2492%, max 1.3681%. The gain is positive in both ordered pairs (+0.761
  and +0.297 tok/s) but is smaller than the max within-arm spread, so the TG gate FAILS by
  0.095 pp. Both C arms individually exceed both P arms, but the frozen gate uses the mean gain
  against the control spread; no rerun and no gate relaxation.
- PP: mean P 602.214, mean C 603.587, delta +0.2280%; spreads 1.1768%/0.3541%; abs delta is
  within the max spread, so the no-regression gate PASSES.
- IDs/counts/placement/finite: PASS for all four arms.
- Overall: FAIL. No deployment; original P restored. The long gain is a combined-version gain;
  IQ-only attribution remains the direct micro T3 (prefill) and T2 (decode) evidence, not the
  long comparison.

## Production disposition

- Final P/C run: production stopped after the controller idle gate at 2026-11-11T21:07:27Z
  (quiesced 21:07:41Z); the prefix and four long arms ran under the host-wide lock; restore
  passed at 2026-11-11T21:56:18Z with the same container 2d43d18b..., config 55960348... and
  binary 67877d40... unchanged, health ready (native 262144, vision enabled); no deployment.
- Earlier iteration-4 micro run: production was stopped after the controller idle gate (started 2026-11-11T20:25Z, quiesced
  20:26:09Z) and restored at 2026-11-11T20:37:30Z: same container
  2d43d18b75c572eeb3fb69f9f173f0b36dd564722c756c78b0b517e9b4c40f31, config 55960348... and
  binary 67877d40... unchanged, health ready (native 262144, vision enabled).
- The direct bench containers used docker run --rm with no lab name. Because the restore guard
  expects the arm cleanup attestation, controller/cleanup_attest.py recorded the direct-run
  cleanup evidence (no lab containers, no bench/docker processes, only the known stopped
  production container uses the image); every restore guard was then re-run live and passed.
- No candidate binary was deployed. The earlier micro phase used no long slots; the final P/C run used the remaining four, so the campaign is now 12/12.

## Limits

- This is a historical-micro-filter FAIL plus a bounded workload finding, not a general IQ4_NL
  conclusion. Reuse is present and bitwise-exact; the 3-entry case is unreachable in the current
  production decode and the reachable 2-entry case is small; its production frequency was not
  measured.
- The direct P/C gain was measured and rejected at the TG gate (+1.273% vs 1.368% control
  spread); it is a combined-version gain, not IQ-only. The historical B53 TG -0.7164% FAIL
  remains recorded and is not reinterpreted. Long-run budget is now 12/12 used.
- Push to the existing origin remains blocked by missing write credentials; the local commit
  and bundle are the publication artifacts.

## Artifacts

- artifacts/task-iq4nl-53e6.patch - exact two-file candidate diff.
- controller/ - build.sh, isa.sh, micro.sh, analyze_micro.py, cleanup_attest.py, labctl.py,
  setup.json.
- evidence/ - stop/restore JSON, micro-decision.json (parsed cells), micro-all.log and every
  per-cell bench/CTest output, binary hashes before/after.
- provenance/ - build.json, isa-summary.json, ntc-relevance.md, configure/build exits.
- evidence/ntc-check.json - production args, code references and the prefix/long DONE counts
  used by the bounded NTC check.
- evidence/final-comparison.json, prefix-final-comparison.json, stop-final.json,
  restore-final.json and runs/{p16-1,c17-1,c17-2,p16-2}/ - final gate arithmetic, exact prefix,
  disposal and per-arm result/IDs.

