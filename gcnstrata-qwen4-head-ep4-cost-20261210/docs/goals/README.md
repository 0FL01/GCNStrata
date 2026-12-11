# GCNStrata goal map — four gfx906

## Active Qwen4 decode frontier (2026-12-09)

[Qwen4 single-stream decode frontier](2026-12-09-qwen4-decode-frontier-gfx906.md)
targets at least200 pooled generated tokens/s on real AgentOps, with actual
TTCR, frozen replay, prefill and production qualification. The starting HC
replay is70.253 t/s. Hardware profiling, Qwen4 DFlash2 and a parallel expert
verifier are in progress. This is separate from the closed prefill goal;
CPU prototypes and donor performance do not establish target acceleration.

Historical deploy/benchmark files are catalogued in [the immutable evidence archive](../EVIDENCE.md). Missing historical relative paths can be restored byte-for-byte; dated entries do not select a deployment or qualify current HEAD.

GCNStrata is the source of truth for goals and the [Hypothesis Ledger](ledger.md).
The map shows what was tried, what happened, and where the evidence is. Imported
links to control-plane evidence are pinned and may require repository access.
Private access details and request identifiers are omitted from imported records.
Deployment claims are dated observations, not live status. For operations, use
the [control-plane runbook](https://github.com/0FL01/strata-mi50-lain/blob/master/docs/RUNBOOK.md)
and verify the actual service on the deployment host.

## How to read this map

- Start with the [ledger](ledger.md) when choosing a new hypothesis. It records
  decisions and negative results; this file records campaigns.
- `Status` is the status written in the record. Several completed rounds retain
  `active` from their start or were closed by a later goal; the outcome column is
  the handoff, not a fresh host inspection.
- `E2E`, `A/B`, `MICRO` and `SIM` in a record have the meanings defined in the
  ledger. A component gain is not an end-to-end gain.
- [`archive/`](archive/README.md) contains historical records that are not current
  baselines.

## Qwen4-35B-A3B (2026-12-08)

- [Qwen4-35B-A3B gfx906 bring-up](2026-12-08-qwen4-35b-a3b-gfx906.md)
  records the initial artifact, geometry and runtime work. Its historical
  checkpoints are superseded by the qualified frontier releases below.
- [Qwen4 prefill frontier](2026-12-08-qwen4-prefill-frontier-public.md):
  **Final combined milestone; source integration complete.** HC SMALL+HPA,
  asynchronous MTP prefill scheduling and cooperative QSA selection coexist in
  the published source with generic defaults off. The release scope covers combined
  qualification, selection of the best qualified profile and production closure;
  further research is deferred and the former throughput targets are not
  completion criteria. Source publication and installation evidence are separate.
  The journal retains the qualified HC checkpoint and tracks the final scope.

  Historical R2 checkpoint: matched native R1 -> R2
  gains are +6.48% at 32K / +6.08% at 64K, followed by exact canonical state/STOP,
  long-context/decode, live AgentOps/replay and HTTP/vision gates. Actual
  production repeats report 32K 2357.3/2483.7 and 64K 2796.3/2795.4 PP.
  See the historical
  [R2 production receipt](../../bench/qwen4_frontier/receipts/r2-production.json).

The [initial frontier journal](2026-12-08-qwen4-prefill-frontier-gfx906.md) remains
the historical campaign record. The public journal records the qualified R1, R2
and HC checkpoints, their separate service qualifications, and the final source
integration scope. Operational closure remains in the private owner journal.

## Media pipelines (2026-09)

These are historical, outside the current text-inference scope.

| Goal | Status | Outcome / handoff |
|---|---|---|
| [MiniMax H3 video quality](2026-09-21-improve-h3-video-quality.md) | complete | R1–R7 verified; 832×480×56 sweet spot, two-pass 992×576 without seams, turbo4/8 and Q4_K tested. Artifacts in `h3-gfx906-kit/`. |
| [Qwen-Image 2.1 on 2×MI50](2026-09-24-qwen-image-2.1-mi50.md) | complete | ComfyUI INT8 ConvRot stack on two MI50s; 1024×1024 PNGs, MultiGPU loaders and tiled VAE; workspace `artifacts/qwen-image-2.1/`. |
| [Qwen-Image Turbo r128 A/B](2026-09-25-qwen-turbo-r128-ab.md) | complete | Turbo r128 LoRA compared with the 25-step base; no merged weights; four A/B PNGs and a custom node retained. |

## Early Strata and model comparisons (2026-11-10 → 11-22)

| Goal | Status | Outcome / handoff |
|---|---|---|
| [Unsloth Q2 on Strata / 64K](2026-11-10-unsloth-q2-strata-64k.md) | blocked | Production rollout complete; only the exact shared-Q8 sidecar R2 remains unqualified and needs an explicit scope decision. |
| [Q2_K_XL download and rollout](2026-11-11-unsloth-q2-k-xl-64k.md) | complete | Weights verified, shared Btrfs extents and symlinks, selected model rolled out; engine binary and non-model settings unchanged. |
| [gfx906 undervolt calibration](2026-11-13-gfx906-undervolt-baseline.md) | blocked | Second-pair outputs and MTP counts did not match; production was restored. This is not a qualified undervolt baseline. |
| [Four-GPU deployment and 64K](2026-11-13-strata-four-gpu-64k.md) | completed | Four-card use and the matched 64K comparison were established; the record itself left R3/R4 open, so treat it as a checkpoint, not a release receipt. |
| [Four-GPU PP/TG tuning](2026-11-13-strata-four-gpu-perf.md) | closed | 25 runs; engine switches were within ±5% or slower. 1500 MHz/1000 mV caused an ECC/host failure; settled at 1300 MHz/925 mV. |
| [IQ3 production and verify window](2026-11-14-iq3-production-verify-fix.md) | done | IQ3_XXS + IQ4_NL deployed; verify-window defect reproduced and fixed under the triggering and harsher workloads. |
| [Q2 + IQ4 production restore](2026-11-14-q2-iq4-production-fix.md) | complete | Verify capture heartbeat fixed, test added, Q2_K_XL + IQ4_NL restored; active binary `d398fe48…`. |
| [Q5 numerical audit](2026-11-14-q5-numerical-audit.md) | complete | Source/GPU Q5 defect confirmed; corrected candidate passed all 27 numerical invocations. Candidate was not deployed; Q2/IQ4 production restored. |
| [gfx906 kernel tuning](2026-11-14-strata-gfx906-kernel-tuning.md) | closed | FP16 prompt path raised 64K PP from a 1164 to a 1427 median (+22%) with TG essentially unchanged; production moved to the new binary. |
| [Premature stop after DCP reminder](2026-11-14-strata-premature-stop.md) | fixed | Defect localized to the client plugin, not the Strata engine; no engine change. |
| [Unsloth Q3_K_XL comparison](2026-11-14-unsloth-q3-k-xl.md) | complete | Q2_K_XL / Q3_K_XL / IQ3_XXS compared at 64K/512; IQ3 short smoke hit verify-window #267 while both 64K runs passed. No universal-stability claim. |
| [Strata vs llama.cpp Q3 quality](2026-11-15-strata-vs-llama-quality.md) | complete | Both 11/24 on the same task set; corpus NLL 3.312465 vs 3.320505; 265 logit rows and 24 reuse rows checked. No Strata-specific accuracy defect established. |
| [Bartowski Q4_1 qualification](2026-11-16-bartowski-q4-1-gfx906.md) | complete | Q4_1 qualified on gfx906; earlier “complete” was reopened to fix the cold-first-request spread and the missing grouped-MMQ prefill path. |
| [MI50 boot recovery](2026-11-17-mi50-boot-recovery.md) | blocked | Real device/profile/runtime recovery, independent review and constraint checks were still pending at close. |
| [Q4_0 hybrid qualification](2026-11-17-q4-0-hybrid-gfx906.md) | active → completed | Production answered on verified B1; engine change `f2054255`. The record retains its original `active` status. |
| [Q4_1 decode TG](2026-11-17-q4-1-tg-gfx906.md) | complete | Closed with production `4a4951f4` + `adapt4`; rollback receipt retained. |
| [HC read as one kernel](2026-11-18-hc-one-kernel-gfx906.md) | complete | Fused HC read 51.2→39.6 µs cold T1; static window −2.3%, adapt4 −5.7%; 26/26 token-identical, deployed. |
| [Q4_0 + BF16 HC decode TG](2026-11-18-q4-0-tg-gfx906.md) | complete | Decode-once Q4_0 and Q6_K head changed the window 25.23→23.2 ms static and 26.60→23.83 ms adapt4, with identical texts; deployed `2445f174`. |
| [Decode architecture on four cards](2026-11-19-decode-arch-gfx906.md) | complete — no-go | Hedge/H variant was bitwise and +2.7–4.0% in static modes, but no measurable gain in production `adapt4`; not deployed. |
| [Head split on gfx906](2026-11-19-head-split-gfx906.md) | complete | Q6_K head −16% T1 / −12% T2 and pick 91.7→12.6 µs; window −1.5% static / −2.1% adapt4; deployed. |
| [Layer bandwidth](2026-11-19-layer-bw-gfx906.md) | complete — no-go | Fused launches saved ~0.2–0.3 ms GPU time per window but did not survive the window spread; production unchanged. |
| [Layer chain](2026-11-19-layer-chain-gfx906.md) | complete | Router chain and wide QSA top-k cut the window by 4.2%; 26/26 token-identical; deployed. |
| [Prefill / decode vectors](2026-11-19-pp-tg-vectors-gfx906.md) | complete | `--prefill-pipe 3000` deployed, 4–16K reads −10..−17%; other pipe values and the faster-drafter branch rejected by measurement. |
| [Sampler / speculation](2026-11-19-sampler-spec-gfx906.md) | complete | QSA merge v2 and theta 0.1 shipped; round-free sampler reverted because the pick was not on the critical path. Release total −1.2% window. |
| [Tensor parallelism for decode](2026-11-19-tp-decode-gfx906.md) | closed — no-go | TP4 projection −11..+2%; direct TP2 port also slower. User stopped TP work; no TP integration. |
| [Verify head over two cards](2026-11-20-head-two-card-gfx906.md) | complete — deployed | Head split 0.90→0.40 ms T1, window −2.2% static; DPM high mode −2.6%; DPM boot unit enabled. |
| [Decode implementation](2026-11-22-decode-implementation-gfx906.md) | research only | Component and production profiling; established prices and dead ends, but did not restart or reconfigure production. |
| [Decode RECON](2026-11-22-decode-recon-gfx906.md) | research only | Measured live decode and P2P/QSA components; research input, not a release. |
| [Prefill direct and pipeline](2026-11-22-prefill-direct-and-pipeline.md) | deployed | Five changes in `453e60db`, ELF `b73ce7bc…`; client TTFT 4K −10.1%, 16K −6.3%, 64K −3.4%, append −7.6%. |
| [Prefill end-to-end](2026-11-22-prefill-e2e-gfx906.md) | deployed | Six commits in `dc790de9`, ELF `a1328ef7…`; TTFT 4K −11.1%, 16K −12.8%, 60–64K −9.1%. |

## Inkling-2-Mini on gfx906 (2026-11-23 → 11-26)

| Goal | Status | Outcome / handoff |
|---|---|---|
| [Inkling-2-Mini bring-up](2026-11-23-inkling2-mini-gfx906.md) | completed — deployed | Single-GPU gfx906 weights, DSpark and Vision in production; GGUF/VMM audit and TP2/TP4 roadmap recorded. |
| [Inkling TP2](2026-11-23-inkling2-tp2-gfx906.md) | completed — deployed | T1 decode 34.77→60.91 tok/s, DSpark 53.99→104.68, 4K prefill 282.5→427.7; 100% expert VRAM hit, no CPU spill. |
| [TP2 prefill frontier](2026-11-24-inkling2-tp2-prefill-frontier-gfx906.md) | complete — RECON | Flash/GEMM/PCIe experiments priced; next step defined as a diagnostic Flash A/B; no runtime change. |
| [TP2 prefill](2026-11-24-inkling2-tp2-prefill-gfx906.md) | complete — deployed | P0–P5 qualified and released as `b817e560`; trace-backed split of attention, GEMM, copies and waits. |
| [TP2 Q4_0 prefill](2026-11-24-inkling2-tp2-q4-0-prefill-gfx906.md) | complete — deployed | Flash, grouped Q4 down-tail and GU scatter in `34de7fe8`; three qualified steps with re-profiles. |
| [Inkling TP4](2026-11-24-inkling2-tp4-gfx906.md) | unmet | Lab TP4 measured but the numerical barrier for production was not passed; production stayed TP2. |
| [Inkling DualTP](2026-11-24-inkling-dualtp-gfx906.md) | active | Four-card windows measured, no production promotion; R1–R4 remained open at close. |
| [Inkling loop implementation](2026-11-25-inkling-loop-implementation.md) | complete — deployed | Production `f4422227`→`385e7530`; TG +6.7% at 2K, +12.5% at 19K, +31.1% at 64K, all compared output IDs matching. |
| [Inkling loop memory](2026-11-25-inkling-loop-memory-gfx906.md) | complete — research | Both research results obtained; no ELF published or installed; production stayed `f4422227`. |
| [Inkling phase-adaptive](2026-11-25-inkling-phase-adaptive-gfx906.md) | complete — deployed | `fdad71f8`, then `0d973ac9`; transition/migration costs measured, next cut-24/return-to-pair plan recorded. |
| [Inkling GPU-resident](2026-11-25-inkling-resident-implementation.md) | completed — deployed | Five qualified releases, final `f4422227`; LDS reuse, work distribution and HBM locality not separated. |
| [PolyStrata port](2026-11-25-polystrata-port-gfx906.md) | complete — deployed | Ported features and architecture adaptation; final `fd7923b0`; closing profile shows dispatch changes, not one dominant kernel. |
| [Speculative V3](2026-11-25-specv3-dflash2-multidrafter-gfx906.md) | partial | R1 done, R2 width-invariant verifier `159abe3` deployed; R3 remained in progress at the record's close. |
| [Tideglass weights](2026-11-25-tideglass-production.md) | complete | Exact file acquired and inspected; no model switch and no GPU qualification. |
| [Prefill V7 / AgentOps](2026-11-26-prefill-v7-phase-adaptive-agentops-gfx906.md) | completed — deployed | V7-R4 `023f973c`; AgentOps PP 26.71→16.56 s (−38.0%), wall 44.96→34.75 s (−22.7%), exact 8/8 + 9/9. |
| [Speculative V4](2026-11-26-specv4-row-shared-dflash2-gfx906.md) | deployed | Row-shared verifier `9ad07d5e` and native DFlash2 `56d2bdb6` in production; component prices recorded. |
| [Speculative V5](2026-11-26-specv5-dflash2-context-verifier-gfx906.md) | deployed | V5-R3 `563779dd`; AgentOps TG −8.0% warm, −11.9% cold, up to −14.8% tool turns; all phase SHAs identical. |
| [Speculative V6](2026-11-26-specv6-dflash2-distributed-gfx906.md) | RECON / profiling | Baseline `563779dd`; five-way DFlash2 quant study and verifier fusion; V6-R2 `b93c7f4a` became the next baseline. |
| [V8 distributed target](2026-11-26-v8-distributed-target-adaptive-pipeline-gfx906.md) | partial | V8-R1 `c623a9a5` deployed at 90.15 tok/s; V8-R2 built and ISA-verified, W6 interrupted by the host uplink drop. |

## Qwen3.8 speculative, resident and AgentOps work (2026-11-27 → 11-29)

| Goal | Status | Outcome / handoff |
|---|---|---|
| [Qwen DFlash2 cross-architecture](2026-11-27-qwen38-dflash2-cross-architecture-gfx906.md) | research | Qwen DFlash2 RECON and drafter capture; production switched back to Qwen `453e60db`; no Qwen release yet. |
| [Qwen DFlash2 wide verifier V2](2026-11-27-qwen38-dflash2-wide-verifier-v2-gfx906.md) | no release | Serial DF2 was 25–45% slower than production MTP `pw2`; no deployment. |
| [Qwen MTP pipeline V3](2026-11-27-qwen38-mtp-pipeline-target-execution-v3-gfx906.md) | partial — deployed | R1 `90115af2` entered production; later R2 was held only in a window. The record remained a working journal. |
| [Qwen PP4 prefill V7](2026-11-28-qwen38-adaptive-credit-based-pp4-prefill-v7-gfx906.md) | complete — deployed | V7-R1 stayed production; R2b was exact but saved only 18.5 ms and was 35.5 ms slower than R1 in the linked run; no-ATS boot entry selected. |
| [Qwen AgentOps hot session V5](2026-11-28-qwen38-agentops-hot-session-distributed-head-v5-gfx906.md) | complete — deployed | Cache release `705ddab9` deployed; distributed head and both decode-tail experiments stayed out. |
| [Qwen penalty-aware speculative V6](2026-11-28-qwen38-penalty-aware-speculative-pipeline-v6-gfx906.md) | complete | R1 remained selected after the post-release window; speculative head, prefill, cache matching and automated deploy unchanged. |
| [Qwen resident target V4](2026-11-28-qwen38-resident-target-coupled-mtp-v4-gfx906.md) | active — no candidate | V3 R1 `90115af2` restored; none of the V4 candidates deployed; R4 not closed. |

## Qwen context, memory and publication (2026-11-29 → 12-01)

| Goal | Status | Outcome / handoff |
|---|---|---|
| [384K agent context](2026-11-29-qwen38-384k-agent-context-gfx906.md) | complete — deployed | Unchanged V7 ELF at 393216 / YaRN 1.5; client retained ledger facts through compaction; synthetic qualification only, not a broad quality claim. |
| [Adaptive layer contrastive decoding](2026-11-29-qwen38-adaptive-layer-contrastive-decoding-gfx906.md) | active | Late-depth L44/L48 controls, next L45–L47 in the same residual seam; no production policy change. |
| [B3 Hugging Face publication](2026-11-29-qwen38-b3-huggingface-publication.md) | complete | Production B3 GGUF published with manifests and closure receipt; no weights or production edits beyond publication. |
| [CPU-assisted page-major QSA V8](2026-11-29-qwen38-cpu-assisted-page-major-qsa-prefill-v8-gfx906.md) | complete | Native cold 128K −5.767%, 384K −18.811%; 26/26 retained outputs and cold signatures exact. No page-major/CPU speedup claimed; ELF `48362526…` deployed. |
| [Looped full context](2026-12-01-qwen38-looped-full-context-gfx906.md) | complete — quality trial | `9cac29f3…d91a3` live with 393216 advertised; 90-token smoke 44/45 MTP accepted. Not a performance qualification. |
| [RAM, leaks and pressure](2026-12-01-qwen38-ram-gfx906.md) | research / complete | PLE `ram`→`mmap` warm: PSS 100.575→74.993 GiB, Locked 99.547→72.724 GiB, 64K PP unchanged; PLE `ram` retained. Tokenizer Pss_Anon 145128→116056 KiB. Cache churn bounded. |

## Loop T2 and UD LoopFast (from 2026-12-02)

| Goal | Status | Outcome / handoff |
|---|---|---|
| [Loop T2 decode implementation](2026-12-02-loop-t2-decode-implementation-gfx906.md) | complete | Same-ELF route flags: P2 58.546 s → GDN+empty 57.823 s, p95 gaps 53.18→51.88 ms; both are manual choices, not global defaults. |
| [Loop T2 decode profile](2026-12-02-loop-t2-decode-profile-gfx906.md) | complete — research | R1–R3 planning closed; component prices and falsifiers recorded; nothing deployed by this goal. |
| [Loop wavefront](2026-12-02-loop-wavefront-gfx906.md) | complete — deployed | `d779cbb4`; ABBA 57.421/56.193/56.009/57.037 s; 393152 gate 572.78 t/s; cold 64K 523.15 vs 558.52; sustained 41.546 vs 34.886. Stretch targets not reached. |
| [Loop wavefront request](2026-12-02-loop-wavefront-request.md) | request | Exact plan and operating instructions for the wavefront campaign. |
| [LOOP phase arena](2026-12-03-loop-phase-arena.md) | prototype — not run | Default-off source prototype for a two-tier prefill arena; CPU API/lifecycle checks passed, no HIP build or device execution. |
| [Parallel execution / weight-stationary prefill](2026-12-03-parallel-loop-gfx906.md) | complete — deployed | Production `d779cbb4`; AgentOps 57.229→56.101 s (717 identical IDs), sustained 41.546 t/s, pooled/cold 64K 42.390 TG / 523.15 PP. No 1000 PP, 55 sustained or subsecond-append claim. |
| [Parallel execution request](2026-12-03-parallel-loop-request.md) | request | Exact hypotheses, change envelope and working instructions for the parallel round. |
| [UD Dynamic 3.1 stock T1 / I15 transplant](2026-12-03-ud-loopfast-t2.md) | active — stock T1 R1 deployed; T2 parked | Qualified production9b506394/ELF404b3d41; role views + ordinaryPW2,85.08nativeTG, longPP~1194. Matched heldout tests-pass−23.41%, committed-state/rollback/STOP/remount/256K/authHTTP PASS. Stock quality limits retained; HC/newplacement/KNOWN_PP4 R&D continues. Explicit rollbackI15. |

## Historical llama.cpp-era goals (2026-08-31 → 09-28)

These 34 records were deleted in `780d777` and recovered from `780d777^` before
migration. They are **not** current baselines. Read the
[archive note](archive/llama-cpp-2026-09/README.md) before using any number from
them.

| Goal | Status | Note |
|---|---|---|
| [HBM above 16 GiB](archive/llama-cpp-2026-09/2026-08-31-mi50-hbm-capacity.md) | complete | Tested usable HBM above the nominal 16 GiB. |
| [Chained MTP](archive/llama-cpp-2026-09/2026-09-02-chained-mtp.md) | complete | Isolated chained-MTP experiment. |
| [Chained-MTP softmax elision](archive/llama-cpp-2026-09/2026-09-02-chained-mtp-softmax-elision.md) | complete | Softmax elision when probability is unused. |
| [Safe 32 GiB prompt cache](archive/llama-cpp-2026-09/2026-09-02-safe-prompt-cache.md) | blocked | Safety/capacity blocker recorded. |
| [Adaptive chained-MTP depth](archive/llama-cpp-2026-09/2026-09-03-adaptive-mtp-depth.md) | complete | Adaptive depth experiment. |
| [Full patch-stack A/B](archive/llama-cpp-2026-09/2026-09-03-full-patch-baseline-ab.md) | complete | Baseline A/B for the full patch stack. |
| [DPP wave reductions](archive/llama-cpp-2026-09/2026-09-03-gfx906-dpp-reductions.md) | complete | gfx906 DPP reduction experiment. |
| [Vocab-sharded MTP head](archive/llama-cpp-2026-09/2026-09-03-vocab-sharded-mtp-head.md) | complete | Sharded MTP head experiment. |
| [Native Q4 FlashAttention](archive/llama-cpp-2026-09/2026-09-04-gfx906-q4-native-fa.md) | complete | gfx906 native Q4 FA experiment. |
| [Milpster ports](archive/llama-cpp-2026-09/2026-09-05-milpster-ports.md) | complete | Time-boxed port comparison. |
| [PP/TG boost](archive/llama-cpp-2026-09/2026-09-06-gfx906-pp-tg-boost.md) | complete | Iterative hypothesis A/B. |
| [HIP graph gate](archive/llama-cpp-2026-09/2026-09-10-hip-graph-gate.md) | complete | Diagnostic gate before dummy-MMVQ work. |
| [Long-context adoption](archive/llama-cpp-2026-09/2026-09-10-long-context-adoption.md) | complete | Long-context qualification and incremental adoption. |
| [MoE admission](archive/llama-cpp-2026-09/2026-09-10-moe-admission.md) | complete | Frequency-gated admission decision. |
| [NVMe model storage](archive/llama-cpp-2026-09/2026-09-10-nvme-model-storage.md) | complete | Models moved to Btrfs NVMe. |
| [Migrate to Qwen3.8](archive/llama-cpp-2026-09/2026-09-10-qwen38-next-layer.md) | complete | Host migration record. |
| [Dynamic expert LRU](archive/llama-cpp-2026-09/2026-09-10-qwen38-next-lru.md) | complete | LRU evaluation. |
| [Dummy MMVQ](archive/llama-cpp-2026-09/2026-09-11-dummy-mmvq.md) | complete | Skip explicitly marked dummy expert dot products. |
| [FA/QSA fusion](archive/llama-cpp-2026-09/2026-09-11-fa-qsa-fusion.md) | complete | FA batch3 dispatch, masked tile and stateless QSA pooling. |
| [Unused indexer V](archive/llama-cpp-2026-09/2026-09-11-indexer-unused-v.md) | complete | Removed unused V without misreading state. |
| [Next incremental optimizations](archive/llama-cpp-2026-09/2026-09-11-next-incremental-optimizations.md) | complete | Ranked112 + MTP2 follow-ups. |
| [PLE history index](archive/llama-cpp-2026-09/2026-09-11-ple-history-index.md) | complete | Indexed predecessor lookup. |
| [Prefill execution trace](archive/llama-cpp-2026-09/2026-09-11-prefill-execution-trace.md) | complete | Actual expert execution/transfers during prefill. |
| [QSA pooled target](archive/llama-cpp-2026-09/2026-09-11-qsa-pooled-target.md) | complete | Target-only incremental QSA summaries. |
| [MTP draft quant](archive/llama-cpp-2026-09/2026-09-12-mtp-draft-quant.md) | complete | Shared-Q8_0 vs shared-Q4_K_M at 16K. |
| [MTP 2→3 / uneven split](archive/llama-cpp-2026-09/2026-09-12-mtp3-uneven-split.md) | complete | Depth and split A/B on the accepted baseline. |
| [Expert cache / ubatch](archive/llama-cpp-2026-09/2026-09-13-expert-cache-ubatch-ab.md) | active at close | 128-slot cache + 2048 ubatch A/B. |
| [Strix Halo portability](archive/llama-cpp-2026-09/2026-09-14-pwilkin-strix-halo-qwen38.md) | complete | Portable Strix Halo optimizations qualified on 2×gfx906. |
| [R9V expert reuse](archive/llama-cpp-2026-09/2026-09-14-r9v-gfx906-expert-reuse.md) | complete | Expert reuse and memory hypotheses. |
| [R9V q3_K decode reuse](archive/llama-cpp-2026-09/2026-09-15-r9v-q3k-decode-reuse.md) | complete | Intra-call expert reuse. |
| [Qwen3.8 qualification](archive/llama-cpp-2026-09/2026-09-20-gfx906-qwen38-qualification.md) | active at close | Qualification campaign; not a current baseline. |
| [Q4_0 planar repack](archive/llama-cpp-2026-09/2026-09-25-gfx906-q4-planar-repack.md) | complete | Large planar-repack record; see archived measurements. |
| [Throughput hypotheses](archive/llama-cpp-2026-09/2026-09-28-qwen38-throughput-hypotheses.md) | active at close | Hypothesis sweep. |
| [Throughput results](archive/llama-cpp-2026-09/2026-09-28-qwen38-throughput-results.md) | results log | Results responding to the hypothesis sweep. |

## QEngine archive (2026-10-31)

Bounded QEngine transfer round, no production deployment. Source and hashes:
[`archive/qengine-2026-10/README.md`](archive/qengine-2026-10/README.md).

| Goal / record | Status | Outcome |
|---|---|---|
| [QEngine-inspired research](archive/qengine-2026-10/2026-10-31-qengine-gfx906.md) | closed | Larger chunks and the first suffix screen rejected; repeated controls and shortlist work continued into the results log. |
| [QEngine results](archive/qengine-2026-10/2026-10-31-qengine-gfx906-results.md) | complete | E006/E007 closed the bounded round; no production deployment. The three bench files and the link adaptation are documented in the archive README. |
| [Draft shortlist profile](archive/qengine-2026-10/2026-10-31-qengine-gfx906-shortlist-profile.md) | R&D only | Opt-in profile documented; not deployed. |

## Engine correctness and upstream integration

| Goal | Status | Outcome |
|---|---|---|
| [Upstream gfx906 PP/TG and agent runtime](2026-10-29-upstream-gfx906-agent-runtime.md) | engine record | Upstream fixes and agent-runtime correctness work. |
| [Serve stop bound](2026-11-15-serve-stop-bound.md) | complete | Bounds speculative serve commits to native output. |

## Adding a goal

1. Put the new record in GCNStrata's `docs/goals/` (or `docs/goals/archive/` for a closed
   historical round) with the same date-prefixed name.
2. Add one row here and, if the finding changes a future decision, add or update
   an entry in [`ledger.md`](ledger.md).
3. Keep measured numbers and their conditions in the goal record; the index only
   points to them.
