# Hypothesis Ledger

Historical deploy/benchmark files are catalogued in [the immutable evidence archive](../EVIDENCE.md). Missing historical relative paths can be restored byte-for-byte; dated entries do not select a deployment or qualify current HEAD.

Reusable findings from the [GCNStrata goal map](README.md), first consolidated on 2026-12-03.
This is an index of decisions and their evidence, not a new goal, experiment
queue or replacement for the goal records. No new inference runs were made for
this consolidation. Stable `H-` IDs name mechanisms; update an entry when
comparable evidence changes it, retaining the old conditions and links. Deployment
notes describe the measured campaign, not the live service.

## Reading the ledger

- **Verdict:** `accepted` within the stated conditions; `rejected` for the tested
  mechanism and conditions, not forever; `partial` for a bounded win or
  incomplete qualification; `inconclusive` where the evidence cannot decide.
  Completed research can have a rejected or inconclusive result.
- **Evidence:** **E2E** = full engine/protocol/service path; **MICRO** = isolated
  operator or component; **TRACE** = instrumentation or captured state;
  **SIM** = replay/oracle/model using recorded inputs; **EST** = extrapolation;
  **UNVERIFIED** = untested assumption or explanation. A source reading
  establishes dependencies, not timing. A fixed-input replay does not establish
  live performance.
- Unless stated otherwise, measurements concern `benchmark host`: four AMD Radeon
  Instinct MI50 (`gfx906`, 16 GiB each), HIP, the stated model and quantization.
  A result on one placement, quantization or client policy is not a family-wide
  claim.
- Keep model, quantization, placement, context/YaRN, sampling and verifier policy
  attached to every number. Qwen3.8 B3 Q4_0, Inkling-2-Mini Q4_0, UD-Q2/Q3,
  IQ3_XXS and the various Tideglass/Bartowski records are different baselines.
- Do not sum gains from different series. Separate component time from end-to-end
  wall, cold start from warm reuse, TTFT from decode, and token throughput from
  time to a correct task.

## Stock T1 / original UD Dynamic 3.1


### H-ud-t1-pw2-iq1 — recover ordinary two-window scheduling

- **Verdict:** partial, actual paired gain; first IQ1 heldout screen fails SAVE with an undefined helper after turn_limit. Functional state qualification remains separate; no production selection.
- **Conditions:** same v4 ELF and placement, UD/HC194/INT8, native W2,
  verifier capacity6, PW0/2 request switch, explicit IQ_MT_MIN1 in both arms.
- **Result:** **E2E** exact output ABBA: C04cap512 56.27→85.43 TG tok/s;
  C01cap256 56.85→83.96. Durations −34.13%/−32.29%. No measured lazy
  capture; actual speculative pipeline counters present.
- **Why:** default IQ_MT_MIN2 changed CPU grouping arithmetic and produced
  divergent trajectories; explicit1 uses the existing per-row stable path.
  Same precision and weights, but no exactness claim to the default2 baseline.
- **Evidence:** goal T1-2 IQ1 section; A/t1-pw2-iq1-v1 raw/root analysis.
  Full state/rollback/STOP/remount/AgentOps remain required before selection.

### H-ud-t1-prefill-borrow — reuse existing expert-cache storage

- **Verdict:** diagnostic main state/reset logits exact; frozen raw-MTP-after64K assertion FAIL retained. Functional continuation and clean speed checks remain open.
- **Conditions:** ordinary static serialT1, PP4096/pipe0, same reserves,
  default per-owner borrowing and default refill, native UD/immutable role views.
- **Why:** existing lifetime/drain/refill implementation can release permanent
  PP reservation; owned8192 would charge2720 MiB more per owner. Startup
  placement may change, so this is a numerical configuration experiment.
- **Evidence:** goal T1-3 and source review f97c49fa; active diagnostic packet.
- **Pitfall:** refill is already in PP/TTFT; decode-only blob counters exclude
  it. Do not infer free cache-payload validation from residency-map readback.


### H-ud-t1-cpu-role-views — avoid reassembling CPU misses in ordinary T1

- **Verdict:** partial; native/state exact benefit and matched HTTP nonregression verified. Full T1 production is pending: one heldout task is semantically incomplete in both OFF/ON stock controls despite passing its frozen tests.
- **Conditions:** original UD-Q3_K_XL Dynamic 3.1, HC194 BF16, four gfx90616GiB,
  INT8 KV resident32768/configured393216, native MTPW2, pw0, static split10/23/36,
  PP4096, explicit route-tail-skip0 and suffix-draft0. No adapter or LOOP lab.
- **Result:** **E2E/TRACE** I15 anchor then same-ELF OFF/ON/ON/OFF. C04cap512
  OFF13618.3/13614.9ms, ON9106.2/9079.3ms; mean37.60→56.31TGtok/s,
  duration−33.22%. C01cap25640.73→56.44, duration−27.85%.20/20 requests
  exact in tokens/text/finish/MTP/cache/reuse/chunk. No GPU event observer in ABBA.
- **Why:** the existing native CPU dispatcher supports immutable GGUF role views,
  but only LOOP enabled the setter. Ordinary four-owner T1 shares one Drive.
  The opt-in setter reuses the same kernels and format/row/range fallbacks.
  C04 contiguous assembly24,904,755,200→0 bytes; jobs16.98→0.03ms/window,
  CPU execution~6.6ms unchanged. Engine/kernels/prefill/spec libraries byte-identical I15.
- **Limit:** two samples per arm; no confidence interval. Not a prefill speedup,
  not yet AgentOps-qualified. Native file_read_MB includes direct role ranges,
  not physical HBM/disk traffic. Old T2 placement remains temporary.
- **Next:** full owner state, MTP/STOP/reset/parked-remount,256K and frozen HTTP
  tasks; qualify T1 early, then restore ordinary speculative pipeline fast paths.
- **Evidence:** [T1 goal](2026-12-03-ud-loopfast-t2.md),
  `A/t1-roleview-i15-abba-v1-root-analysis.json`; raw archive SHA
  `b4c5331585f06287518c8df96c37201fc28481be993c43f60ed5f3db87e52ac9`.
- **Tags:** UD, stock T1, CPU role views, native W2, exact, host dispatch.

### H-ud-t1-control — qualify the actual full target before using speed numbers

- **Verdict:** accepted as the initial measurement contract.
- **Conditions:** same original I15 ELF/UD as above; no LOOP adapter or lab mode.
- **Result:** **E2E** cold4K377.02/16K821.27/64K1142.48/128K1201.07/256K1194.83
  PPtok/s. Native C04cap51237.22, C01cap25640.13TGtok/s. The short4K/16K
  slices ended after one token, so they do not establish sustained decode.
  Dedicated long semantic fixtures passed; append32/97/141/405/512/4096 reused
  exact prefixes. An attempted ckpt0 remount reread everything and was not a pass.
- **Why:** removing the adapter alone was insufficient: the gfx906 compatibility
  build hit a stock default tail-skip7, silently dropping CPU-miss experts.
  That first control was stopped through normal recovery. Full target explicitly
  uses STRATA_ROUTE_TAIL_SKIP=0; native-only control also sets suffix-draft0.
- **Limit:** initial residency16166slots, boundary freeVRAM2832MiB or higher;
  boundary samples are not a peak-memory trace. B3 V8 is different weights/placement,
  an architectural reference rather than a UD measurement.
- **Evidence:** [T1 goal](2026-12-03-ud-loopfast-t2.md),
  `A/t1-stock-i15-baseline-v2-root-analysis.json`; raw archive SHA
  `bbef1da3ed087277920f424bb15390e43cc30c5d86bba49b1a88024f06511091`.
- **Tags:** UD, full target, baseline, measurement, default guard.

## Loop T2 carry-join and follow-up experiments

### H-loop-carry-join — carry-join T2 is the qualified Loop baseline

- **Verdict:** accepted and deployed in the 2026-12-03 campaign.
- **Conditions:** four gfx906 16 GiB, Qwen3.8 B3 Q4_0, 393216 / YaRN 1.5, native
  W2; the same eight AgentOps turns; same ELF and policy.
- **Result:** **E2E** strict T2 → carry-join **57.229 → 56.101 s**, 717 identical
  output IDs; sustained **41.546 t/s**; pooled 64K **42.390 TG / 523.15 PP**;
  full fresh boundary **572.78 PP**. ABBA was **57.421/56.193/56.009/57.037 s**
  (strict/carry/carry/strict). Live `d779cbb4`, ELF `f6332a20…`.
- **Why:** carry-join removes a redundant target pass while preserving the
  committed state and policy. The gain is task-wall, not an isolated kernel.
- **Revisit:** only a different state/commit mechanism. Do not repeat the
  unchanged ABBA or promote a component result from a different policy.
- **Evidence:** [parallel-loop completion](2026-12-03-parallel-loop-gfx906.md),
  [wavefront completion](2026-12-02-loop-wavefront-gfx906.md).
- **Tags:** Loop, carry-join, production baseline, Qwen B3.

### H-loop-route-flags — GDN + empty-route flags are a manual baseline, not defaults

- **Verdict:** accepted as measured manual choices in the same ELF.
- **Conditions:** four gfx906, B3, 393216 / YaRN, native W2, current loops; the
  route experiment kept placement, IDs and penalties fixed.
- **Result:** **E2E** mirrored HTTP means: P2 **58.546 s**, +GDN **58.083 s**,
  GDN+empty **57.823 s**; p95 gaps **53.18 / 52.46 / 51.88 ms**. Both small gains
  survived order reversal. The compiler-side win was a reduction in graph nodes,
  not proof that every removed node is exposed.
- **Why:** GDN segmentation and removing the empty PCIe branch shorten the
  repeated path without changing arithmetic. The result does not justify making
  them global defaults for other policies.
- **Revisit:** only with a different route graph or a new critical-path profile;
  keep the flags explicit in the release config.
- **Evidence:** [Loop T2 implementation](2026-12-02-loop-t2-decode-implementation-gfx906.md).
- **Tags:** Loop, route flags, GDN, PCIe, same-ELF.

### H-loop-parallel-taskwall — component wins did not become a task-wall win

- **Verdict:** rejected for the tested task-wall paths; individual components are
  real but too small or not additive.
- **Conditions:** four gfx906, B3/AgentOps and 32K/64K traces, fixed placement;
  P1 weight retention, P2 helper experts, P3 selective TP, P5 short append.
- **Result:** **E2E/MICRO** P1 L10 cut submitted bytes **1,437,696,000 →
  729,907,200** and the clean layer **377.10 → 342.00 ms**, but full 8192 PP was
  **20.967 → 21.030 s** (no gain). P1 L27 cut bytes **3.108 → 2.046 GB** and the
  layer **1492.07 → 1460.71 ms (−2.1%)**, while the full request A/B/B/A was
  **33.451/33.438/35.369/33.418 s** (no reproducible gain). P2's 25 eligible
  components offered only **0.67 ms mapped / 0.91 ms P2P** of a **~42 ms**
  target window. P3's split projection was **87.68 µs local vs 92.16–113.16 µs**
  split. P5's +32 path reached **1572.83 → 621.17 ms TTFT** but changed or
  truncated outputs.
- **Why:** saving bytes or launches did not proportionally reduce exposed
  critical-path work, and helper/transport costs were paid inside the same
  window. A subsecond append that changes the answer is not a task win.
- **Revisit:** only with a mechanism that reduces exposed layer work or preserves
  complete task outcomes; do not extend the same width/transport grids.
- **Evidence:** [parallel-loop completion](2026-12-03-parallel-loop-gfx906.md).
- **Tags:** weight retention, helper EP, selective TP, short append, no-go.

### H-loop-prefill-arena — promising byte ledger, not yet a device result

- **Verdict:** inconclusive; source prototype only.
- **Conditions:** Loop T2, B3, four gfx906, default-off
  `STRATA_LOOP_PREFILL_ARENA=512`; CPU API/lifecycle checks only.
- **Result:** the prototype lends a 512-row tail from the 4096-row main prefill
  arena. Its accounting estimates **5.501 GiB** of usable expert-space gain before
  rounding, moving payload capacity toward **~62.14%**; a 4096 suffix would need
  a **5.689 GiB** temporary refill. No HIP build, device execution, speed claim or
  production qualification was recorded.
- **Why:** the benefit depends on residency and CPU/GPU arithmetic mix, so the
  arithmetic ledger is not a performance result.
- **Revisit:** build and run the documented HIP harness; qualify refill cost,
  routing hit rate, numerical parity and same-policy state before any deployment.
- **Evidence:** [LOOP phase arena](2026-12-03-loop-phase-arena.md).
- **Tags:** prefill arena, expert residency, prototype, unverified.


### H-ud-full-expert-phase — original UD full-cache execution is feasible in a bounded lab

- **Verdict:** correctness/physical proof only; no production or performance qualification.
- **Conditions:** original UD-Q3_K_XL + BF16 HC194 + slider v3.1 T2, four16GiB gfx906,
  I10-based lab controller, split13/25/37, KVresident20480, logical393216.
- **Result:**24576 original experts/52.319GiB physically resident at quiescent
  boundaries; short and6144-row PP4, actual PP4096 STOP, postcancel replay,
  append32 and equal-prefix remount passed. Source payload and active state
  were audited; all observed native callback routes hit, no VRAM eviction.
- **Limit:** owner1 free about37MiB, not sustained256K/AgentOps/full production
  admission. Serial diagnostic refill/readback still adds seconds.
- **Why:** request-bounded borrowed main/LoopRows storage can share the expert
  tail when every host consumer drains before GPU fencing, park, refill and
  map publication. Old global scratch admission is not proof of actual fit.
- **Next:** isolate four-owner parallel refill, then hot readback cost; private
  GGUF source buffers are required because blob_stable storage can be recycled.
  Dense-scratch-only cuts cannot eliminate short refill under current bindings.
- **Evidence:** [UD LoopFast](2026-12-03-ud-loopfast-t2.md).
- **Tags:** UD, Loop T2, physical residency, phase storage, bounded proof.

## Prefill, context and memory

### H-prefill-v7-agentops — phase-adaptive prefill cut the AgentOps wall

- **Verdict:** accepted, deployed.
- **Conditions:** Inkling-2-Mini Q4_0, TP2 target on GPU0/1, DFlash2 backbone and
  context on GPU2, split draft head on GPU2/3; sampled AgentOps, nine turns.
- **Result:** **E2E** V7-R4 `023f973c` cut AgentOps PP **26.71 → 16.56 s
  (−38.0%)**, total wall **44.96 → 34.75 s (−22.7%)**, with **8/8 `serve6` and
  9/9 `agent5` output SHAs identical**. Cold 19K PP fell **43.3%**;
  `append2k` −30.3%, `detour` −26.9%, `restore` −30.3%, 64K long −36.0%.
- **Why:** the gain came from phase-aware staging and scheduling, not a single
  faster kernel. Exact output SHAs rule out a policy change in this window.
- **Revisit:** reprofile after the next scheduler change; do not transplant the
  percentage to a different model, quantization or placement.
- **Evidence:** [Prefill V7](2026-11-26-prefill-v7-phase-adaptive-agentops-gfx906.md).
- **Tags:** prefill, AgentOps, phase-adaptive, production.

### H-prefill-qsa-v8 — native QSA prefill scales with context; page-major/CPU path did not

- **Verdict:** partial; native path accepted, page-major/CPU mechanism not.
- **Conditions:** Qwen3.8 B3 V8, four gfx906, native cold 128K/384K; 26 fresh
  retained outputs and cold signatures.
- **Result:** **E2E** native cold **128K −5.767%**, **384K −18.811%**; short
  controls and decode neutral. **26/26** retained outputs and all cold signatures
  exact. No page-major or CPU-assisted speedup is claimed. Qualified ELF
  `48362526…d98` was deployed.
- **Why:** the native QSA path benefits from longer context; the alternative
  staging adds host/transfer work that did not produce an end-to-end win.
- **Revisit:** a different offload/overlap mechanism, not another variant of the
  same page-major staging.
- **Evidence:** [QSA V8](2026-11-29-qwen38-cpu-assisted-page-major-qsa-prefill-v8-gfx906.md).
- **Tags:** QSA, prefill, long context, no page-major win.

### H-context-384k — 384K is deployed, with a narrow quality claim

- **Verdict:** partial; deployment and retention verified, broad quality not.
- **Conditions:** unchanged V7 ELF, 393216 / YaRN 1.5, OpenCode client; synthetic
  functional check plus one real compaction trajectory.
- **Result:** **E2E** production advertised 393216; health, auth/401 and live SHA
  passed. The client retained the ledger facts through a completed remote summary
  and reduced input from **263232 to 1158** tokens. The initial reply contained
  only the stop code, not the other two identifiers recovered after compaction.
- **Why:** surviving one compaction trajectory proves the path is reachable, not
  that every long-context task retains the right facts.
- **Revisit:** independent long-context tasks, repeated time-to-correct results
  and a separate YaRN quality/performance study.
- **Evidence:** [384K context](2026-11-29-qwen38-384k-agent-context-gfx906.md).
- **Tags:** YaRN, context, compaction, partial qualification.

### H-ram-ple-mmap — PLE `mmap` buys memory headroom, not speed

- **Verdict:** accepted for the warm memory trade; speed neutral.
- **Conditions:** Qwen3.8 B3 V8, four gfx906, PLE `ram` vs `mmap` vs `ram` on the
  same V8; 64K PP, 384 output IDs, no global page-cache drop.
- **Result:** **E2E** PSS **100.575 / 74.993 / 100.532 GiB**, Locked
  **99.547 / 72.724 / 99.547 GiB**, minimum MemAvailable
  **12.311 / 39.142 / 12.329 GiB**; 64K PP **36.499 / 36.509 / 36.502 s**; all
  384 IDs and counters matched. The change releases PLE pinning; it is not a leak
  fix. Tokenizer work separately reduced Pss_Anon **145128 → 116056 KiB** in five
  pairs. PLE `ram` was retained after this A/B.
- **Why:** `mmap` trades page-cache pressure for the same compute path. The warm
  measurement does not establish cold behavior.
- **Revisit:** long mixed `adapt4`, parked restore and cold-page behavior without
  drop-caches; otherwise do not switch on the memory number alone.
- **Evidence:** [RAM goal](2026-12-01-qwen38-ram-gfx906.md).
- **Tags:** PLE, mmap, PSS, Locked, tokenizer, memory headroom.

## Speculative decode and Inkling

### H-spec-dflash2 — row-shared verification is exact; context lifecycle is the next boundary

- **Verdict:** accepted for the deployed row-shared/native-DFlash2 path.
- **Conditions:** Inkling-2-Mini Q4_0, four gfx906, DFlash2 Q8_0 + lookup,
  width-invariant row-shared verifier; V4 `9ad07d5e` + `56d2bdb6`, then V5-R3
  `563779dd`.
- **Result:** **E2E** V5-R3 vs pre-V5 in the same window: AgentOps TG **−8.0%**
  warm, **−11.9%** cold, **−14.8%** on `tool1`; cold PP **−2.3%**; all eight
  `serve5` phase token SHAs and all nine `agent5` text SHAs identical.
- **Why:** sharing one verifier read and keeping the committed row policy exact
  removed repeated work without changing outputs. Per-window parity is necessary
  but not sufficient for live policy changes.
- **Revisit:** a live W1-equivalent verifier, repair/commit/rollback and
  acceptance cadence still need their own gates; do not infer them from frozen
  window parity.
- **Evidence:** [Spec V4](2026-11-26-specv4-row-shared-dflash2-gfx906.md),
  [Spec V5](2026-11-26-specv5-dflash2-context-verifier-gfx906.md).
- **Tags:** DFlash2, verifier, row-shared, exactness.

### H-spec-serial-df2 — serial DFlash2 did not beat production MTP

- **Verdict:** rejected for the tested Qwen serial path.
- **Conditions:** Qwen3.8 B3, same production model and proposal policy, serial
  DFlash2 vs production MTP `pw2`; not a W1-equivalent verifier study.
- **Result:** **E2E** serial DF2 was **25–45% slower** than production MTP `pw2`;
  changes that were no-ops by default did not justify a release.
- **Why:** the serial drafter/verifier cost exceeded the value of its accepted
  tokens at the measured widths. A smaller drafter or a cheaper verifier is a
  different mechanism.
- **Revisit:** only a serial path whose proposal cost is below the measured
  acceptance value, with a same-policy target verifier.
- **Evidence:** [Qwen DFlash2 V2](2026-11-27-qwen38-dflash2-wide-verifier-v2-gfx906.md),
  [cross-architecture record](2026-11-27-qwen38-dflash2-cross-architecture-gfx906.md).
- **Tags:** Qwen, DFlash2, MTP, no-go.

### H-inkling-tp2 — TP2 is the qualified Inkling topology

- **Verdict:** accepted, deployed.
- **Conditions:** Inkling-2-Mini UD-Q4_K_M, two MI50 (`gfx906`), 32 GiB HBM2,
  same prompts and greedy settings; production `737a6fab`.
- **Result:** **E2E** T1 decode **34.77 → 60.91 tok/s (+75.2%)**; DSpark 3
  **53.99 → 104.68 tok/s (+93.9%)**; 4K prefill **282.5 → 427.7 tok/s
  (+51.4%)**; **3072/3072** expert VRAM hits, **0.0 ms/token** CPU spill; 0 ID
  differences in the measured rows.
- **Why:** splitting the target across two cards lets the whole expert working set
  stay resident and removes CPU spill. The result is a topology change, not a
  kernel-only claim.
- **Revisit:** four-card TP4 is a separate goal with its own numerical barrier;
  do not extrapolate this percentage to TP4.
- **Evidence:** [Inkling TP2](2026-11-23-inkling2-tp2-gfx906.md).
- **Tags:** Inkling, TP2, expert residency, production.

### H-inkling-tp4 — TP4 remained behind a numerical barrier

- **Verdict:** unmet for production; lab measurements only.
- **Conditions:** Inkling-2-Mini on four gfx906; TP4 collective and kernel
  experiments, with the TP2 production path as control.
- **Result:** the lab measured TP4 components, but the numerical/qualification
  barrier was not passed; production stayed TP2. The record explicitly does not
  claim TP4 E2E, TTFT or a production-proven rank-failure path.
- **Why:** a faster collective or a lower component time does not establish
  equivalent target arithmetic or a safe production topology.
- **Revisit:** only with a complete numerical contract, TP2 control and failure
  qualification; do not treat lab TP4 data as a deployment result.
- **Evidence:** [Inkling TP4](2026-11-24-inkling2-tp4-gfx906.md).
- **Tags:** Inkling, TP4, numerical barrier, no deployment.

### H-inkling-loop — loop architecture raises TG; the full wall gain is smaller

- **Verdict:** accepted for the deployed loop releases; do not read the TG
  percentage as a full-prompt gain.
- **Conditions:** Inkling-2-Mini Q4_0, Q8 KV, TP2, DSpark3 + lookup; same weights
  and policy; production `f4422227` → `385e7530`.
- **Result:** **E2E** TG **+6.70%** at 2K/64, **+12.52%** at 19K code/64,
  **+31.14%** at 64K/256, all compared IDs matching. The full 64K prompt+decode
  wall moved **84.381–84.408 → 82.904–82.934 s**, only **−1.75%**, because
  prefill still dominates that workload.
- **Why:** the loop change reduces repeated decode work; it does not remove
  prompt processing. Mixing the TG percentage with the full wall overstates the
  user-visible gain.
- **Revisit:** long-prompt workloads need a separate prefill result; short
  requests may not use the helper path at all.
- **Evidence:** [Inkling loop implementation](2026-11-25-inkling-loop-implementation.md).
- **Tags:** Inkling, loop, TG, full-wall caution.

### H-inkling-phase-transition — migration cost must be paid before a phase switch

- **Verdict:** partial; the mechanism is measured, the production switch is not
  justified by the current record.
- **Conditions:** four gfx906, Inkling loop architecture, 19K/64K/256K state;
  paired full-plane migration vs serial; 48/48 exact.
- **Result:** paired migration **25.20 / 71.44 / 266.23 ms** vs serial
  **43.15 / 121.78 / 453.06 ms** at 19K/64K/256K. Last-2048-rows only was
  **7.81–7.88 ms**, conditional on correctly preseeded history. At the measured
  19K T1 penalty, a full transition needs about **56–59** later output advances
  to pay off.
- **Why:** a cheaper migration is not free; the switch also has to preserve
  canonical state and beat staying staged on the real task.
- **Revisit:** measure true transition + continue vs stay staged vs the deployed
  release, including a long append and a divergent restore.
- **Evidence:** [Inkling phase-adaptive](2026-11-25-inkling-phase-adaptive-gfx906.md).
- **Tags:** Inkling, phase switch, migration, state.

## Quantization and arithmetic

### H-quant-q5-defect — Q5 had a real source/GPU defect; the fix was not deployed

- **Verdict:** accepted defect, corrected candidate not released.
- **Conditions:** Q5_0 on gfx906, same-input expert invocations, 635 fixed
  prefixes; Q2_K_XL + IQ4_NL production as the restored baseline.
- **Result:** **MICRO** the original implementation failed the numerical audit;
  the corrected candidate passed all **27** numerical invocations and removed the
  same-input expert error. Q3 full-vocabulary logits changed over **635** fixed
  prefixes. Production restored the original `d398fe48…` binary; the candidate
  was not deployed.
- **Why:** a correct operator is necessary but not sufficient for a release; the
  quality delta and the full workload still needed their own gates.
- **Revisit:** a Q5 release only with a task-quality series, matched 64K/512
  performance and broader format coverage.
- **Evidence:** [Q5 audit](2026-11-14-q5-numerical-audit.md).
- **Tags:** Q5, numerical audit, defect, not deployed.

### H-quant-q3-comparison — IQ3 was faster but not universally stable

- **Verdict:** partial; comparison accepted, stability claim rejected.
- **Conditions:** UD-Q2_K_XL, UD-Q3_K_XL and UD-IQ3_XXS + IQ4_NL, same saved 65536
  prompt / 512 outputs / seed / four GPUs / FP16 / MTP; caches off.
- **Result:** **E2E** Q3_K_XL about **1156 PP / 57.3 TG**; IQ3_XXS about
  **1253 PP / 66.2 TG**; each quant's two successful runs were output-identical.
  IQ3's short 128-token smoke hit verify-window #267 while both full 64K runs
  passed. The Q2 variation remained unexplained.
- **Why:** one short failure and a format-specific prefill gap mean the faster
  IQ3 series cannot be called universally stable.
- **Revisit:** a wider stability series and a separate quality study before
  choosing IQ3 for production.
- **Evidence:** [Q3 comparison](2026-11-14-unsloth-q3-k-xl.md).
- **Tags:** IQ3, Q3, quantization, stability, partial.

### H-q4_0-decode-once — decode-once restored Q4_0 bandwidth without changing sums

- **Verdict:** accepted, deployed.
- **Conditions:** B3 Q4_0 + BF16 HC, four gfx906, same HTTP harness, 4×3000
  tokens; static greedy and production `adapt4` sampled.
- **Result:** **E2E** static window **25.23 → 23.2 ms**, TG **60.3 → 65.8 tok/s
  (+9%); `adapt4` window **26.60 → 23.83 ms**, TG **52.2 → 59.7 tok/s** (+14%);
  texts identical 4/4; **26/26** fixtures token-identical. Production
  `2445f174`.
- **Why:** legacy 32-element decode kernels were latency-bound at one row per
  wavefront and re-decoded expert weights per token; more rows per wavefront and
  decode-once recovered bandwidth with bitwise sums.
- **Revisit:** the remaining small-matrix latency floor needs a different kernel
  shape; do not repeat weight-alignment changes.
- **Evidence:** [Q4_0 TG](2026-11-18-q4-0-tg-gfx906.md).
- **Tags:** Q4_0, decode-once, Q6_K head, bitwise, production.

## Kernel and architecture boundaries

### H-hc-one-kernel — fusing the HC read helped only when the grid stayed resident

- **Verdict:** accepted, deployed.
- **Conditions:** B3 Q4_0 + BF16 HC on gfx906; fused norm + down + up with
  in-kernel dependencies; static greedy and `adapt4`.
- **Result:** **E2E** HC read **51.2 → 39.6 µs** cold T1; static window **−2.3%**
  (22.79 → 22.27 ms), `adapt4` **−5.7%** (23.98 → 22.62 ms); **26/26**
  token-identical. Fusing the norm alone saved only ~1 µs; the gain came from
  one grid and occupancy.
- **Why:** kernel boundaries and occupancy, not the norm arithmetic, were the
  limiter. The fused grid only wins while it fits the SIMD/wave budget.
- **Revisit:** a different tiling or register budget; do not generalize the
  fusion to grids that spill occupancy.
- **Evidence:** [HC one kernel](2026-11-18-hc-one-kernel-gfx906.md).
- **Tags:** HC, fusion, occupancy, bitwise.

### H-head-split — the Q6_K head and pick were latency-bound, not bandwidth-bound

- **Verdict:** accepted, deployed.
- **Conditions:** B3 Q4_0, gfx906, Q6_K head 248320×2560, greedy and sampled;
  same texts and row masks.
- **Result:** **MICRO/E2E** head **1.079 → 0.911 ms** T1 and **1.451 → 1.279 ms**
  T2; pick + nonfinite guard **91.7 → 12.6 µs**; window **−1.5%** static /
  **−2.1%** `adapt4`; **26/26** token-identical. Deployed.
- **Why:** a byte-wise saturating subtract that never saturated and paired u16
  loads dominated; fewer instructions won without changing the result.
- **Revisit:** only a different head layout or a wider multi-column path; the
  single-column latency floor is already exposed.
- **Evidence:** [Head split](2026-11-19-head-split-gfx906.md).
- **Tags:** Q6_K, head, sampler, latency, production.

### H-layer-chain — small router/QSA kernels were worth more than their kernel time

- **Verdict:** accepted, deployed.
- **Conditions:** B3 Q4_0, gfx906, serial router → bell → plan path; T1/T2 and
  static/`adapt4`.
- **Result:** **E2E** router chain **31.7/27.0 → 24.0 µs** T1; QSA wide top-k
  **70.7/61.1/64.6 → 20.2/27.1/36.9 µs** at 4K/11K/20K; window **−4.2%**;
  **26/26** token-identical. Deployed.
- **Why:** the small single-block kernels cost more in the serial window than
  their isolated time suggests; shortening the chain removed exposed waits.
- **Revisit:** a different chain decomposition; do not add isolated kernel wins
  that leave the serial dependency intact.
- **Evidence:** [Layer chain](2026-11-19-layer-chain-gfx906.md).
- **Tags:** router, QSA, layer chain, production.

### H-tp-decode — tensor parallelism lost on this decode shape

- **Verdict:** rejected for the tested decode topology.
- **Conditions:** B3 Q4_0, four gfx906, one window over multiple cards; TP4
  projection and a direct TP2 port with current kernels.
- **Result:** **MICRO/E2E** TP4 projection **−11..+2%**; direct TP2 was slower per
  layer (split HC GEMVs, generic expert kernel, replicated floors, six hops).
  User stopped TP work on 2026-11-19; no TP integration.
- **Why:** the split added communication and lost the resident-expert/kernel
  shape that makes the current single-card layer fast.
- **Revisit:** only a different collective/overlap contract or a layer where the
  split removes a measured exposed wait; do not port the same TP2 kernel set.
- **Evidence:** [TP decode](2026-11-19-tp-decode-gfx906.md).
- **Tags:** TP2, TP4, no-go, decode.

### H-decode-hedge — static gains can disappear under production sampling

- **Verdict:** rejected for production `adapt4`; static result accepted.
- **Conditions:** B3 Q4_0, gfx906, hedge/branch-draft variant; static sampled with
  fixed seed and production `adapt4`.
- **Result:** **E2E** static **+2.7–4.0%** with bitwise sampled text; `adapt4`
  showed a −1.5..−2.9% window but 2–4% fewer tokens per window, leaving tok/s
  within noise of both baselines. Not deployed.
- **Why:** production sampling changes the accepted trajectory and the number of
  tokens per window; a fixed-seed static win is not a production win.
- **Revisit:** only a policy change that preserves the production acceptance
  distribution or a different hedge mechanism.
- **Evidence:** [Decode architecture](2026-11-19-decode-arch-gfx906.md).
- **Tags:** hedge, sampling, static vs adapt4, no-go.

### H-prefill-pipe — pipeline depth 3000 was the measured prefill operating point

- **Verdict:** accepted, deployed.
- **Conditions:** B3 Q4_0, gfx906, `--prefill-pipe` values 1000/2000/3000/5000/8000;
  matched reads and appends.
- **Result:** **E2E** `3000` cut 4–16K reads **10–17%**, 60K appends **15–22%**
  and 32K about **4%**; other values were worse, and 8000 did not split at
  4K/16K. Deployed in production. The per-request HTTP tuning knob did not reach
  the engine.
- **Why:** the pipeline depth balances overlap against staging cost at this
  model/placement; it is not a universal constant.
- **Revisit:** a new placement or prefill kernel needs a fresh sweep; do not
  copy 3000 blindly.
- **Evidence:** [Prefill/decode vectors](2026-11-19-pp-tg-vectors-gfx906.md).
- **Tags:** prefill, pipeline, configuration, production.

## Serving, memory and measurement

### H-serving-agentops-cache — hot-session cache helped the client; distributed head did not ship

- **Verdict:** partial; cache accepted, distributed head/decode-tail rejected.
- **Conditions:** Qwen3.8 B3, four gfx906, same eight-turn wire trajectories;
  production cache settings; learned profile.
- **Result:** **E2E** cache release `705ddab9` deployed. Whole client trajectory
  **26.732 → 26.302 s** (greedy) and **24.924 → 24.254 s** (sampled); hot TTFT
  sum **6.233 → 5.438 s** and **5.925 → 5.275 s**; decode and MTP counts
  unchanged. Distributed head and both decode-tail experiments stayed out of
  production.
- **Why:** the cache reduced repeated prompt work; the head/tail changes did not
  produce a repeatable whole-task gain.
- **Revisit:** a different cache ownership or a task-level head change; do not
  re-run the same distributed head without a new critical-path argument.
- **Evidence:** [AgentOps hot session](2026-11-28-qwen38-agentops-hot-session-distributed-head-v5-gfx906.md).
- **Tags:** AgentOps, cache, distributed head, partial.

### H-measurement-noise — small deltas need paired, same-policy controls

- **Verdict:** accepted as a measurement rule.
- **Conditions:** multiple gfx906 campaigns with static and `adapt4` sampling;
  same model/placement but different runs.
- **Result:** engine switches in the four-GPU tuning round were within **±5%** or
  slower; static run-to-run spread was about **±0.5%**, while `adapt4` spread was
  several percent. Several component wins of 0.2–0.3 ms did not survive the
  window spread. A/A and order reversal exposed the difference.
- **Why:** first-run tails, placement, host scheduling and sampling policy can
  exceed a small candidate gain. A single arm or a component timer is not enough.
- **Revisit:** every performance claim needs same-day paired controls, the same
  outputs, and an explicit statement of what was not measured.
- **Evidence:** [Four-GPU tuning](2026-11-13-strata-four-gpu-perf.md),
  [layer bandwidth](2026-11-19-layer-bw-gfx906.md).
- **Tags:** measurement, A/A, noise, methodology.

### H-four-gpu-clocks — 1500 MHz/1000 mV was not a safe operating point

- **Verdict:** rejected for production; settled clocks are the baseline.
- **Conditions:** four MI50 `gfx906` on `benchmark host`, paired PP/TG runs; 1500 MHz /
  1000 mV trial after 1400/1000 and 1350/1000 observations.
- **Result:** **E2E** 1500/1000 gave PP 1202–1265 and TG up to 66, but on the
  eighth run card `0b` failed with ECC, all four cards disappeared from the bus,
  the amdgpu driver failed during recovery and the host hung. The settled
  operating point became **1300 MHz / 925 mV**, written at boot; engine switches
  at that point were within noise.
- **Why:** a short performance win is not a stable operating point; the failure
  was host-wide, not a single benchmark outlier.
- **Revisit:** only with a hardware-level safety case and a recovery plan;
  otherwise do not reopen clock tuning for a few percent.
- **Evidence:** [Four-GPU performance](2026-11-13-strata-four-gpu-perf.md),
  [undervolt goal](2026-11-13-gfx906-undervolt-baseline.md).
- **Tags:** clocks, undervolt, ECC, host stability.

## Historical media (outside current inference scope)

### H-media-pipelines — the media stack is reproducible but not an inference baseline

- **Verdict:** accepted as historical media results; outside the current
  text-inference scope.
- **Conditions:** two MI50 / ComfyUI for Qwen-Image; 2×gfx906 for MiniMax H3.
- **Result:** **E2E** H3 found 832×480×56 as a sweet spot and a two-pass
  992×576 path without seams; Qwen-Image ran an INT8 ConvRot ComfyUI stack and
  produced 1024×1024 images. These are separate pipelines with their own model
  weights, not evidence for the current B3/Inkling serving path.
- **Why:** the media work shares hardware but not the text engine, quantization
  or task metrics.
- **Revisit:** only for a media-specific goal; do not cite these numbers as
  text-inference performance.
- **Evidence:** [H3 video](2026-09-21-improve-h3-video-quality.md),
  [Qwen-Image](2026-09-24-qwen-image-2.1-mi50.md),
  [Turbo r128](2026-09-25-qwen-turbo-r128-ab.md).
- **Tags:** media, ComfyUI, historical, out of scope.


## 2026-12-05 — Stock T1 v4/PW2 exact host role-view admission

- **Problem:** ordinary T1 discarded the existing immutable native CPU role views;
  CPU misses repeatedly assembled complete blobs. Ordinary PW2 was separately
  disabled by the narrow originalT1 opt-in guard.
- **Change:** preserve the serial guard and admit captured last-owner PW2/spec6/W2
  under the same static native/source/topology/full-target guards. DefaultOFF;
  no device kernel/library/precision/weight/reserve change.
- **Measured:** matched default-PW2 heldout344.061582→263.500614s tests-pass
  (−23.414694%), same10119completion tokens/19turns/23tools/final sources.
  Single fresh pair; no confidence interval. C04cap512control85.075nativeTG,
  actual append97cap12882.062TG; external tracing overhead excluded from these.
- **Qualification:** same-policy46requests/176owner observations, committed4owners,
 135forced rollback witnesses/arm, STOP/reset/live remount/boundaries/256K PASS.
  Instrumented state timing is not speed evidence. Raw physical differences,
  strict HTTP hits/lookups comparatorFAIL and outer observer assertion retained.
- **Quality scope:** unchanged13+12heldout goldens pass in both arms; identical
  stock logit-bias semantic defects remain. Routing original suite2/3, runconfig
  turn_limit12, no post-edit tests-pass. No all-task-perfect/T2-productivity claim.
- **Next:** canonical main build and authenticated firstT1cutover, then measured
  HC/newT1placement/knownPP4/sustained medium-long decode. Pipe768 changed
  trajectories and increased heldout tests-pass8.64%; retain as donor.
- **Evidence:** goal journal and bench/results/2026-12-05-gfx906-ud-stock-t1;
  state archive0269bafe, feedbacka32ac358, profile8407eefb, routing1d5f9881.


### 2026-12-05 — Stock UD3.1 T1 R1 selected; continue R&D

- **Production:** main/runtime9b506394, ELF404b3d41;48layers/4owners, PW2/spec6/MTPW2,
  role views1, defaultCPU, ownedPP4096/pipe0/static15944slots and original reserves.
- **Build:** exact published5244-file tree and ELF; all9I15 libraries byte-identical.
  Initial inventory observer4vs9 FAIL preserved; independently reviewed v2 PASS.
- **Selected proof:** deploy0, actual native/Python identity/authHTTP/aliases/401,
  sampled19tokens and reasoning-budget content/count-policy smoke PASS. NoT2snapshot import.
- **Identity:** qualificationb54a35d8/configb6bc36d5/compose3ca29cf1/deployed2292131d.
- **Limits:** PP~1194, clean greedy C04cap51285.08TG; same-policy heldout−23.41%
  with identical application history. Stock model defects/routing2of3 remain;
  no all-task-perfect/T2-productivity/sustained256Kdecode claim.
- **Next:** versioned T1recovery leases; HCshort and T1placement ABBA, KNOWN_PP4,
  sustained medium/long output and next critical-path hypothesis. Goal remains active.
- **Rollback:** explicit preserved I15T2 compose; automatic experimental recovery
  now targets qualified T1 R1. Complete operational proof in A/t1-pw2-release-preparation-v1.


## 2026-12-08 — Qwen4-35B-A3B artifact and host PLE

- **Verdict:** partial, no GPU inference or deployment.
- **Evidence:** [bring-up record](2026-12-08-qwen4-35b-a3b-gfx906.md): 912 tensors, 284 fused row views, exact 64-row/8192-value PLE oracle, verified manifest.
- **Next:** geometry-selectable gfx906 build, native mixed K-quant prefill, embedded MTP and vision, lifecycle and 350000 INT8 qualification. Keep current runtime admission and cleanup intact.

## 2026-12-08: Qwen4-35B-A3B initial PP4 baseline

- LIVE: native gfx906 PP4, 10240 experts resident, 350000 INT8 KV capacity, embedded Q5_K MTP and F16 CPU vision.
- Measured cold PP8446 1156.4 tok/s; TG128 70.0 tok/s, MTP 78/147 accepted. Single synthetic HTTP smoke, not a production workload median.
- Fixed native MTP pack dispatch, qwen4 tokenizer admission and glibc ABI; Flash-Next stopped, old Engram archived and removed from NVMe.
- Next: numerical parity, full-context and lifecycle gates, profile matched PP4 then TP2/PP2 and phase-adaptive execution.
- Evidence: [Qwen4 bring-up](2026-12-08-qwen4-35b-a3b-gfx906.md).

## 2026-12-08: Qwen4 PP4 profile and opt-in QSA prompt kernel

- Matched cold PP32K 1913.2 -> 2000.5, PP64K 2169.2 -> 2293.5 tok/s. 16K 1704.5 -> 1727.9, repeat 1701.2 -> 1770.4.
- 468/468 gfx906 QSA bitwise parity, five paired raw token ID sequences and MTP counters equal. QSA phase sum ~30% lower.
- Combined MMQ/ring/handoff screen not consistently beneficial; do not promote. QSA remains opt-in, prior production restored.
- Evidence: [QSA A/B](../../bench/results/2026-12-08-qwen4-pp-pattn-gfx906/README.md).

## 2026-12-09 — Qwen4 Prefill Frontier R1 qualified and deployed

- **Verdict:** R1 is the qualified production/research baseline. The 4000+ PP
  direction remains active; it has not been demonstrated.
- **Identity:** runtime source `20f1deab2a8a4a180417363cc766913a901f1d10`, ELF SHA256
  `5884471adc7c97cd26f26bbf8cde046ffcb5ad921cd4d569b21f1783d81523ce`.
- **Matched native:** same executable and startup pipe512, controls omitted vs
  enabled: 32K 1953.83 → 2326.91 PP (+19.10%); 64K 2214.78 → 2628.44 (+18.68%).
  The 104 clean requests, 111 lifecycle requests and 36 comparable MTP observer
  cases pass their scoped parity/readback gates. Observer timings are excluded.
- **Actual service:** the isolated prior-policy-to-R1 HTTP comparison combines
  executable and implicit0→explicit512 policy changes. Its 32K/64K PP gains are
  +24.71%/+18.58% on identical rendered public-corpus inputs. Actual production
  then passes eight HTTP requests and one image request against isolated R1;
  live PP medians are 2279.4/2628.1. The real 1024-token decode guard completes
  at reported 69.5 t/s; output/usage and draft counters match.
- **Limits retained:** four owners, all 10240 experts resident, INT8 KV and
  configured capacity 350000. The longest tested cold input is **349000**, with
  128 generated tokens; this is not a 350000-token cold-input claim. The service
  suite observes zero streamed expert blobs or prefix reuse. The prior
  qualified Qwen4 baseline remains retained for explicit recovery.
- **Next:** independent GU/down tiles, resident launch grouping, dense
  projections, owner balance and prefill-only MTP scheduling. Re-profile the
  qualified binary before choosing the next implementation; retain decode and
  lifecycle gates. Live AgentOps time-to-correct-result remains a separate goal.
- **Evidence:** [public journal](2026-12-08-qwen4-prefill-frontier-public.md),
  [native receipt](../../bench/results/2026-12-08-qwen4-prefill-frontier/public-r1/README.md),
  [HTTP/vision and production](../../bench/results/2026-12-08-qwen4-prefill-frontier/public-r1/HTTP_VISION.md).

## 2026-12-09 — Qwen4 R2 native checkpoint; production qualification open

- Combined resident bucket, prefill-only MTP hidden batching and wider QSA
  scratch admission pass actual dispatch, 110 state/lifecycle requests, eight
  full hidden captures and 90 observer-free native timing requests.
- Matched R1 to candidate medians: 32K 2328.76 to 2479.61 PP (+6.48%);
  64K 2627.42 to 2787.09 PP (+6.08%). Two append cases improve about 3%.
  The first 256-token cold request is about 2% slower, largely also present in
  the new ELF OFF control. Two samples per variant are a screen, not a sustained
  decode or live AgentOps qualification.
- Runtime source `5c23dd4cd0268a639a48a4f81e25bed8bd0d91da`, ELF
  `64aa6dddcf11132beb965f6a5a9f67aab1e29f0f68fc705c7c1d5dd7cba77710`.
  All three new options remain default-off. R1 remains selected production.
- Next gates: full canonical GDN state, live AgentOps/replay, sustained decode,
  long context and canonical public source-to-ELF binding. Next hypotheses:
  exact HC mixed-input kernels, QSA lane shape, guarded grouped MoE and updated
  owner balance. The 4000+ PP direction remains unproven and active.
- Evidence: [R2 journal](2026-12-08-qwen4-prefill-frontier-public.md),
  [numeric screen](../../bench/qwen4_frontier/receipts/round12-native-screen.json).


## 2026-12-09 — Qwen4 R13–R15 exact component frontier

- Public runtime `b0af266c2c57eb0e437160dfd5ec2ea390767917` rebuilds to the
  exact R12 ELF `64aa6ddd…`; identities remain explicit. Production is R1.
- Weights-only HPA reduces complete HC-down time by 6.6% at T2560 and
  9.5–9.9% at T4096 on four actual-input cases. Only metadata is persistent;
  no full FP16 weight copy was measured. Runtime integration is next. Dynamic
  W/X conversion loses on complete-chain time.
- Wave8 is exact but costs 9.95% more MoE chain time. QSA D2/D1 are exact but
  cost 4.2–4.5% / 14.4–14.6% more score+value time. Reject these variants;
  retain D4. No occupancy/stall claim.
- HC small/tail shapes: eight diagnostics and sixteen exact clean pairs pass.
  T2048/T1792 pairs improve about 30–33%. Runtime admission remains opt-in
  work in progress; captured-prefix evidence does not qualify a model run.
- Canonical helper fixes cover decode-STOP summary formatting and raw-MTP
  request-history scope. The fresh four-arm / 80-request matrix passes: 19
  completed logical states per comparison, 19 canonical GDN comparisons and
  17 strict matched-history raw-MTP cases per comparison. Prefill-STOP and
  its following two requests retain explicit raw-history observation scopes.
  R1 recovery passes. Live AgentOps/replay and long/decode release gates remain.
- Evidence: [journal](2026-12-08-qwen4-prefill-frontier-public.md),
  [components](../../bench/qwen4_frontier/receipts/round13c-components.json),
  [HC shapes](../../bench/qwen4_frontier/receipts/round14b-hc-shapes.json),
  [canonical80](../../bench/qwen4_frontier/receipts/round13d-canonical80.json),
  [ELF bridge](../../bench/qwen4_frontier/receipts/public-r2-elf-bridge.json).


## 2026-12-09 — Qwen4 R16 complete-chain negative

- All nineteen actual Q4_K GU/Q5_K down component processes pass full numerical
  and integrity gates. Global expansion is 18.80744 ms and LDS unpacking
  16.64432 ms versus current bucket 13.93904 ms: reject +34.93% / +19.41%
  latency. Keep the current bucket path. No global/LDS+bucket combination or
  persistent upload-once layout was measured.
- First Q4/API attempts failed before candidate inference, at environment and
  normalized-Compose guards; separate fixes retain exact scope and recovery.
  R2 native performance remains unchanged; live/long qualification is active.
- Next architectural probes target actual persistent down layouts and the
  measured critical-path DAG, alongside production-linked HC candidates.
- Evidence: [journal](2026-12-08-qwen4-prefill-frontier-public.md),
  [Q4 full chain](../../bench/qwen4_frontier/receipts/round16b-q4k-components.json).

## 2026-12-09 — Qwen4 R18 native long/decode gate and next components

- Four fresh ABBA processes / sixteen clean native requests pass identical
  output, reuse and draft counters. Cold128K weighted PP is 2637.14 -> 2781.29
  (+5.47%); cold349000 is 2296.04 -> 2395.25 (+4.32%). Every long request
  actually generates512 tokens. TG changes are -0.0021% / +0.0565%.
- Actual AgentOps first/append requests gain3.47% / 3.68% native PP. This is
  not live TTCR. Full residency, INT8/350000 capacity and R1 recovery pass.
  Candidate remains public source `b0af266`, ELF `64aa6ddd…`; production
  qualification remains open pending completed live/replay and HTTP gates.
- New HC native/helper compilation binds the same production code object;
  HPA static38VGPR/24SGPR/3072LDS/private0 is not device occupancy evidence.
- CPU-qualified bench-only Q5 J64 tile and persistent compressed/signed-byte
  Q6 DOWN experiments now have independent controls. No runtime performance
  is claimed. The calibrated MTP DAG motivates a bounded same-owner input
  snapshot with complete state/drain obligations, not a flag-only async change.
- Evidence: [journal](2026-12-08-qwen4-prefill-frontier-public.md),
  [native long receipt](../../bench/qwen4_frontier/receipts/round18-native-long.json).

## 2026-12-09 — Qwen4 R2 qualified and deployed; next frontier active

- **Verdict:** the resident bucket, prefill-only MTP hidden batching and wider
  QSA scratch admission are accepted for the selected R2 profile. Runtime
  source `b0af266c2c57eb0e437160dfd5ec2ea390767917` independently rebuilds to
  ELF `64aa6dddcf11132beb965f6a5a9f67aab1e29f0f68fc705c7c1d5dd7cba77710`.
- **Completed closure:** native dispatch, exact canonical state/STOP, 349000
  cold input with 512 generated tokens, eight live AgentOps tasks, 28 exact
  request replays, isolated HTTP/vision and actual production HTTP/vision.
  The production decode guard actually generates 1024 tokens at 69.4 t/s,
  versus 69.5 in isolated R2. The fixed four-owner, 10240-resident-expert,
  INT8/350000 profile is retained.
- **Matched measurements:** the earlier clean native R1 -> R2 gains remain
  +6.48% at 32K / +6.08% at 64K. Fresh isolated HTTP gains are 6.47%/6.62% at 32K
  and6.46%/6.83% at 64K. Live replay PP improves 3.37%, TG changes -0.091%, and
  exact acceptance remains 7888/15315. Live task total TTCR is 1.13% lower
  against retained R1 D; one of eight observations is 0.59% slower. This is
  not a same-window interleaved TTCR comparison.
- **Actual selection:** production 32K 2357.3/2483.7 and 64K 2796.3/2795.4 PP
  repeat the isolated R2 result. Qualification SHA256
  `d1c590b079ed6889c58f47558d9e6301e094e4bec3e3d060eedab4dfd2e68aa6`.
  Future research recovers R2; R1 remains a retained explicit rollback.
- **Limits and next tests:** preserve the approximately 2% cold256 first-use
  regression and failed API attempts. Do not multiply gains from separate
  windows into a directly measured cumulative claim. The 4000+ direction is
  still open. Test production-linked HC pairs, persistent native Q6 down,
  Q5 tile shapes and bounded MTP overlap against reprofiled R2.
- **Evidence:** [journal](2026-12-08-qwen4-prefill-frontier-public.md),
  [live AgentOps/replay](../../bench/qwen4_frontier/receipts/r2-agentops-c.json),
  [HTTP/vision and production](../../bench/qwen4_frontier/receipts/r2-production.json).

## 2026-12-09 — Qwen4 production HC components and native Q6 decision

- **HC admission:** all sixteen production-linked complete down+inject cases
  pass fullword/input/guard checks and improve both reversed rounds on GPU
  and wall clocks. HPA pair time falls 8.64–11.45%; SMALL 16.42–37.42%.
  This admits both families to native screening, not production. The SMALL
  inputs are retained-capture prefixes; natural runtime chunk dispatch and
  all-owner HPA startup still require their own evidence.
- **Native Q6 decision:** fresh fixed22 passes actual layer32 Q5_K/Q6_K
  fullword/integrity gates. Compressed planes are 0.20% slower per complete
  4096-token chain. Signed bytes reduce chain time 1.62% and separate down
  time 5.20%, but add282 MiB per layer and1007–1008 ms preparation. Defer both
  runtime integrations; the small measured saving does not yet justify the
  full-model residency and startup cost. No model PP gain is added.
- **Evidence correction:** the failed Q6 v2 expected an incorrect library
  `whole` header after twelve successful prefixes. V3 corrects the predicate
  expectation and reruns all22 processes without loosening numerical or
  actual-dispatch gates. Both successful component leases recover the exact
  authenticated, healthy and idle R2 selection with unchanged pins.
- **Next discriminators:** Q5 J64 smaller tiles retain the native weights
  without auxiliary expansion; source451b and six actual component ELFs are
  bound by the R19c build receipt. Static register/LDS metadata is not an
  actual occupancy result. Native HC and current R2 phase/owner measurements
  will decide the next runtime changes.
- **Evidence:** [HC16](../../bench/qwen4_frontier/receipts/hc16-production-components.json),
  [build](../../bench/qwen4_frontier/receipts/round19-native-down-build.json),
  [native Q6](../../bench/qwen4_frontier/receipts/native-q6-components.json),
  [journal](2026-12-08-qwen4-prefill-frontier-public.md).


## 2026-12-09 — Current R2 phases, QSA resources and Q5 tile rejection

- **Current critical path:** four diagnostic requests/two fresh processes
  close exact same-history owner state/raw MTP and actual dispatch. Owner3
  64K wall 23475.089 ms comprises fill 3095.891, service 18596.882,
  callback 1668.059 and the explicitly retained gaps/drain. HC is 3491 ms,
  routed GU+down 3822 ms; GDN input projections 2629, recurrence plus
  normalization 816, output projection 880 ms. These per-owner stream
  intervals include waits; they are not GPU busy measurements or clean PP.
- **Selected QSA resource hypothesis:** actual ELF 64aa has a counted reg33
  top-k with 432 private B/thread and compiler-recorded spills. An exact
  streaming alternative needs actual-input/fullword/attention-chain timing;
  compiled metadata and a control switch do not establish a speedup.
- **Q5 decision:** fixed28 passes all numerical, input, guard, actual-grid
  and closure gates. I64w4/I64w8 increase whole-chain time by 7.434/14.853%
  for Q4_K/Q5_K T2560 and 6.808/13.765% for IQ4_XS/Q5_K T4096. Each loses
  to every control. Reject both runtime integrations. Lower VGPR and
  source-derived LDS come with more selected row CTAs and repeated staging;
  their causal cost shares and actual occupancy remain unmeasured.
- **Scope:** selected source b0af/ELF 64aa/config cf73 and production qualification
  remain unchanged. No PP gain is added. Native HC and MTP scheduling remain
  qualification candidates. The earlier failed phase acquisition is retained
  separately; its corrected wrapper reruns the complete matched matrix.
- **Evidence:** [current phase profile](../../bench/qwen4_frontier/receipts/r2-current-phase-profile.json),
  [selected QSA resources](../../bench/qwen4_frontier/receipts/r2-qsa-static-resources.json),
  [Q5 fixed28](../../bench/qwen4_frontier/receipts/q5down-fixed28.json),
  [source/method](../../bench/qwen4_frontier/GDN_PARALLELISM_RECON.md),
  [journal](2026-12-08-qwen4-prefill-frontier-public.md).


### Qwen4 HC native85 and chunk scheduling follow-up

- **HC SMALL+HPA advances to broader qualification:** matched clean native32K
  +1.3838%,64K +1.1400%, real974 first turn +2.4763%, append1462 +1.1258%.
  All15 processes/85 requests and diagnostic exact state/raw-MTP/dispatch gates
  closed. Preserve added453.503 ms median startup and the first8-token TG outlier;
  cache4 is not production cache0. Full qualification/promotion open, R2 selected.
- **Small-prefix ramp and additional successor credits rejected as next runtime
  changes:** current calibrated DAG has only millisecond-scale conditional
  exposure. Uniform logical2560 remains unmeasured and needs an explicit plan
  identity; allocation-cap2560 would disable the current QSA-wide arena.
- See [the goal checkpoint](2026-12-08-qwen4-prefill-frontier-public.md) and
  [native85 receipt](../../bench/qwen4_frontier/receipts/hc-native85.json).

- **HC canonical40 subsequently passed:** 19 logical/canonical-GDN comparisons,
  all 17 strict matched raw-MTP cases, STOP/reset/follow, park/remount, refused
  SAVE/RESTORE and full owned/recovery closure. The three prefill-STOP raw-history
  observations retain their previous limit. Production-cache0/long/decode/API/
  live qualification remains open; see [canonical40](../../bench/qwen4_frontier/receipts/hc-canonical40.json).



### Qwen4 HC production-cache0 and HTTP qualification checkpoint

- **Long16 accepted:** four fresh R2/BOTH/BOTH/R2 processes, exact outputs and
  production cache0. Weighted PP improves131K +0.7791%,349K +0.3583%, actual
  AgentOps974 +1.9586% and full-reread2432 +1.2802%. Every candidate PP sample
  beats both controls. Actual512-token TG changes stay within0.081%; startup
  adds356.228 ms median. [Receipt](../../bench/qwen4_frontier/receipts/hc-long-cache0.json).
- **HTTP/vision/1024 passed:** eight matched HTTP requests plus one red224 image
  per arm;32K +1.171 to1.359%,64K +0.984 to1.067%,1024 TG69.5 ->69.4.
  All outputs/usage/draft counters exact and authenticated R2 recovery closed.
  [Receipt](../../bench/qwen4_frontier/receipts/hc-http-vision-1024.json).
- **Live reference correction:** preserve the exact previously executed replay
  package separately from newly generated live tool-call IDs. Completed-window
  admission and next-reference round-trip pass28 CPU groups. No new live claim.
- **Selection:** R2 remains qualified/selected. HC live AgentOps is pending;
  QSA streaming selection and combined scheduling remain measurement candidates.


## 2026-12-09 — HC qualification complete and selected baseline

- **Accepted:** SMALL+weights-only HPA, source 6a9/ELF f789/config 24a, with
  PP4/pipe512, unchanged mixed quantization, full 10240 residency and 350K INT8 KV.
  Weighted native gain over R2: +1.384% 32K/+1.140% 64K; long-cache0
  +0.779% 131K/+0.358% 349K. Startup and first-use limitations are retained.
- **AgentOps:** 8/8 live tasks and 28 exact replay requests. TTCR
  602.128540→604.069733 s (+0.322%, slower); replay PP +0.706%, TG +0.048%.
  No live TTCR improvement is claimed; draft 7888/15315 stays exact.
- **Selected service:** HTTP8 + vision + 1024-token decode PASS, exact inputs/outputs/usage/
  draft counters. Cold 32K 2403.2/2521.0 PP, cold 64K 2824.8/2822.2 PP;
  actual 1024-token decode 69.5 t/s. Actual authenticated health and 82 checksum entries
  reclosed; new qualified HC recovery lease materialized.
- **Historical follow-up at this checkpoint:** HC smaller-pipe scheduling, bounded
  MTP overlap and QSA selection; superseded by the final milestone below.
  QSA build control audit is unresolved: original 26 function bodies/descriptors/
  resources match but containing objects differ. No component gain or GPU pass.
- **Evidence:** [AgentOps](../../bench/qwen4_frontier/receipts/hc-agentops.json),
  [selected production](../../bench/qwen4_frontier/receipts/hc-production.json).


## 2026-12-09 — Final combined prefill milestone: source integration

- **Source decision:** HC SMALL+weights-only HPA, asynchronous MTP prefill
  scheduling and cooperative QSA selection coexist in published source
  [`f7b51137a13adf3c8f0203f83111ac3c10702c7b`](https://github.com/0FL01/GCNStrata/commit/f7b51137a13adf3c8f0203f83111ac3c10702c7b).
- **Defaults:** the feature controls remain independent and opt-in; leaving
  them unset keeps the existing generic paths. Source integration does not
  select an installed profile.
- **Scope:** complete combined qualification and stabilize the best qualified
  configuration under the existing release contract, or retain the qualified
  baseline. The former throughput targets are not completion criteria. Further
  kernel and scheduling research is deferred.
- **Evidence boundary:** this entry records source integration, without new
  measurement or production-qualification claims. Installation evidence and
  final production closure are tracked in the private owner journal. Prior
  public measurements retain their original identities and conditions.
- **Source details:** [final milestone](2026-12-08-qwen4-prefill-frontier-public.md#final-combined-milestone--source-integration-and-bounded-scope).


## 2026-12-09 — Qwen4 decode frontier: first adaptive DFlash2 candidate

- Actual frozen28-request native replay: 12993 emitted token IDs/finish/counts
  exactly match selected-final MTP4. Adaptive DFlash2 reaches88.4841 t/s;
  selected-final P0 is70.1151 t/s. FixedT8 regresses to64.4710 t/s.
- Counted windows replace the anchor proxy: baseline5133, adaptive4437.
  Adaptive emission2.9283 tokens/window and verifier28.8477 ms show both
  useful-depth and critical-path contributions. Live TTCR/state/lifecycle
  qualification and promotion are pending; the200 t/s goal is still open.
- Actual original-slot EP2/EP4 probes pass fullword comparison but regress
  complete-chain latency in all16 measured cases. Revise scheduling and
  dense/HC architecture; do not claim the CPU placement model as speedup.
- [Goal](2026-12-09-qwen4-decode-frontier-gfx906.md),
  [source-bound receipt](../../bench/qwen4_decode/receipts/20261209-p0-dflash2.json).


## 2026-12-09 — Qwen4 decode native qualification and parallel-verifier gates

Adaptive DFlash2 source19975338 repeats the actual28-request replay at
88.4471 t/s with all12993 emitted IDs and work exact. Four-owner state,
forced rejection/rollback, STOP/reset, PP64K and349000-token capacity
gates pass. Long-context short decode regresses and is recorded explicitly.
HTTP/live and production promotion remain pending; a startup-only failed
attempt restored the selected f7b5113 release without running tasks.

SDK clean-bridge parity closes; diagnostic kernels are essentially serial.
Corrected captured DMA closes distributed dense arithmetic, but fixedT4
warm gains are small and cold cost is material. Q8 R/LDS actual component
parity passes720 cases/114130944 words; grouped K-quant and persistent EP
window graphs are the next executable paths. MTP1207 adaptive85.3420 t/s,
PW2's weak screen and negative two-pass DFlash2 results remain distinct.
The [goal](2026-12-09-qwen4-decode-frontier-gfx906.md) is open below200 t/s;
the [native receipt](../../bench/qwen4_decode/receipts/20261209-r1-native.json)
records exact identities and evidence hashes. Production was restored.


## 2026-12-09 — Qwen4 actual live DFlash qualification

Source199/c9/config21028 passes8 actual AgentOps tasks and exact-target
frozen28 replay. Actual live pooled TG is90.9666t/s versus70.4134 (+29.19%),
TTCR556.8178s versus685.8234 (−18.81%), with matching trajectories/artifacts.
Frozen replay is88.9103t/s,12993 actual generated tokens. Complete Q4_0,
Q8_0 and BF16 draft-file closure resolves the retained startup failures.
Production v1's host-output ownership error triggers verified f7 rollback;
the UID fix is CPU-tested before a separate promotion retry. The
[goal](2026-12-09-qwen4-decode-frontier-gfx906.md) stays open below200t/s.
[Evidence](../../bench/qwen4_decode/receipts/20261209-dflash199-http.json).


## 2026-12-09 — Adaptive DFlash2 installed as the decode baseline

Promotion v2b passes for source19975338/ELFc9caf606/config21028ee7,
composeabf53644 and owner-planff6592db. Installed frozen 28-request replay is
88.9546t/s on 12993 generated tokens, with exact canonical target work,
usage and finish. Raw A/O mismatch remains visible under the declared
drafter policy. Functional vision and final healthy/loaded/idle readback
pass; all three original drafter files are installed read-only. V1's
ownership failure and exact f7 rollback remain preserved. The new release
is the qualified research baseline, while the
[goal](2026-12-09-qwen4-decode-frontier-gfx906.md) remains open below 200t/s.
The preceding live 90.9666t/s and TTCR result is unchanged, not remeasured
by this installed replay. [Production evidence](../../bench/qwen4_decode/receipts/20261209-dflash199-production.json).

### 2026-12-09 — Qwen4 decode R2 Q8 native checkpoint

Published64fd156 retains target/DFlashspec8 and adds measured T1–T8 Q8 dispatch.
Full frozen native AgentOps:12993 identical IDs/work/finishes,100.970853t/s
versus88.447141t/s selected-source native comparator; PP1512.7628 vs1514.9066.
Actual live and installed production remain the qualified source199 baseline
until new state/performance/live/deployment gates complete. Goal remains open.
Evidence: `bench/qwen4_decode/receipts/20261209-r2-q8-native.json`.

### 2026-12-09 — Qwen4 Q8 native qualification and R2 closure

Source64fd156 passes state/STOP/reject/reuse, PP64K and349000+16 capacity with
exact target work; PP64K3035.3107vs3038.7588t/s. Fresh SDK confirms serial
GPU decode; actual routed7.514ms/T4 window differs from EP component14.578ms,
so no direct component-to-engine speedup is claimed. R2 all30 jobs PASS,
lease0 and selected199 restored; live64 qualification continues.
Evidence: `bench/qwen4_decode/receipts/20261209-r2-q8-profile-and-qualification.json`.

### 2026-12-09 — Qwen4 Q8 actual live104.02t/s checkpoint

Source64fd156 passes8 actual AgentOps tasks with30504 generated tokens,
104.021808t/s versus90.966592; TTCR512.906315vs556.817800s. All28 frozen
requests exact target work:101.843498t/s,12993tokens. Raw proposal-counter
MISMATCH retained. HTTP lease0/restorationPASS; production V1 CPU proof-schema
mismatch causes no service mutation and is superseded by fresh V2 evidence.
Evidence: `bench/qwen4_decode/receipts/20261209-q8-64-http.json`.

### 2026-12-10 — Qwen4 Q8 source64 production qualified

Actual installed64fd156/a87/dccea replay:101.420337t/s,12993 exact generated
tokens; vision and final healthy/idle identity readback PASS. Actual live
104.021808t/s/30504tokens, TTCR512.906315s is the new selected baseline.
Qualification42814738/Compose dd64e982; R3 restoration binds this release.
Goal200 remains open. Evidence: `bench/qwen4_decode/receipts/20261210-q8-64-production.json`.

### 2026-12-10 — R3 HC native gain; EP phase scheduling revised

Combined HC fixedT8 same-ELF +3.679% with exact256IDs/A177O574; adaptive28
102.614121t/s and12993 exact target IDs (+1.6275% vs native64), state/rollback
PASS. First EPc716 T4 epoch fails after successful weight proofs/capture;
KFD drains. Suspected owner/peer queue cycle motivates ten-layer stage-local
graphs, not an increased timeout. Live104.021808t/s source64 remains selected.
Evidence: `bench/qwen4_decode/receipts/20261210-r3-hc-native-ep-epoch.json`.

### 2026-12-10 — Causal prompt lookup parked after actual-ID CPU probe

All28inputs/12993outputs, proposals strictly causal,10000 independent prefix
checksPASS. Minimum8/12 suffix coverage11.36%/5.44%, lookup-window yield
3.897/4.638 in a targetT1-fallback simulation. No DFlash-mixture orTG claim;
limited coverage parks this as a primary path. Evidence: `bench/qwen4_decode/receipts/20261210-causal-prompt-lookup.json`.

### 2026-12-10 — Combined HC native state/performance/capacity PASS

Actual28 native102.614121t/s, exact12993IDs/work. PP64K3033.6668t/s,
349K+16 capacity passes; long-context short TG968.1→1000.8ms regression
retained. Four-owner state/rollback/STOP exact in admitted scope. Actuallive
TTCR/production pending; selected64 unchanged. Evidence: `bench/qwen4_decode/receipts/20261210-hc-native-qualification.json`.

### 2026-12-10 — Qwen4 stage-local EP4 negative engine screens

The525e28b stage scheduling fix passes actual output/work parity atT4,T8 and
adaptive widths, but pooled screens regress1.42%,4.38% and1.63%. This closes
the first-epoch issue in the measured scope, not the decode-speed goal.
EP4 remains default-off; adjacent EP2 is a new transport/launch-cost hypothesis.
Evidence: `bench/qwen4_decode/receipts/20261210-ep-stage-screens.json`.

### 2026-12-10 — R3 closes; width cost full-neutral, selected64 restored

Width-median cost passes all12993 frozen target IDs/work but100.965596t/s
versus100.970853t/s native baseline. Short+2.727% does not transfer; no
promotion. R3 closes33jobs/2retainedfailures/0timeouts, leaseexit0 and exact
selected64 healthy loaded idle. R4 addresses EP2/Kquant and selectiveTP.
Evidence: `bench/qwen4_decode/receipts/20261210-width-cost-full.json` and
`bench/qwen4_decode/receipts/20261210-r3-closure.json`.

### 2026-12-10 — R4 reconciliation and R5 resumption

Adjacent EP2 atop PP4 is exact but slower: T4 -6.45%, T8 -13.97%; parked.
Local Kquant full-native102.269319t/s,12993 exact IDs/work, state/rollback,
PP64K and349K capacity PASS; live/production pending. GDN tree parent paths
pass two134234112-word oracles; QSA/runtime pending. R4 drains15 jobs with
2 preserved packaging/export failures, lease0 and selected64 restored.
Evidence: `bench/qwen4_decode/receipts/20261210-r4-reconciled.json`.

### 2026-12-10 — R5 parallel hardware campaigns; selective TP parked

Four disjoint-GPU QSA jobs pass concurrently and matched serial jobs pass:
110.102146→31.676586s worker span,3.476x R&D campaign speedup. Observer
records four GPU devices busy at once; no inference throughput claim.
Selective TP exact T4/T8 screens regress37.84%/18.76%; warm second requests
also regress. It stays off, with no losing-candidate full/live promotion.
QSA/tree runtime closure and full MoE channel TP remain active research.
Evidence: `bench/qwen4_decode/receipts/20261210-r5-parallel-campaign.json` and
`bench/qwen4_decode/receipts/20261210-selective-tp-native-negative.json`.

### 2026-12-10 — Complete TP2 transport schedule misses its planning allowance

MICRO: exact nine-arm zero-compute graph oracle passes611,578,560 words.
T3 TP2 permanent-pair schedule5.507507ms versus TP4 control6.861412ms;
unchanged353 phases exceed the predeclared3.795383ms allowance. Park that
unchanged model rewrite pending material phase/barrier reduction. This is no
additive engine decomposition, universal TP2 bound or model/TG qualification.
Evidence: `bench/qwen4_decode/receipts/20261210-transport-window-floor.json`.

### 2026-12-10 — Cooperative complete transport does not remove phase cost

MICRO:16copyCTAs and one cooperative kernel/device pass18 payload/fault/reset
cases with real compiled residency admission. T3 TP2 graph5.434740→cooperative
6.872401ms; TP4 6.904314→8.449299ms. Park the unchanged mechanism; no isolated
barrier/fence attribution or model/TG claim. Evidence:
`bench/qwen4_decode/receipts/20261210-persistent-transport-window-negative.json`.

### 2026-12-10 — Native gfx906 arithmetic discriminator qualified

MICRO:44 cases /307,758,336 final-output words /880 timing samples pass on
four overlapping independent GPU jobs. A16 FDOT2 spans18.811–19.038TFLOP/s,
SDOT8 76.941–76.976TOP/s, HPA9.392–9.516TFLOP/s. No clock/submission flags;
power unavailable. A1 includes overhead; no summed four-GPU peak, model or TG
claim. Advance only actual-frame arithmetic/runtime discriminators. Evidence:
`bench/qwen4_decode/receipts/20261210-vega-native-arithmetic-roof.json`.


### 2026-12-10 — R8 closed; selected e12 recovered

[E2E operational closure](../../bench/qwen4_decode/receipts/20261210-r8-campaign-closure.json):
20 immutable jobs accounted for (18 zero exits, one retained qualifier failure,
one dependency skip), zero timeout/cleanup/unresolved jobs. Guard exit zero;
all 17 selected pins, healthy loaded idle e12 and installed authenticated CPU
probe pass. Final width-policy full28 remains native-only evidence; no new
production selection. Subsequent execution follows the owner native-arithmetic
decode and prefill priority.

### 2026-12-11 — Matched device image, parallel immutable host bank rebind

[Static identity](../../bench/qwen4_decode/receipts/20261211-r16-modality-build-witness.json)
and [R16 native timing](../../bench/qwen4_decode/receipts/20261211-r16-immutable-clean-switch.json):
full readback and repeat leaf outputs hold on the five cold native requests.
Four-way fill removes serial repacking but still costs 10.09–12.38 s/transition
and 32.27 GiB of host arena. Retain the cost negative alongside the gain over
c574; no real task, fixed32 or deployment claim from this screen.

### 2026-12-11 — immutable Phase/Original compatibility versus cost

[R16/031–032](../../bench/qwen4_decode/receipts/20261211-r16-immutable-modality.json):
26/26 native cases, 720 full GDN witnesses and unchanged fixed32 visible-color
predicate pass. Paired HTTP 3.969→16.668 s; 13.596 s just for the transition.
The whole-bank path is functional, not a deployment choice on these costs.
Changing numerical trajectories is allowed; do not extend the fixed32 budget
or substitute the historical R13 AgentOps tasks for fresh qualification.

R16 immutable text-only follow-up: actual 349K+16 capacity and own rollback
are not the deployment blockers. 64K prefill +2.75% vs selected e12, actual
349K prefill +1.72%, neither an improvement. The separate 4.20× fixed32 wall
regression remains. [Native text receipt](../../bench/qwen4_decode/receipts/20261211-r16-immutable-text-native.json).

### H-qwen4-phase-router-f32 — isolate routing off qualified Phase

- **Verdict:** partial — R12 complete-operator cost and oracle pass; this
  same-ELF Phase ablation is CPU-admitted only.
- **Conditions:** gfx906, 256 experts/top-8 on layers 0/3/20/39, BF16 projection
  and resident planning unchanged; narrow timing uses actual T8 prefixes.
- **Result:** raw R12/050 independently reproduces mean T2 37.929→22.153 µs
  and T3 39.834→24.114 µs. Phase + FP32 routing introduces no new weight bank.
  The combined original-dense 7/8 task result cannot isolate HC from routing;
  it neither qualifies nor rules out this one-operator change.
- **Revisit:** fresh own full state, same-ELF full28 decode and actual 64K/350K
  gates, then unchanged live tasks, own replay and vision before promotion.
  Do not combine with the pending immutable modality admission.
- **Evidence:** [scope, private pins and runnable gates](../../bench/qwen4_decode/QWEN4_PHASE_ROUTER_ABLATION.md),
  [R12 measured router](../../bench/qwen4_decode/receipts/20261210-r12-router-f32-component.json),
  [qualified Phase](../../bench/qwen4_decode/receipts/w4a4-phase-r13-qualification.json).

R16/041: Phase/router passes the same original fixed32 predicate without a
modality switch, 2 vs 32 tokens generated. [Paired evidence](../../bench/qwen4_decode/receipts/20261211-r16-phase-router-fixed32.json).
This separates the no-rebind option from the R16/032 expensive correct path;
fixed32 does not establish text task quality or general vision quality.

R16/048 established a fresh matched e12 comparator for the isolated Phase/router
experiment: 54 live turns, 8/8 task successes, 117.208 t/s, 428.018 s total TTCR;
27 own committed replay requests. [Receipt](../../bench/qwen4_decode/receipts/20261211-r16-fresh-agentops-reference.json).
This does not qualify a candidate or change the installed release.

R16/041–045: [Phase/router native qualification](../../bench/qwen4_decode/receipts/20261211-r16-phase-router-native.json) passed actual 350K, rollback and the fixed32 predicate without switching expert banks. Equal-length decode gain over same-ELF Phase was 1.40% on 18 rows; do not extrapolate the component router gain to the full decoder. The remaining discriminator for this ELF is a fresh paired task run and its own installed replay.

R16/055 rejects the unchanged Phase + FP32 router combination: [4/8 tasks](../../bench/qwen4_decode/receipts/20261211-r16-phase-router-live-negative.json), versus matched e12 8/8. Both `cache-audit` and `retry-debug` failed in both rounds. Passing state, actual capacity and fixed32 did not predict AgentOps quality. Do not promote or retry unchanged.


### 2026-12-11 — P0 production cache0 regression repaired; warm qualification active

The inherited production `--prompt-cache 0` disabled ordinary live/checkpoint
continuation. New e12/DFlash and MTP1207 profiles select cache6/every16384 with
parking0. Actual OpenCode 2.5.1 long tool turns show stable-prefix reuse with
matching rendered/native/HTTP counters and a 28/28 independent task oracle.
This is one long-context task, not the unchanged full eight-task qualification;
see [the independent receipt](../../bench/qwen4_decode/receipts/20261211-production-prefix-cache-opencode-independent.json).
The installed pre-stop controller refuses historical cache0 rollback profiles;
old cold receipts and ready R17 ELFs are preserved. Fresh warm AgentOps and
exact-policy native state/capacity gates remain active. This operational repair
makes no new arithmetic or 200 t/s claim.

### 2026-12-11 — exact OpenCode wire gate and fresh warm AgentOps baseline

[Installed exact-wire proof](../../bench/qwen4_decode/receipts/20261211-production-prefix-cache-installed.json)
matches original HTTP bytes and input-ID hashes for 43,510 / 44,120 / 44,726
tokens. Reused 43,506 / 44,116 with fresh 614 / 610 agrees across HTTP usage,
native summaries and metrics. Frozen continuation correctly restores the last
compatible turn checkpoint when newly generated assistant text differs. The
earlier canonicalized-input gate remains a distinct retained variant.

[Fresh warm official reference](../../bench/qwen4_decode/receipts/20261211-production-warm-agentops-baseline.json):
8/8 tasks, 115.612022 native generated t/s, TTCR 420.781434 s, 56 requests
(eight cold, 48 warm), 19,280 fresh / 142,398 reused tokens. Own 28-request
replay passes committed application text, usage and stable token work, retaining
19 adaptive draft-only raw mismatches. The report-only KeyError and scoped
replay continuation are preserved; successful task rounds were not rerun.
Cold reference receipts keep their original policy and interpretation.

R17 now executes through the sole combined owner. Its cache6 operational guard,
recovery and closure reader are explicitly separate from frozen cold scientific
identities. Exact-policy warm state/capacity and new candidate task quality are
still required; no 200 t/s or new arithmetic qualification follows from P0.

### 2026-12-11 — Coeff16 runtime integration, CPU-only admission

The ready coefficient-only component now has a separate default-off runtime
profile, `STRATA_Q4_W4A4=g16-g32pp-coeff16`, with its own numerical identity.
Compact payload/layout/cache extents are consistent, finite-RNE conversion
finishes before publication, and both G16/G32 narrow/bulk GU/Down paths consume
the compact planes. Focused CPU scalar, dispatch and cache-publication tests
cover the new profile and unchanged controls; they are not GPU or task quality
evidence. [Runtime contract and remaining gates](../../bench/qwen4_decode/QWEN4_COEFF16_RUNTIME.md).
Build/hardware advancement remains conditional on the actual R17/071–072
complete-operator result. Existing component ELFs and receipts are unchanged.
### 2026-12-11 — Front32 runtime integration after useful R17/081–082

The actual L0 complete-operator screen passed at median ratios 0.641252/T2
and 0.602212/T3. Bulk T512 passed at 0.794627 using layer-10 routing as a
proxy, with NRMSE 0.209542; it is not the actual L0 prefill distribution or
task-quality evidence. The ready source/ELF and packets remain unchanged.

`STRATA_Q4_W4A4=g16-g32pp-front32` now provides an independent default-off
runtime: IQ4_XS GU layers 0–7, ordinary Phase layers 8–31, original coda 32–39,
G16 decode and G32 prefill including narrow tails. Exact source-format checks,
finite preflight, resident/cache budgets, full-byte loader receipts and native
session identity all cover the expanded layer range. Coeff16 and QSA remain
separate numerical profiles. Owner0 needs a calculated extra 1 GiB over ordinary
Phase; actual residency and task quality remain open.

[CPU evidence](../../bench/qwen4_decode/receipts/20261211-front32-runtime-cpu.json)
records 19 host process cases and 91 qualification regressions. The independent
IQ4_XS oracle, 252 mixed-format cache checks and separate profile fingerprints
passed. No HIP build, GPU work or full-model finite scan was performed.
[Runtime and next gates](../../bench/qwen4_decode/QWEN4_FRONT32_RUNTIME.md)
include the all-6,144-expert Coeff16 finite-RNE inventory before its separate
state/capacity/warm-task qualification. A later common ELF may contain both
opt-ins; neither profile inherits the other's evidence.

### 2026-12-11 — Explicit Front32 + Coeff16 runtime target

`g16-g32pp-front32-coeff16` has a separate immutable enum, arithmetic identity,
native session fingerprint and complete typed inventory. It composes the exact
Front32 pack with finite-RNE coefficient packing before any device copy or
publication. Independent Front32 and Coeff16 controls remain available; the
combined control does not inherit their future state or quality results.

The compact 8,192-expert payload saves 3 GiB versus FP32 Front32 and grows
640 MiB over original weights: PP4 owners 288 / 160 / 160 / 32 MiB. Both
figures are storage calculations. The source includes the earlier review fix:
native QSA/router admission uses the exact ordinary-Phase enum, so the combined
profile is refused there even though it shares the same consumer schedule.

[CPU receipt](../../bench/qwen4_decode/receipts/20261211-front32-coeff16-runtime-cpu.json):
22 host cases, 91 qualification regressions, 291 combined-cache checks with
independent half-conversion payload reference and late-GU/late-Down overflow,
and 206 session-file checks passed. Actual all-8,192-expert finite inventory,
new ELF, hardware memory/state/350K and warm AgentOps gates remain pending.
Only one coherent source build is planned; ready R17 candidates are untouched.

### H-QWEN4-PHASE-QSA-OUTPUT — isolate the QSA output projection

- **Verdict:** implemented as a default-off diagnostic; device result open.
- R11/031's T2/T3 mixer budgets price GDN and QSA, not the output matrices
  alone. R12 vector W4F16 QSA output is slightly faster on the representative
  T512/T4096 input; GDN output is slightly slower. Prefer the ten QSA output
  matrices before touching all thirty direct GDN outputs or either family's
  inputs. The 130-matrix composition and R15 original-dense task negatives
  establish risk, not an isolated cause or an inherited quality verdict.
- Keep Phase experts and original HC/router. The 55 MiB derived sidecar,
  explicit consumers and same-ELF recipe are CPU checked. Do not promote
  without the new target's device state, capacity, clean costs and task gates.
- Evidence and handoff: [Phase QSA output-only](../QWEN4_PHASE_QSA_OUTPUT.md).

### 2026-12-11 — P0 native cache6 gates and first R17 window closed

[Independent native cache evidence](../../bench/qwen4_decode/receipts/20261211-production-prefix-cache-native.json)
closes the missing e12 cache6 state/rollback and filled-capacity gates. The
review checks 41 recorded cases, 38 complete 30-layer recurrent-state
inventories and 44 own-output/committed-state comparisons across T1, DFlash2,
fresh-process replay and forced rejection. Edited-prefix fallback, own live
append and recovery after decode/prefill STOP remain coherent. Actual
349000+16 followed by 349016+16 reuses 349015 tokens and reads one, with
1.6/2.0 ms diagnostic prefill in first/fresh-replay arms. These state and
capacity measurements do not replace the separate clean warm AgentOps baseline.

[R17 first-window evidence](../../bench/qwen4_decode/receipts/20261211-r17-first-window.json)
records nine zero-exit jobs and recovered cache6 selection. Coeff16 complete
T2/T3 ratios 0.946203/0.962661 and Front32 layer0 T2/T3 ratios
0.641252/0.602212 justify their own runtime qualification; neither is a
full-model task-gain claim. Bulk semantics remain explicit: Coeff16 uses
actual T512 with synthetic common combine, Front32 uses the layer10 proxy.
QSA own state and same-ELF cold64K pass; its clean decode and live task gates
are still pending. Ready ELFs and raw cold receipts were not rebuilt or rewritten.

The owner confirmed the newer text-first directive directly. The next
sequential R17 continuation excludes fixed32 vision as a mandatory release
gate. A coordinator-only BadFD attempt ran only target001 and recovered the
selected service; it is retained as an operational failure. The scoped fix
observes the actual worker's live inherited lock descriptors, while native
children still enforce their original inherited-FD contract. Thirteen genuine
fork/flock CPU cases cover positive observation and rejected wrong process
birth, lineage, inode, missing/unlocked descriptors and expired worker.
