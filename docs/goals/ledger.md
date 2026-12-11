# Qwen4 decision ledger

Architectural reset, 2026-12-11. [Active goal](2026-12-09-qwen4-decode-frontier-gfx906.md) contains hardware, critical-path and architecture results; [EVIDENCE](../EVIDENCE.md) indexes exact source and historical receipts.

## Current decision

PP4 is the working production baseline, not a requirement. The active architectural task seeks a substantially better multi-GPU architecture for ≥200 generated t/s single-stream with correct AgentOps results, useful TTCR, 350K and warm reuse. Ownership, scheduling, memory layout, verification and arithmetic may change. Keep the existing profiler, harness and stratactl.

e12 cache6 remains selected: direct warm 8/8, 115.587 t/s, 275.712 s. No newer candidate completed release qualification.

## Preserve under a changed architecture

- Full40 head-sharded EP4 source 6499676c and QSA WIP 9469558c: replacement expert banks, 80 exchanges and useful ownership/state proof. Faster than its prior EP4; not fully qualified or faster against production.
- Permanent ownership, helper EP/TP, MICRO, tree speculation and GDN carry: retain code and measured limits. Failure of an implementation is not a permanent ban on EP, TP or a new combination.
- Live-only DFlash/QSA observer/commit drain source 0efd89bc: host and compile complete; hardware pending.
- G16 bulk source c4c6a142: actual T512 component −25.0%, with scope restrictions; runtime/full-model pending.
- Arithmetic-preserving router/parallel commit: measured local gains, incomplete release gates. Preserve error-drain fix and failing-before/passing-after proof.

## Closed unchanged selections

- Phase warm 3/4: cache-audit turn budget and stream-usage TTCR 132.629 versus 22.164 s.
- Front32+Coeff16 and Coeff16: 3/4, retry-debug protected-file boundary. Front32 alone 4/4 but TTCR 203.163 versus 137.668 s.
- HC W8A8 and independent GDN W4A8: 2/4 warm tasks each; component speed did not preserve task quality.
- Snapshot DFlash caching: 4/4 but TTCR 138.162 versus 136.933 s; 3.74 GiB snapshot saves cost 2.386 s.
- MMVF rows tiling: no useful matched native gain.
- Historical Phase+QSA output: 117.35→115.14 t/s; Phase+FP32 router 4/8; full dense/HC/router 0/8; original-dense ablation 7/8.
- Helper EP/TP, 352/353-phase transport, tree/MICRO and linear-carry compositions have the specific negative/limited outcomes in the active goal. New ownership/dataflow hypotheses remain allowed.
- Vision, modality rebind, Resident Dual/host-one and legacy MTP compatibility are retired requirements.

[Current numerical/dataflow results](2026-12-11-native-frontier-evidence.json). [Full pre-reset ledger](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/goals/ledger.md) retains earlier decisions and receipt links.

## Evidence rules

Report task correctness, native generated tokens/time, TTCR, prefill and cache state separately. Bind claims to actual source/ELF/config. Component, synthetic transport and failed-run rates do not establish production gain. Own replay preserves committed results and stable prefix counters; arbitrary adaptive draft-counter equality is not a state oracle.

Architectural execution continues under the authorized contract. The second hardware cycle closes two incorrect explanations: amortizing remote control polling does not materially accelerate narrow push, and neuron T8 loss recurs inside a K16 graph rather than being only a host-launch tax. Push8 recovers the neuron advantage, but only≈6 µs/step versus best modulo; no model architecture is selected.

### H-full40-push8 — partial

`9d5b0cce`, actual prefix32, original banks. HC init alone T3 25.965→24.011 ms. Push8 at checked HC 24.020→23.424 ms; T8 50.018→46.690 ms, T1 +0.19%. Keep as research baseline, not a release. See active goal for phase medians; raw `head-full40-r2-{hc-independent-summary.json,push8-{cost.jsonl,state.jsonl,phase.stderr}}` under the goal evidence root.

### H-hc-planes — rejected

Norm-once F32 +27.29%; `87cc59f4` FDOT2 single/dual +29.90/+56.74% vs selected at actual T3 half1 despite alias/width checks. Require different work decomposition. Evidence `hc-dot2-r1-t3-half1.jsonl`.

### H-qsa-bulk — partial

`qsa-score-r0.jsonl`: GPU0 synthetic keys, 14 samples/arm. Batch8 grid64 wins at 512, 2048 and 16384, loses 21.5% at 350000 despite exact score/guard checks. Captured steps remove empty CTAs, not long-context dot products. Do not select universally from short scores.

### PP direct512 — research only, hardware pending

From `980e7b6d`, `STRATA_Q4_DIRECT512=1` tests fully resident local Q4_K/Q5_K
2048/512, K8, group T1–4 (including MICRO). `verify.cpp` normally issues
`resident_plan` before shared work. `native_expert_grouped` mode 7 falls
through to the logical-32 `row_dot` kernels for these types, not IQ LDS:
per-group entry loops, global Gate/Up, separate SwiGLU and Q8, scattered
Down. The direct path keeps input quantization and combine unchanged. Two
launches replace those five: 32-neuron paired GU/SiLU/Q8 tiles publish one
resolved pointer per route, then direct Q5_K Down reuses native row arithmetic.
No sharding, weight transformation or extra allocation. Hidden order changes
from grouped to original slots. The mapped resident error remains sticky.

This removes 12 KiB/entry of FP32 scratch reads+writes vs 1,900,544 weight
bytes/entry. The hypothesis is launch/parallelism gain, not weight savings;
repeated experts may lose cache locality and T1 has only 128 GU CTAs. A
component win including plan cost can overstate verifier gains if planning
was hidden by shared work. No speed or bitwise result yet.

amude `~/strata-rd/pp-gu512`: gfx906 Release, q4_lite, HC ON, components ON,
strata + strata-poly + qwen4_head_ep4_cost_probe linked. GU/Down metadata:
40/24 VGPR, no spills or private segment. Host-only fixture load passed actual
layer 10 T1/2/3/4 (8/12/16/19 distinct experts), no GPU device opens. After
exclusive GPU admission, source `./fixtures.sh` there and run
`build/qwen4_head_ep4_cost_probe --direct512 "$model" "$frames" 32`.
Zero cycles is host-only. Require exact native Q8 bytes after ungrouping and
all Down output bits, then compare ABBA graph samples before any model gate.

### PP direct512 R2 — independent original-bank switches, not deployed

Keep R0 `ab32c2fe` separate. Its `pp-gu512/direct512-r0.jsonl` actual L10
MI50 graph medians native→direct including planner (µs, T1/2/3/4) were
76.88→65.12, 117.76→96.00, 160.80→126.24, 205.44→156.48. These are NOT R2
measurements. The actual trunk40 GGUF tensor census and compiled R2 resources:

| layers | switch (=1) | GU→Down | row bytes | VGPR GU/Down |
|---|---|---|---|---|
| 0–7 | STRATA_IQ4_DIRECT512 | IQ4_XS→Q5_K | 1088/352 | 61/24 |
| 8–31 | STRATA_Q4_DIRECT512 | Q4_K→Q5_K | 1152/352 | 40/24 |
| 32–39 | STRATA_Q5_DIRECT512 | Q5_K→Q6_K | 1408/420 | 45/31 |

Each GU uses 2560 B LDS. All six kernels have zero reported spills and
private bytes. IQ mode 7 uses native LDS (61 VGPR, 9216 dynamic LDS bytes)
with DotG<23,1> and two logical-32 terms per lane, not the Q4_K fallback.
Mode 0 uses Split<23> multi (83 VGPR in the SUB16-enabled instantiation;
2048-wide inputs take the 32-lane path). Both can reuse weights across
repeated routes where direct cannot. Check this especially at T3/4.

`generate.cpp` supplies slots from xcache and each stage cache; `init`
copies the map. R2 logs each stage's eligible layer bits, device, slots,
offsets and initial residency after checking gfx906/wave64 and exact layout.
Eligibility is not evidence of replay. A missing resident entry disables
the entire stage via refresh_ar. EP/helper, affine, any defined
STRATA_Q4_KQUANT_REUSE and local widths outside 1–4 do not run direct.

amude `~/strata-rd/pp-gu512-r2`: Release gfx906 q4_lite HC ON, Q6K ON,
strata, strata-poly and cost probe linked. `host.jsonl`: 32 host-only
actual captures across all 16 outer layers plus L10; no GPU opens. Q4MOCAP1
stores mixed input, routes and combined output, not hidden Q8. Regenerate
hidden with mode 7, compare all Q8 bytes in route order and every Down bit,
then replay combine against the stored output. IQ also compares mode 0;
its timing order is native/multi/direct/direct/multi/native. Hardware pending.
After exclusive GPU admission, from that directory:

```sh
. ./fixtures.sh
for l in 0 3 10 32 39; do
  frames_for "$l" || exit 1
  build/qwen4_head_ep4_cost_probe --direct512 "$model" "$frames" 32 || exit 1
done
```
