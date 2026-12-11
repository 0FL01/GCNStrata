# Qwen4 decision ledger

Current decisions at the 2026-12-11 execution reset. This is a decision index, not a campaign log. [Execution context](2026-12-09-qwen4-decode-frontier-gfx906.md) holds the baseline and next work; the [historical ledger](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/goals/ledger.md) retains complete prior reasoning.

## Continue

- **Live-only DFlash tap carry:** replace snapshot copies with the existing live ring; snapshot mode passed tasks but saved 3.74 GiB at a cost of 2.386 s and did not improve TTCR. Minimal implementation excludes failed HC/GDN targets.
- **Arithmetic-preserving dataflow:** router fast passed 4/4 at 117.507 t/s / 135.395 s; parallel commit improved matched native warm rate to 118.714 t/s versus 115.658/114.968 controls, pending own-state/STOP review. MMVF rows tiling was not useful.
- **QSA and routed experts:** new warm T2/T3 phase means are mixer 6.984/8.043 ms, routed experts 4.595/6.381 ms and HC 3.487/4.052 ms. Ten QSA mixers cost roughly as much as thirty GDN mixers. Extend only the retained observer to identify useful dataflow work.
- **Pure G16 bulk prefill:** prior cold task quality passed; release was blocked by +8.10%/+6.90% 64K/350K prefill. Evaluate a changed bulk tile, not an unchanged repeat. EP4 GDN/QSA code remains available without a performance claim.

## Closed; do not repeat unchanged

- **Original-expert HC W8A8 and GDN QKV W4A8:** source 7a8 passed only 2/4 warm tasks for each. Both exhausted cache-audit turns and failed the retry-debug boundary. Component speed does not override actual task quality. [Current evidence](2026-12-11-native-frontier-evidence.json).

- **Ready Phase cache6:** current direct warm screen failed `cache-audit` at 12 turns (3/4 tasks), 110.524 t/s over the failed run; `stream-usage` TTCR 132.629 s versus e12 22.164 s. Not promoted. Existing cold, native state and long-context gates do not establish warm task quality. [Current evidence](2026-12-11-native-frontier-evidence.json).
- **Cleanup Front32+Coeff16 and Coeff16:** each passed 3/4 warm tasks; `retry-debug` changed protected task files. **Separate Front32:** 4/4 at 118.512 t/s, but TTCR 203.163 s versus e12 137.668 s for the same round. None promoted; unchanged repeats and redundant state/350K gates are unnecessary. [Current evidence](2026-12-11-native-frontier-evidence.json).
- **Phase + QSA output:** whole corpus 117.35 → 115.14 t/s; equal-length +0.29% is insufficient. [Closure](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/20261211-r17-qsa-capacity-decode-closed.json).
- **Phase + FP32 router:** 4/8 tasks. [Negative live evidence](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/20261211-r16-phase-router-live-negative.json).
- **Full dense/HC/router composition:** 0/8 tasks. [Composition decision](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/QWEN4_NATIVE_COMPOSITION.md).
- **Original-dense ablation:** 7/8 tasks. [Ablation decision](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/QWEN4_NATIVE_ORIGINAL_DENSE.md).
- **Tree + MICRO and linear carry:** no unchanged retry. [Tree evidence](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/QWEN4_TREE_MICRO_PIPELINE.md), [carry evidence](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/QWEN4_LINEAR_MICRO_GDN_CARRY.md).
- **Previous EP/TP and W4A8 GU-only:** component work did not establish superiority over selected PP4; a retry needs a changed implementation and a specific reason. See [historical ledger](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/goals/ledger.md).
- **Modality rebind / Resident Dual / host-one:** obsolete compatibility requirement cancelled by the owner. Historical function checks do not justify retaining this complexity.
- **Hardware discovery and controller churn:** measured roof and working tools already exist. Do not replace performance implementation with another infrastructure campaign.

## Measurement rules

Different arithmetic may change output trajectories. Record successful task quality, generated tokens / native decode time, TTCR and cold/warm prefill separately. Preserve failures and scope each claim to its actual source/ELF/configuration. Own replay checks committed application results and relevant stable counters; arbitrary adaptive draft-counter equality is not a substitute for state correctness.

The permanent task inputs and external oracles remain unchanged. Closed code and receipts are recoverable from [EVIDENCE](../EVIDENCE.md) and archive refs without re-entering the active runtime.
