# Stock T1: C2/C3 memory experiments and memory-tail candidate

Production remains qualified KNOWN R3: runtime commit `d3d6d78cf139495a93c4ebeeaf8a603375d0d8ae`, ELF `322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188`. This checkpoint records R&D; it does not select an experimental binary.

## Results

- **C2 VMM held versus dynamic: native FAIL retained.** Held control completed seven requests; dynamic completed six exact requests, then reset C04 returned zero tokens with nonfinite logits. The first observed bad boundary is owner1, layers10:23, before the current retirement. Current retirement did not change the observed hashes. This does not establish a ROCm defect.
- **C3 ordinary heap: bounded exact PASS.** Four fresh processes, 28 full-cap requests and 21 cross-arm comparisons passed. Inputs, outputs, logical/MTP/prefix data, committed/raw state and observed PP240 boundary hashes match. This does not clear the earlier VMM failures or qualify speed, long-context state or AgentOps.
- **C3 external physical usage remains unresolved.** Although the four managed allocations are freed and hipMemGetInfo reports the expected deltas, external sysfs usage rises by4MiB on repeated long phases and8MiB on short reset. Both dynamic arms reproduce it. Observed savings decline from about400 to368MiB per owner across the seven phases. Two small scale allocation addresses change while larger K/V addresses recur. A bounded repeated-reset gate with WITNESS0 is running; STATE_HASH remains enabled, so this is not fully unobserved execution.
- **T1 memory-tail v2: actual CPU build/readback PASS, hardware pending.** It transplants the existing unused GEMM workspace, unused RoPE arena carve and foreign PLE key mechanisms to ordinary T1. The original cache admission price is preserved; no live KV/snapshot/MTP/graph storage is freed. Candidate ELF `56d81e556cc9e77b65d32c102c8a06ad347d5fc99cccb434d200db4920fe8891`. Only host generate/prefill objects change; all four prefill GPU objects, N4 and the other eight static libraries remain byte-identical. Requested/carved620430336 bytes is not an actual physical-saving claim. The first compile failure and the two namespace corrections are retained.

## Reproduction and raw receipts

The complete original artifacts and frozen packets are under `/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203` on nc-lab. This directory contains compact source patches, exact build/source receipts, independent reviews and root analyzers. The analyzers retain their original expected filenames under that artifact root; copy the files back to those recorded names before replaying.

C2 raw archive: `t1-qengine-c-hold-diagnostic-v2-receipts.tar.gz`, SHA `c5618e0da06241e2d4e22534d52d7d4a12a510b21236faa0af071e73be1cc873`.

C3 raw archive: `t1-qengine-c-phase-heap-diagnostic-v3-receipts.tar.gz`, SHA `f044d36d508879d0bd3142fa59d710bd36ed3c8dec71b243a884dde9106b8f88`,230files. C3 candidate build raw archive SHA `88efd78bf7c657ce84bffdac87d6a28f0a07619e9080e4e8fe4144e653232fc7`.

Memory-tail v1 failed build archive SHA `49d871abb9427ee48fee606073b67a333a1af8bff907b6f7fe9eb259f284cff9`,20files. Memory-tail v2 actual build archive SHA `40557753b17e1c26c860c13e65dd1facc2bf08a3aa10ba3a77ccd52075bd6c72`,20files.

All new GPU runs require the frozen selected-R3 lease kit `t1-selected-known-lease-r3-v1`: manifest `81dc58bdb48f153f4e4666b1f965c95593866afc7d3b2a206e5d645b94e5ac67`, pins `19e0c383b0e511cf64d9b6e3e0c7eabe9374cae11416909042f060b3fadfba81`. The lease independently checks actual production identity and idle status, refuses a busy server, and restores R3 through STOP/drain recovery. Historical R2/R1/T2 leases are not valid for new experiments.

## Scope

Original UD Dynamic3.1, HC194 BF16, INT8 KV, configured393216/working256K, four owners10/23/36, old expert profile, PW2/spec6/W2 and reserves1600/2300 remain fixed. Target2000PP/100TG is still open. Full residency is not a goal by itself. Raw token throughput and AgentOps tests-pass remain separate measurements.
