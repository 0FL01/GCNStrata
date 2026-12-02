# Loop T=2 native decode on four gfx906 cards

Xeon E5-2698B v3, B3 Q4_0, frozen expert placement and cuts `10,23,36`, 4096-row prefill with four credits. Native MTP W2, instruct penalties, INT8 KV/resident 32768, context 393216 and YaRN 1.5. All switches below are manual; they are not defaults for other models or backends. T=2 is the model's second pass, not the verifier width or PP credit count.

| Change under test | Paired decoded tok/s, 10,216 / 45 fresh | Paired decoded tok/s, 28,905 / 512 fresh | HTTP AgentOps wall |
|---|---:|---:|---:|
| `5c772b1e` CPU role view vs staged mmap | 18.25 → 32.92 | 15.66 → 32.19 | 73.79 → 59.93 s |
| `4ae0e476` four-ahead adapter projection vs view only | 32.89 → 34.91 | 32.23 → 33.97 | 59.67 → 58.52 s |
| `STRATA_GDN_SEG=1` vs view + four-ahead | 35.01 → 35.51 | 34.05 → 34.60 | 58.546 → 58.083 s |

Each row uses its own control. The first two native comparisons are unprofiled ABBA; the third used separate processes in a symmetric six-arm screen with a separate empty-PCIe arm. The CPU profile attributes the first gain to eliminating assembly, not removing CPU compute: at 28,905 input, 27,649 distinct CPU jobs, 41.15 GiB staged per 256-token request → zero, preparation 62.33 → 0.05 ms/window, pool execution 15.60 → 15.74. It does not allocate the 29.57 GiB packed resident complement. The two other changes affect the native target graphs. Standalone P2 shape checks covered W1/W2, FP32/FP16, tails, low-rank and padded outputs. Segmented Q4 projections appeared **122 times** in the W2 graph list, against zero on the control. A node count is not a GPU time measurement.

Exact public output IDs, finish, prefix seam, proposals and acceptance were checked on the native pairs. HTTP used matching requests and responses for all eight turns (including tool use, title detour and rollback). First two HTTP rows are single process pairs; GDN numbers average the two reversed-order replicates. Above are warm decode measurements, not cold prefill or a replay of a private trajectory. P1/P2 mean 512-row PP rose by 36/28 ms respectively; the separately qualified 393152-row cold traversals took 665.76/697.87 s. Both accepted cap 46 after 393159 reuse and rejected 47. Neither change is a prefill optimization.

Qualified runtime ELF: `807377a211d2d9bdb294ba7b1b6a8282ddafd1a82a05857a13d95b4f02b4e3a4` (source `4ae0e476`, pinned gfx906 ROCm image `bccb7ee7…1f2c646`). Both code changes are explicitly enabled with `STRATA_LOOP_CPU_ROLE_VIEW=1` and `STRATA_LOOP_DECODE_PROJECT4=1`. Keep GGUF, adapter, sampler, MTP and expert profile unchanged. Source/build/deployment receipts and rollback chain are maintained in the `llama-mi50-lain` control plane, under `artifacts/loop-decode-impl-20261202/` and `docs/RUNBOOK.md`.
