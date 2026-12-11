# Qwen4-35B-A3B: gfx906 prompt-attention A/B

2026-12-08, amude (4 x MI50 16 GiB). Same UD-Q4_K_M weights,
IQ4_NL PLE, embedded Q5_K MTP, all 10240 experts resident,
INT8 KV capacity 350000, PP4 split 10,20,30, prompt cap 4096,
spec 4, no prompt cache/borrowing. Verified derivative on NVMe.
Same candidate ELF with STRATA_PATTN_GFX906 unset/1; profiling
STRATA_PREFILL_TIMING=1 in both arms. ELF SHA256:
851e6c071694cee16a885dbb3a605cae927341b0d5a0ceedfb10e68da6d41995.
Base source was published main 8c1989de32a81c12e6ac73b62e19213a3ffc8ad3.
Prototype uses webzone/strata-gfx906 57471502fcea7db6c958c67e86915ee92ab50b7d
(PR #3943 lineage), adapted to the retained GCNStrata implementation.

The first sweep uses different one-token headers across cases; it is a
chunk-planning screen, NOT matched token-parity evidence. The second sweep
uses identical input IDs for each pair and repeated cold 16K. All reads
report reused=0. Both arms include event timing overhead. Each output
is capped at 16 tokens, so TG/MTP numbers are diagnostic only. The first
8K case includes capture/warm-up effects. No full-context, STOP/restore,
vision, or independently repeated production qualification claimed here.

Matched cold PP (tok/s):

- 8192, pipe 0: 1033.3 -> 1076.1 (+4.14%)
- 16384, pipe 1024: 1704.5 -> 1727.9 (+1.37%)
- 32768, pipe 512: 1913.2 -> 2000.5 (+4.56%)
- 65536, pipe 512: 2169.2 -> 2293.5 (+5.73%)
- 16384 repeat, pipe 1024: 1701.2 -> 1770.4 (+4.07%)

All five paired generated ID sequences and acceptance counts match.
QSA synthetic GPU parity: 468 cases, 0 differ, 19644888 nonzero
output values. At 32768, summed QSA attention GPU phase time fell from
7107 to 4962 ms (-30.2%); at 65536, 14496 to 10016 ms (-30.9%).
These are summed phase intervals across owners, not elapsed wall time.
At 32768 in the planning sweep the largest summed phases were HC read
18.51%, QSA attention 14.55%, gate/up GEMM 12.77%, GDN input 11.62%,
GDN recurrence 7.04%, down GEMM 6.93%.

The combined dense MMQ/ring/handoff/long-score screen did not consistently
improve PP. Do not select those flags as a bundle. Keep the new attention
path opt-in; production was restored to its prior verified Qwen4 ELF
719875aa6cc6cd7362173806a2e0b2b77ad5a83516fb3973fecb23f8b44b7ecd
and authenticated text smoke passed. Production still uses HDD-derived
paths, while all original weights and verified derivative exist on NVMe.
No Flash-Next restart.

results.json retains both sweeps' per-case counters, emitted synthetic
document-summary IDs and summed phase durations. replay.py is the exact
host-specific A/B harness, using Docker and the already prepared local
profile; it assumes isolated GPU access, the candidate built, and a fresh
output directory. Do not run it alongside the production GPU holder.
