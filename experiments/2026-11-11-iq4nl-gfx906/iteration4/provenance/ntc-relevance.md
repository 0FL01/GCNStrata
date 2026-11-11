# Bounded runtime check: is NTC=3 reachable in production decode?

Date: 2026-11-11. Read-only check of the actual 53e6c6a5 runtime plus the existing
iteration-3 prefix and long-run DONE counts. No new GPU run, no kernel change, no long slot
was used.

## Question

The micro bench matrix varies T = entries per group (all groups uniform). The acceptance
correction asked whether the T3 case is a real production case under the current
--spec 6 --mtp-max-t 2 --suffix-draft 0 settings, i.e. whether the grouped-down kernel
can receive cn = 3 entries in a decode window (the hypothesis "2 drafts + target").

## Findings

1. The production decode window is at most 2 rows, not 3.
   - src/program/generate.cpp:11289-11291: S = o.spec (6); S_mtp = min(o.mtp_max_t, S)
     = min(2, 6) = 2; mtp.set_max_drafts(S_mtp - 1) = 1.
   - src/core/mtp.hpp:56: set_max_drafts(k) caps the drafts at k per round; with k=1 the
     MTP offers one draft, so the window is the target row plus one draft = 2 rows.
   - Both serve loops start at T = S_mtp and only reduce it:
     src/program/generate.cpp:14623-14628 (pipelined) and 15161-15165 (serial).
   - The first window is T=1; the prompt-merge path that could make a longer first window
     is disabled for max_new != 1 or the pipeline (src/program/generate.cpp:14316, 15166).
     The production long run uses max_new=13000 and --pipeline-windows 2.
   - --suffix-draft 0 and no --lookup-chain keep from_sfx/chain_n off, so nothing extends
     the window beyond S_mtp.
2. The down kernel chunk is bounded by the group entries in that window.
   - src/kernels/cuda/iq_kernels.cu:3903: LDS_NT = 4; 4017-4018: cn = min(LDS_NT, e1 - e0).
   - e1 - e0 is the number of routed entries of that expert in the current verify window,
     i.e. the number of tokens that selected it. With a window of at most 2 rows, cn <= 2.
   - The specialization switch at 4069-4073 can therefore take pass<1> or pass<2> only;
     pass<3> and pass<4> are unreachable in steady decode.
3. The existing DONE counts agree with the 1-draft cap.
   - iteration3/evidence/prefix-P.json: generated 200, drafts offered 100, accepted 72 =>
     128 rounds; offered < rounds is consistent with at most one draft per window.
   - iteration3/runs/p53-1/result.json (and all four long arms): generated 13000, drafts
     offered 7079, accepted 5631 => 7369 rounds; offered < rounds again. If any round
     offered two drafts, the offered count would exceed the number of draft-capable rounds
     in this accounting; the source cap is the direct proof, the counts are consistent.
4. Consequence for the micro matrix.
   - The T3 cells (51.6 -> 50.8 us, etc.) and mixed T8 cells are synthetic for this
     production setting. They measure a 3-entry group that the decode loop cannot produce.
   - The T2 cells are the closest reachable maximum, but they are uniform (every group has
     2 entries). Production groups are mostly 1 entry: with top-10 of 512 experts and 2
     tokens, a uniform estimate gives ~0.2 two-entry groups per layer-window (about 1% of
     groups, ~2% of entries); the exact router overlap was not measured. The T2 per-group
     gain therefore applies only to a small part of the real down work.
   - The T1 cells fall through the unchanged path and measure the noise floor (~0.58% max).
     The T2 gains (0.23-0.70%) are positive but not clearly above that floor; the T3 gain
     (1.37-1.56%) is above it but is not a production case.

## Conclusion

At the recorded production arguments, the 3-entry down-kernel case is unreachable in
steady decode. The T3-based support for "useful measured micro evidence" does not hold for
this workload. This is a workload fact, not a new percentage threshold: the historical
executor median heuristic (median T2/T3/T4 >= 1.0% on both GPUs) remains an unapproved
executor filter and its FAIL is retained as history, not as an authoritative gate.

## Limits and re-evaluation

A different setting (for example --mtp-max-t 3 for a 2-draft + target window) or a
demonstrated router overlap that makes 2-entry groups common could make the reuse relevant.
The same C binary eb6cedb3... and the same review cover that case; no new kernel patch or
micro matrix is required to re-evaluate it. No direct P/C long arm was run for this check,
so no throughput or deployment claim is made.

