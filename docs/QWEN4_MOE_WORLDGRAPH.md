# Qwen4 four-rank composite window graphs

This default-off prototype composes the output-row MoE tensor-parallel path
into one ordered HIP graph per physical GPU. Enable it only with both
`STRATA_Q4_MOE_TP=1` and `STRATA_Q4_MOE_WORLDGRAPH=1`. T1 retains the local
path. It is not a qualified production profile.

Each rank's graph contains four ordered stages. On its own stage it executes
the original verifier graph; on the other three it executes the corresponding
MoE peer graph. Every stage ends with a complete four-rank epoch barrier.
The barrier includes the owner's residual and mapped handoff stores, not just
the peers' final expert contributions. This prevents a later owner reading a
handoff before its predecessor has produced it.

The four full graphs are launched once per window. Before launch, all owners'
inputs and host flags are staged. Each peer stream waits for prior work on its
owner stream, and each owner stream waits for that full graph's completion.
Existing completion, target-state commit, DFlash tap publication and sampling
remain on their original owner streams. No stage schedules a waiting peer graph
ahead of a later owner graph on the same GPU. STOP uses the existing terminal
epoch cancellation and bounded drain path.

Raw owner/peer graphs are retained for composition, with independent composite
executables for T2..8. A recaptured owner cannot silently replace an already
bound composite. Memory admission includes added barrier storage and checks
reserve after composition. Head splitting, pending commits/copies, nonresident
experts and split-overlap prelaunch are not admitted by this prototype.

## Falsifier and limits

First compare the same coherent ELF with MoE TP enabled in both arms, changing
only WORLDGRAPH. Use real AgentOps inputs, exact output/work/finish and fixed
proposal counters; retain graph construction and warmed-request times
separately. Also bind the output to the historical target. A launch failure,
stale epoch, token mismatch or warmed latency regression prevents promotion.

A positive screen still needs complete native AgentOps replay, committed-state
and natural/forced rejection, STOP/reset, prefill, 350K residency/capacity, live
AgentOps and installed-production qualification. This change only removes
host stage scheduling and enables a common graph structure for future dense/HC
distribution. It does not claim that eliminating four host joins alone reaches
the 200 t/s goal.
