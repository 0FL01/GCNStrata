# Qwen4 known-window micro-pipeline

This default-off full-runtime prototype changes PP4 scheduling inside one
already-proposed DFlash window. `STRATA_Q4_MICROPIPE=2` or `4` divides the
window into at most that many contiguous groups. Every owner executes all
ten of its layers for one group, publishes that group's residual, pending
write and injection rows, then processes the next group. The next GPU can
consume the published group immediately. Four groups can occupy all four
pipeline stages concurrently after filling the pipeline. This is a source
dependency argument, not yet a hardware overlap or throughput result.

The tokens are already known. There is no guess about the bonus token or
the next window, no second speculative window and no extra state snapshot.
GDN retains each layer's full input history: later groups replay the prefix
from canonical state and emit only their own rows. This repeats recurrence
work, so more groups can lose despite more overlap. QSA and PLE process rows
in their original order. Commit and the final vocabulary head still consume
the complete window; the same acceptance policy decides the committed prefix.

The new publish kernel writes three disjoint slices of the existing
`[R][bo][inj]` handoff image. Every block fences its payload before the last
block publishes the increasing group number. A consumer waits for that
number and reads only those rows. The last publisher resets its counter.
Ordinary staging resets outgoing flags once per window; existing cancellation,
bounded waits and chain draining remain in use. All four owner/commit graphs
are captured before any graph can wait on a peer.

Only ordinary all-resident Qwen4 PP4 split10/20/30, DFlash PW0 and capacity2..8
are admitted. Resident plans reuse slot0 because each group completes before
the next group starts on that device. CPU-doorbell scheduling, other peer
experiments, tree mode, batching, side branches, split head and the old
two-group profiler/trace buffers are rejected. No verifier object layout or
canonical session identity changes. Initial T1 retains ordinary arithmetic
and uses the existing flagged handoff.

Qualification compares one coherent ELF with OFF, two groups and four groups,
retaining historical selected64 target IDs and actual work. Cold capture,
repeated GDN work, host scheduling and communication remain inside TG.
A winning screen still needs actual-T1 full owner state, partial/rejected
windows, EOS, STOP/reset, hot append/remount,350K capacity, live AgentOps,
exact installed replay and production recovery evidence. This document
makes no device correctness or performance claim.

## Measured grouping follow-up

The first coherent runtime (`8ad9331`) passed same-ELF OFF/G2/G4 exact target
and counter screens on real AgentOps indices 2 and 18. T8 pooled TG was
53.2346/68.1413/69.0474 t/s; T4 was 73.0469/81.1951/73.3735 t/s. T2 pooled
differences were below 0.7%, with warm TG 1638.4/1639.0/1640.2 ms: one-row groups
provided no useful gain. These are native screens, not live qualification.
The first G4 implementation also passed actual-T1 full canonical GDN state
comparison, hot append/remount, all-reject windows and STOP/reset.

The next policy therefore requires at least two rows in each group. With
setting 4, T1..3 use one whole window; T4/5 use two groups; T6/7 use three;
T8 uses four. Setting 2 caps this at two groups. The requested-policy override
must suppress legacy split scheduling for T2/3. Resident and profiler guards
remain active even for a requested one-group window. This follow-up requires
fresh coherent hardware qualification, especially odd widths and early EOS;
the first runtime's state receipt does not qualify changed grouping.
