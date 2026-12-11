# Bounded T4 cost exploration on micro4

This is a new, default-off policy experiment. It does not revise R8 job080:
that complete COST_BY_WIDTH treatment was2.44% slower and had only one usable
T4 sample before either warm request. Both failures retain their frozen verdict.
The changed hypothesis is that a limited intervention can train the measured
T4 price which the affine fallback did not visit enough to learn.

## Runtime contract

`STRATA_DFLASH2_EXPLORE_T4=1` requires COST_BY_WIDTH=1, MICROPIPE=4,
adaptive real DFlash2, spec8, PW0, single-stream PP4 split10,20,30, and Qwen4
geometry. Tree, lookup/chain, recording and replay do not combine with it.
Default affine scoring and default per-width scoring retain their original
`choose()` implementation. Only the opt-in wrapper can intervene.

An eligible choice has at least three actual proposals available. The first
16 eligible choices use ordinary scoring. Starting with eligible choice17,
the wrapper may select three proposals (T4) when the ordinary selection differs
and T4 still has fewer than three usable timing samples. Later interventions
are at least16 eligible choices apart:17,33,49,65 if each opportunity is used.
Short prefixes retain ordinary scoring and do not advance that spacing count.
Natural T4 visits train the same median and are not interventions.

At most four interventions occur during one policy instance's lifetime.
Greedy and sampled requests already have separate process-local policy
instances. Request/reset/hot-cache boundaries preserve the learned timings,
spacing and spent budget. A pending unexecuted proposal is abandoned at the
request boundary; its count remains spent, while no elapsed time is invented.
An actually truncated T4 choice is not recorded as a completed T4 intervention.
These are host state semantics, not hardware STOP/state qualification.

The wrapper stops future interventions once their cumulative observed verifier
cost reaches150ms. This is measured run+commit/output, excluding next-draft
time, and is charged only when the pending T4 choice executes. It is not a
preemption deadline: one running verifier call can cross150ms. The experimental
screen rejects any such overshoot. The hard work bound is four interventions;
there is no claim of a hard real-time latency bound. Insufficient proposals,
spent count, elapsed budget or a trained T4 price all fall back to ordinary
scoring. Exact target acceptance remains unchanged; no future target labels,
held-out acceptance labels or external hardware priors enter the policy.

## Frozen first-screen criteria

The next packet, when built and explicitly queued by the owner, will run four
fresh processes OFF–ON–ON–OFF on the same candidate ELF. OFF is the installed
affine production policy. ON enables the complete width-median plus bounded
T4 exploration treatment. This tests that treatment against the actual selected
policy; it is not an isolated comparison of the median estimator.

Every process runs actual AgentOps request2 then18 at cap512, keeping only
within-process policy learning. Native target IDs, input/work/finish and paired
PP read/checkpoint geometry must match. A/O and width trajectories may differ.
Advance to a separate full28 canary only if all of these conditions hold:

- Pooled TG ratio at least1.02, each ON warm-request TG latency no greater than
  1.01×the mean OFF warm latency, and pooled PP latency ratio no greater than1.02.
- Both ON policies have at least three actual usable T2/T3/T4 timing samples
  before the warm request. Log readback establishes the used model, not an
  aggregate visit count. An untrained width remains inconclusive.
- Each ON policy has at most four lifetime interventions, no timing/accounting
  inconsistency, and no more than150ms cumulative observed intervention cost.
  There are no additional interventions once T4 is trained. Budget overshoot
  or training failure cannot be hidden by a favorable pooled rate.

Thresholds are fixed before device results. The screen does not authorize
production, full-model quality or350K capacity. Any positive candidate still
needs its own source/ELF state, STOP/reset, full28, live AgentOps and installed
qualification. No GPU execution is claimed by this CPU prototype.
