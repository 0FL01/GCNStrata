# Qwen4 DFlash observed prefixes and per-width cost

`STRATA_DFLASH2_COST_BY_WIDTH=1` is an opt-in experiment for the existing
`STRATA_DFLASH2_T=0` policy. It keeps the B8 drafter call, proposals, margins,
conditional acceptance learner and target exact-match rule. It changes the
cost estimate used to choose the prefix offered to the verifier.

## Why this experiment exists

The qualified full-width Q8 replay generated 12,993 tokens in 4,547 windows:
2.85749 emitted tokens/window. It offered 10,495 draft tokens and accepted
8,472. The apparently high 80.72% acceptance is selected by the policy. There
were 397 noninitial T1 windows and 2,514 windows whose accepted prefix ended at
depth 1–6 because the remaining suffix was not offered. Those suffixes have no
observed target labels.

The retained fixed-B8 replay on source `2a745735` generated the same 12,993
target token IDs in 3,711 windows: 3.50121 emitted tokens/window. Its raw accepted
prefix histogram for lengths 0 through 7 was
`[920, 789, 535, 350, 231, 183, 137, 538]`. Each of its 3,683 noninitial windows
offered all seven drafts, so there is no policy censoring before depth 7.
Raw acceptance can extend beyond the final EOS/output-budget boundary; it
exceeded emitted non-anchor tokens by 54 in that arm.

These are different anchor trajectories and different verifier builds. The
fixed-B8 histogram is an observed yield, not a universal drafter quality bound
or a counterfactual speed prediction. Its observed 3.50-token yield would
require a whole round at most 17.51 ms to reach 200 t/s. The old fixed-B8 timing
cannot price the new Q8 or EP kernels.

The existing policy reports an affine W(T) for every T. A line cannot represent
a width-specific occupancy or dispatch cliff. The new mode makes that
assumption testable without changing model weights or using future target
tokens. Exact request/hash/counter closure is recorded in
`receipts/dflash2-actual-prefix-accounting.json`; the parser is
`analyze_dflash_policy.py`.

## Cost model and diagnostics

The mode is restricted to native Qwen4 DFlash with adaptive T. It rejects
lookup/chain proposals and replay files whose real confidence margins are not
available. Values other than literal `0` and `1` are rejected. Unset/zero
preserves the old affine arithmetic and observation order.

The initial request/merged-prompt window is not a timing observation in the new
mode. For every width, its first later observation is also excluded because it
may construct a graph. After three further observations, the price is the
median of at most the last nine positive finite observations at that width.
A single later stall cannot dominate the price, while a persistent genuine
cost change replaces the older samples. Before that threshold, the original
affine model supplies a fallback. The policy does not force exploration;
unvisited widths remain estimates and are visible as zero samples.

The measured interval is the existing run-through-commit/emit interval, before
the next draft call. Only the opt-in mode observes the completed interval
before selecting the next prefix. The old mode retains its previous one-round
observation lag. Context feeding is unchanged. Its per-kept-token cost is not
folded into W(T); clean TG and TTCR remain the performance gates.

A per-request diagnostic line now reports noninitial window counts and raw
mean interval by T, in both modes. These means can include graph construction
and stalls; they are not claimed to be clean warmed kernel timings. The new
mode also reports cumulative post-first-visit sample counts, with a separate
policy state for greedy and sampled requests. Its estimate uses the latest
nine samples, not the entire cumulative history. No per-window I/O or profiler
fast-path change is introduced.

## Validation and next gate

`test_dflash_cost.cpp` covers cold-width exclusion, isolated stalls, sustained
latency increases/decreases, nonlinear width choices, availability bounds and
acceptance censoring. Its `--signature` path is compiled against both the
parent and candidate headers with the same compiler: 50,000 deterministic
observations produce identical default-mode choices, costs and probabilities.
The byte-level signature is a same-compiler comparison, not a portable
floating-point ABI promise.

The runtime build changes `generate.cpp` and a host policy header only. It is
separate from the frozen EP `c7165ab` packet. The native harness must explicitly
admit the new environment transition. Device gates are same-ELF off/on actual
AgentOps replay with exact emitted IDs/work, per-width coverage and cost
diagnostics, then state/restore/STOP/capacity and live TTCR qualification if the
full replay improves. No device or production gain is claimed by CPU tests.
