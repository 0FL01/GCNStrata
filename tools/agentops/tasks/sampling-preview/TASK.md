# Preview the worker's sampling pool

The generation debugger needs to show which tokens could be drawn next, without actually sampling. Implement `solve(request)` in `app.py` only.

`weights` lists nonnegative integer weights by token ID (zero-based position). Discard zero weights and any IDs in `blocked`. Rank the rest by decreasing weight, breaking ties by smaller ID. Keep the first `top_k` candidates, or all if `top_k` is zero.

Apply nucleus filtering to this reduced pool. In rank order, keep the shortest prefix whose combined weight reaches at least `p_percent` percent of the reduced pool's total. The cutoff is exact; do not round probabilities or extend the prefix for ties.

Return an object with `ids` (selected token IDs in rank order) and `mass` (the sum of their original weights). If nothing is eligible, return empty IDs and zero mass.

Inputs are valid. There are up to 256 weights, each at most 10^16. `blocked` lists up to 256 valid IDs and may repeat them. `top_k` is an integer from 0 to 256 and `p_percent` is an integer from 1 to 100.

Inspect only relevant files in this task workspace, including `examples.json`. Do not list system directories or collect machine or time metadata. Run `python3 -B test_public.py` and call `check` on the final edit. Both must pass.
