# Qwen4 causal draft-tree discriminator

The executable `dflash2_tree_study.py` tests a narrower hypothesis than a new
inference engine: can the existing DFlash2 candidate/selector scores spend a
fixed target-row budget on branches that contain a longer correct prefix?
The retained result is `receipts/dflash2-causal-tree-row18.json`.

## Inputs and causal boundary

The study reuses the mixed Q4 / Q8-head capture from 64 overlapping anchors of
one actual AgentOps request. Before scoring a tree, it independently reconstructs
all 448 native draft selections from the captured unary scores and selector
codebooks. Every proposed topology is then frozen using only the current anchor,
the native sixteen candidates at each future depth, and the selector edge scores.
The future target tokens are passed only to the separate scoring function.

The allocator uses a fixed temperature of one, conditional softmax over the
sixteen candidates, and a maximum cumulative-prefix-probability frontier. It has
no fitted parameters. Its expected-prefix objective is an exact property of this
finite Markov proposal model; it is not a calibration claim about target token
probabilities. Host tests also verify prefix closure, ancestor-only masks, and
the selected path's canonical order.

## Observed discriminator

Among 63 first rejections, 31 correct target tokens are the selector's second
choice, 41 are in its first four choices, and 47 are in its first eight. Sixteen
are outside the native sixteen-candidate set. This supports testing branches
within the existing candidate set. Earlier larger-head and two-pass controls are
separate experiments and are not repeated by this study.

With eight total target rows, including the pending anchor, the tree contains
24 more accepted tokens over these 64 anchors. Twenty anchors improve, three
regress, and 41 are unchanged. The mean `accepted + 1` output proxy is 3.390625,
versus 3.015625 for the native linear proposal at the same eight-row budget
(+12.44%). With four rows it is 2.78125 versus 2.671875 (+4.09%). Budgets twelve
and sixteen reach 3.6875 and 3.875, but use extra target work that this study does
not price and exceed the current narrow verifier's eight-row limit.

These are overlapping observations on one trajectory, not independent held-out
requests or a corpus throughput measurement. The accepted-token proxy does not
include tree GDN state storage, QSA visibility, extra commit work, or a changed
verifier latency. A device implementation must prove each node equivalent to its
independent linear parent path and measure those costs before an E2E claim.

## Reproduction

Run the four CPU tests directly with Python. The study's `--help` describes its
pinned capture, mixed-arm binary, selector-book GGUF and output arguments. Raw
prompts, token IDs, per-anchor cases and weight files remain private; the public
receipt contains their hashes and aggregate results only. NumPy performs the
bounded CPU analysis, with two BLAS threads in the retained run.
