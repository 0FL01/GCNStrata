# Full40 concurrent rank ownership prototype

This default-off executable path is an architectural discriminator. It is not a
qualified production profile. The target remains a 10–15 ms verifier window,
real AgentOps quality, all 10240 resident experts and 350K context.

`STRATA_Q4_RANK_OWNED=1 STRATA_Q4_FULL_OWNED=1` enables four ordered full40
graphs. Every rank executes HC0, mixer, HC1 and routed/shared MoE for every
layer. The transient four-stream residual is cached and replicated; GDN state
retains paired key/value heads per rank across windows. Canonical QSA KV and
the PLE history remain on their existing owners. Canonical prefill is unchanged.

HC down owns 64 complete BF16 rows with the original 8192-element dot; HC up
owns 512 contiguous features in each of four streams. Norm materializes the
entire pending residual update once. Up never applies it a second time. Routed
and shared GU own 128 complete rows; down owns 512 complete output rows.
Whole Q8 blocks are gathered between GU and down; the native top8 slot order
and shared add are retained. The owner borrows its original expert blob;
foreign ranks keep packed quarters. Banks are copied and byte-proved against
resident original addresses before activation.

Each collective writes an uncached receive plane and copies the result to its
local cached consumer. Every layer/half/role has a distinct receive plane
through whole-window completion. A fast rank cannot overwrite a slow reader's
mailbox. The four composite graphs order the same forty layers without the
previous PP stage barriers or per-operator owner return. QSA broadcasts its
complete mixer output; PLE broadcasts the post-PLE residual. The final owner
imports the last pending residual/output/injection into the original head.

Request import/export uses the previously qualified generation lifecycle and
remains inside TG timing. Errors observed by the coordinator refuse the window. Expert
source slot/address closure is checked at import and every launch. The new
mode refuses incompatible routing, QFUSE, HC quantization, side experiments,
nonresident execution, Cvec, tree and micro schedules rather than falling back.

## Budget and falsifier

`bench/qwen4_decode/full_ownership_budget.py` accounts for 251166720 bytes of
new HC/shared/router banks per rank, separate foreign expert banks, phase
buffers and original canonical state. The logical cross-rank payload is
21645312 bytes at T4 and 43290624 bytes at T8, excluding flags and physical
transaction overhead. No unmeasured link rate is converted into a speed claim.
There are 322 distinct full-path phases plus 30 GDN Q8 phases; collective and
small-grid cost can defeat otherwise parallel matrix work.

The older GDN-only path preserved full canonical state but lost 0.684 ms per
warm T4 window and paid 27.829 ms boundary work per warm request. This candidate
must remove a material amount of whole-window latency, with boundary work
included. The newer qualified PP4 micro schedule is the practical performance
control; a same-ELF OFF/T1 arm remains necessary to diagnose arithmetic and
portability independently. A component improvement is insufficient.

Before a production proposal: exact actual T1/historical tokens, full canonical
state fingerprints and accepted-prefix/rollback/STOP/reset/park, odd widths and
EOS, 350K capacity with reserve, full actual28 and real same-head AgentOps are
required. CPU layout/admission checks and compilation are not these gates.

## First complete hardware discriminator

Source `0ea16f317ceeb8cfe8d5090e4129812cb6d15fd8`, ELF
`a005e69605c09b57d3b589d50d31602f1562b6bb1020dde9bb78d02d82983d39`,
passed the original-target T1 and fixed-T4 two-request screens. Each arm matched
all 256 historical output IDs and target work. T4 also matched A159/O288.
All four GDN, HC/shared/router and foreign-expert bank proofs and both request
generation import/export pairs were observed.

The result is negative. At T1 the warm second TG rose from 1938.6 to 3031.2 ms.
At T4 the warm noninitial window rose from 27.042 to 37.680 ms; warm TG rose
from 1570.4 to 2149.1 ms. Pooled TG fell from 73.6627 to 55.3011 t/s. The
27.942 ms request boundary cost is included in TG; removing it would still
leave 550.758 ms extra latency on the warm request. This is an ownership and
collective cost problem, not an export-timer artifact.

These are frozen native AgentOps screens, not live qualification, full state,
350K capacity, or a comparison against the newer best PP4 micro schedule. Keep
the unchanged 352-phase path parked. Combining the payload and publication,
then the wait and cached copy, is a separate hypothesis: it changes graph node
count while preserving payload words and ownership. It requires its own
four-GPU transport oracle and same-ELF whole-window comparison.

The source's `finish()` checks the device error word. A late cancellation after
the last successful wait is not separately proven to set that error word;
its guard and lifecycle proof remain required before any production proposal.
See the exact evidence and scope in
[`20261210-full40-persistent-ownership-screen.json`](../bench/qwen4_decode/receipts/20261210-full40-persistent-ownership-screen.json).
