# Fixed red224 phase diagnostic

The phase v2 installation passed its resident-bank check and own26 text replay,
then failed the unchanged red224 color predicate. It restored exact e12.
The original helper persisted nothing before that predicate, so its actual
answer is unknown. The retained32-token `length` result alone cannot explain
the failure: the predicate accepts both `stop` and `length`.

`vision_observed_probe.py` runs the same request through the exact frozen
AgentOps transport. It tees parser input into a private SSE file and writes the
parsed response before reading final metrics, checking accounting, or applying
the color predicate. It preserves partial SSE on transport/parser failure.
Output files are exclusive, synced writes; existing evidence cannot be replaced.
No credentials or HTTP headers are written. The caller owns the isolated
loopback endpoint and campaign lease. This helper starts no service.

The fixture remains the pinned224px red PNG. The original prompt,32-token cap,
greedy sampling, seed1234, disabled thinking and disabled checkpoint are fixed.
The original color predicate and no-expert-streaming check are unchanged. A
semantic failure still exits1; an infrastructure/accounting error exits2.
The caller must retain both arms even if one has a semantic failure.

## Prospective paired scope

Use the actual recovered e12 identity as the campaign selection. Run separate
owned endpoints for exact e12 and exact phase96d/53630831/cb80, with identical
renderer, vision encoder/projector, fixture, request and fresh process history.
Both use all four GPUs exclusively and retain startup banks, raw SSE, parsed
response, native accounting and cleanup. Pin the actual selected e12 guard
separately from the uninstalled phase experiment.

This first pair diagnoses the fixed request in a fresh process. It cannot erase
the original v2 failure, which occurred after26 replay requests. If both fresh
arms pass, a separately frozen sequence may replay that exact preceding request
corpus before the same32-token request. Different budgets or prompts, if ever
needed to identify a failure mechanism, are separately labeled diagnostics.
They cannot satisfy the original32-token functional gate. No response or
promotion result is inferred from these CPU tests.

## CPU closure

The first CPU admission evaluates the original probe's request expression using
the actual pinned PNG and proves identical encoded request bytes. It also
compares the color predicate AST directly with the original helper. Four tests
cover nine semantic boundaries, failed-answer retention before metrics, exact
SSE-parser results, partial malformed-stream retention, parser restoration and
exclusive output creation. Hardware execution is a later campaign-owned step.

## Isolated worker driver

`vision_paired_gate.py` binds the literal selected e12 and experimental phase
identities to the fresh campaign and its target pin. It requires a descendant
of the all-four exclusive worker reservation and inherited installed locks.
Each arm gets a distinct immutable manifest and a sequential owned container;
no selected service is started or changed. Compose retains the selected image,
model and vision configuration, converts mounts to explicit read-only binds,
uses an owned loopback port, and preserves the credential binding in memory.
Existing pinned HTTP ownership, actual-process/config snapshots, diagnostics
and guarded cleanup helpers are reused.

These are explicitly diagnostic arm manifests, not AgentOps qualification
packets. The baseline arm runs exact e12 and the phase arm changes only the
phase control and its exact ELF. Both must start with zero preceding inference
requests. A semantic FAIL is recorded and the second arm still runs; transport,
accounting, ownership or cleanup errors stop the pair. Completed measurement
can contain a failed color verdict and never authorizes promotion. The complete
input closure is rehashed before and after the pair.

The first paired driver packet was not hardware-admitted: its runtime registry
comparison omitted the worker-normalized empty `labels` list. Its source,
plan and CPU-only attempt remain immutable. The v2 driver requires the exact
normalized three-field resource descriptor, while the declared job still has
only `gpus` and `exclusive`. Concrete CPU admission parses that exact draft
through the current campaign worker before publication. V2 also retains the
raw private Docker-exec stdout envelope before exit and JSON checks, so a
malformed transfer cannot silently discard its diagnostic bytes.

V2 also remained unsubmitted after review found the canonical KFD status was
`OWN_DEVICES_EMPTY`, while the new wrapper expected `EMPTY`. V3 binds the
actual status explicitly and executes the pinned resource helper's empty
branch on a CPU registry fixture before submission, rejecting a wrong device
set and a remaining own holder. This validates the status contract; it does
not substitute for actual post-request GPU cleanup. Both earlier packets and
the review that superseded v2's publication approval remain intact.

## R14/036 retained fixed32 regression

The reviewed v3 pair completed with worker exit0, no timeout and clean owned
container/KFD teardown. The original32-token request bytes were identical in
both fresh-process arms: e12 passed the unchanged color predicate and phase
failed it. Both generated32 tokens and ended with `length`. The baseline
mentioned a solid red square inside a visible analysis-style preamble; phase
was still paraphrasing the request and had not emitted a color. Both emitted
that preamble despite `enable_thinking=false` and the one-word instruction.

This is evidence of the fixed32 trajectory regression. It does not establish
whether phase would recognize the color later. No longer completion is used
to replace the failed production gate. The original v2 installed failure
after26 text replays remains retained separately from this fresh-process pair.

`recompute_vision_paired.py` rehashes113 pinned input and raw files, reparses
both SSE streams with the frozen protocol, recomputes native accounting and
the original predicate, checks identical request bytes and stable process
bindings, and reconstructs the full phase bank witness byte-for-byte. The
40-file private run archive includes both raw transport envelopes, SSE and
parsed responses. CPU-only v1/v2 wrapper admission failures remain immutable.

The public receipt is
`receipts/20261210-r14-fixed32-phase-vision-paired.json`. Phase remains
unqualified for production. The next runtime direction is an explicit
modality policy selected before prefill: phase arithmetic for text and
original expert arithmetic for an image-bearing session, sticky through
subsequent requests and SAVE/RESTORE. It must never reuse live KV/GDN state
created by the other arithmetic. This direction requires a fresh implementation
and qualification; it is not a gate exception.
