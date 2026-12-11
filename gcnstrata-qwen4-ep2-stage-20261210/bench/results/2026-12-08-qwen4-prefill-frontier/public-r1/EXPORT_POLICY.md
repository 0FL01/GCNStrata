# Public export field policy

Scope: this newly constructed delta relative to canonical source
`20f1deab2a8a4a180417363cc766913a901f1d10`. Previously published repository files
are not rewritten or deleted. The owner journal and raw evidence are retained
privately. Publication of this delta remains a separate owner action.

## Admitted fields

- Public source commit and native ELF SHA256 identities.
- Public model name, quantization inventory, geometry and hardware class.
- Logical numeric execution/sampling/cache policy and explicitly enumerated
  public optimization controls. Null controls mean omitted, not textual zero.
- Aggregated or per-context-length PP/TG, generated/fresh/reused token counts,
  request counts, repeat order, correctness counts and scoped pass/fail states.
- Original user goal text, preserved byte-for-byte; public technical decisions
  and clearly bounded interpretations of these allowed measurements.

## Excluded from this new delta

Operational paths, private deployment/selection bindings, host identifiers,
container commands, process command lines, environment/config dumps, secrets,
raw observations/manifests, private AgentOps fixture/task/turn identities,
prompts/responses/token sequences and their derived hashes. Input/bundle/log
manifest hashes are not a substitute for redaction and are excluded as well.
Operational staging/rollout helpers and the private qualification exporters
remain private. This small export does not add HTTP/vision drivers.

## Construction and audit

The receipt is built field-by-field from allowlisted numeric/scoped values.
It does not copy a raw dictionary and then delete a few sensitive keys.
AgentOps results are aggregated across request sequences; no per-turn rows are
published. Raw correctness comparisons remain private and the admitted pass
conditions are unchanged.

The local audit checks the exact new-file allowlist, canonical parent, preserved
original goal text, allowed full source/ELF digests, absence of new operational
bindings or non-allowlisted digests, and recomputes all numerical claims against
the owner evidence. Audit inputs and the detailed audit receipt remain private.
The native JSON preserves its historical pending boundary. Separate service
and production receipts record the subsequently completed gates.

The seven new publication files are:

- `native.json` — allowlisted native result.
- `README.md` — measurement method, findings and limits.
- `EXPORT_POLICY.md` — this field policy.
- `http-vision.json` — allowlisted isolated service result.
- `production.json` — allowlisted actual running-service result.
- `HTTP_VISION.md` — service methodology, scoped findings and limitations.
- `docs/goals/2026-12-08-qwen4-prefill-frontier-public.md` — public journal copy.

The existing goal map receives the frontier checkpoint link and status; the
ledger receives one appended R1 entry. Earlier records remain unchanged.

No numerical, lifecycle, hardware-admission or recovery gate is relaxed by the
public export. Reproducible conclusions are published at their qualified scope;
private raw evidence is retained for owner review.
