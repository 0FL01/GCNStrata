# Goal: Tideglass Inkling weight acquisition and inspection

Status: complete
Source: user request, 2026-11-25; [Tideglass v2.1 GGUF](https://huggingface.co/MECHUK/Tideglass-Inkling-2-Mini-Unbound-v2.1-GGUF)
Last updated: 2026-11-25

## Objective

Acquire, verify and inspect the named Tideglass GGUF on benchmark host without changing production.

## Execution Directive

Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes

- R1: Acquire the exact published main GGUF, preferentially reusing unchanged local weights.
  - Source: user request to download quickly because weights duplicate existing ones.
  - Acceptance: independent file on benchmark host with published size and SHA-256 `7af63a2c9362f0ac6fc708443348ead5dbfcb7ecde8cd454ea3572c68864aa72`.
  - Primary evidence: size, SHA-256 and GGUF metadata.
  - Status: verified
  - Evidence: `/home/bench/strata-rd/tideglass-20261125/acquisition-receipt.json`: size 15,537,527,488 and published SHA-256; file stat independently confirmed. Downloaded via background aria2c after delta HTTPS failed.
- R2: Inspect the downloaded weights and report their composition and compatibility evidence.
  - Source: user instruction: «веса в проде пока не менять, тупо качай и гляди на веса».
  - Acceptance: report the verified model identity and GGUF tensor types, architecture and differences from current model where established.
  - Primary evidence: GGUF metadata and tensor inventory of the verified file and current model.
  - Status: verified
  - Evidence: same receipt records `inkling2_loop`, GGUF v3, 704 tensors, 539 payload matches and 165 differences versus base. All tensor names/shapes match; 117 types differ. Type counts (base → Tideglass): F32 478→478, BF16 0→32, Q4_0 162→57, Q4_1 3→3, Q6_K 13→1, Q8_0 48→133.

### Constraints

- Any download exceeding 10 GB must use `aria2c` in the background, per user.
- Never change/delete existing model weights. Keep existing production files and explicit compose backup for manual rollback.
- Do not switch weights, stop/restart production, run GPU qualification, or change the production JSON/compose. Do not expose secrets.

### Non-goals

- Upstream model modification, production rollout or automatic model/profile switching.
- Claims that the modified model is numerically or behaviorally identical to its predecessor.

## Change Envelope

- Target: the named pinned GGUF and task-specific acquisition/inspection artifacts.
- Paths: `/home/bench/models-nvme/` (new weights only), isolated `/home/bench/strata-rd/` artifacts and this goal.
- Do not alter existing weights or unrelated dirty worktrees; no credentials in outputs or artifacts.

## Current Checkpoint

- Closes: R1, R2
- Closure: published verified GGUF and receipt; no further action in scope.

## Current State

- Resolved: published GGUF `/home/bench/models-nvme/tideglass-inkling-2-mini-unbound-v2.1/Tideglass-Inkling-2-Mini-Unbound-v2.1.gguf`, revision `0c20059bb4a345278e73cf1f9fdc320617f46cc1`, SHA `7af63a2c9362f0ac6fc708443348ead5dbfcb7ecde8cd454ea3572c68864aa72`. Existing vision projector hash matches the published one. NVMe free space 44 GiB.
- Last relevant evidence: acquisition receipt and GGUF comparison; production is healthy and still reports `Inkling-2-Mini-Q4_0`. Compose SHA `ce726e8483ec34a27baf86cdf92a72403f5743e3487e7847abd2757739942366` and original config SHA `689809543fad033a53a036cb947e12e2a1012e8bbbf2ce9769643ad83ef05210` unchanged.
- Blocker: none.
- Next: none; user explicitly deferred production changes and GPU tests.

## Material Decisions

- 2026-11-25: User approved validation and rollout with rollback; for downloads over 10 GB use background `aria2c`.
- 2026-11-25: User superseded rollout: only download and inspect weights; do not change production. The >10 GB background aria2c constraint remains.

## Checkpoint History

- 2026-11-25: planned pinned-revision, hash-verified delta acquisition; existing `hf_xet` cannot be assumed to reuse a plain local GGUF.
- 2026-11-25: R1 delta scan found 539 matching payloads, but HTTPS failed at the first changed range. Started background aria2c fallback; inspect documented jump proxy if direct connectivity does not recover. R1 remains pending until full SHA verification.
- 2026-11-25: R1 and R2 complete: full aria2c fallback downloaded and SHA-verified; metadata and payload comparison recorded in the acquisition receipt. Production config remains unchanged and service healthy; no GPU testing by this task.

## Completion

- Resolved outcomes: exact file acquired and inspected; no model switch.
- Commands and artifacts: background aria2c; acquisition receipt and independently checked file size, service state and config hashes as above.
- Constraint and diff-scope check: production configuration and old weights untouched by this task; no GPU qualification. Download exceeded 10 GB and used background aria2c.
- Final status: complete.
