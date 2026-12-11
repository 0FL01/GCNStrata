# Goal: 262K effective agent context on the MI50 remote

Status: complete
Source: user approval on 2026-11-29 to implement the preceding RECON proposal, update `~/.config/opencode/opencode.jsonc`, and commit/push that configuration after `git pull --rebase`.
Last updated: 2026-11-29

## Objective
Qualify and manually deploy Qwen3.8 B3 with 393216 state capacity / YaRN 1.5, then retain the client's 64000 output allowance and 28000 compaction buffer while moving its estimated compaction threshold to 262144.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes
- R1: Qualify the approved extended server context and manually deploy it if successful.
  - Source: user approval of the RECON proposal; repository deployment rules.
  - Acceptance: production is healthy at 393216 / YaRN 1.5 with the qualified V7 ELF; long input, summary/continuation, authenticated smoke and unauthenticated rejection succeed. Restore the prior deployment if qualification fails.
  - Primary evidence: recorded runtime configuration, startup/memory observations and request receipts.
  - Status: verified
  - Evidence: `artifacts/context384-20261129/qualification.jsonl` (262416 / cap64000, 297478 beyond native, summary and continuation), production health/SHA and auth text/tools/401 in `production-smoke.jsonl`; new JSON b51676d6, compose 82f4126f. Explicit baseline backup `compose.yaml.before-context384-20261129-190525`.
- R2: Update the remote provider's OpenCode limits without removing the approved reserves.
  - Source: user request to fix `~/.config/opencode/opencode.jsonc`.
  - Acceptance: `Llama-L/current` resolves context 393216, input 290144, output 64000; global buffer remains 28000; client context/compaction check succeeds against the qualified server.
  - Primary evidence: effective OpenCode model limits and client compaction/continuation receipt.
  - Status: verified
  - Evidence: `artifacts/context384-20261129/opencode-client.json`: actual input 263232, requested remote compaction completed on 263817 input positions, new continuation 1158 input with all three exact handoff identifiers; limits 393216 / 290144 / 64000 and buffer 28000.
- R3: Pull/rebase first, then commit and push the global configuration change.
  - Source: explicit user instruction.
  - Acceptance: the narrow global configuration commit is on its upstream branch, unrelated changes preserved.
  - Primary evidence: Git pull, commit and upstream equality.
  - Status: verified
  - Evidence: clean `~/.config/opencode` main; `git pull --rebase` fast-forwarded 21b1737 to 15b80f0 before implementation. Commit `4a117940c3c7ad76bce2dfe9d43945716017108f` changes only two limit values; push succeeded, HEAD equals origin/main, worktree clean.

### Constraints and Non-goals
- Preserve model weights, qualified ELF, INT8 KV, 32768 residency, existing performance flags, secrets and host memory locks / `pci=noats`.
- Read exact runtime files before editing; create a new JSON, back up compose, and keep deployment and rollback manual.
- Stop production only after checking traffic, GPU use and test ownership; never run production and a GPU lab together. Restore a healthy deployment before completion.
- Do not commit secrets or pre-existing control-repository changes. No unrelated source optimization, model conversion, downloads, or automatic switching/rollback.

## Change Envelope
- Remote: new JSON derived from current V7 production config, compose selection and backup, isolated qualification scripts/receipts under `~/strata-rd/context384-20261129/`.
- Local control repo: this contract, narrow runbook update and sanitized qualification receipts under `artifacts/context384-20261129/`.
- Global config repo: only `Llama-L/current` context/input limits in `opencode.jsonc`; existing output cap and compaction buffer unchanged.
- No engine source changes expected. A concrete qualification blocker requires recording the smallest necessary replan before any code change.

## Current State
- Baseline: V7 e65bb8ed, ELF SHA256 `29c7b518489c4dc812c662e48886fe9bb2b6c811b94a4f17c10222edc827be1c`, capacity 262144, unscaled RoPE.
- RECON: native model length 262144; larger state supported, YaRN must be explicit. Source estimates are not measured peak-memory qualification.
- Runtime: qualified candidate manually deployed, healthy, old lab stopped before startup. ELF and all non-context/YaRN configuration remain unchanged.
- Global configuration is live, validated, committed and pushed. Real OpenCode compaction/continuation passed; all required outcomes are verified.

## Current Checkpoint
- Closed: R1/R2/R3. No further implementation work.

## Completion
- Qualified and deployed unchanged V7 ELF at 393216 / YaRN 1.5; production smoke, auth/401 and live SHA passed.
- Actual OpenCode client retained the ledger facts through a completed remote summary and reduced input from 263232 to 1158. Initial reply contained only the stop code, not the other two identifiers recovered after compaction.
- Global pull/rebase preceded edits; commit `4a11794` is pushed and the global worktree is clean. Output cap and compaction buffer unchanged. No model weights, secrets, engine source or host memory-lock settings changed.
- Existing unrelated control-repository modifications remain untouched and uncommitted. Functional qualification is synthetic; this is not a broad YaRN quality/performance claim.
