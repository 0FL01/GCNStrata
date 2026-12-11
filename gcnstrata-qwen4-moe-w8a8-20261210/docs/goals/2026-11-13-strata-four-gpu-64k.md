# Goal: Strata four-GPU deployment and 64k comparison

Status: completed
Source: user 2026-11-13 requests four-GPU Strata with the same model and 64k workload; latest continuation requires a four-GPU benefit without performance regression, permits runtime modifications for demonstrated defects, re-allows subagents, and proposes equal GPU clocks as a possible diagnostic. The original DIRECT-only stage is completed history.

## Frozen contract
- R1: Verify current binary supports four stages and select the existing placement mechanism. Evidence: native startup/logs and actual GPU workload, not open device FDs alone.
- R2: Matched saved 65536-input/512-output native workload on two and four GPUs, same image/model/weights/sampling/context; report raw PP/TG, median, per-card load/VRAM and limitations. Fresh engines, no prompt reuse; two runs/arm unless a concrete failure blocks qualification.
- R3: Deploy the qualified four-GPU configuration using existing compose/config only, preserve rollback; otherwise restore known-working two-GPU production and document blocker. Do not claim balanced use or stability when unproven.
- R4: Resolve the observed four-GPU repeatability/performance blocker using evidence-driven configuration or a minimal owner-level runtime fix for a demonstrated defect. Acceptance: bounded matched current two-GPU versus four-GPU measurements on the same 65536/512 workload, no median PP or TG regression and an improvement beyond observed run variation in at least one, meaningful work on every card, repeatable same-arm output/MTP and no new hardware/RAS errors. If the allowed narrow changes cannot meet this, report the exact remaining cause/limitation instead of weakening the criterion or silently broadening into a pipeline rewrite.

## Override 2026-11-13 (user: fast mode)
User instruction: cut process and checks, find the solution fast, risk accepted. This supersedes the one-variable/Pareto/escalation rules above and the handover's stop. Clock/voltage table writes, production stops and runtime switches are allowed without separate approval. Still in force: no secrets in output, no model-weight changes, restore production after each test.

Target unchanged: four GPUs, same model and 65536/512 workload, repeatable output, no PP/TG regression versus two GPUs.

### Findings after resume
- Four GPUs with `STRATA_VERIFY_ALL_RESIDENT=0`: `DONE nonfinite` at the first decode window (run-20261113T143019Z).
- Same plus `STRATA_DBG_NAN=1`: run 1 finite, 512 tokens, MTP221/273; run 2 native engine GPF in libc during prefill (run-20261113T144011Z). Debug mode itself logs `gr_write` stream-capture errors, so the crash is not clean evidence.
- Undervolt goal already recorded the same symptoms on 0b/0e alone (two GPUs, normal pipeline): `DONE nonfinite` at 925 mV, divergence from output index 20 at 925/950 mV. First pair at 925 mV is repeatable. Tables differ only in gfxclk levels 3-8 (1316..1700 vs 1300 MHz) and the 0x3f2 maximum. Working hypothesis: second pair miscomputes at 1700 MHz under undervolt; not a Strata four-stage defect.
- `compare.py --equal-tables` (run-20261113T151251Z): first pair's exact live table written to 0b/0e (all four 1300 MHz / 925 mV). Two four-GPU serial runs: identical output, MTP216/271, PP1148.10/1134.22, TG45.16/44.16. Hypothesis confirmed.
- The qualified binary is newer than the source tree: it pipelines N stages. The earlier forced `--pipeline-windows 0` for four GPUs came from stale source.
- `compare.py --four-pipe` (run-20261113T152512Z): four GPUs, `--pipeline-windows 2`. PP1143.33/1098.45, TG60.28/56.13, identical output (also identical to the serial runs), MTP208/271, no kernel/RAS fault. Versus two-GPU medians 644.39/54.85: PP +74%, TG +6%. Mean busy 60/64/71/77%, peak junction 50-55 C at fan100.

### Result: deployed 2026-11-13 15:36 UTC
- Production runs on four GPUs: `configs/unsloth-q2-k-xl-4gpu-20261113.json` (gpu 0-3, layer split auto = 12,24,36, pipeline 2), compose `HIP_VISIBLE_DEVICES=0,1,2,3`. Healthy; API smoke request ok.
- `/usr/local/sbin/gpu-duct-fan-control` now reads all four junction sensors.
- Rollback: `compose.yaml.before-4gpu-20261113`, `gpu-duct-fan-control.before-4gpu-20261113`, then `docker compose --env-file [private access path] up -d`.
- Not persistent: pp_tables reset to stock (1700 MHz / 1162.5 mV) on reboot; there is no tuning autostart. Four-GPU production at stock tables is untested.
- Local evidence: `artifacts/strata-four-gpu-20261113/final/`.

## Constraints / change envelope
- Latest user allows subagents. Remote runtime through mi50 MCP as radneon. No secrets in artifacts.
- Preserve current temporary voltage ceilings925/925/925/950mV unless the user separately authorizes a voltage change. An evidence-driven temporary clock-normalization experiment may be considered under the latest instruction; first prove the supported mechanism, preserve per-card rollback and all other fields, use the established exclusive-holder guard, and never add GPU tuning autostart. Equal clock ceilings do not establish synchronization or repair a missing event/wait.
- Runtime modifications are now allowed only for a concrete demonstrated in-scope defect. Existing owner: `/home/bench/strata`, especially actual qualified build provenance and split/pipeline code. No broad engine rewrite, new dependency/service/benchmark framework or unrelated numerical shortcuts. A missing optional four-stage pipeline is not automatically a bug.
- Existing native controller and hardware telemetry reused from `deploy/gfx906-baseline-20261113/baseline.py`; new remote experiment `deploy/four-gpu-64k-20261113/`, small local reproducible helper/results under `artifacts/strata-four-gpu-20261113/`.
- Fresh authenticated idle gate before approved production stop. Hardware/thermal fault abort and guarded restore; never auto-restart onto faulted hardware.
- Physical setup is operator-confirmed, outside scope. Fan100 for matched tests. Existing automatic cooling observes only 05/08; deployment must minimally account for all actively used GPUs without changing voltage persistence.
- Preserve foreign local `.opencode` changes and all existing remote Strata source modifications.
- If a code change is necessary, first establish the exact source and dirty-patch provenance of the qualified binary. Use an isolated worktree/snapshot and candidate binary path; never overwrite the qualified production binary or build an unrelated HEAD and call it a one-fix comparison. Escalate a material isolation/provenance blocker rather than guess.
- Pareto: reuse the existing comparison artifacts, do not rerun completed tests unchanged. One falsifiable control at a time, normally one repeat pair when determinism needs testing; stop after two successive checkpoints that do not change the in-scope action. No full clock/voltage/split matrix or unrelated stress suite.

## Plan / checkpoints
1. Snapshot current config/compose/binary and GPU tables. Current binary supports multi-stage split; four GPUs force pipeline-windows off, unlike production's two-stage pipeline. Use native auto placement, report this supported-runtime difference.
2. Matched 2/4 runs with per-card telemetry and native validity checks. Assess balance and bounded repeatability; output differences across different GPU placements are not automatically an undervolt diagnosis.
3. Only after successful four-card qualification, deploy separate config, adjust compose GPU visibility and minimal fan sensor coverage, validate health/placement; retain original configuration rollback. If blocked, restore two-card runtime without widening scope.
4. New continuation: distinguish same-image serial/pipelined runtime behavior from placement/clock sensitivity using the smallest diagnostic that changes the next edit. In particular, two GPUs currently use pw2 while four use pw0; clock metadata also reports1.70GHz for cards actually capped at1300MHz. These are hypotheses/known mechanism differences, not proven explanations of the token20 divergence.
5. Locate a reproduced cause before editing owner code. Prefer removing an unsupported setting, an explicit supported balanced split or reuse of an existing mechanism over a new runtime path. Review a proposed source fix and then actual diff narrowly; validate with the targeted reproduction plus the same workload. Final qualification uses a current matched two-GPU control, not an unqualified speed number or different output workload treated as equivalent.

## Current checkpoint (latest continuation)
- **Paused by explicit user stop/handover instruction, 2026-11-13 14:26 UTC.** Final handover: `docs/handover/2026-11-13-strata-four-gpu.md`. No further test/research authorized until user resumes.
- Closes R4 and unblocks R3. Attempt to resume the existing General-Sol executor was rejected by the tool (`permission.rejected: Permission denied: subagent`); no child work started. User explicitly selected DIRECT continuation. No subagents in this continuation.
- First control: two runs on the known-working05/08 pair, same config/clocks/voltage/workload but pipeline-windows0 instead of2. This separates serial execution-path sensitivity from the new pair/four-stage topology without changing two variables at once. No source/clock edits before this evidence.
- Serial control completed `run-20261113T140810Z/`, job1794586121342-154 exit0: PP643.484/641.407, TG43.867/43.958; both outputs identical, MTP218/272, restore passed. The serial path alone does not reproduce nondeterminism on05/08. Four serial is faster than two serial, but below current two-stage pipeline performance.
- Next smaller existing-mechanism control before any clock-table write: four GPUs at unchanged settings with only `STRATA_VERIFY_ALL_RESIDENT=0`. Source `verify.cpp`570–618 and actual four-run stderr show a separate zero-doorbell all-resident graph enabled when all24576 experts fit. Disabling it uses an existing supported switch; validate actual log path and repeatability, do not presume it is defective.
- That all-resident-off control was launched as job1794586878760-165, run `run-20261113T142047Z`, then cancelled at user request via SIGTERM. Exit130/KeyboardInterrupt, no completed result and empty hardwarefault list; this is not a hypothesis verdict. Guarded restore passed; at14:26:34UTC production healthy, normalfan active, only production container running. No clock/voltage/source edits, no four-GPU rollout, no further action after handover.
- Next: inspect only the relevant runtime/source provenance and formulate the first discriminating control; do not repeat the prior ABBA unchanged.
- Expected evidence: reproduced defect or a meaningful falsification separating runtime/pipeline behavior from clock/placement sensitivity, followed by one minimal edit/config candidate if supported.
- Escalate only a material choice or proven external blocker. Restore known-working production when no further approved experiment can proceed; never claim success from equal layer counts alone.

## Current state
- Initial local HEAD `0d6583e62274a1b39f0b9d909e8d40c01bd10d50`, foreign D `.opencode/agents/explore.md` and two untracked agent files untouched.
- Runtime healthy on 05/08, config `configs/unsloth-q2-k-xl-20261111.json`, same qualified binary. Prior second-pair 950 trials completed without hardware faults but outputs differed; this is a qualification risk, not established voltage causality.
- R1 verified: native four-GPU auto selected 12,24,36; all 48 layers covered, all four cards reached 100% sampled busy and held substantial model VRAM. Equal layer counts do not establish equal utilization.
- R2 verified for the bounded comparison: ABBA completed 4 native requests, each 65536/512, reuse0, finite timings, no hardware-monitor abort. Two-GPU repeats have identical output IDs and MTP219/271. Four-GPU repeats diverge at output index20 (MTP241/260 versus211/263), so reported four-GPU rates are observations, not correctness-qualified speedup.
- R3 blocked: four-GPU repeated-output mismatch prevents a qualified permanent deployment; cause not established. No source, compose, production model config, fan script or voltage settings changed. Existing two-GPU container and normal fan policy restored, health ok, same config/image/binary/table identities checked. Do not represent the requested permanent four-GPU deployment or equal compute utilization as complete.
- Experiment: `/home/bench/strata/deploy/four-gpu-64k-20261113/run-20261113T133500Z/`; local report `artifacts/strata-four-gpu-20261113/results.md`.

## Completed checkpoint
- DIRECT execution only; no subagents. `compare.py` syntax compile passed, followed by remote `PYTHONDONTWRITEBYTECODE=1 python3 /home/bench/strata/deploy/four-gpu-64k-20261113/compare.py`, job1794584131361-145, exit0. Original container restored through the guarded finally path, `restore.json` passed.
- PP median644.392 ->1175.924 tok/s (+82.49%); TG54.850 ->50.043 (-8.77%). GEN-to-DONE roughly111 ->66s. Both settings use same weights/fixture/native binary, but supported pipeline differs: two GPUs pw2, four GPUs pw0. Four-stage output mismatch is unresolved; no general quality or stability claim.
- Subsequent `/health` ok, container healthy, normal fan service active, GPU tuning unit disabled. Telemetry and per-run results retained. One summary-export quoting error was corrected without re-running workloads.

## Completion
Prior checkpoint partial: comparison and real four-card use established, deployment remained blocked. Latest user has authorized targeted research and proven-defect runtime fixes to resolve it; R4 is pending and R3 unresolved. No new result or implementation is implied by this contract update. Foreign changes remain preserved.
