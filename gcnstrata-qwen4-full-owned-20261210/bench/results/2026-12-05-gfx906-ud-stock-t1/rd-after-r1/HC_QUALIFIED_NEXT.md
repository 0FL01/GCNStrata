# HC qualification, KNOWN short prefill and long AgentOps profile

Selected production at this checkpoint is T1 R1, commit9b506394 / ELF404b3d41.
HC candidate ELF322c3e3c has completed its scoped runtime qualification. Canonical
published build and production selection remain pending; this file does not claim
a deployment. The runtime opt-in stays default OFF. New expert placement, KNOWN,
prefill pipeline and HTTP budget policy are not selected here.

## HC qualification

The existing N4 arithmetic now has a guarded ordinary T1 owner path. It reuses
dead call-scoped scratch, requests no new HC device storage and drains all owner
streams before reuse/release. No new kernel, model weights or numeric format.

Serial shadow:1,044,096 actual FP32 activation words exact,72requests, four-owner
committed state and68first-logits dumps. Current defaultCPU/PW2 state:69requests,
264owner observations, v4→v5OFF bridge and HC OFF→ON exact, including forced MTP
rollback, STOP/drain/reset, live and parked remount, physical block completion,
64K and256K. These are scoped committed-state gates, not a universal equality
claim for every inactive raw MTP/QSA backing cell.

Native clean ABBA: both paired short prefill measurements improve, C04−3.31%
and C01−3.96%; no long-prefill or sustained-decode speedup. Original strict
cache-accounting FAIL remains a FAIL. Its separate preregistered logical replay
passes; timing-dependent serviced/doomed work remains in raw receipts.

Matched frozen HTTP HC OFF/ON: both SAVE and logit-bias tasks pass unchanged
goldens, with identical10119completion tokens,19turns,23tools,0argument errors,
normalized actual requests/responses/final files and full native input/output
IDs (including drained tokens), MTP/prefix/PP. Tests-pass264.633899→261.640317s,
−1.1312% in one fresh pair. No confidence interval. Native observer I/O is inside
HTTP wall; startup is outside. Actual HC direct672calls, T93/95/96/100/214/335,
21drains on each owner, zero requested HC scratch.

The two HC arms retain identical existing semantic defects: logit21/29 frozen
probes, SAVE16/16. Runtime equivalence does not imply a perfect generated fix.
Root qualification7605748f revalidates1679raw files across four archives.

## New expert placement is not qualified

The new profile used the same15944slots and per-layer allocation geometry,
replacing2231resident pairs. Native coding throughput improved, but numerical
CPU/GPU dispatch changed trajectories. In frozen HTTP SAVE reached12-turn limit;
logit passed124.997909s. Full-suite tests-pass is null, not a partial speedup.
Final SAVE source passes16bounded probes, but no successful test run after the
last edit occurred inside the frozen budget. Logit passes28/29 probes: eight
improvements and one lost reverse_order_valid_dict case. Pass-set containment
fails. No golden, model budget, output or original combined FAIL is changed.

## KNOWN_PP4 actual short-path gain, qualification incomplete

Eight fresh R1 processes, OFF/ON/ON/OFF with positive32 and negative97 isolated.
All36requests match logical input/output/text/MTP/prefix/PP. Actual width6 path
uses [6749,6811) for the prime and [6812,6839) for append32. Two pairs:
append32 PP1534.85→1252.15ms, TTFT1565.57→1282.82ms,
wall2469.65→2185.66ms; negative97 and sustained decode do not improve.
Owner-state/partial-known STOP/drain/reset/remount/256K/HTTP gates remain pending.

## Real long AgentOps native profile

Actual current T1 runconfig turn11 was reconstructed with pinned production
renderer/tokenizer:15635input IDs,512output IDs, native diagnostic sampler.
Historical receipts did not record input IDs; historical byte equality is not
claimed. Clean PP24273ms=644.131tok/s, TG7336.7ms=69.786tok/s,
TTFT24310.756ms, MTP216/295,296windows/1.73tokens per window/24.79ms per window.
Clean/traced full IDs and logical protocol match. This native slice does not run
AgentOps tools/tests and is not an end-to-end task-quality measurement.

Tracer adds12.94% to decode time; detached control differs0.045%. Decode has
complete bidirectional launch correlations. Prefill has615unmatched launch API
records, all in PP: coverage is partial, and no true GPU idle or complete PP
kernel budget is claimed. No HBM/PMC or measured occupancy claim.

Observed overlapping PP unions:BLAS11.00s, UDdirectMMQ8.09s, QSA5.68s;
DMA9.90s overlaps compute22.34s over24.44s. Do not sum these into removable time.
Decode owner unions2.76/3.53/3.39/4.65s indicate a heavier last owner with MTP;
they do not prove which dependency is the critical path. Next component work
must identify actual geometry/dispatch and measure E2E, not add inclusive waits.

## Long-context baseline and reproduction

The frozen R1 matrix uses unique canonical source context plus an original
AgentOps task, exact full prompts4/16/64/128/256K and caps256/512, cold KV and
unchanged reserves. It is running at this checkpoint. Natural EOS is retained;
a shorter answer does not qualify sustained256/512-token decode. A complementary
long coding workload will address this if the task naturally stops early.

Each packet directory contains immutable input.tar.gz, receipts.tar.gz where
complete, root analysis and transport receipts. copy-map.json maps curated files
back to their original A paths. Use safe regular-file-only extraction, python3 -B
and the pinned source/observer dependencies; replays run on NC without GPU.
The exact paths and all hashes are in the parent MANIFEST.json. Hardware runs
require a lease bound to the currently selected T1; do not invoke old I15 recovery.

## Independent replay and release source review

Independent review8e89537d replays all4archives/1679raw files and the HTTP/state/semantic/assembler outputs without writing existing receipts. No blockers. Root read the runtime diff and every callable build/release script, verified actual HTTP native args and the exact three-flag production delta; reviewd1bdee68. Host tooling reviewab32b74a. Published canonical commit and actual CPU build/deployment remain separate pending steps.
