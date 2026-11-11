# Iteration 3 — provenance-correct source control qualification

Status: qualification FAIL on TG comparability; exact output IDs PASS; candidate mode17 not run; no deployment.

## Question and starting evidence

Iteration 2 showed that the ab495ec dirty snapshot (B2) is deterministic but produces a different
token stream from deployed P starting at index 79. Iteration 3 tested the concrete hypothesis that
P is the externally replaced code-identical 53e6c6a5 release build, and that the recovered source
commit 53e6c6a5e9aa1d934469b499a881cef6c446905c reproduces P on the current IQ fixture.

Starting evidence (historical, not a PASS for this fixture):
- /home/radneon/strata-rd/src-53e6c6a5 at 53e6c6a5..., clean status.
- /home/radneon/strata-rd/builds/source-53e6c6a5-workpath/strata, SHA256 c8d0e663..., 30,608,680 B,
  built in image bccb7ee7... with the recorded Release/gfx906/HC options.
- results/20261103T063807Z-source53e6-abba2: exact text/token parity with P on the older shefowl
  workload; aggregate B-vs-A +0.452% within the largest spread, one per-case delta 0.011 pp outside
  its own spread, so the old strict performance gate did not pass.
- baseline-private/evidence/replaced-20261103T092429Z.md: P's loaded .text is byte-identical to the
  preserved original .text; the 22,552-byte file delta is in symbol/string tables.

## Bounded provenance check before long runs

A 200-token exact-prefix diagnostic used the fixed 22,107-token prompt and the production config.

| arm | exe | PP tok/s | TG tok/s | output IDs |
|---|---|---:|---:|---|
| P | /qualified-strata | 604.982 | 49.854 | first 200 |
| B53 | /lab/strata (c8d0e663...) | 603.326 | 49.645 | first 200 |

Result: 200/200 output IDs identical, first_mismatch_index null, mismatch_count 0. This rejects the
hypothesis that the fixture or the 53e6 source build differs at the known index-79 divergence. The
short-run TG numbers are warm-up dominated and are secondary, not a gate.

## Full qualification P/B53 ABBA (13,000 tokens)

Order p53-1, b53-1, b53-2, p53-2; one fresh engine container per arm; same model/args; mode 16.

| arm | PP tok/s | TG tok/s | decode ms | output tokens | IDs SHA256 |
|---|---:|---:|---:|---:|---|
| p53-1 | 603.975 | 41.806 | 310,960.3 | 13,000 | 0ed356d9... |
| b53-1 | 606.702 | 41.637 | 312,218.6 | 13,000 | 0ed356d9... |
| b53-2 | 604.911 | 41.431 | 313,772.0 | 13,000 | 0ed356d9... |
| p53-2 | 605.904 | 41.862 | 310,542.2 | 13,000 | 0ed356d9... |

All four arms: finish=length, prompt_tokens=prompt_read=22,107, reused=0, generated=13,000,
drafts 5,631/7,079, same layer placement. All four ids.bin files hash to
0ed356d9edb2f2a0734a84fda72f227785894adf6dd4b03ae5bce8e6b8572ffd, the same P token stream
measured in iteration 2. Exact-ID gate PASS.

Formulas: between-arm delta = meanB/meanP - 1 (P is the baseline);
qualification abs delta = abs(meanB/meanP - 1); within-arm spread = abs(X1-X2)/mean(X1,X2);
gate = abs(delta) <= max(P_spread, B_spread).

| metric | P mean | B mean | delta vs P | P spread | B spread | max spread | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| PP | 604.9394 | 605.8062 | +0.1433% | 0.3188% | 0.2957% | 0.3188% | PASS |
| TG | 41.83412 | 41.53443 | -0.7164% | 0.1345% | 0.4963% | 0.4963% | FAIL |

Overall qualification FAIL: exact IDs and PP pass, but the TG delta magnitude is 0.7164%, i.e.
0.2201 percentage points beyond the largest measured within-arm spread. Per the frozen contract,
candidate GPU work stops; no finite/bitwise 16-vs-17 matrix, no CTest regression, no micro and no
candidate ABBA were run. This is a control performance-equivalence gap, not a source/deployed token
mismatch.

## What differs between P and the source build

The binaries are behaviorally exact on this fixture but not byte-identical: P .text 7,869,988 B vs
control 7,870,084 B (96 B delta). Symbol-level comparison shows all named function sizes equal except
strata::core::RemoteExpertOpt::adapt (7,090 B in P, 7,189 B in the control). In that function the
vector used as the layer bound (layers_present_ by source mapping) begins at 0x228 in P and 0x280 in the control (0x58 = 88 bytes later),
so the source/build differs in RemoteExperts layout. This is a precise lead, not a proven cause of
the 0.7% TG offset; no source patch was applied and the historical binary was used as-is.

## Bounded lead check: adapt and layout (no rebuild)

A CPU-only checkpoint (pinned image, no GPU devices, no production stop) localized the
7,090 vs 7,189 B RemoteExpertOpt::adapt difference and the 0x58 layout shift:

- The only post-introduction change to adapt is f71c5307 (2026-10-09), which adds
  source.note_async_read(in_blob, r.stream_) inside the swap loop to fence a pinned
  staging buffer before recycling (#1237). f71c5307 is an ancestor of ccba2d5f, so
  ccba2d5f is post-fence. Pre-fence fb58e0db compiles adapt to 7,083 B, post-fence
  ccba2d5f to 7,090 B, and 53e6c6a5 to 7,189 B. The adapt source text is identical at
  ccba2d5f and 53e6c6a5 (sha256 31bc3947...), so the 99-byte growth follows the changed
  RemoteExperts/ExpertCache layout, not the fence. P's 7,090 B matches the post-fence
  ccba2d5f compile; P's exact source commit is not established.
- The layer-bound vector offset is 0x228 (552) in P and 0x280 (640) in 53e6c6a5. Probed
  commits give 480 (abe8919c), 488 (fb58e0db/f71c5307), 536 (ccba2d5f/268647d2), and 640
  (53e6c6a5); none matches P's 552. The remaining 88 bytes are a source/merge state, not a
  compiler setting.
- The fence is a correctness fix; reverting it would remove #1237 protection and is not a
  simple reconciliation. Full binary identity is not achieved: SHA differs, .text is
  7,869,988 vs 7,870,084 B, and adapt/layout differ. No rebuild, no GPU/long runs, no gate
  change. Details: provenance/lead-check.md, evidence/layout-probe.json,
  evidence/adapt-source-diff.txt.

## Run accounting and production

- Iteration 3 long runs: 4 qualification, 0 candidate. Campaign total: 8 of the allowed 12.
- No extra pairs or retries. Prefix diagnostic was bounded and not counted as a long run.
- Production stopped after a 3-sample idle gate at 2026-11-11T16:23:23Z; quiesced at 16:23:35Z
  (no 8080 listener, no KFD PIDs, no qualified process). Restored at 2026-11-11T17:21:39Z:
  same container 2d43d18b..., config 55960348..., binary 67877d40..., health ready.
- No deployment; no rollback change. Original checkout and foreign diff unchanged.

## Artifacts

- provenance/build-basis.json — source/binary hashes, build manifest, historical evidence, binary
  difference.
- provenance/qualification.json, evidence/qualification.json — per-arm data, formulas, verdict.
- evidence/prefix-comparison.json — bounded 200-token exact-prefix result.
- runs/{p53-1,b53-1,b53-2,p53-2}/ — result.json, delivery.json, manifest.json, ids.bin.
- controller/ — labctl.py, setup.json, prefix.py used for the run.

## Decision

Do not deploy and do not claim a mode17 win. A qualified control needs a build whose TG is within
the measured spread of P (likely the source/build corresponding to P's RemoteExperts layout), or
a new authorized qualification cycle. With the four fresh qualification runs consumed, the bounded
path stops here with exact-ID provenance established and a measured 0.72% TG control offset.
