# Qwen4 PW2 / MTP1207 independent review

2026-12-09. Source review and CPU preparation only. The parent campaign owns all
GPU runs and any production changes. Qwen3.8 results below are mechanism donors,
not Qwen4 measurements.

## Decision

Run one bounded, matched pair with the new MTP1207 weights. The previous PW2
failure is insufficient to reject the new acceptance regime. Keep the current
DFlash2 candidate as the promotion anchor until another candidate passes its own
actual AgentOps, target-state, STOP, capacity, and performance gates.

The prepared pair uses source `19975338cd660091da0692dea1958decd026831e`, ELF
`c9caf6060a7f989694c100561c19214bc50f03a930a7e762dd57f0a6578a884f`, actual
AgentOps corpus indices 2 and 18, and cap512 each. Both arms use the same native
driver, target, MTP1207 files, sampling, context350000, INT8 KV and resident-expert
requirements. This is a native diagnostic, not an HTTP TTCR qualification.

Prepared jobs and their immutable CPU receipt are in:

`/home/radneon/strata-rd/qwen4-decode-frontier-20261209/pw2-mtp1207-199-preparation/`

Receipt SHA256: `fb87badabf047add40054bcfb48d2e18dc6097287531045a6f5e60d6a210d3c9`.
No jobs were inserted into the active queue during preparation.

## Actual bounded pair

The prepared pair subsequently ran under the root-owned research lease. Both
arms emitted 1,024 tokens, and both 512-token sequences matched each other and
the qualified full199 reference exactly (corpus indices 2 and 18).

PW0 measured 14,633.4 ms / 69.9769 t/s; PW2 measured 14,430.9 ms / 70.9588 t/s:
1.40% pooled decode improvement. The first request slowed 0.75%; the second
improved 3.84%. Prefill increased 389.2 ms (7.60%), and total native wall time
increased 185.0 ms (0.94%). This pair does not establish a useful end-to-end gain.

PW2 ran 414 windows: 275 provisional attempts, 94 promotions, 181 rollbacks and 137
below the gate. Promotions are 22.71% of all windows or 34.18% of attempts. The
logs report 49 forced-chain disagreements and 71 late chains. The 320 fresh
windows averaged about 38.92 ms; 94 promoted windows about 14.89 ms. Emitted yield
fell from 2.599 to 2.473 tokens/window. The new acceptance regime therefore turns
the earlier substantial decode regression into a marginal result, while the
longer drafter chain and lower effective yield absorb most of the overlap.

Evidence: `selected-final-r1/mtp1207-pw{0,2}-199-screen512/` and the CPU receipts
`pw2-pair-199-{actual,prefix-parity}.private.json` under the general-agent private
directory. Prefix receipt SHA256:
`74d650e7389b70760d2036774ee8a71cd902d6b3673db41d3c97356cfabfd7ed`.
No promotion or further retry is justified without a new mechanism addressing
the additional work, late chains or placement.

## Why one new pair was warranted

The old two-request cap128 screen measured PW0 59.1047 t/s and PW2 53.0757 t/s.
PW2 promoted only 2 of 112 actual windows. The steady second request reported
fresh windows at 38.84 ms and promoted windows at 9.72 ms, versus the serial
request's 35.92 ms/window. The pipeline's own timer omitted about574 ms of
preparation/capture across the pair; the actual TG denominator retains it.

The new MTP1207 spec4 full28 run measured 81.6234 t/s, 12,993 emitted tokens,
4,382 real windows, and 2.9651 emitted tokens/window. Its already-executed spec8
screen accepted the first four drafts in 21/78 eligible windows. That 26.9% is
only a proxy for the next-window anchor agreement that PW2 needs; it is not an
actual PW2 promotion rate. It is nevertheless materially different from the old
PW2 screen's approximately1.8% promotion rate.

A deliberately rough cost model using the old steady fresh/promoted times gives
about10% promotion to break even with that old serial request. Using the new
full28 yield and the DFlash199 88.4471 t/s rate gives about18% promotion to match
that throughput. Reaching200 t/s under those same cost assumptions would require
about82.5%. These estimates mix different measured conditions and are motivation
for the pair, not forecasts or measured gains.

Evidence: `selected-final-p0/{candidate-mtp4-screen,candidate-pw2-v2-screen,
mtp1207-spec4-full,mtp1207-spec8-screen}` under the same remote campaign root.

## Exact config differences and interpretation

`--pipeline-windows 0` becomes `2`; `--spec 4` remains unchanged. Remove only:

- `STRATA_QWEN4_MTP_PREFILL_PIPE=2`;
- `STRATA_QWEN4_MTP_PREFILL8=1`;
- `STRATA_QWEN4_MTP_HIDDEN_BATCH=1`.

PW2 forces the drafter's internal maximum T to8 for its seven-step continuation
chain. The removed controls require maxT4 and reject startup otherwise.
`STRATA_MTP_STAGE0=1` remains present, but its effective placement changes: PW0
uses the last GPU and PW2 uses GPU0 when the subset draft vocabulary is available.
This is therefore an admitted architecture/config pair, not an isolated single
flag microbenchmark. MTP adaptive-depth remains absent because that controller is
PW0-only. The existing pipeline gate remains at its default0.10.

Source anchors: `src/program/generate.cpp` PW2 admission, `mtp_first`, MTP load
geometry, and the serve pipeline loop; `src/core/mtp.cpp` prefill8/hidden-batch
admission. Source reference at the measured engine is the199 commit above.

Acceptance is necessary but not sufficient: promotion needs all drafts in A and
the predicted B anchor to agree with A's actual bonus. The remaining chain runs
on GPU0 and can contend with the first verifier stage. Preserve and inspect the
existing pipeline on/undo/gate, forced-chain disagreement, chain-late, and
calibration lines. Compare exact emitted IDs and per-request cap/finish/prompt/
read/reused work before considering pooled TG. Per-stage split counters cover
only the primary parity; use the full request TG as the performance denominator.

## Strongest bounded zero-lag DFlash2 direction

The current drafter uses taps20/24/28 on GPU2 and32/36 on GPU3, and by default
borrows the original Q8 output head on GPU3. The final required block-input tap
is available before the remaining target layers36–39 and the target head.

A useful prototype is an independent context encoder on an already-idle GPU0/1:
compute the unchanged context FC/norm and five K/V projections for all proposed
rows as soon as tap36 is available; after the verdict, publish only the kept
prefix. This needs only context-encoder weights, avoiding relocation and another
copy of the full output head. Early tap publication and cross-device copies need
their own real graph/epoch visibility proof.

Keep provisional K/V in a separate at-most-eight-row buffer. The current2048-row
ring overwrites old slots during `context()`; appending provisional rows and merely
lowering the logical high-water mark after rejection would not restore those
slots. Require exact prefix K/V/position parity across all accepted depths,
ring-wrap boundaries, STOP, hot reuse and remount before an engine admission.

The ordinary `ask()` needs the actual corrected pending anchor. Moving it earlier
requires predicting that anchor and handling rejected branches; a config toggle
cannot hide the entire call. Even hiding the entire measured approximately3.38 ms
draft portion at the current yield would only approach99 t/s. Context-only
overlap offers a smaller gain and complements verifier work rather than replacing
it. Retained Qwen3.8 one-round-lag experiments lost approximately42–44% accepted
length; they are evidence against repeating lag without a new mechanism.

Source anchors: `src/core/dflash2_qwen.cu::{append,context,ask}`, the serve
`df2_feed` path, and `docs/goals/2026-11-26-specv6-dflash2-distributed-gfx906.md`.
