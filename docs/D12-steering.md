# D12 lab pipe (H5, research branch only)

No adapter or production integration. In a guarded lab job, use binary stdin/stdout:

```sh
NEMO_STEER="$EDGE_F32" NEMO_D12=1 NEMO_STATE_TEST=1 NEMO_MTP=1 NEMO_RAM_MIB=32768 "$ELF" "$H5" 500000
```

Leave `NEMO_LOOP` and tracing unset. Only Pipe3 with exactly 32768 MiB RAM is supported. Wait for `READY`. D10 P/K/C/S/D/J framing
unchanged. SW/SL disabled; D/J hash **physical committed
state as in D11-adapt** (D includes recipe, edge SHA and THINK age when active; off matches D10), not D12 schedule identity. Record commands/seeds/vector hashes
separately. Use only own H5 executions, verified outcomes for fits and selection;
keep vectors private. Malformed lab commands are fatal. Never issue during MORE.

## Cold graph selection

Start off. Exactly after `R` (reply `OK`), optionally send **one** `L` line
(reply `OK 0`), then `V 0` (reply `OK 0`) and clear the client prompt mirror.
Use `NEMO_STATE_TEST=1`. For T1/T2 provide the D11 `NEMO_STEER` file:
9216 finite little-endian float32 values, no header; pin and verify its SHA.

```
L off
L 12:12:1:0:0:steer:-1
L 12:12:2:1:0.5:steer:-1
```

These are alternatives, not a sequence. **R alone retains the chosen graph**
for cold handoffs. Explicitly send `L off` after R to return to H5. N/V also
retain depth. R/N/V all erase windows and captures. Never send V after arming.
The block-12 observation precedes both D12 and D11. D12 translates the common
input once, then D11 applies its unchanged THINK ramp and optional T2 shortcut
probe. There is no second GDP update. The two later sites see upstream changes.

## RAM and replay diagnostics

Cold means **R with the cache still enabled**. R drops all parked branches;
N/V reset the active history but may park plain text and leave other entries
in RAM. Clear any visual binding with `V 0` **before** R if selecting L.
L without an immediately preceding R, twice, during MORE or after `R,V 0`
is fatal in D12. Test each rejection in a separate process.

Stock and fixed Y use normal RAM. Y is not saved: reissue after every P/K.
A pending capture forces active replay so a donor cannot skip the observation.
A plain donor invalidates old captures and reconstructs row ancestry and THINK
age from the installed IDs, not the parked tip. No branch retaining W/U (even
expired, default or zero-gain) parks or uses donors. Divergence clips at token
LCP **after** deciding eligibility. Reuse resumes on subsequent plain requests.
A different schedule over the same IDs needs reset and explicit replay; N/V
cannot recover a discarded schedule. During MORE send only C or X.

Hardware diagnostic, draining C to OK and reading M after each prompt:

1. Load T2. Use 96 synthetic IDs with `[/INST]` at 0, THINK opener at 1,
   closer at 90 and ordinary filler elsewhere. P first 80 then P all 96;
   record D/J. `V 0`, P all again: expect M source 2, reused 96, same D/J.
   Compare fixed Y draws with identical seeds against cold replay.
2. Repeat parking without sampling. `V 0`, P with ID 85 changed: expect
   source 2, LCP 85, reused 80, replay 16. Compare D/J and a subsequent
   mode-1 W continuation inside open THINK against the same cold split tape
   (omit the closer for this variant). Check `reused + replay = prompt length`.
3. With the plain 96 donor still available, `V 0`, P first 80, `U 80 1 0`,
   extend to 96. Require source 1, LCP/reused 80, never source 2. K keep 85
   with changed suffix: LCP 85, reused 80; compare D/J with cold clipped U.
   Repeat with W alone and both. `V 0` or N must not park that fork; return
   to plain original IDs and compare against plain D/J. Repeat extension
   with `A 95` alone and require G succeeds. `R,L off` then P must be cold.

## Warm depth protocol

Load **T2** once (`R`, `L 12:12:2:1:0.5:steer:-1`, `V 0`), verify the
logged edge SHA, then use `U start span mode\n` → `OK start\n` (decimal
integers, no payload). Reuses this direction and workspace without reloading,
replaying committed tokens or changing the sampled distribution at the tip.
U discards uncommitted guesses even when selecting the default.

* `0` = off (no D11 arithmetic), `1` = T1 (ramp only), `2` = T2 (ramp
  and shortcut correction). W/A/G remain independent and may use the same
  position. No additional phase gating from W: U selects the D11 recipe for
  every input in `[start,start+span)`, including across reply boundaries.
  D11's own THINK rule still applies. Age counts from the real opener even
  across off intervals. Ages 1–64 are unchanged, full ramp at age 192.
* `committed <= start < ctx`, `0 <= span <= ctx-start`; zero span means
  through context. Starts strictly increasing **within U** (1024 entries
  maximum). Latest replaces earlier; expiry returns to T2, never resumes
  an older U. No U under cold off/T1 or during MORE. As with W, a divergent
  P/K with a not-yet-started U is fatal. Extensions retain U, divergence
  clips at token LCP, X clips at committed length, R/N/V erase all U.
  The loaded T2 persists. To keep off after X, re-arm at the committed tip
  (after any rewind), before consuming more IDs.
* Example: `U 0 0 0`, P through 1000 IDs, `U 1000 32 1`, S. Inputs
  0–999 run off, 1000–1031 T1, then T2. The first S still samples the
  existing tip; only the second can reflect T1. To affect the first draw
  arm before processing the final prompt ID. Record the entire schedule.

D still hashes the **loaded** T2 recipe, pinned vector SHA, real THINK age
and committed target state, not the U schedule. J remains committed draft
state only. D/J must not change on U alone. Compare D across matching loaded
recipes, not `L off` or `L ...T1` vs U under T2. For those cross-recipe
checks compare fixed-tape Z logits, G captures, IDs and J. Require uniform
U modes vs their cold graphs, mixed U vs identical cold schedule under T2,
including off→T1→T2 across 64/65 and 191/192 inside one bulk tile. Repeat
with micro=1, Pipe3 hits/misses vs fixed-tape replay, W paid-zero and active, X/re-arm,
P/K rewind to earlier checkpoint and cold clipped replay. Verify exact warm
reuse, invalid framing rejection and STOP/reset before drawing conclusions.

## Residual protocol

* `W start span mode mask gain\n` immediately followed by **one little-endian
  float32[3072] per set bit**, low to high, no separators or trailing LF. Mask
  bits 1/2/4 select zero-based blocks 12/26/36. Reply `OK start\n`.
  On selected rows add `gain * vector` to each of three residual lanes before
  that block, after flushing any deferred update. No normalization. `gain=0`
  with nonzero mask pays the kernel but skips writes. Omit W/A for a true
  no-intervention control; mask 0 ends prior windows without launching a kernel.
* `start` is the zero-based **input** position; span counts input IDs (half-open,
  0 = through context). Mode 0 includes the start even before THINK, stopping
  before the first `[/THINK]` at/after start. Mode 1 additionally requires open
  THINK (opening ID included). Mode 2 continues through plain answers. All
  suppress `[TOOL_CALLS]`, `[ARGS]`, EOS and subsequent rows until a new reply
  boundary (`[/INST]` or `[/TOOL_RESULTS]`), which itself needs a new window.
* `A pos\n` → `OK pos\n` arms one position, independent of phase. After P/C or
  S commits exactly `pos+1` IDs, `G\n` → `VEC pos\n` then exactly **36864 bytes**
  (`<9216f`, no LF), consuming the arm. Three lane means, each 3072 floats, in
  block order 12/26/36, **before** same-site addition, affected by earlier sites.
  Only read after completing P or receiving T; S already decodes that T.
* W/A require start/pos ≥ committed length and drop in-flight proposals, not
  committed state. Windows have strictly increasing starts (max 1024), latest
  replaces rather than stacks, no resumption. P/K extension preserves schedule.
  On divergence truncate at exact token LCP, replay retained schedule even if
  physical restore is earlier. **Rewind before arming**: divergent P with a
  future W/A fails. X cuts at committed length, R/N/V clear all. Use R then
  reissue schedule and full P for changed past interventions or independent trials.

Example with 100 input IDs: `R`, `A 99`, `P <100 ids>` (C until OK), `G`.
To change the **first** sampled distribution, `R`, `W 99 0 0 1 0.25` + 12288
bytes, then full P. To reuse the prefix after observation, `W 100 128 1 7 0.5`
+ 36864 bytes then S: this affects the second draw at earliest. For a new
turn with reserialized history send P through the penultimate prompt ID first,
then arm at the next index and send full P. Never derive indices from text.

For `act.py` controls: after full P arm `A (prompt_length+32)`, consume G
at the 33rd T only if still reasoning, then W at committed length (+ delay).
Keep start/span/mode/mask/vectors identical for the paid control, gain 0;
omit W for observation-only. X at turn end also cancels an unread arm or a
delayed window that has not begun. A/W discard guesses even at zero gain.

Host check: `g++ -std=c++17 tests/nemo_steering.cpp -o build/d12-test` then
`build/d12-test` (existing build directory). Hardware checks still required:
first compare fixed IDs and D/J against `55b28ae3` without W/A for each
recipe across THINK ages 64/65 and 192, then compare no-op vs paid zero, Pipe3 vs fixed-tape D and captures, bulk vs micro=1
D/J, divergent P vs cold clipped schedule, and X/re-arm including rejected guesses.

## Adaptive sharpening (sampling only)

Under `NEMO_D12=1`, **after** final P/K/C `OK`, send `Y omega` → `OK n`
(current committed length). Applies immediately to subsequent S draws until
replaced. `Y -1` disables (initial state), `Y 0` pays for the margin but
leaves T unchanged, finite positive values sharpen. Every P/K (even STALE),
X/R/N/V disables and clears diagnostics. Y does not discard guesses or alter
U/W. No phase gate: send Y after the opener to affect the first THINK draw,
then disable after the closer. No payload, model file or direction needed
for Y itself. D/J and ordinary S replies are unchanged.

For an enabled draw, use all current H5 target logits z (including any active
model-side interventions), without sampling filters or temperature. Let m be
the gap between the two largest probabilities of softmax(z), counting ties
as separate IDs. Draw with the stock sampler at `T/(1+omega*(1-m))`, same
seed, k, p and min-p. Greedy stays greedy. Positive T rounding to zero is
fatal. While enabled, each split target projection reduces full FP64 mass
relative to each 512-ID tile maximum in the same wave as top-2 (or the
ordinary top-4 shortlist for ranked sampling). One receipt per GPU, 12 KiB
or 20 KiB total, includes the leaders and masses. The host rescales all
512 sums to the global peak, retains the scalar for that projection only,
and preserves the ranked shortlist separately. No additional stream wait
at S in steady state. Enabling Y on an existing unmeasured device tip costs
a separate top-2 pass; disabling cannot refund an already projected tip.
Materialized tips (including ordinary prompt checkpoints) and special
subnormal scores use CPU logits. FP64 reduction order can differ slightly
between these paths.

Optional `Y?` → `Y m effective_T` (17 significant digits), valid only after
an enabled S since the last Y/reset. Invalid Y commands are fatal. For an
untimed validation run add `NEMO_D12_VERIFY=1`. Each enabled draw independently
checks the full dense margin (absolute tolerance 1e-10) and the dense CPU ID
at both the applied and reference temperatures. A mismatch aborts; on normal
Q inspect stderr `D12_VERIFY gpu=N host=M max_abs_margin_error=E`. Require
nonzero GPU checks; a single S after each prefill can test only host tips.

In verify mode `YC` returns `YC gpu_checks host_checks max_error` cumulatively via IPC. Use it before Q; the normal Python engine discards child stderr.
