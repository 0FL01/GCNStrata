# R23 frozen Dymoo application — diagnostic only

Base `4d3b5fdf`; application source `c23549ed4caee8074d4dc07dab361689306d358c`; amude `~/models-nvme/ttcr24-risk-lab/build/strata` SHA256 `906c5322003d8c4c076e1ae61a0e6825eaa0e422759c669158625362a54a10cb`. No production use. CPU-only in the lab directory:

```sh
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=$HOME/strata-rd/swift13-pilot/blas
nice -n 10 python3 -B risk24.py preflight
nice -n 10 python3 -B risk24_wide.py risk preflight
```

Parent only, after establishing maintenance, empty KFD and both inherited locks (`9` RD, `8` home). Without inherited locks use `bash ~/strata-rd/swift14-svc/locked` before each `nice`, never double-lock. First audit, then separate fresh clean processes:

```sh
nice -n 10 python3 -Bu risk24.py audit
nice -n 10 python3 -Bu risk24.py run
```

`audit` uses the first 8 original inputs, no stored labels. Counts in order: fresh full, early full, fresh compact, early compact. A zero is unobserved, not validated. Verify post-RMS local/previous/anchor features, normalization with clipped ±5, depth bias and exported residual against independent NumPy on the GPU input rows; then recompute the actual returned IDs' Q8 logits from the GPU-adapted rows and pinned Swift head. Native selector keeps its original `aq2`, without the old donor's edge calibration. Only the seven vocabulary rows are adapted after either fresh or early RMS. Both HEAD4 paths broadcast the same corrected Q8 scratch; the native backoff policy chooses the vocabulary. No change to verifier or acceptance semantics.

`run` compares native, risk all requests (gain .5), price greedy only (gain 1; sampled stays native). All use the original 32 synthetic inputs in original order, 16 per sampling mode; `comparison.json` includes per-request generated-ID SHA256, native matches, totals and decode time. `compare` repeats the report CPU-only. Individual commands `native`, `risk`, `price` allow continuing after interruption, never overwriting an arm. Freeze `1b991a158e398d7ce1e7ddbdd3d5c4bd6c045560bf0c4fd7c409289a58e4431e` and both raw export hashes checked on each run. No labels or old responses loaded by these commands. This is a follow-up on previously scored families, not new blind validation. Nonmatching IDs require separate quality checks; never infer matched-work timing from different outputs.

Optional parent-owned real advanced smoke, same maintenance and inherited locks, one at a time; no training:

```sh
nice -n 10 python3 -Bu risk24_wide.py native live
nice -n 10 python3 -Bu risk24_wide.py risk live
nice -n 10 python3 -Bu risk24_wide.py price live
```

Reuses pinned `wide-rc23.py` with unmodified permanent harness and four advanced tasks. Only lab paths, identity, frozen read-only mount and opt-in config differ. Inspect `wide-<mode>/advanced/server.log` for `RISK24` request markers (price bypasses sampled) and `run/run.json` for **all** attempts and correctness before timing. A failed suite is not a suite TTCR. No production config edits. CPU preflight config SHA256 (native reserialized without semantic changes):

- native `4bfa7c09c1e3ae60bdba597c3c7a108d1fdf548538de876858ff6d3a21db5164`
- risk `0c40e246bde6eeb0fef5414880254c51eaff8bea83ce87ca23435d63643ba7f0`
- price `6c1ee7c22bc1e299ff899e820533ae2f9fa2aed2962536c2acaf126ac507a877`
