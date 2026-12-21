# D12 lab pipe (H5, research branch only)

No adapter or production integration. In a guarded lab job, use binary stdin/stdout:

```sh
NEMO_D12=1 NEMO_STATE_TEST=1 NEMO_MTP=1 NEMO_RAM_MIB=0 "$ELF" "$H5" 500000
```

Unset `NEMO_MTP` for target-only. Wait for `READY`. D10 P/K/C/S/D/J framing
unchanged. RAM branches forbidden, SW/SL disabled; D/J hash **physical committed
state as in D10**, not schedule identity. Record commands/seeds/vector hashes
separately. Use only own H5 executions, verified outcomes for fits and selection;
keep vectors private. Malformed lab commands are fatal. Never issue during MORE.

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

Host check: `g++ -std=c++17 tests/nemo_steering.cpp -o build/d12-test` then
`build/d12-test` (existing build directory). Hardware checks still required:
compare no-op vs paid zero, Pipe3 vs target D and captures, bulk vs micro=1
D/J, divergent P vs cold clipped schedule, and X/re-arm including rejected guesses.
