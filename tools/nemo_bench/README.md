# Nemo D9 / D10 lab

Host only, no ROCm or ggml:

```bash
cmake -S . -B /path/to/host -DSTRATA_NEMO_ONLY=ON
cmake --build /path/to/host -j3
ctest --test-dir /path/to/host --output-on-failure
python3 -B tests/test_nemo_lab.py
```

After integration run `tools/lab/install` on the controller, then
`tools/lab/push-build NAME [--probes]`. This uses standalone Nemo with
`STRATA_HIP_GFX906=ON`, `CMAKE_HIP_ARCHITECTURES=gfx906` and
`STRATA_NEMO_PIXTRAL=ON` (`pixtral.so` links rocBLAS, not hipBLAS).
`--probes` adds `STRATA_NEMO_PROBES=ON` (`nemo-plane`, `nemo-rank`,
`nemo-route`, `nemo-sparse`); builds only, no GPU execution. For a D9 arm
use an existing D9 build with its own adapter, not the D10 source builder.

The historic default is **MC**, not Heretic. For a matched **H5** run prepare
an immutable receipt before the lease, then pass **both** variables to each
lab job (e.g. `/usr/bin/env STRATA_MODEL=... STRATA_WEIGHTS_RECEIPT=...`).

```bash
R=$HOME/strata-rd; E=$R/exp/my-experiment; C=$E/scratch/snapshots
export STRATA_MODEL=/absolute/path/to/Heretic-H5.gguf
python3 -B "$R/bin/snapcache.py" "$C" "$STRATA_MODEL"
export STRATA_WEIGHTS_RECEIPT="$C/weights.json"
. "$R/bin/env.sh" "$R/builds/my-d10/src"
```

`env.sh` checks H5 SHA-256 `c2fd1d7ac804df54ec06fb0dc3c4aa2d73ee53dd14fef1ab7f7447064fd6214d`
against the receipt and file identity, not size alone. It selects each tree's
exact D9 or D10 policy and drops the embedding lock for lab memlock limits.
D10 defaults to chunk/micro 8192/256 without exporting legacy flags.
RAM is separate (`RAM_CACHE_MIB` for `live`, `:NEMO_RAM_MIB=...` on a native
arm). `pp OUT SIZES REPS ARM...` and `ab-decode NEW_OUTDIR SIZES TOKENS
ROUNDS ARM...` accept `BUILD[:NEMO_KEY=value,...]`. Use fresh outputs;
a failing arm or incomplete/malformed decode JSONL fails the job.

For `pp` and `ab-decode`, opt in **per arm** with
`my-d12:NEMO_DECODE_PLAN=mi50` or `my-d13:NEMO_DECODE_PLAN=mi50` after
preparing H5 as above. `env.sh` clears inherited `NEMO_*` before arm flags;
do not export a global plan. Direct `ppbench.py` / `dec2.py` calls read the
same variable after sourcing `env.sh`. Unset means stock, including D9/D10.
MI50 requires the matching H5 receipt and a plan-aware adapter. Profile and
steering overrides are rejected. Check each JSON row's `engine` (adapter
identity after READY, `null` for legacy adapters without identity), not just
`env`: D12 reports `decode_plan=mi50`; H5MX1 additionally reports
`weight_layout=h5mx1`. MI50 snapshot keys include this identity, so even a
shared arithmetic tag cannot mix D12, H5MX1 or stock snapshots.

Lab only: `NEMO_D13_BULK=control|lean|share` (or `UP+DOWN`, e.g. `share+lean`)
picks the grouped MoE prefill kernels of H5MX1 banks for tiles of 64..256
tokens. It has no effect on stock banks, shorter tiles or decode. Each prompt
forward of at least 64 tokens prints cumulative `d13 bulk ... pairs= full=
tokens=` to stderr. `nemo-bulk` checks bits and costs of all arms on one GPU.

## Decode snapshots

Use a private directory under your labctl experiment's **declared expendable scratch**.
Snapshots contain prompt IDs, logits and model state. Never publish or archive them.
Single writer only; no concurrent edits, mounts shared with untrusted users or symlinks.
Before the lease, create a receipt once for the immutable GGUF (includes tokenizer):

```bash
R=$HOME/strata-rd; E=$R/exp/my-experiment; C=$E/scratch/snapshots
. "$R/bin/env.sh" "$R/builds/my-d10/src"
"$R/bin/labctl" df --need 9
python3 -B "$R/bin/snapcache.py" "$C" "$p"
```

Run the following argv **only via `stratactl lab run`** with an idle lease and
controller heartbeats (`ops/lab-owner` on the controller). Substitute absolute
paths, use a fresh evidence directory, and allow for engine startup and the
longest cold miss between completed prompts. For example, two fresh processes:

```bash
/usr/bin/env APIMODE=1 DEC_SNAPSHOTS="$C" "$R/bin/ab-decode" \
  "$E/evidence/example" 0,8192,cap:0010,cap:0013 1024 2 my-d9 my-d10
```

Without `DEC_SNAPSHOTS`, normal prefix planning is unchanged. For mandatory
cold qualification omit it and set `DEC2_ARGS=--cold`. Snapshot mode resets
each prompt. A miss computes the complete prompt in this process and tries to
save it. `prefill_mode=restored` has `computed=0`, null prefill rates/time,
separate lookup time; cold misses report save status/time. Compare `out_sha256`
and `verdict_sha256`, not only average acceptance. Never mix API and B3.

## Compatibility and resources

D9/D10 text under `NEMO_STATE_TEST=1` accepts `SW key ids` / `SL key ids`
(two lowercase SHA256 hex arguments) at completed command boundaries. The
private immutable file binds STATE_ABI, GGUF, arithmetic tag, ordered int32 IDs,
context, PP cuts, actual layer/cache strides and NEMO flags. The bench key
also separates policy generations and includes effective chunk/micro and RAM. Default arithmetic
tag is the ELF digest. For a reviewed compatible pair, set the same
`BUILD:NEMO_SNAP_ARITH=<64-hex>` on both arms. Never share across FP16/E4M3,
new weights, changed layout/arithmetic or untested state producers. Use independent
cold computation or first prove equivalent cold D/J (includes logits), draft
verdicts and continuation at relevant lengths. Bump ABI when interpretation
changes. Release and prefill performance checks must always run independently.

The snapshot includes all valid KV/index rows (MTP excludes BOS), committed
GDP and in-flight logical banks, sibling backup, residuals, previous hidden,
score ownership, policy and the six checkpoint records. Copy index and ranked
shortlist rebuild from tokens/device scores. XXH3 validates all parts before
mutation; not authentication. Transfer/allocation failure after validation kills
the engine, never resumes partially. Atomic publish via O_TMPFILE and rename.

File-backed mmap uses reclaimable page cache; cold disk reads can take seconds.
Default parallel pageable, `NEMO_SNAP_PIN=1` adds up to 32 MiB staging.
`SNAP_GIB=9` default LRU cap; reserve 80 GiB MemAvailable and 40 GiB disk
on write. Remove only your own cache when done. A daemon and incremental
file chains are unnecessary for this measured workload.
`snapstress.py DIR` kills its own engine children and evicts files, so only use
an isolated, freshly prepared test directory inside a lab job.

Use `PP_EFFORT=low` for `pp`, `DEC2_ARGS='--effort low'` for `ab-decode`
(or `max`); numeric prompts retain the historical high default if omitted.
Captured items keep their original render. Oversized numeric book requests
fail instead of silently reporting a short prompt. `ramfault.py vision`
accepts the weights path followed by an optional Pixtral shared object.
