# D11: tied projection on Pipe3 chained drafts (lab only)

D10 `3f941764` plus a proposal-only experiment. Not a second target block,
second attention lookup or new KV bank. Enable `NEMO_MTP=1`, no tracer.
Leave **both** variables unset for disabled. Configuration is per process;
use separate snapshot/cache identities per recipe and weight digest.

| `NEMO_PROJECT` | `NEMO_PROJECT_PATH` | effect |
|---|---|---|
| `collect` | new absolute output file; immediate directory owned by caller, mode 0700 | both feature sets, native proposals, private aggregate stats |
| `t1` | absolute input file | learned correction from one visit and chained hidden |
| `t2` | absolute input file | learned correction from two tied visits |
| `null` | omit (absolute path ignored if supplied) | compute T2 including mixing but use untouched first projection |

## Teacher and eligibility

At position A the working draft `step` uses committed hidden A−1 and ID A.
`chain` uses its normalized output `h` and candidate embedding B to predict C.
Save only first projection `r`, hidden `h`, second projection `s` and a ticket
(A, B, C, restart). At B require the primary to match the verified ID and C
to advance. Now `previous` contains **committed** hidden A. Compute teacher
`t` from that hidden and B with the same Q8 projection only, no DSA or MoE.
At C, count this row whether the primary C hits or misses (including sibling
wins). A new ticket and the previous eligible row can overlap. No labels for
copy or sibling *proposals*, rejected parents, unverified tails, interrupted
speculation or proposals restored without a ticket. Rewind and restore drop
pending tickets; earlier counted samples remain. Initialization after warmup
keeps warmup out. Use real sampled trajectories, not forced target-only calls.

Let `P(h)` be MTP pair normalization and `eh_proj` with the same embedding B,
`R(v)=sqrt(mean(v²))`, `D(v)=R(v)+1e-6`, `N(v)=v/D(v)`.

```
r = P(h)                         s = P(r * R(h) / D(r))
x = N(r)                         y = N(h) [T1] or N(s) [T2]
z = (t-r) / D(r)                 corrected = r + D(r) * (a*x + b*y + c)
```

Only `chain` substitutes the corrected projection before attention and shortcut
normalization. Its speculative MTP row is outside the committed range; the
next cycle writes the real pair as in D10. No correction to fresh prediction,
append, target sampling or verification. GPU0 additional float rows: T1 3,
T2/null 4, collect 7 (12 KiB/row). T2 adds a 6144×3072 Q8 projection. Collection
synchronizes teacher features to CPU; do not time it as inference.

## Private binary format

One **process aggregate**, not one per prompt. For equal trajectory weighting
use one trajectory per process, or combine a fixed balanced set per process
and report pooled opportunity weighting. Finish with `Q`, wait for exit 0,
and require a new file of exactly **491584 bytes**; never reuse an output path.
Only collect creates a file, mode 0600, at normal serve-loop return (also EOF).
Interrupted jobs or nonzero exits are not training receipts. Keep stats and
weights in private scratch; never publish them.

* Little-endian header `<8s7Q`: `NEMOPR01`, 3072, steady count, steady hits,
  restart count, restart hits, 0, 0. Counts describe verified **chained**
  children classified by launch, not all MTP attempts.
* Immediately followed by `<f8` C-order `[2,3072,10]` (T1, T2), sums of
  `x², xy, x, y², y, 1, xz, yz, z, z²`. Check each count against header total;
  exclude empty fits. Solve channelwise ridge for `[a,b,c]` using the first
  six entries as upper triangle and entries 6–8 as RHS, same data, scaling,
  task-grouped folds, penalty grid and selection budget for both arms.
* Frozen input is exactly **36864 bytes**: little-endian finite FP32
  `[3,3072]`, contiguous `a` then `b` then `c`. No header. Check recipe and
  hash externally; the format does not identify which arm was fitted.

## Validation

CPU: `g++ -std=c++17 -O2 tests/nemo_project.cpp -o build/nemo_project` then
`build/nemo_project` (also standalone CTest `nemo_project`). CPU tests do not
qualify HIP. Before drawing conclusions compare D10, disabled, collect, paid
null and both trained arms on matched low/max tasks. Require native IDs and
committed D/J including miss, restart, sibling recovery, context tail, warm
restore, rewind and STOP; disabled/collect/null should also retain draft
verdicts. Report acceptance and restart costs, real wall/TTCR and solves on
untouched tasks. Lower regression loss alone is not a speed result.
