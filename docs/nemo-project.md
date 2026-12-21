# D11: tied expert readout on Pipe3 chained drafts (lab only)

For `d11-distill1` check out the measured source **`f9cb437e`**. This branch
shares the file format but **not** the teacher or features of `d11-project1`
(`9edd4d31`); never interchange adapters or statistics. Set `D11_RECIPE=distill`
and pin `D11_COLLECTOR_ELF` for the [control-plane driver](https://github.com/0FL01/strata-mi50-lain/tree/master/tools/d11).

D10 `3f941764` plus a proposal-only experiment. Not a second target block,
second attention lookup or new KV bank. Enable `NEMO_MTP=1`, no tracer.
Leave **both** variables unset for disabled. Configuration is per process;
use separate snapshot/cache identities per recipe and weight digest.

| `NEMO_PROJECT` | `NEMO_PROJECT_PATH` | effect |
|---|---|---|
| `collect` | new absolute output file; immediate directory owned by caller, mode 0700 | both feature sets, native proposals, private aggregate stats |
| `t1` | absolute input file | learned correction from the first head input and its expert contrast |
| `t2` | absolute input file | learned correction from the first head input and a second expert contrast |
| `null` | omit (absolute path ignored if supplied) | compute T2 including mixing but use untouched first readout |

## Teacher and eligibility

At position A the working draft `step` uses committed hidden A−1 and ID A.
`chain` uses its normalized output `h` and candidate embedding B to predict C.
Save three readout features and a ticket (A, B, C, restart). At B require
a primary hit and C to advance, then retain those features on the host. At
C, `previous` contains the **committed target head input after B**. Count
this row whether the primary C hits or misses (including sibling
wins). A new ticket and the previous eligible row can overlap. No labels for
copy or sibling *proposals*, rejected parents, unverified tails, interrupted
speculation or proposals restored without a ticket. Rewind and restore drop
pending tickets; earlier counted samples remain. Initialization after warmup
keeps warmup out. Use real sampled trajectories, not forced target-only calls.

Let `r0` and `r1` be the pre- and post-attention residuals, `H` the MTP
head normalization and `M` the MoE with separate shortcut and FFN input
normalizations. `t` is the committed target head input above.

```
y1 = M(r0, r1)                   y2 = M(r0 + .25*y1, r1 + .25*y1)
x  = H(r1 + y1)                  z  = t - x
y  = x - H(r1) [T1] or H(r1 + y2) - x [T2]
corrected = x + (a*x + b*y + c)
```

Only `chain` substitutes the corrected head input before the single draft
vocabulary projection. No second attention or KV write, no correction to
fresh prediction, append, target sampling or verification. GPU0 additional
float rows: T1 4, T2/null 5, collect 5 (12 KiB/row). T2 adds a tied MTP
MoE visit. Collection synchronizes the feature transfer to CPU; do not time
it as inference.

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
