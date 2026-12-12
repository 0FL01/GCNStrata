# PP10: selector transition census (diagnostic, not serving code)

Reuses the exact `pp9-census/census01` matched R8 clean and fixed7 prices and
frontiers. On amude in `~/strata-rd/pp10-edges`, `python3 -B matched_pp10.py`
checks the CPU-side pins. Only in an authorized idle GPU window under the
usual inherited RD lease on fd 9:

```sh
python3 -B matched_pp10.py --run edges01
python3 -B score_edges.py edges01
```

Only the first command uses GPUs: **one** observation arm, no fresh baseline,
replay, reference tape, fixed sweep or oracle. Use a fresh directory. Leave all
files on amude, including inputs, binary observations and analysis. The second
command is CPU-only (NumPy); aggregate table on stdout, full results created
exclusively at `edges01/analysis.private.json`. No labels are sent to the
model. There is no runtime selector or policy change.

## What the observer measures

Read `edges_kernel` scratch **after** the original synchronous walk, before
another append/ask. Live readbacks follow policy pricing, and skipped-anchor
readbacks follow each PP9 interior ask at its committed tap frontier. No second
selector pass. `census/edges.private.bin` contains four consecutive requests:
little-endian int64 count then `<qi1552f` records (absolute position, pending
ID, 16 step-zero logits for the actual anchor, then 6 × 16 × 16 logits in
step/predecessor/successor order). The other 15 root rows are undefined on
device and never copied. The logits include unary; `edge - unary` recovers the
transition contribution up to float rounding. Join with PP9-format `anchors`
and live proposal records. Reject missing/trailing positions, key mismatches,
nonfinite values, invalid baseline segmentation, changed target trajectory,
changed top IDs/unaries or any failure to reconstruct the exact native greedy
walk. Wall-clock noise may change widths, not the required candidate history.
`actual` always uses retained PP9 live widths, never observer time.

## Frozen analysis protocol

- Corpus order is fixed by digest. Ignore seed 0 and later 3 for fitting and
  reporting. Fit **only** earlier continuation 1 (43 outputs); test once on
  longest continuation 2 (1407 outputs). Different matched requests, not a
  random split of overlapping anchors. They share conversation context; there
  is no claim of independent tasks. The short training sample is exploratory.
- Conditional transition NLL, top-1 and confidence use true represented
  predecessor/successor pairs solely for offline diagnostics and request-1
  scale/temperature fitting. Report support separately; these conditional hits
  are **not** free-running acceptance. Grid ties prefer identity. Compare native,
  unary-only, 0.5× and 1.5× transition, fitted local, two-step max and full
  Viterbi on row-normalized log probabilities, and two-step/full backward
  log-sum-exp mass on raw potentials. Row normalization before sum-product
  would make all backward masses equal. Raw mass is sensitive to row offsets.
- Inference functions see only the candidate graph and frozen parameters.
  Confidence is the chosen conditional probability (mass methods include
  backward mass); fit a single pooled survival correction per method on request
  1 prefix Brier loss. Price T1..8 by `(1 + sum(prefix survival through T-1)) /
  (clean ask + measured verify+commit[T])`, even for T1. No remaining-length
  feature. Before evaluation nominate primary methods by train mean full-depth
  prefix and train priced elapsed time, native first on ties. Other methods are
  prespecified ablations, not a held-out sweep for choosing winners.
- Compare prefix survival at each depth over **all** anchors with that depth
  available. `mean_prefix7`, paired better/worse use the same seven-output
  support regardless of scheduling. Brier uses every available prefix. For
  time, simulate real prefix mismatch/correction or bonus through recorded
  STOP/cap, charging each visited width and fixed clean request overhead.
  `native_width_control` uses the native confidence width map at every position,
  not a gold segmentation. `fixed` contains all eight widths. These are models
  on frozen outputs and taps, not hardware throughput. Selector overhead beyond
  native ask is not measured; no independent-sample significance or TTCR claim.
