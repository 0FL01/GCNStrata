# R9 PP endpoint discriminator (diagnostic only)

Base `b4208291`, matched e12 stream-usage, `pp-screen-r1/nine.json`.
The build on amude uses the pp9-row CPU build recipe with gfx906 targeted;
no GPU is needed to compile or score. Use the existing pinned ELFs. A rebuild
with a different digest requires a deliberate pin review, not an automatic update.

```sh
cd ~/strata-rd/pp10-earlyhead/source/bench/qwen4_decode
OMP_NUM_THREADS=4 python3 -B -m unittest test_pp10_early
OMP_NUM_THREADS=4 python3 -B pp10_early.py
```

Only in an independently authorized, confirmed idle GPU window (exclusive RD
lease, no KFD holders), with a fresh name, **not while production runs**:

```sh
cd ~/strata-rd/pp10-earlyhead/source/bench/qwen4_decode
python3 -B pp10_early.py --run early01 9<>/home/radneon/strata-rd/gpu.lock
```

After the capture, CPU only, even after the lease is released:

```sh
cd ~/strata-rd/pp10-earlyhead/source/bench/qwen4_decode
OMP_NUM_THREADS=12 nice -n 10 python3 -B pp10_early.py --score early01
```

Keep the entire run directory private, including all binary records, logs,
requests, proposals and resolved launch files. Publish only aggregate scores.
The native warm harness runs clean R9 then the diagnostic in census mode,
not replay. It requires equal emitted IDs, finish and prefix counters, not
equal adaptive widths. No hidden or label data is ever supplied to inference.
The synchronous diagnostic excludes the direct copy interval from adaptive
pricing but can still change timing and widths. Do not benchmark its speed.

For each noninitial window, immediately after `run` and before `commit`,
materialize the PP0..2 residual plus pending FFN using native `gr_write_multi`
into separate scratch. PP3 already materialized L40. This is post hoc
observation, not a head scheduled during execution. The scorer joins request,
position, current input, actual full B8 ask, native picks and emitted prefix;
rejects incomplete or extra records and excludes terminal transitions from
boundary scores. The raw L40 sanity check includes all rows (also rejected
branches); <95% top-1 agreement invalidates the run. The independent CPU
lens uses the trunk GGUF output HC norm, down, SiLU, up, sigmoid, mean and
Q8 output, with float32 GEMM and approximate Q8_1 activation rounding. It is
not a bit-exact replica of GPU reductions or HC activation rounding.

Train only on requests 0 and 1, evaluate only on 2 and 3, with disjoint
absolute endpoint positions checked. The inputs are related warm continuations,
not independent tasks. Fit one fixed dual ridge residual map per stage from
early mixed rows to final mixed rows on train only. No test-time fitting,
label-derived candidate filtering or test threshold tuning. The raw and ridge
lenses use the first disagreement with an offer, or the full-width bonus, and
predict the corresponding token. `joint` requires both depth and token;
`oracle_depth_rank` reads the true row for diagnosis only. `predicted_depth_rank`
counts only correct depth. `coverage`/`precision` gate on a top-two gap >=1
on every used row. `margin_joint` instead takes the lowest offered margin <1
and the best non-offer lens token there, else the lens bonus. `full_accept`
is a lens-free baseline and abstains from bonus prediction at T8.

This measures a necessary condition for useful overlap, not child reproduction,
launch latency, state isolation, task quality, or throughput. A correct anchor
alone does not buy a full verifier window. The R8 economic thresholds are not
measured R9 prices.
