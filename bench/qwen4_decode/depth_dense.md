# Swift13 dense depth probe (gfx906, research only)

Freeze before evaluation. From `~/strata-rd/swift13-dense` on amude, with the
research source under `source/` and `llama` as for pp6:

```sh
PYTHONPATH=$HOME/strata-rd/swift13-pilot/blas OPENBLAS_NUM_THREADS=10 python3 -B source/bench/qwen4_decode/depth_dense.py ../swift13-pilot/train01/pilot/taps.bin dense.bin
bash ../pp6/build.sh
```

Only synthetic training taps (96 ordered trajectories, 55,302 positions).
The unconstrained affine map uses centered ridge with a copy-28 prior,
penalty 0.03 times mean centered Gram diagonal (368.6476284791206).
The intercept accounts for rounding the weights to FP16. Training relative
L2 after packing (double accumulation) for 32/36: 0.422747 / 0.500649 vs
per-channel 0.690 / 0.784. This is not a proposal yield measurement.

Verify the frozen file before mounting it read-only at `/pilot/dense.bin`:

```sh
echo '7fbf70e93003798a55a103b0949d871a4df1a6e4f6801de21c62c2a7d3b565a7  dense.bin' | sha256sum -c -
```

Use `STRATA_DEPTH_MASK=31d` or `32d` for the first one or two drafter
layers. The existing timed branch probe uploads only the first three taps
for the kept rows, projects both missing taps together on the drafter
stream, revises those layers, asks with the actual anchor, and restores
those layers with all five real taps. Other layers retain true context.
This estimates sensitivity, not causal end-to-end overlap or throughput:
the inner observed ask timer excludes both branch revisions and projection.
