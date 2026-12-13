# QSA23 DOT4 cost discriminator (not a selector)

Build from `bench/qsa23_dot4` with `nice -n 19 make -j2`. The Makefile checks the
2af1ed9d scorer SHA before extracting FP32 kernels. For a detached lab copy,
stage `Makefile`, `dot4.hip` and the generated `fp.inc` and add `-o fp.inc`.
On amude AMD clang 23, device assembly for `screen` has 128 static
`v_dot4_i32_i8` (16 loop trips, 2048 per lane), 104 VGPR, 32768 B LDS,
zero scratch. All seven kernels report zero SGPR/VGPR spills. CPU build only.

Only in a reserved, idle GPU lab with captures available, for example:

```bash
cd ~/strata-rd/qsa23-dot4
set -e
for start in 65280 199680 348672; do
  for layer in {3..39..4}; do
    HIP_VISIBLE_DEVICES=0 ./dot4 "../qsa23-capture/data/$start.$layer"
  done
done
```

Each invocation reads one actual start/layer, validates the five raw files,
checks sampled scores against scalar host arithmetic and the full causal mask
before timing. Query rows share compact active extent stride, not production
capacity. `warp`, `thread` (long opt-in), `simt` (32/64/32/4 opt-in) are
separate FP32 comparators: match the capture's configuration, not the slowest
arm. All include the original FP32 dead-key tail. SIMT changes reduction order.

`dot4` reads resident signed INT8 vectors with FP32 max-abs/127 scales and
nearest-even rounding, not the CPU interval prototype's double metadata.
`hot` includes query packing and newly completed pooled blocks; `cold` packs
all complete keys instead. `key_full`, `key_delta`, `query` isolate these
costs. Twelve forward/reverse HIP event samples, four executions each, in µs
per 256 queries; cold denotes repacking, **not** cold caches.

`oracle_refine` gathers only the distinct winning complete blocks from captured
cell IDs, assuming perfect candidate discovery and free compaction. It uses
warp FP32 arithmetic, not a proof of bit parity. `hot_plus_oracle_us` sums two
medians, an optimistic workload scenario, not a mathematical time bound.
Budgets subtract this sum from FP32 score alone: the remaining time for extra
work if final selection costs cancel. No intervals, threshold search, actual
candidate counts, selection, cache maintenance, attention or model timing.
A positive budget does not establish a win or exact selection.
