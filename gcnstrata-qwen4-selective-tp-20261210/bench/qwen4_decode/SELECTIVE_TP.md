# Selective front/head row return component

The retained dense-peer implementation already captured one ten-layer graph per
foreign participant. This prototype changes two decisions rather than repeating
that scheduling experiment: distribute only front matrices with at least 8192
rows (optionally 4096), plus the head on owner 3, and return peer quarters directly
to their original output rows. Small QSA K/V matrices stay local. The two
distributed controls compare compact return DMA plus owner gather with coalesced
remote row stores; each has one owner graph and three foreign graphs per stage.

Every result keeps the original full-input Q8 row arithmetic. Full local matrices
use the qualified Q8 policy; quarter matrices use the already qualified R1 row
API. The component checks actual GGUF formats/shapes, full and quarter weight
bytes, fullword outputs, guards, input immutability and captured DMA node counts.
It executes A→B→A on the same buffers/graphs before ABBA whole-stage timings and
B again afterward. Quantization, quantized-input DMA, publish, returns and joins
are inside the measured stage; host input upload, setup and graph construction
are outside.

The inputs are two complete actual MoE capture windows for the selected owner's
ten layers. Their normalized hidden rows are reused as component activations for
actual front/head weights. They are not claimed to be the original causal front
or head activations. No attention, HC, GDN, expert, state or full-model speedup is
simulated. A run explicitly selects ordinary cached output allocations or
uncached allocations, using the same choice for all three controls. Each owner
graph reads the previous full output before production and reads the new output
after the join through ordinary cached loads into a separate observer buffer.
The observer is checked before host readback of the produced output. There is no
host readback, memset or explicit cache flush between production and consumption.
Both consumer nodes are included in all measured controls. Cached-output failure
must be retained; an uncached-only success would require an explicit production
allocation and capacity change, together with validation of the real consumers.
A successful component does not qualify a production integration or a
tensor-parallel factor-of-four bandwidth claim.

```sh
selective_tp_probe target.gguf ten_capture_paths_A_csv ten_capture_paths_B_csv \
  owner T minimum_rows include_head uncached_output repetitions
```

`STRATA_Q4_Q8_POLICY=1` and exactly four gfx906 GPUs are required. Head admission
requires owner 3. Queue under the current root-owned exclusive lease only; this
source checkpoint does not include an executable lease wrapper yet. The wait
protocol has a five-second terminal failure bound. No foreign peer graph runs on
the owner GPU, and all foreign tails drain before the next replay.
