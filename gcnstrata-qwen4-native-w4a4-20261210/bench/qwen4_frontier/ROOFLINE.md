# Vega20 arithmetic and copy discriminator

This standalone probe never enters the inference runtime. It reuses the owner
DOT8/DOT2 extension and retains the original full grid experiment with 16
independent accumulators. It measures the exact gfx906 instruction forms emitted
into its ELF, not an architectural marketing peak or a model throughput prediction.

## Two arithmetic geometries

Every arithmetic loop issues 16 vector instructions. The default uses 16 independent
accumulators per thread, 256 threads per block and 8 blocks per actual CU. Each of
the four Radeon Pro VII devices must report 60 CUs and wave64.

`--accumulators 1 --single-wave 1` instead launches one 64-thread block. All 16
instructions update one accumulator. Its result is elapsed nanoseconds per vector
instruction including loop, launch and writeback overhead. It is not a measurement
of isolated instruction latency in cycles. This arm caps iterations at 65536;
the integer results do not overflow and all floating results remain exact integers
below 2^24. The full grid arm permits up to 1048576 iterations under its separate
oracle range. HBM retains only the original full grid geometry.

The compiled resource rows use the actual selected kernel and thread count through
HIP function-attribute and occupancy APIs. Occupancy admission is not utilization.

## Prospective first device packet

Run one immutable job per physical device, each exposed as visible device 0. These
jobs may run concurrently under the existing owner and per-device locks. Each job
runs the five arithmetic modes `sdot4`, `sdot8`, `udot8`, `fdot2`, `hpa` first with
independent accumulators, then with the single-wave dependent geometry, plus one
full grid HBM case. Freeze 65536 iterations, 8 blocks/CU, 20 timed repetitions and 5
warmups; arithmetic batch 1, HBM 256 MiB and batch 32, sensor period 10 ms. Input
values and operation counts are fixed by the source. Retain all raw samples,
oracles, clock observations and resource rows. No frequency or power setting changes.

Each case requires a clean source/ELF/compiler binding, the expected physical BDF,
all 20 samples, complete exact output readback and positive admitted occupancy.
The analyzer must pass. If submission exceeds 10% of any timed host span or there
are no in-window clock samples, preserve the result with its limitation; a new
longer-batch packet is required before making a roof claim. Do not select only the
fastest result or silently change iterations after looking at device results.

The first packet is a discriminator, not a promotion gate. Report per-card rates
and dependency cost. The jobs use the same host monotonic clock domain, but have
separate measurement envelopes and no synchronized sample schedule. Their rates
must not simply be summed into a simultaneous-system measurement. A future
explicit four-device probe has a shared measurement span for that distinct question.

## Interpretation limits

SDOT4 counts 8 scalar operations/instruction, signed and unsigned DOT8 count 16,
DOT2 counts 4, and HPA counts 2. HBM reports logical read+write bytes, not measured
physical DRAM traffic. Sparse sysfs clock observations are neither integrated
cycle clocks nor strict frequency bounds. Cross-device HIP event durations do not
form a common timestamp axis. A simple rate model at sampled clocks is labelled
conditional and is disabled for the single-wave arm.

The numerical oracles cover every output word. Timing excludes output/readback,
hashing and printing; the sampler runs during timed work. A follow-up inference
candidate must demonstrate actual operator savings with real weights and traces,
then same-new-target consistency, task quality, 350K capacity and full runtime
latency before any deployment.
