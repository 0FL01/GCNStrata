# STATUS: CPU stage complete, waiting for a GPU window

Read [HANDOVER.md](HANDOVER.md). Branch `research/d12-think-cpu`, base `19318231`, local only.

- Done: cost baseline, calibrated model, remote expert routes (XR), certified draw, short suffix tiles, gfx906 compile, symbolic replay with seeded defects.
- Nothing is measured on MI50. Forecast for the whole task: about -7%, range -3..-9%.
- Next action: GPU plan step 1 (identical IDs and D/J), then step 2 (`NEMO_CHAIN_TIMES=1` A/B of restart and steady cycle).
- Open: XR cold prefill cost, port to sharp3 for T1-THINK, rebuild with the HIP 7.14 compiler.
