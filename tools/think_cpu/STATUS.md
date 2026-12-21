# STATUS: iteration 2 written, not compiled

Read [HANDOVER.md](HANDOVER.md). Branch `research/d12-opus`, base `e1abe936`, local only.

- Iteration 1 (XR, certified draw, short tile): CPU stage complete, GPU test of `e1abe936` in progress elsewhere. Whole-task forecast about -7%, range -3..-9%, not measured on MI50.
- Iteration 2 (`NEMO_SPLIT_GDP`, explicit draw flag, coherent XR buffers): source only. No compile, replay, forecast or GPU run yet.
- Next action: compile, `mock/mutants.py` in a fresh directory, `split.py`, then `split_probe.hip` on idle cards.
- Stop rule: probe gain below 10 us on the mapped card pairs closes the split without an engine run.
- Open: XR cold prefill cost, port to sharp3 for T1-THINK, rebuild with the HIP 7.14 compiler.
