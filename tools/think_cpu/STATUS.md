# STATUS: iteration 4 written, not compiled

Read [HANDOVER.md](HANDOVER.md). Branch `research/d12-opus`, base `e1abe936`, experimental.

- Iteration 1, measured on MI50 at 8192: XR is exact but 27.8% slower per ID (5.439 vs 4.256 ms, matched queues). Closed. Exporting 12 hardware queues alone costs about 0.075 ms/ID.
- Iteration 2 (`NEMO_SPLIT_GDP`): compiled, symbolic tests passed, GPU probe pending. Stop rule: gain below 10 us on the mapped card pairs closes it without an engine run.
- Iteration 3 (`NEMO_GDP_STEP=64|32|16`, `NEMO_GDP_OUT=2`): compiled, mock replay passed all 258 positions and caught the seeded bank error, 34/36/36 VGPR, no scratch. GPU probe pending. Stop rule: any `FAIL` closes that arm; no engine run unless the stage delta is at most -2% on both stages.
- Iteration 4 (`NEMO_DSA_FRONT=1`): source only. No compile, replay or GPU run yet. Independent of iterations 1-3.
- Next action: compile, `mock/mutants.py` and `mock/front.py` in fresh directories, ISA check of `index_front`, then `front_probe.hip` on stages 1 and 2 with default queues.
- Stop rule for iteration 4: any `FAIL` closes it; no engine run unless the stage delta is at most -1.5% on both stages at both depths; close it if the engine gains less than 1.5% ms/ID at 90K with ordinary MTP acceptance.
- Open: the exchange cost in `sim.py` is too low on busy cards, so its XR and split forecasts are unreliable.
