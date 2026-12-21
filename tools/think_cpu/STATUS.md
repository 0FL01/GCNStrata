# STATUS: iteration 5, CPU checks complete

Read [HANDOVER.md](HANDOVER.md). Branch `research/d12-opus`, base `e1abe936`, experimental.

- Iteration 1 (XR), measured on MI50 at 8192: exact but 27.8% slower per ID (5.439 vs 4.256 ms, matched queues). Closed. Exporting 12 hardware queues alone costs about 0.075 ms/ID.
- Iteration 2 (`NEMO_SPLIT_GDP`), measured with `split_probe`: gain -22 to -24 us on every card pair. Closed, no engine run.
- Iteration 3 (`NEMO_GDP_STEP=64|32|16`, `NEMO_GDP_OUT=2`): compiled, mock replay passed all 258 positions and caught the seeded bank error, 34/36/36 VGPR, no scratch. GPU stage table pending. Stop rule: any `FAIL` closes that arm; no engine run unless the stage delta is at most -2% on both stages.
- Iteration 4 (`NEMO_DSA_FRONT=1`): compiled, `index_front` 81 VGPR, no scratch, 258 mock positions, all 13 mutants of the combined run caught. GPU stage table pending. Stop rule: any `FAIL` closes it; no engine run unless the stage delta is at most -1.5% on both stages at both depths; close it if the engine gains less than 1.5% ms/ID at 90K with ordinary MTP acceptance.
- Iteration 5 (`NEMO_TAIL_NORM=1|2`): clang 17 gfx906 device assembly: 39–64 VGPR single, 77 dual, zero scratch. Mock T1 and T2 THINK replay 258 target heads, ten tail arms pass and five new defects detected. No GPU run yet. Independent of iterations 1-4.
- Next action: clean amude build and `tail_probe.hip` on stages 1 and 3 with default queues.
- Stop rule for iteration 5: any `FAIL` closes that level; less than 1.5 us saved per removed norm refutes the idea; no engine run unless the stage delta is at most -1.5% on both stages.
- Open: the exchange cost in `sim.py` is too low on busy cards, so its XR and split forecasts are wrong.
