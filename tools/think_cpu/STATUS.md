# STATUS: iterations 3 and 4 passed their stage rules, iteration 6 CPU checks complete

Read [HANDOVER.md](HANDOVER.md). Branch `research/d12-opus`, base `e1abe936`, experimental. Stage deltas are probe results, not model speed.

- Iteration 1 (XR), measured on MI50 at 8192: exact but 27.8% slower per ID (5.439 vs 4.256 ms, matched queues). Closed. Exporting 12 hardware queues alone costs about 0.075 ms/ID.
- Iteration 2 (`NEMO_SPLIT_GDP`), measured with `split_probe`: gain -22 to -24 us on every card pair. Closed, no engine run.
- Iteration 3 (`NEMO_GDP_STEP`, `NEMO_GDP_OUT`), stage probe on H5, all arms exact. Rule: at most -2% on stages 1 and 2. Passed: step64+out2 (-2.77 / -2.94%), step16+out2 (-2.66 / -2.75%), step64 (-2.24 / -2.37%). Failed: step32, step16 and out2 alone. Engine candidate: `NEMO_GDP_STEP=64 NEMO_GDP_OUT=2`.
- Iteration 4 (`NEMO_DSA_FRONT=1`), stage probe on H5, exact. Rule: at most -1.5% on both stages at both depths. Passed: -1.63 / -1.68% at 8192, -3.45 / -3.61% at 90112. Engine candidate. Close it if the engine gains less than 1.5% ms/ID at 90K with ordinary MTP acceptance.
- Iteration 5 (`NEMO_TAIL_NORM=1|2`): builds clean on amude (`456ab34f`), 39-64 VGPR single, 77 dual, zero scratch, ten mock arms pass, five new defects detected. `tail_probe` scheduled. Stop rule: any `FAIL` closes that level; less than 1.5 us saved per removed norm refutes the idea; no engine run unless the stage delta is at most -1.5% on stages 1 and 3.
- Iteration 6 (`NEMO_GDP_CHAIN=1|2`, `NEMO_SHARED_CHAIN=1`): clang 17 gfx906: fused_step 44/56 VGPR, up_down 67→61 after encoding input in pairs; all scratch-free. Bound 64 alone spilled 16 B. Weight loads precede the wait. Mock 13 arms, 258 targets, five mutants caught. Not GPU evidence.
- Next action: clean amude build and `chain_probe.hip` on stages 1 and 2, default queues.
- Stop rule for iteration 6: any `FAIL` or counter error closes that arm. `gdp2` less than 5 us below `r3` in the `alone` column refutes the launch-boundary explanation. No engine run unless `gdp1` or `gdp2` is at most -1.5% against `r3` on both stages. The shared pair needs `r3+shared` at most -0.7% against `r3` on both.
- Open: the exchange cost in `sim.py` is too low on busy cards, so its XR and split forecasts are wrong.
