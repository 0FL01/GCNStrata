# Swift R12 tap observer (diagnostic only)

Set `STRATA_SWIFT_TAPS=1` on the native clean warm Swift R12 run, MICRO4,
greedy, compact target TP4, no phase/width overrides. Not a speed baseline:
the observer substitutes a single kernel for each strided D2D tap copy,
writes mapped memory and prints during commit, so adaptive widths can change.
There are no separate timestamp launches. Graph segmentation/node counts
and perturbation still need device verification.

`dflash_qwen.hpp` selects Q4 Lite block inputs. `Verifier::record_window`
looks up `tap_of_layer(l - 1)` **after** HC0 `gr_read_group` materializes
`mixed_`. Thus indices 19/23/27/31/35 mean normalized inputs to blocks
20/24/28 on GPU2 [20,30) and 32/36 on GPU3 [30,40), not FFN outputs.
The captured Swift release startup confirms these split ranges. The stamp
is after the copy CTA barrier, not the earliest possible HC0 consumer;
take the last row per group. It is not a new inter-stream release protocol.

All five `sink_stage_rows` calls are **outside** capture. In `Verifier::run`
GPU2 enqueues three full-window ring copies after its graph and launch-helper
join, before recursive GPU3 `run`. GPU3 enqueues two after graph sync and
`top_finish`. `commit` waits for the sink event and tags only kept rows.
Tap readiness does not mean host ring availability or accepted-prefix validity.

`PP_ACCEPT`: position, T, raw accepts, STOP-bounded keep, initial, merged,
host run start and host decision ns. Exclude initial/merged windows.
`PP_TAP`: device, layer begin/end, position, T, keep, group, row begin/end,
wait entry/exit, publish, L20/24/28/32/36, GPU3 head input publication,
GPU3 pick, host publication observed/merge done, GPU2 helper pick. Zero
means absent. All GPU stamps use gfx906 wall clock ×40 ns. The last field
is **GPU2** even though emitted with GPU3. Never subtract between clocks.

- GPU2 group end = payload ready before flag; stage end = last publish.
- GPU3 group end = next wait entry, last = head publication including final
  mixer/quantization. Even T uses TP4; GPU3 pick is only a local shard.
  Odd T bypasses TP4, so use full GPU3 pick as last group/stage end instead.
- `top_finish` merges only after helper drain on CPU. The actual choice is
  host-only after `serve_stop_bound`; report host run→decision, observed
  publication→merge and merge→decision separately, not GPU→host deltas.

Private runner and reducer on amude: `cd ~/strata-rd/swift13-taps`, then
`sh run.sh sample01` in the coordinator's idle window (takes both locks).
Re-reduce with `python3 -B reduce.py sample01`. Summary is in microseconds
by width/group, including the group containing the last kept row. Clean
outputs, cache reuse, fresh counts and finishes must match the pinned Swift
capture. No qualification, deployment or speedup claim.
