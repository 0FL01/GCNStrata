# Swift causal continuation (diagnostic only)

Start with the eager PP2 block-input mailbox. `STRATA_OFF13_CAUSAL=sham|use`
requires `STRATA_OFF13=0:2:5:8:1:1`, `STRATA_OFF13_EAGER=1`, a read-only
`STRATA_OFF13_FIT` and `STRATA_OFF13_CUT=1..5`. The normal adaptive policy
must choose widths: `STRATA_Q4_WIDTH_DIAGNOSTIC=record`, never `match`.
The worker has no access to the target decisions or a saved trajectory.

`swift13-pilot/frozen/taps.bin` is the 65536-byte coefficient tensor, **not**
the raw dump. Pilot `train.sh` ran the unmodified `depth_tap_fit.py` from
f80d51bc on `train01/pilot/taps.bin` (55,302 synthetic rows). No fit file
belongs in Git. The adapter verifies its frozen hash before loading inputs.
In the new private lab root, after building and recording `elf.sha`:

```sh
umask 077
install -m 600 ../swift13-pilot/frozen/taps.bin fit.bin
python3 -B source/bench/qwen4_decode/swift13_causal.py FULL_COMMIT_SHA
python3 -B native.py  # input/ELF/fit pins only
```

Only in an authorized idle GPU window under the lab locks:

```sh
sha256sum -c elf.sha
python3 -B native.py scale01 swift12 5
# Optional independent split run: two provisional and three canonical layers.
python3 -B native.py scale02 swift12 2
```

The arms are clean, sham (execute the entire private path but discard), and
use (consume a finite landed FP16 residual only on a validated hit). The wire
encodes residual/256 in FP16 and restores the factor in FP32, leaving tap
transport unchanged. `used_only_ms` averages only asks consuming that payload,
not all key matches (including nonfinite fallbacks). A cut of
5 still runs final RMSNorm, head and selector on the normal drafter. For a
smaller cut, PP3 resumes at the next layer with its true, committed ring. The
private provisional rows occupy spare slots only. Misses, missing proposals,
short context room, discontinuous history and clipped branches cannot consume
the residual. Worker failure poisons the run rather than reusing its buffers.

`CAUSAL13` columns: `p T predicted_k raw_k kept eligible hit used incoming
joint prediction_ms post_commit_join_ms next_ask_ms`. `incoming` associates a
residual used in the previous ask with this window's realized yield. `used`
describes the next ask. `EAGER13` retains the eager timestamps; decision is
sampled before commit, joined after commit. A post-decision completion can
therefore still avoid an exposed wait. Host timestamps are observations,
not GPU timestamps. No predicted or target token IDs are logged in markers.

`summary.json` omits the seed in warm performance and coverage figures. It
compares actual generated IDs, reuse, request and input bindings and permits
adaptive width/acceptance differences. Compare pooled TG and full wall time
across arms, not just conditional yield or hits. No output-identity assertion
constitutes canonical KV equality or serving qualification.

The driver requires `STRATA_OFF13_CPU=31` (physical core 15 on amude, SMT
sibling of pool CPU 15). All 15 non-host physical cores have pool workers;
this is not an exclusive reservation. The fully resident verifier should
leave that worker parked. `PIN13 p T host_cpu poll_cpu ready_cpu done_cpu
host_pkg host_core worker_pkg worker_core submit_wall submit_cpu total_wall
total_cpu` verifies placement and reports thread time vs elapsed ms from
mailbox observation. Odd widths have no TP4 poll (`-1`). Fail closed on
unknown topology, a shared physical core or changed affinity.
