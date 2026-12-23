# Native NemoChonk server

Run from the repository root with Python 3 and the `regex` package. By default the only
model input is the native engine's MC Fidelity Nano GGUF, including its Tekken
v15 vocabulary. No tokenizer sidecar, model download or GPU Python library is
needed.

```sh
python3 -m serve.nemo --model /path/model.gguf --engine /path/strata-nemo --ctx 8192 --port 8080
```

Defaults to `127.0.0.1`. Set `STRATA_API_KEY` in the service environment to
require `Authorization: Bearer …` or `X-Api-Key` (comma-separated keys are
accepted). Prefer the environment over `--api-key` to avoid exposing a key in
process listings. Non-loopback binding requires a key; use a TLS proxy for
network traffic. `/health` is public and indicates subprocess liveness, not
inference success. The adapter never logs request or response bodies, headers, raw native stderr
or error details. See [progress](#operator-progress) for operational events.

For production, run `python3 -m serve.nemo --config /configs/nemo.json` with
one `STRATA_API_KEY` supplied by the service environment. No CLI overrides,
duplicate or extra fields are allowed. D10 builds the D9 production graph and
its 8192-token chunks / 256-token microbatches into the native engine. Use the
binary and adapter from the same revision; a D9 binary still depends on the old
switches. Roll back the pair, not just the executable.

Baseline `--config` sets `NEMO_MTP=1` and `NEMO_LOCK_EMBED=1` as execution policy.
Only those exact `NEMO_*` settings may already be present. Even old switches
with matching values fail startup. Allow sufficient memlock for the 816 MiB
host embedding table. The adapter requests sample counters privately via
`NEMO_DRAFT_STATS=1`. The D9 RAM budget is a separate optional JSON integer
`ram_cache_mib` (0–49152 MiB, omitted or zero disables RAM, not GPU reuse).
A positive budget sets `NEMO_RAM_MIB` internally; never export it for `--config`.
The optional production JSON field `profile` is `"off"` by default. `"t1"`,
`"t2"` and `"t2-think"` require a matching D12 engine and an absolute
`steering` file path; omit `steering` when off. Keep both inputs immutable.
Before launch the adapter checks SHA-256 of the steering file and the entire
H5 GGUF against the pins in `engine.py` (allow an extra model read at startup).
Only the child receives `NEMO_PROFILE` and `NEMO_STEER`; never export them.
For standalone use, add `--profile t1` (or `t2` / `t2-think`) and
`--steering /absolute/path/edge0.f32` instead of `--config`. The adapter
requires a matching native profile acknowledgment; an old D10 binary is not
an opt-in implementation. The profile is fixed for the process. Standalone health and the `engine` object in `/metrics`
report the profile and, when active, both hashes. Only `t2-think` changes the
sampler at reasoning boundaries (`Y 0.5` inside, `Y -1` outside); `y_draws`
and `y_changes` in timings and latest request metrics count enabled draws
and explicit sampler changes, not implicit prompt resets.

Research only: `NEMO_LOOP=shadow|replay|reroute|fixed` in the environment of a
standalone `--profile t2` process replaces the T2 probe with a second block-12
expert visit ([src/nemo/loop.hpp](../../src/nemo/loop.hpp)); `--config` rejects
it. READY must end in `loop-<mode>`. `shadow` computes and records the visit but
must stay bit-identical to `t1`. After the last draw the adapter sends one `L`
and reports ten content-free values as `loop` in timings and latest metrics and
as one `[LOOP]` log line, for committed THINK rows past the 64-ID hold computed
since P/K. Any nonzero `mismatched` invalidates the run as treatment evidence;
`open` counts rows with a nonzero gate (in `shadow`, rows that would have had
one). Cancelled and failed requests report nothing.
`fixed` instead keeps T2's own probe but holds the primary's expert IDs and
weights: `t1` → `fixed` changes only the expert input, `fixed` → `t2` releases
routing. Its `rel_*` is the change of the expanded route over the primary route
and `dose_mean_ppm` half the mean `rel`; the other modes measure the mix before
expansion, so their ratios are not comparable. `open` counts rows whose probe
differed from the primary at all. `capped`, `switched` and
`switch_energy_ppm` are zero by construction in `fixed` and say nothing about
how often T2 would have switched experts.

`NEMO_LOOP=memory` is `fixed` with one change: the second expert input moves
toward block 12's own GDP readout for the token instead of along the effort
vector. Use the orthogonal part of the readout, bounded by both the orthogonal
effort step length and its angular displacement **before** RMS gain. These are
not bounds on the expanded write. Held route, gain 0.5 and all ten counters are those
of `fixed` and directly comparable, except that `capped` counts shortened rows.

`NEMO_LOOP=deep` runs every thought as exact `t1` through its first 2048 IDs and
as shipped `t2` from there until it closes. The count is the THINK age both
profiles already use, so nothing before the thought affects it and there is no
new state. While no thought in the context is longer, target and MTP state must
equal `t1`. Compare `D0` (target without the recipe string, including age)
and `J` (draft) on the same tokens. `D0` is a state-test diagnostic only on
`t1` and `deep`; `D` still hashes the recipe. No forced stop or correctness label. `open` counts rows with a `t2` response, `capped` late rows
that ran as `t1`, `mismatched` also covers that choice, and `rel_*` and
`dose_mean_ppm` include the `t1` rows as zero. A request with `open` 0 had no measured new correction;
previously cached rows can still influence it.

`NEMO_LOOP=steady` has no second visit. It is `t1` with a dose between 0 and 2
shifts instead of always 1. The residual entering block 12 is read along the
effort vector, where one shift is one unit. If the last 64 IDs of a thought read
closer to max effort than the THINK IDs before that thought did on average, the
dose rises by that difference; if closer to low effort, it falls. Each context,
including a child's, is its own reference, and a context without 64 earlier THINK
IDs is exact `t1` (compare `J`). The running sum and count are two FP64 values per position in
block 12's cache, so prefill, drafts, rewind and RAM donors handle it like KV.
`dose_mean_ppm` is the mean dose (1000000 is `t1`), `rel_*` its distance from 1,
`switched` counts rows above 1, `capped` rows at 0 or 2 and `open` rows above 0.
The reading precedes all steering, so replaying recorded IDs gives the dose
this mode would have chosen on them, whatever profile sampled them.

`NEMO_LOOP=reread` is shipped `t2` plus a second attention read on the rows `t2`
leaves alone: the first 64 IDs of each thought, and the first 64 from the ID that
ends it (text, tool name, start of the arguments). Blocks 14 and 19 repeat the
same query with every THINK row withheld before the top-2048 selection, and the
attention output becomes the mean of both reads. No text, tool, result or length
is interpreted; control IDs alone decide. GDP states and the first read still hold
the thoughts. One int per position in block 12's cache counts rows outside THINK,
so rewind, drafts and RAM donors handle it like KV. With fewer than 2048 such rows
the second read is not applied; until one is, the draft state must equal `t2`
(compare `J`). The `L` fields describe these rows, not late THINK: `rows` counts
them, `open` those with the second read applied, `capped` those after the thought.
Over `open` rows, `rel_*` is the difference of the two reads over the first
(larger of the two blocks), `dose_mean_ppm` half its mean, `switch_energy_ppm` the
mean share of the first selection that was THINK, and `switched` counts rows where
that share exceeds one half. None of these measures whether an action is better.

`NEMO_LOOP=circuit` is shipped `t2` plus a second pass through blocks 14 to 18, one
whole period of the network: a sparse read of the context, then four recurrent
blocks. The second read uses a new query, formed after the first pass, on the same
stored rows. The recurrent blocks keep a second state for it, saved and restored
with the first. Every token takes the second pass, but only THINK rows keep part of
its result: in each residual lane, what is orthogonal both to the residual before
the first pass and to the first pass's own step, and no longer than that step. A
second pass that only repeats the first writes nothing. Until a context holds its
first THINK ID, the draft state must equal `t2` (compare `J`). The `L` fields cover
all THINK rows, from the opening ID: `rel_*` is the second step over the first,
`dose_mean_ppm` the mean of what was written over the first, `open` rows with a
write, `switched` rows where most of the second step was new, `capped` rows with a
shortened lane. Five more blocks run on GPU 1 for every token, prompts included.
None of these fields measures whether an action is better.

`NEMO_LOOP=ground` is shipped `t2` plus a balance on what a thought reads. For every
THINK row, blocks 14 and 19 count how many of the 2048 rows their attention selected
are THINK themselves. At half or fewer the output keeps its bits. Above that,
`reread`'s second read without THINK rows is mixed in, just enough to bring the rest
of the context back to half by row count, and never by more than half. The
composition of the read alone decides: no step, length, tool or text does, and rows
outside THINK are never changed. It stores the same int per position as `reread`,
and until a row opens the gate the draft state must equal `t2` (compare `J`). Both
selections and both attention reads run on every THINK row, open or not. `rows`
counts THINK rows, `open` those changed, `capped` those without a second read (fewer
than 2048 rows outside THINK), and `switched` those whose read held a larger share of
THINK than the context does. Over rows with a second read, `rel_*` is the difference
of the reads over the first, `dose_mean_ppm` the mean of what was written, and
`switch_energy_ppm` the mean share of THINK in the first read. None of these
measures whether a thought is right or repeats itself.

`NEMO_LOOP=renew` (lab only) keeps the current thought in both reads. During THINK,
blocks 14 and 19 independently mix in half of a second read without **earlier**
thoughts if those earlier rows (1) number at least 2048 in context, (2) outnumber
current thought rows in the first selection and (3) exceed their context share
there. All comparisons use counts, not attention mass. Reopening starts a new
thought. No history is deleted; the same one-int cache as `ground` is used.
`L` as for `ground`, but `capped` means fewer than 2048 surviving rows including
current THINK, `switched` is either block qualifying, `open` a nonzero write.
`switch_energy_ppm` averages the larger selected earlier share, counting it as
zero in a block where earlier did not beat current. This tests reliance on past
reasoning, not whether it was redundant or correct.

`NEMO_LOOP=finish` runs each thought either as shipped `t2` or as exact `t1`, chosen
before it opens and fixed until it closes. An action is what the model writes from
the end of a thought (or a call without one) to EOS, and is substantial from 512 IDs.
Thoughts are `t1` once a second substantial action has ended before the context took
in 16384 IDs the model did not write. Each further substantial action renews that
span; when it runs out, thoughts are `t2` again and two are needed once more. THINK
and small actions do not use up the span, tool results and user text (a meter
included) do. No text, exit code, tool name or message role is interpreted, and
success is not judged. The choice is a fold over committed IDs on the host, so there
is no new state to save, and prefill, drafts, rewind and RAM donors agree. Until a
thought runs as `t1` past its 64th ID, the draft state must equal `t2` (compare `J`).
The `L` fields are those of `deep`: `capped` counts late rows that ran as `t1`,
`open` those with a `t2` response, `rows` both, and `mismatched` also covers the
choice. In a request that computed only its own thought, `capped` is 0 or `rows`.

`NEMO_LOOP=outset` is shipped `t2` plus its full response on the first 64 IDs of some
thoughts, rows that `t1` and `t2` leave at stock MAX. These are the thoughts that open
after a tool result while the current request has no completed substantial action
(`finish`'s 512 IDs to EOS). From the 65th ID they are `t2` with its usual ramp. The
first thought about a request and every thought after that action are unchanged `t2`.
A user block with no tool result since the last EOS starts a new request; a meter
behind the results does not. A context that begins with a summary has no attempt yet.
No result, exit code, tool name or text is interpreted, and an attempt counts whatever
came of it. Like `finish`, the choice is a fold over committed IDs on the host. Until
the first such opening the draft state must equal `t2` (compare `J`). The `L` fields
describe openings: `rows` counts the changed rows, `capped` opening rows left alone,
`switched` thoughts opened this way, `open` rows whose probe differed, and `rel_*` and
`dose_mean_ppm` are those of `fixed` over `rows`. `mismatched` also covers late THINK.
None of these measures whether a thought took a better course.

`NEMO_LOOP=outset-returns` uses the same gate and counters but ignores an EOS
following tool results with neither THINK nor TOOL_CALLS since the previous EOS.
This preserves both the results and any completed attempt across a client-written
assistant turn and the following user meter. No prompt or text inspection is
needed. A real plain answer in that position is indistinguishable: the next
user block will also be treated as part of the same request.

`NEMO_LOOP=adrift` is shipped `t2` with a shift that grows to as much as three times
`t1`'s while a thought goes over its own ground in no order. Each 128 IDs of a thought
are described by how often block 12's router picks each expert, read from the residual
before any steering. While a thought moves on, the stretches most like the present one
are the latest; when it checks or restarts, they lie anywhere. The mean lag of the four
most alike is scaled to 0 for the last four and 1 for chance at that number of
stretches, so length alone does not raise it, and averaged over eight stretches. Up to 0.5 the row
keeps `t2`'s bits, at 1 it gets two more shifts, and the gate closes when the thought
moves on. It has no reading through ID 2048. No text, tool, step or outcome is
interpreted, and it cannot tell useful checking from useless. The probe stays one shift
beyond the primary input. Picks and readings are 24 bytes per position in block 12's
cache, so rewind, drafts and RAM donors handle them like KV. Until a row opens the
draft state must equal `t2` (compare `J`). In the `L` fields `switched` counts rows with
a reading, `open` those with a larger shift, `capped` those with all of it; `rel_*` is the
reading and `dose_mean_ppm` the mean opening, both over all late rows. The reading
depends on IDs alone: replaying a recorded thought gives the one it would have had,
whatever profile sampled it. For that, `A` (`NEMO_STATE_TEST=1`, raw pipe) answers
`ADRIFT n`, then for each thought with a reading that was computed whole since the last `P`
` | from rows opens half changed peak_ppm`: its first position and length, the ages at
which the opening first exceeds 0 and reaches one half (0 if never), the rows changed
and the highest reading.

`NEMO_LOOP=retrace` is `adrift` with a reading near the start of a thought. `adrift`
compares a stretch only with its own thought and so says nothing through ID 2048. Here
the first 16 stretches of a thought are compared with 16 before them, taken from earlier
thoughts of the context as far as the thought has too few of its own, and four
orders are enough for a reading. It starts at ID 513 if the context holds eight earlier
complete stretches, at ID 1537 if it holds none. The shift, its bound and the opening are
`adrift`'s, and from ID 3073 on the gate for the same IDs is `adrift`'s bit for bit.
Returning to an earlier thought is not proof of waste: a thought that uses one can read
as adrift. Rows take 28 bytes in block 12's cache. `J` equals `t2` until a row opens.
In `L`, `rows` and `mismatched` cover all late rows computed, `output_rows` those sampled,
and **all other fields sampled rows only** (every row if nothing was sampled, as in a
replay). `switched` counts rows with a reading, `open` a larger shift, `capped` all of it;
`switch_energy_ppm` is the share of `open` rows through ID 2048, exposure that `adrift`
cannot have. Which rows have a reading follows from the IDs, and `mismatched` checks it.
`A` answers `RETRACE` with `adrift`'s fields.

To test whether ordering predicts persistence beyond age, replay recorded **non-Adrift**
IDs with their original prefixes, without sampling. At THINK ages `a = 2049, 3073, 4097, …`
(opening ID is 1), `P` through age `a-1`, then append just ID `a` with `K` or a longer
`P`. Drain `MORE` with `C` each time. Require the second `OK` to reuse exactly the
previous length. `L` now covers just that row: `rows=switched=1`, `output=mismatched=0`.
`rel_p50_ppm` is the reading through `a-1`; `dose_mean_ppm` is the opening. Continue
forward on the same tape. `A` omits prefix-cut thoughts; whole-thought peaks and
active counts also see the future.

At each age compare thoughts reaching `a+1024` with those ending sooner. Exclude
unknown outcomes (truncated before that horizon without a close), deduplicate repeated
prefixes and count each pair at that age once. Score 1 if the survivor had higher
opening, 0 if lower, ½ for ties. An age-only schedule scores ½; report pair and tie
counts, not a score for empty strata. Compare raw readings too: a signal lost to
clipping is not evidence for the applied gate. Repeated ages are not independent.
This tests prediction, not whether steering helps.

`NEMO_LOOP=broad` is shipped `t2` with a wider sparse read in long thoughts about large tool
output. Attention keeps the 2048 rows that a separate index scores highest; a batch of
results can hold several times as many. At blocks 14 and 19 a widened row also attends to
the next 2048 by the same scores, and the two reads are joined by the model's own attention
weights, as one cut at 4096 would have done.

A batch is at least 8192 IDs brought in since the model's own last turn, up to the end of a
tool result; an assistant turn with neither THINK nor a call is the client's and ends
nothing. A thought is exposed if it opens before the context has grown by another 8192 IDs.
Only its rows past ID 2048 are widened. All other rows, short thoughts included, run `t2`'s
kernels alone. The choice is a fold over committed IDs on the host, so there is no new state
to save, and turns, tool names, text and time are not looked at.

Until a row is widened the draft state must equal `t2` (compare `J`). In the `L` fields
`rows` are the widened rows, `capped` rows past ID 2048 of thoughts that are not exposed,
`rel_*` the share of attention weight on the added rows (the mean over heads, the larger of
the two blocks'), `dose_mean_ppm` the mean relative change of the read, `switched` rows where
some head gave the added rows more than half. `mismatched` includes widened rows that were
not read twice; `switch_energy_ppm` is 0. A small share means that the cut costs these blocks
nothing; a large one does not show that the added rows help. To measure without sampling, `P` the
prompt with the batch, append a thought of more than 2048 IDs and read `L`.

`NEMO_LOOP=asked` (lab only) is shipped `t2` plus the user's request. An attention query keeps
2048 rows of the whole context, so in a long session the few hundred rows that say what was
asked compete with every result and thought. The hypothesis is that a model which does not
read the request cannot see that it is fulfilled, and goes on checking. On every row the model
writes, thought and action, blocks 14 and 19 also attend to the rows of the request that their
selection left out, and the two reads are joined by the model's own attention weights, as
`broad` joins its two. No row is displaced and nothing is preferred. Where the selection
already holds the whole request, or the missing rows get no weight, `t2`'s bits stay.

A request is a user block with no tool result since the model's own last turn; a meter behind
results is none. The second read holds 2048 rows: whole requests, from the latest back, and one
that does not fit is passed over. At most eight are remembered. A user block after an answer
with neither THINK nor a call is missed if results came before that answer. This is a fold over
committed IDs on the host: no new device state, no text, tool name, turn count or outcome. EOS,
`[THINK]` and tool calls are sampled as before. Until a row that the model wrote lies past
position 2048 the draft state must equal `t2` (compare `J`).

In `L`, `rows` are the rows the model wrote, `capped` those without a second read (no request
that fits, or a context of one selection), `open` those whose read had left out some of the
request, `switched` those where a head gave the missing rows more than half the weight. Over
rows with a second read, `rel_*` is the weight on the missing rows (mean over heads),
`dose_mean_ppm` the relative change of the read and `switch_energy_ppm` the part of the request
that was left out; count and ratios are the larger of the two blocks'. `A`
(`NEMO_STATE_TEST=1`, raw pipe) answers `ASKED n`, then for each turn computed whole since the
last `P` ` | from thought action calls ended asked read left_ppm share_ppm dose_ppm peak_ppm`:
first position, rows in and outside THINK, whether it holds a call and an EOS, rows of the
request, rows with a second read, and their means.

Test the premise before running a client:

1. **Is the request missing?** Replay recorded `t2` sessions without sampling (`R`, `P`, `C`
   while `MORE`, `L`, `A`). If `left_ppm` or `share_ppm` is near zero on the turns after the work
   was complete, the hypothesis is wrong. Stop there.
2. **Does it change the right decision?** Take recorded prompts from two groups: *complete* (an
   independent check passes everything asked) and *incomplete* (something asked for is still
   missing). From each, sample one turn under `t2` and under `asked` with the same seeds, and
   record whether it ends in a call or an answer. The hypothesis predicts more answers on
   complete prompts and no more on incomplete ones. More on both is only brevity: reject it.

Neither step shows that whole sessions get faster.

`NEMO_LOOP=ready` leaves the target exactly shipped `t2` and changes the sampler
inside THINK ([src/nemo/proposal.hpp](../../src/nemo/proposal.hpp)). When the
stock draw goes on thinking, a second independent draw is taken from the same
scores. Only if that draw is `[/THINK]`, a second pass closes the thought on a
temporary branch and follows the model's own first choices for up to 16 IDs. If a
stock draw agrees at every one and the opening includes a tool name and `[ARGS]`, the thought closes;
otherwise the first draw stands. With stock closing probability `p` and
probability `s` of drawing that opening, closing becomes `p + P(stays)*p*s`: zero
stays zero, stock closes stand, and there is no length, timer or forced exit.
Actions and final answers are sampled as before, and a proposed final answer is
never supported. It keeps no state, so equal IDs and seeds decide equally after
rewind or from a RAM donor, and `D` equals `t2` on the same IDs. Tool-call
arguments, results and correctness are not judged.

`NEMO_LOOP=ready-shadow` does all of this but never closes a thought: with the
same seeds it must return exactly the IDs of `t2`. Both report other `L` fields:
`think_draws`; `proposals` (second passes); `supported`; `accepted` (0 in shadow);
`after_support`, the THINK IDs drawn from a thought's first supported proposal
on, which `ready` would not have generated; `compared`, supported openings later
set against the action taken, with `same_tool` (equal through `[ARGS]`) and
`same_action` (all previewed IDs); and the rows and microseconds of second passes.

Two native lab commands judge such a gate on recorded IDs without decoding a
thought. They need `NEMO_STATE_TEST=1` and MTP, work on the raw pipe only and
require `ready-shadow` or `ready`. `H <least>` reports the last measured prompt
and arms subsequent prefills (`H -1` reports all and disarms). Only newly
computed rows count: append the entire recorded thought after its prompt,
checking the exact reuse offset. The two-row screen uses the head’s FP32 octets
and wave tree, cross-checked against both scores at every full projection. The reply is
`HAZARD listed thoughts ids saved closing_ppm projections us`, then for each
thought of at least `least` continuing IDs ` | from rows saved hazard_ppm loose_ppm last_ppm
exact offer_ppm cut cut cut cut`. `hazard` sums the `[/THINK]` probability at temperature 1
without filters over the IDs that went on; `loose` is the part counted by an upper bound; `last`
is the probability where the thought ended. `saved` is the expected number of
recorded IDs that `ready` would not have generated if its second pass always
agreed: a ceiling on that path. `closing_ppm` averages `hazard+last` over all
complete thoughts; for the model and sampler that generated them it should be near
1000000. `offer_ppm` gives the chance of any offer. Each `cut` is a prefix length drawn from where that ceiling would close.
`P` that prefix under `ready-shadow` and send `B <seed>`: `BRANCH supported n ids…` is one
second pass there, and its mean over seeds and cuts estimates the support rate.

`W <from>` is a third such command, for any profile and mode. It reports the last
prompt and scores the following ones from row `from` on (`W 0` stops): how probable the
recorded IDs were at temperature 1 without filters. Nothing is sampled. The reply is
`SCORE at rows top first opening all us`, the last four as thousandths of a nat (surprise,
lower is more probable) for the first scored ID, the 16 after it and all of them, then
microseconds; `top` counts IDs that were the first choice. `at` must equal `from`,
otherwise the first rows were reused and not scored. To ask how early a thought had
settled the action it led to, end it at a cut, append `[/THINK]` and the recorded
action, and score from `[/THINK]`: `all - first` is the action alone. A low value shows
that the action was within reach there, not that the model would have taken it. A
high one says nothing about other actions as good.

`NEMO_LOOP=firm` leaves the target exactly shipped `t2` and changes the sampler outside
THINK ([src/nemo/firm.hpp](../../src/nemo/firm.hpp)). An ID that is not the model's first
choice is drawn a second time from the same scores, and the more probable of the two
stands. A rare ID then needs two rare draws; equal alternatives stay equal. THINK and its
end are drawn as before, and EOS and `[THINK]` keep exactly their stock chance at every
prefix. Whether a reply calls a tool or answers is such a draw and moves towards the
model's preference. There is no threshold, tool name, text or outcome, no further model
pass and no state: `D` equals `t2` on the same IDs, and with the same seeds the IDs are
`t2`'s until a draw is replaced. A mistake that the model prefers becomes more likely, not
less. `L` reports `action_draws`, `second_draws`, `changed`, `changed_through_args` (up to
the reply's first `[ARGS]`) and `second_draw_us`.

Judge it on recorded sessions before sampling any. Under `firm`, `W` adds to its reply, for each
action that opens within the scored rows, ` | from rows other select_ppm content_milli
worst_ppm at`: its first position and length, the IDs that could be replaced, the chance
that any through the first `[ARGS]` would be, the expected number after it, and the largest
single chance with its position. Send `R`, `W 1`, `P` with the whole recording, `C` while
the answer is `MORE`, then `W 0`. This assumes temperature 1 without filters and `t2`'s
state, so use recordings that `t2` sampled. A replacement is a different ID, not a better one.

`U <lo> <hi>` (`NEMO_STATE_TEST=1`, profile off, raw pipe) prints
`MEAN at rows` and 9216 values: the mean residual entering block 12, where `t1` and `t2`
add the effort vector, over rows `lo` to `hi-1` of the last prompt. It then reads the same
rows of the following ones (`U 0 0` stops). It is a host sum over rows that prefill has
already copied there. `tools/nemo_bench/outcome_direction.py` turns such means of
repeated graded OFF responses into another vector for `--steering`, or writes none if
the direction does not predict later work in projects it was not learned from. For each response
send `R`, `U a b`, `P` with the first `b` IDs, `C` while the answer is `MORE`, then `U 0 0`.
`a` is the row after `[THINK]` and `b-a` half the shortest thought of that prompt, rounded
down; `rows` must equal `b-a`. A learned vector runs in the unchanged `t1` or `t2`
of a standalone process that declares its hash in `NEMO_STEER_SHA256`; health, digests and
the RAM namespace then carry that hash, and `--config` rejects the variable. A file of
zeros is the bypass: `t2` then writes nothing.

`NEMO_LOOP=exit` splits T2's correction into the same experts on the shifted
input (held) and the change of route on top of it (route), each with its own
gain `0.5*clip(w . (1, familiar, decisive, familiar*decisive), -1, 1)`.
`familiar` is the share of a token's GDP value energy that block 12's memory
predicted before writing it; `decisive` is the probe's selection margin over
margin plus the largest score move. It requires `NEMO_LOOP_EXIT`: `zero` (must be
bit-identical to `t1`), `live` (`0,1,0,0,0,0,0,1`) or eight numbers, held then
route. `1,0,0,0,0,0,0,0` must equal `fixed` and `1,0,0,0,1,0,0,0` shipped `t2`.
READY must end in `loop-exit=<value>`, which is also part of the RAM namespace.
Every value runs the same work, so `zero` measures the signals and the cost
without a treatment. `rel_*` and the switch counters describe T2's ungated
response; `dose_mean_ppm` is what was written, `capped` a gain at ±0.5. Twelve
more fields give the signals and mean absolute gains (0.5 is 500000);
`familiar_head_ppm` and `familiar_tail_ppm` split the request's sampled rows in half.
The last three report the ungated RMS of the activation, routing (including
mixture weights), and combined differences divided by the primary norm per
row, in ppm. The two components need not be orthogonal. These are local
changes to the expanded route, not a measure of task utility.

`NEMO_LOOP_EXIT=witness` is shipped `t2` except where the extra effort step
changed the expert set. There the same router also scores the finished `t1`
block, and the route part is scaled by how much of the probe's preference for
the new experts over the replaced ones that score confirms, from 0 (`fixed`'s
write) to 1 (`t2`'s). It costs one more router scoring than the other values.
Here `capped` counts changed sets admitted at less than `t2`'s gain, and
`decisive_*` reports this trust, which is 1 on rows without a change. Mean trust
on changed rows is `1 - rows*(1 - route_gain_ppm/500000)/switched`.

The optional JSON string `decode_plan` defaults to `"stock"` (legacy behavior).
The only [qualified MI50 deployment](../../docs/OPERATIONS.md#current-production)
is `"decode_plan": "mi50"` with `"profile": "off"` on H5, 32768 MiB RAM,
500000 context and four gfx906 cards. Steering configurations remain research
options, not part of this qualification. The MI50 plan requires an explicit
`profile` in production JSON, even when off. For standalone
runs use `--decode-plan mi50`. The plan is process-wide and independent of
`profile`. Never export `NEMO_DECODE_PLAN`: only the child receives it for
`mi50`. Startup in this revision requires `READY mi50 h5mx1` or
`READY <profile> mi50 h5mx1`. Never mix an older MI50 adapter and this ELF.
`/health` and the `engine` object in `/metrics` report `"decode_plan": "mi50"`
and `"weight_layout": "h5mx1"`. The stock plan retains the previous layout.

H5MX1 is a lossless device representation, **not** a new GGUF. Only the
MI50 plan uses it. At load time each MXFP4 bank is split into unchanged
16-byte payloads and E8M0 scales. Up packs a positive row minimum and 24
2-bit offsets into 8 bytes. Down packs four 64-lane mask pairs per 256 blocks
(base 119, MTP 120); outliers and marker collisions use a 256-byte escape.
All payloads and reconstructed scale bits are checked before serving. The
adapter requires the original pinned H5. No offline converter, sidecar or
writable model mapping is needed. GPU 0 gathers target embedding rows from
the same read-only host mapping as MTP into its own pinned tile; production
still requires `NEMO_LOCK_EMBED=1`. All expert banks stay resident on GPU.

The MI50 plan overlaps the sparse DSA index path with K/V/Q projection
on the existing MoE fork and stages per-head GDP inputs in shared memory.
For unfiltered unit-temperature draws a split-head DMA reduction may certify
the original CDF choice; uncertified draws reuse the same scores and seed.
Check `local step=… front=…` and `unit direct=… fallback=…` at orderly
`NEMO_CHAIN_TIMES=1` lab teardown for actual exposure. These counters include
warmup/discarded kernel work or sampler attempts, not user-visible tokens.
Changing the plan requires a process restart, not an in-session toggle.

For diagnostic runs use explicit `--engine` and `--model` instead.

Example stock JSON, **not** the MI50 plan. The matching
[MI50 template](https://huggingface.co/MECHUK/NemoChonk-Nano-95B-A7B-Heretic-MC-GGUF/tree/ee438d1bf0be277be08d2c920dcf6c5fb1811798/d13) explicitly sets `"profile": "off"` and
`"decode_plan": "mi50"`; both examples omit Vision. The MAX reasoning
setting belongs to requests, not this file.

```json
{
  "arch": "nemo",
  "exe": "/qualified-strata",
  "model_name": "mistral-5-nano",
  "model": "/home/radneon/models-nvme/nemo.gguf",
  "context": 500000,
  "ram_cache_mib": 32768,
  "bind": "0.0.0.0",
  "port": 8080
}
```

For OpenCode set `limit.context` to `500000` after deployment. This includes both input and generation; reserve output space when constructing prompts. Use the matching engine, adapter and a new profile JSON together; do not edit the previous release profile.

- Public `GET /health` reports `status`, `loaded`, `model`, `max_context`,
  `api_key` (boolean only) and `images` (whether Pixtral is enabled). It returns 503 during shutdown
  or after engine exit. Authenticated `GET /v1/status` adds `activity.in_flight`
  (preparing, queued and running jobs). Pause clients before maintenance; this is not a drain.
- `GET /v1/models` reports `mistral-5-nano` (override via `--model-id`).
- `POST /v1/chat/completions` accepts JSON with a Content-Length, up to 16 MiB.
  Supports text, `tools` (`auto` or `none`), tool history, `reasoning_effort`
  (`low`, `high` default, `max`), `temperature`, `top_p`, `top_k`, `min_p` (0–1, default 0), `seed`,
  `stop`, `max_tokens` or `max_completion_tokens`, and `stream`. Omitting the token limit
  permits the entire remaining context; a larger limit is clipped. Use
  `reasoning_effort`, not Qwen thinking switches. Only neutral penalties
  (repetition 1, frequency and presence 0) are supported.
  Nonzero `min_p` requires an engine
  supporting the optional fifth sampling argument. Tools are
  advertised in the prompt, not executed or schema-constrained by the server.
  `parallel_tool_calls: false` ends output before a second tool call. Function
  `strict: true` is rejected; an unadvertised generated name is an error (502), not a valid call.
  Without tools or with `tool_choice: "none"`, a native tool marker ends output
  without emitting a call. Stops apply within content, reasoning, function names
  and arguments. Only act on `finish_reason: "tool_calls"` after validating the
  calls: `stop` or `length` can leave partial arguments. History preserves
  string arguments byte-for-byte, including empty strings, rather than
  reserializing JSON as the Python mistral-common tokenizer does. Returned
  tool IDs are nine alphanumeric characters; incoming IDs remain opaque.
- Streaming sends SSE chat chunks, optional `stream_options.include_usage`,
  and `[DONE]`. Cancellation returns 409 before streaming starts. Once SSE
  has started, failures (including cancellation) can send an error object
  followed by `[DONE]`; the sentinel alone does not establish success.
  SSE keep-alive comments cover queueing, prefill and decode. Both `reasoning_content` and `reasoning` carry the same text;
  use **one**. Aggregate function arguments by tool index. Send back assistant
  messages and matching `tool_call_id` results on continuation. Assistant history
  accepts `tool_calls: null` and `thinking` parts with `closed: false` (omit
  `[/THINK]` but retain the assistant end-of-turn token by default).
  To continue a final assistant text or thinking prefix, set
  `continue_final_message: true` (or `prefix: true` on that message) without
  `add_generation_prompt: true`. This omits EOS; an open thinking prefix
  routes new tokens to reasoning until `[/THINK]` or `[TOOL_CALLS]`.
  As in the [official parser](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/parser/mistral.py),
  a tool name followed directly by `{` also starts arguments.
- To cancel reliably, POST `{"id":"chatcmpl-…"}` to `/v1/cancel` using
  the stream's `X-Request-Id` / chunk ID. Queued requests can also be cancelled.
  Resets and failed writes cancel work. A TCP FIN alone can be a valid
  half-close; streaming probes it with an SSE comment, but a non-streaming
  client that closes gracefully may still run to completion.
  Cancellation is checked between decode steps and at each native `MORE`
  prefill boundary (not a wall-clock deadline). The adapter
  sends `C` to continue or `X` and drains `OK 0` before releasing a cancelled
  session.
- `GET /metrics` returns AgentOps-compatible activity and latest successful
  token counts. Response `timings` include IPC and any
  namespace, image and RAM work during prefill, not just device execution. `usage.prompt_tokens_details.cached_tokens`
  reports the backend's reused count.

## Private session protocol

One lock covers the full request, including image encoding. For RAM or multiple
credentials, `N` selects a random process-local 32-byte namespace on first use
and each credential change. No key is sent to native. A change drops the token
mirror, visual binding and Python embedding LRU. `V` then binds images if needed.

`P` sends all rendered IDs. Within an unchanged binding, `K` can send just the
suffix after at least 4096 mirrored IDs; native checks CRC32 and Adler32 and
`STALE` retries once with `P`. `MORE` requires `C` or a drained `X`. Only after
`OK reused` (and `M` with RAM enabled) does the adapter install the new mirror.
`S` appends every returned token, even if a stop or cancellation prevents HTTP
output. No command is abandoned mid-reply. After cancellation during prefill,
the next full `P` can still reuse the committed native prefix.

With RAM enabled, `M` reports the installed prefix and computed suffix plus
cache counters. An allocation failure counter is not an inference error. A
malformed or inconsistent report fails the request before sampling, without
publishing a mirror. A failed binding or cancellation acknowledgement closes
the engine rather than risking reuse in an unknown state.

## Operator progress

`--config` enables request logs on stderr. On amude use `./stratactl logs --follow`
or `./logs.sh --follow` from `~/strata`. For standalone `--model ... --engine ...`
add `--log-progress` explicitly. Drain stderr when capturing it in a subprocess.
A bounded background writer drops events if the sink stalls (256 queued
lines); inference and cancellation never wait for the operator.

- `[REQ] #N` is an admitted chat, with a process-local number (not an API ID).
  `pending` counts other admitted jobs, including any running one. `[START]`
  marks slot acquisition; `queue_s` excludes body parsing and tokenization.
- `[PP] pos=X/Y` is the committed cursor at a native chunk boundary, **not**
  fresh work. `chunk_tps` uses consecutive cursors. The engine first reports
  exact reuse on completion: `[CACHE] mode=cold|continue|restore|ram` and final
  `[PP] pp_tps` (fresh input only, zero for full reuse). `restore` means a
  saved ancestor rather than continuation at the previous cursor. `ram` marks
  a RAM donor. With RAM enabled the same bounded `[CACHE]` event includes
  `nemo_ram` counters (times in microseconds, resident cache bytes, evictions,
  expiry, pressure and allocation failures).
- `[THINK]` and `[DECODE]` mark the current phase, first seen and then every
  128 draws or 2 seconds at a draw boundary. `tg_tps` is cumulative target
  draws divided by synchronous sampling time across both phases, **not**
  accepted drafts added to output. `mtp` is accepted/offered. `reasoning`
  counts the reasoning payload, excluding control markers.
- `[DONE]`, `[CANCEL]` or `[ERROR]` terminates the record. `ttft_s` measures
  handler entry to first native sample (not first visible text); zero if none.
  For SSE, `first_delta_s` is time to the first successful payload delta
  write (excluding role and heartbeat). `total_s` includes queueing and
  response writes up to the event. Access
  probes and requests rejected before admission are not logged.
- Authenticated `GET /metrics` adds `live.progress` while a slot is occupied,
  refreshed at chunk and phase boundaries and every 16 generated tokens.
  `requests` still describes the last completed inference, not live work.

## Admission and recovery

The server accepts up to 32 simultaneous connections (excess connections are
closed with a best-effort 503). At most two chat requests can read, parse and
tokenize bodies concurrently. At most eight chat requests total can prepare,
queue or run; excess chat requests get 429. Status and cancellation bypass
both chat limits, not the connection cap. Use an upstream proxy with request
and connection limits. Cancellation JSON is limited to 4 KiB.

The native process has 600 seconds to send READY and 300 seconds per command
(including writes and partial replies), not per whole completion. A timeout
kills the engine. Unexpected engine exit fails the standalone server so an
external supervisor can restart it; there is no internal restart loop. SIGTERM
stops admission, interrupts incomplete reads and allows two seconds for active
inference to yield before killing a stuck engine. Intentional shutdown exits
successfully. Use a supervisor policy that restarts on failure only.

### Service order (lab only)

`NEMO_ORDER=observe|returns` ([order.py](order.py)) is about agents that delegate in the
background. All conversations share one slot, and a waiting request is taken in no particular
order. If the parent is served while its subagents still work, it decides without the answers it
asked for, and delays them. The hypothesis is that such *blind* turns repeat work already
delegated. The variable works with any profile or `NEMO_LOOP`; `--config` rejects it. Graph,
sampling, prompts and tools are untouched, nothing is added to a prompt and no request is refused.

- `observe` only counts. Requests are served as without the variable.
- `returns` serves in order of arrival, except that a request waits while anything its
  conversation delegated, at any depth, is queued, running, or due back from a tool call
  (at most 3 s after it). It waits at most 120 s, so a parent can still deal with a runaway child.
  Running requests are never interrupted; cancellation and heartbeats work while waiting.

A conversation is identified by its first user text. It is a child if an argument (24 characters
or more) of an earlier conversation's tool call is the start of that text, or at least half of it.
No header, session ID or tool name is used. The latest 64 conversations of this process are
remembered in memory; no text is logged.

`GET /metrics` adds `order`, cumulative since start: `talks` conversations, `delegated` those
recognized as children, `turns` and `turn_s` served, `blind` and `blind_s` turns during whose
wait something delegated was still at work (the prompt was written without its answer), `held`
and `held_s` requests passed over, `expired` those served at the limit, and `idle_s` when the
engine was free but only held requests waited. The log has `[ORDER] #N talk= parent= blind=
held_s=` per completed request, which separates parent from subagent time (`parent=0`: none known).

Test it in this order:

1. **Are there blind turns?** Run one ordinary client with `observe`; read `order` when the suite
   first passes and at the end. `delegated` must match the subagents the client started, otherwise
   recognition failed and the run says nothing. If `blind_s` is a small part of `turn_s` in between,
   the hypothesis is wrong. Stop there.
2. **Does order save work?** Compare paired clients, `observe` against `returns`. Total turns and
   `turn_s` to the finished delivery must fall by more than `idle_s` grows. If only `blind` falls,
   the same work was reordered: reject it.

A held request keeps the prompt it was sent with, so it still counts as blind. A parent request
that arrives before the child's first is not held. If the client itself blocks the parent until a
subagent returns, nothing changes. Held requests count towards the limit of eight.

CPU-only tests (generated metadata, mock process and real loopback HTTP):

```sh
python3 -B -m unittest discover -s tests -p 'test_nemo*.py'
```

## Optional resident Pixtral vision

Use a separate Python 3.11+ environment. The CPU path tested on amude uses
`numpy==2.5.5 pillow==13.0.0 opencv-python-headless==5.1.0.95 mistral-common==1.13.1 regex`.
No Torch dependency for serving. Set `OPENBLAS_NUM_THREADS=14` before starting
on the 16-core host. Allow about 3.2 GiB resident host weights plus scratch;
CPU-only mode never allocates GPU memory. Large images can take tens of seconds
or more. The text-only configuration does not import these dependencies.

```sh
python3 tools/nemo_oracle/import_vision.py /models/nemochonk-vision-8b1fcd46
```

This selects 276 BF16 tensors (3,339,231,232 payload bytes) from shard 3 of
`mistralai/NemoChonk-Nano-95B-A7B-Preview` at `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`.
Expected `vision.safetensors` SHA-256, checked on load:
`5eb0a9dbca72dbd8364ab90de951b0520884a5f26895bf6b3e005c5e605eddd1`.
Pass `--vision /models/nemochonk-vision-8b1fcd46/vision.safetensors` or set the
optional production JSON `vision` field to the absolute read-only mount path.
The original MC Fidelity GGUF is still required. Use the matching engine with V support.

In the OpenCode OpenAI-compatible provider, set the model entry under
`provider.<provider>.models.mistral-5-nano` to include
`"attachment": true, "modalities": {"input":["text","image"],"output":["text"]}`.
Verify `/v1/models` lists `image` in `modalities.input`. User `content` arrays
accept `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`
interleaved with `{"type":"text","text":"..."}`. PNG/JPEG/WebP only, no network
or file URLs, static images up to 16 MP, 16 images and 16,384 projected rows per
request, within the 16 MiB request cap. The grid rounds up to 28-pixel cells after
scaling the longest edge to at most 1540. Prompt usage includes all visual markers;
`prompt_tokens_details.image_tokens` counts embedding rows only. For SSE use
`stream_options.include_usage` for final `timings.vision_ms` (encode misses only)
and `vision_cache_hits` (includes a retained native binding).

A 64 MiB embedding LRU is keyed by source bytes, weights and preprocessing profile.
The adapter also compares the ordered grid positions and digests before each P/K.
A changed binding sends V (including V 0 on return to text), which discards the
old native prefix, checkpoints and tentative proposals; unchanged images allow
normal snapshot and delta reuse. Image data remains process-local in RAM.

### Streamed GPU tower and engine protocol

Build the optional adapter library on the gfx906 host (with ROCm rocBLAS and
its gfx906 Tensile library installed):

```sh
/opt/rocm/bin/hipcc --offload-arch=gfx906 -O3 -shared -fPIC src/nemo/pixtral.hip -lrocblas -o pixtral.so
```

Set `--vision-gpu /absolute/path/pixtral.so` in addition to `--vision`, or
`"vision_gpu":"/absolute/path/pixtral.so"` alongside `vision` in the operator
JSON. Treat the library as executable code: only mount a trusted, qualified
build read-only. This is not a request option. The adapter needs GPU access in
the same device order as the engine. Without this option it remains CPU-only.
On an embedding miss, <16 projected rows use CPU. Otherwise, inside the engine
session lock, GPU 3 processes all 30 blocks using FP32 rocBLAS, BF16 weights
streamed through two pinned host buffers, and 128-query attention tiles. CPU
handles patches and projection. If the pool plus 256 MiB headroom cannot fit
after BLAS startup, it falls back to CPU before changing the input. The pool
is released on return (also on cancel), not the HIP process context or loaded
kernels. A max-grid encode needs about 1.33 GiB transient plus runtime overhead.

Private engine pipe: `V count\n` followed immediately by `count` binary records
(no final newline). Each is one signed little-endian int32 absolute zero-based
prompt position followed by 3072 little-endian FP32 elements. Positions must be
unique, non-BOS, inside context, and correspond to token 10 on the next P/K.
Maximum count 16384. `OK count\n` acknowledges atomic replacement and full
rewind. Malformed binary framing terminates the child. `V 0\n` clears all rows.
The adapter owns digest identity; it never sends K across a binding change.
Unchanged bindings persist through P/K, C/X, snapshot recovery and decoding;
R clears the token state, not the binding. Existing text-only clients need no V.
