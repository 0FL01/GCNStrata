"""What did T2's second pass do to one recorded turn? Teacher-forced, nothing is sampled.

Library for the lab gateway, in memory only. It prints and stores nothing and returns
counts, chances and nats, never IDs or text. IDs may be lists or array('i') slices.

  compare(engine, tok, prompt, reply)        would its first thought have ended earlier?
  action(engine, tok, prompt, reply, word)   where was the program that it called chosen?

Both read the recorded IDs again behind `prompt`, once per arm:
  t2     shipped T2's arithmetic, which sampled them
  t1     the new THINK rows without the second pass
  stock  the new THINK rows without the second pass and without T1's shift
  base   on request: nothing steered anywhere, old thoughts included. Plain H5 MAX on these IDs
In the first three the prompt is T2's and the first 64 IDs of a thought are never steered, so
they differ only in what the new thinking gets. t1 against t2 is the second pass; stock
against t1 is T1's shift. base against stock is what steering left in the prompt's state.
Rows outside THINK are never steered: an action differs only through the thought before it.

The prompt is read once as stock and stays live: t2, t1 and stock go on from that same state.
An arm neither finds nor leaves anything in RAM, and its rows are dropped at the next change.
t2 is read again after the others. base reads the whole prompt once more, last.
status:
  read          the two t2 readings are equal, and D and J of the prompt are what they were
  unstable      two readings that must agree do not, so no difference between arms means anything
  not restored  D or J of the prompt changed. The live prefix and all RAM branches were dropped
  skipped       see reason; the engine was not used
This compares arms from one state. Whether that state equals a cold read is same_state's
question, and a session where it does not is not evidence about T2, whatever is read here.

compare(). For every ID the model could have written [/THINK] instead. Per arm:
  ended   the chance that it would have, somewhere before the recorded end, on this text
  closes  the expected number of such offers (loose is the part that is only an upper bound)
  saved   the expected number of recorded IDs behind the first one taken
  where   four ages at which that first one falls, drawn at random; empty if there is none
  last    the chance of [/THINK] at the recorded end, or where an interrupted thought was cut
  nats    surprise of the whole recorded thought; gap is that minus t2's: this very thought
          is exp(gap) times less probable in that arm. None if it was interrupted
Reading it:
  ended high in t1, low in t2      on this text the second pass withheld closes that T1
                                   offers. `saved` in t1 minus `saved` in t2 is how much
  ended high in t2 itself          the model offered to stop and the draw went on: chance
  ended alike, gap of a few nats   T1 would have written nearly the same: not the second pass
  ended alike, gap large or None   no verdict. The text itself is T2's, and what T1 would have
                                   written instead, longer or shorter, needs draws

action(). word is the recorded name: of the program, or of the tool. prior counts it in the
prompt by who wrote it: thoughts, calls, or text (system, tools, user, results). said_at is the
age of its first mention in the new thought, None if it was never written there, and mentions
how often it stands in that thought. steered_before counts the steered IDs ahead of the first
mention: 0 up to age 65, and T1's shift is at full strength only from age 192. place is where it
first stands after the thought: calls or text. A mention is a match of bytes. It can be a file
name, another sense of the word or a rejected option, so look at reply[start + said_at - 1] and
reply[end + before] (start is the [THINK], end the ID that ended it) before reading a mention as
the choice. The recorded action, up to and with the word, is put behind the thought at up to
three cuts:
  start   an empty thought: what prompt and model bring along by themselves
  unsaid  just before the first mention
  end     the whole thought, as it happened
and at each:
  word     the chance of exactly its recorded IDs there, behind the recorded action up to it
  first    whether every ID of it was the model's first choice
  close    the chance of ending the thought at that cut
  opening  nats of the action between that end and the word
said is the chance of the first mention where the thought wrote it. Near 1 is a settled
choice, .5 a coin toss; no alternative is named or searched for. Reading `word`, in t2 first:
  start high                  the habit was there before this thought. Only base can differ
  start low, unsaid high      settled while thinking, before it was written
  unsaid low, end high        settled by writing it down, or by what followed. With one mention
                              `said` is then the actual choice; with more it is only the first
  end low                     a marginal draw at the call itself
Then against the other arms, at the cut or mention where the choice was made:
  steered_before is 0         no verdict from t2, t1 and stock at unsaid and said: they are alike
                              there by construction (at age 65 and just below, said can differ
                              by the word's own later IDs). This thought's second pass did not
                              cause that first mention; it can still have acted on what came after
  t2 above t1                 on this text the second pass favours the word
  t2, t1 and stock alike      it does not. If base is alike too, the word is H5's own
  only base differs           steering acts through the old thoughts, not the new one
Cuts with no steered ID ahead (start always, unsaid if steered_before is 0) must be equal in t2,
t1 and stock; if not the reading is unstable. Cuts the model did not make are unusual text:
where close is tiny or opening large, trust said and end more.

Limits of both. The text is T2's. An arm that is alike on it may still have written another
thought, and only draws show that. A turn picked for its cost or its failure is not a fair
sample, and gap is above 0 for any text that T2 wrote: read ordinary turns of the same session
too. An effect that is as large there does not explain this one. Nothing here says whether
stopping, the word or the action was right. One turn is one observation.

Both need an idle lab Engine of this tree in the serving configuration: t2, plan mi50, no
NEMO_LOOP, NEMO_RAM_MIB=32768 NEMO_MTP=1, and NEMO_STATE_TEST=1. The shipped ELF lacks the
commands and is skipped. The caller holds the session. Afterwards the engine is stock t2
again and its RAM branches are as they were. The prompt is live, or nothing is after base.
"""

import math
import re
from collections import Counter

from serve.nemo.chat import EngineError
from serve.nemo.engine import COMMAND_TIMEOUT_S
from tools.nemo_oracle.same_state import ARGS, CALL, CLOSE, THINK, state, tokens

HOLD = 64  # loop::hold
ARMS = {'t2': 2, 't1': 1, 'stock': 0, 'base': 0}  # passes of G <from> <passes>
OFF = (('G 0 2', 'OK'), ('H -1', 'HAZARD'), ('W 0', 'SCORE'))
WRITERS = {THINK: 'thoughts', CALL: 'calls', ARGS: 'calls'}


def ask(engine, command):
    name, *fields = engine._round_trip(f'{command}\n'.encode('ascii'), COMMAND_TIMEOUT_S).split() or ['']
    return name, fields


def expect(engine, command, name):
    got, fields = ask(engine, command)
    if got != name:
        raise EngineError()
    return fields


def digests(engine):
    found = state(engine)
    if not all(re.fullmatch('[0-9a-f]{64}', x) for x in found):
        raise EngineError()
    return found


def first_thought(tok, reply):
    """Indexes of its [THINK] and of the ID that ended it, len(reply) if none did. None without one."""
    opener = tok.special[THINK]
    if opener not in reply:
        return None
    start = reply.index(opener)
    ends = {opener, tok.special[CLOSE], tok.special[CALL], tok.eos}
    return start, next((n for n in range(start + 1, len(reply)) if reply[n] in ends), len(reply))


def refusal(engine, tok, whole, steered, read, max_read):
    identity = engine.identity
    if ((identity.get('profile'), identity.get('decode_plan')) != ('t2', 'mi50') or getattr(engine, 'loop', None) or
            not engine.ram_enabled):
        return 'not the serving configuration'
    if engine.visual or '[IMG]' in tok.special and tok.special['[IMG]'] in whole:
        return 'images'
    if steered < 1:
        return 'too short to be steered'
    if len(whole) >= engine.ctx:
        return 'context'
    if read > max_read:
        return 'budget'
    if any(ask(engine, command)[0] != name for command, name in OFF):
        return 'no lab commands'


def chosen(arms):
    if not arms or arms[0] != 't2' or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        raise ValueError('expected t2, then other arms')


def cost(at, arms, each):
    return at + (len(arms) + 1) * each + at * ('base' in arms)


def enter(engine, start, passes, live):
    if expect(engine, f'G {start} {passes}', 'OK') != [str(live)]:
        raise EngineError()  # the prompt is no longer live
    engine._reset_prompt()  # the mirror may describe rows that G dropped


def leave(engine):
    for command, name in OFF:
        expect(engine, command, name)
    engine._reset_prompt()


def extend(engine, ids, live, check):
    if engine.prefill(ids, check) != live or engine.ram_stats['source'] != 1:
        raise EngineError()  # not from the live rows


def values(reading):
    return {name: x for name, x in reading.items() if name != 'head_ms'}


def across(engine, prompt, arms, check, read):
    """(status, what to report). read() is one arm's reading from the live prompt."""
    at, seen = len(prompt), {}
    engine._reset_prompt()
    engine.prefill(prompt, check)
    before = digests(engine)
    try:
        for name in arms:
            if name != 'base':
                enter(engine, at, ARMS[name], at)
                seen[name] = read()
        enter(engine, at, ARMS['t2'], at)
        again = read()
    finally:
        leave(engine)
    if digests(engine) != before:
        expect(engine, 'R', 'OK')
        return 'not restored', {}
    if values(again) != values(seen['t2']):
        return 'unstable', {'t2': [seen['t2'], again]}
    if 'base' in arms:
        try:
            enter(engine, 1, ARMS['base'], 0)
            engine.prefill(prompt, check)
            seen['base'] = read()
        finally:
            leave(engine)
    return 'read', {'arms': seen}


def measure(hazard, score, at, start, end):
    """One arm from the replies to H and W. Anything but exactly this thought is an error."""
    if len(hazard) != 20 or hazard[7] != '|':
        raise EngineError()
    count, total, *_, us = map(int, hazard[:7])
    opened, rows, saved, closes, loose, last, _, ended, *cuts = map(int, hazard[8:])
    if (count, total, opened, rows) != (1, 1, at + start, end - start - 1):
        raise EngineError()
    nats = None
    if score is not None:
        first, scored, _, _, _, milli, score_us = map(int, score)
        if (first, scored) != (at, end + 1):
            raise EngineError()
        nats, us = milli / 1e3, us + score_us
    return dict(ended=ended / 1e6, closes=closes / 1e6, loose=loose / 1e6, saved=saved, last=last / 1e6,
                where=sorted(cut - opened + 1 for cut in cuts if cut), nats=nats, head_ms=us / 1e3)


def compare(engine, tok, prompt, reply, *, arms=('t2', 't1', 'stock'), check=lambda: None, max_read=400_000):
    """prompt: the request as rendered. reply: the IDs sampled for it by t2 at temperature 1
    without filters; it may end inside the thought. check may raise to cancel."""
    chosen(arms)
    prompt, reply = tokens(tok, prompt), tokens(tok, reply)
    at, span = len(prompt), first_thought(tok, reply)
    if span is None:
        return dict(status='skipped', reason='no thought')
    start, end = span
    complete = end < len(reply)
    # H reports a thought once it ends. The added ID is only asked about, never scored.
    whole = prompt + (reply[:end + 1] if complete else reply + tokens(tok, [tok.special[CLOSE]]))
    result = dict(thought=end - start - 1, complete=complete, steered=end - start - HOLD, prompt=at,
                  read=cost(at, arms, end + 1))
    reason = refusal(engine, tok, whole, result['steered'], result['read'], max_read)
    if reason:
        return dict(status='skipped', reason=reason, **result)

    def read():
        expect(engine, 'H 0', 'HAZARD')
        if complete:
            expect(engine, f'W {at}', 'SCORE')
        extend(engine, whole, at, check)
        hazard = expect(engine, 'H -1', 'HAZARD')
        return measure(hazard, expect(engine, 'W 0', 'SCORE') if complete else None, at, start, end)

    status, found = across(engine, prompt, arms, check, read)
    for reading in found.get('arms', {}).values():
        reading['gap'] = round(reading['nats'] - found['arms']['t2']['nats'], 3) if complete else None
    return dict(result, status=status, **found)


def mentions(tok, ids, word):
    """(who wrote it, first ID, one past the last) of every whole mention, never across a control."""
    pattern = re.compile(rb'(?:(?<![\w-])|(?<=\\[nrt]))' + re.escape(word) + rb'(?![\w-])')
    names = {i: name for name, i in tok.special.items()}
    found, writer, n = [], 'text', 0
    while n < len(ids):
        if ids[n] < tok.count:
            writer = WRITERS.get(names[ids[n]], 'text')
            n += 1
            continue
        data, owner = bytearray(), []
        while n < len(ids) and ids[n] >= tok.count:
            raw = tok.raw[ids[n]]
            data += raw
            owner += [n] * len(raw)
            n += 1
        found += [(writer, owner[m.start()], owner[m.end() - 1] + 1) for m in pattern.finditer(data)]
    return found


def action(engine, tok, prompt, reply, word, *, arms=('t2', 't1', 'stock'), check=lambda: None, max_read=400_000):
    """prompt, reply and check as for compare(); reply must hold the action. word: bytes."""
    chosen(arms)
    if not isinstance(word, bytes) or not word.strip():
        raise ValueError('expected the recorded word as bytes')
    prompt, reply = tokens(tok, prompt), tokens(tok, reply)
    at, span = len(prompt), first_thought(tok, reply)
    if span is None:
        return dict(status='skipped', reason='no thought')
    start, end = span
    spoken = mentions(tok, reply, word)
    written = [(a, b) for _, a, b in spoken if start < a < end]
    said = written[0] if written else None
    place, first, stop = next((x for x in spoken if x[1] > end), (None, 0, 0))
    if place is None:
        return dict(status='skipped', reason='not in the action')
    if tok.special[THINK] in reply[end:first]:
        return dict(status='skipped', reason='more than one thought')
    cuts = {'start': start + 1, **({'unsaid': said[0]} if said else {}), 'end': end}
    whole, prior = prompt + reply[:stop], Counter(writer for writer, _, _ in mentions(tok, prompt, word))
    result = dict(thought=end - start - 1, steered=end - start - HOLD, prompt=at,
                  read=cost(at, arms, end + len(cuts) * (stop - end)), place=place, before=first - end, ids=stop - first,
                  said_at=said and said[0] - start + 1, steered_before=said and max(0, said[0] - start - HOLD),
                  mentions=len(written), prior={x: prior[x] for x in ('thoughts', 'calls', 'text')})
    reason = refusal(engine, tok, whole, result['steered'], result['read'], max_read)
    if reason:
        return dict(status='skipped', reason=reason, **result)

    def score(ids, since, live):
        """Of the rows from since on: all first choices?, nats of the first one, nats of all, us."""
        expect(engine, f'W {since}', 'SCORE')
        extend(engine, ids, live, check)
        row, rows, top, one, _, total, us = map(int, expect(engine, 'W 0', 'SCORE'))
        if (row, rows) != (since, len(ids) - since):
            raise EngineError()
        return top == rows, one / 1e3, total / 1e3, us

    def chance(nats):
        return float(f'{math.exp(-nats):.3g}')  # a rare choice must not become 0 in every arm

    def read():
        # Every P ends in a checkpoint, so each cut goes on from the one before it.
        seen, live, us = {}, at, 0
        for name, cut in cuts.items():
            base = prompt + reply[:cut]
            extend(engine, base, live, check)
            live = at + cut
            opened = base + reply[end:first]
            _, close, total, spent = score(opened, live, live)
            sure, _, nats, more = score(opened + reply[first:stop], len(opened), len(opened))
            seen[name] = dict(word=chance(nats), first=sure, close=chance(close), opening=round(total - close, 3))
            us += spent + more
            if name == 'unsaid':
                _, _, nats, more = score(prompt + reply[:said[1]], live, live)
                seen['said'], live, us = chance(nats), at + said[1], us + more
        return dict(seen, head_ms=us / 1e3)

    status, found = across(engine, prompt, arms, check, read)
    early = [name for name, cut in cuts.items() if cut - start <= HOLD]  # no arm differs before a late THINK row
    same = [[x[cut] for cut in early] for name, x in found.get('arms', {}).items() if name != 'base']
    if any(x != same[0] for x in same):
        return dict(result, status='unstable')
    return dict(result, status=status, **found)
