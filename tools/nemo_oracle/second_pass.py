"""Did T2's second pass keep a recorded thought open? One reading per arm, nothing is sampled.

Library for the lab gateway, in memory only. It prints and stores nothing and returns
counts, chances and nats, never IDs or text. IDs may be lists or array('i') slices.

compare() reads the first thought of `reply` again behind `prompt`, once per arm:
  t2     shipped T2's arithmetic, which sampled it
  t1     the new THINK rows without the second pass
  stock  the new THINK rows without the second pass and without T1's shift: plain H5 MAX
The prompt, old thoughts included, is T2's in every arm, and the first 64 IDs of a thought
are never steered. So the arms differ only in what the new thinking gets. t1 against t2 is
the second pass; stock against t1 is T1's shift.

The prompt is read once as stock and stays live: every arm goes on from that same state. An
arm has a RAM namespace of its own, t2 included, and its rows are dropped at the next change,
so no arm can be given rows of another one or of stock. t2 is read again after the others.
status:
  read          the two t2 readings are equal, and D and J of the prompt are what they were
  unstable      they are not equal (both are in t2), so no difference between arms means anything
  not restored  D or J of the prompt changed. The live prefix and all RAM branches were dropped
  skipped       see reason; the engine was not used
This compares arms from one state. Whether that state equals a cold read is same_state's
question, and a session where it does not is not evidence about T2, whatever is read here.

For every ID the model could have written [/THINK] instead. Per arm:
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
A thought picked for its length is not a fair sample, and a gap above 0 is expected for any
text that T2 wrote. Read a short thought of the same session too: an effect that is as large
there does not explain the long one. This says nothing about whether stopping was right, nor
about which action follows: a session that keeps acting without finishing is not a session
that fails to close its thoughts.

It needs an idle lab Engine of this tree in the serving configuration: t2, plan mi50, no
NEMO_LOOP, NEMO_RAM_MIB=32768 NEMO_MTP=1, and NEMO_STATE_TEST=1. The shipped ELF lacks the
commands and is skipped. The caller holds the session. Afterwards the engine is stock t2
again, with the prompt live and its RAM branches as they were.
"""

import re

from serve.nemo.chat import EngineError
from serve.nemo.engine import COMMAND_TIMEOUT_S
from tools.nemo_oracle.same_state import CALL, CLOSE, THINK, state, tokens

HOLD = 64  # loop::hold
ARMS = {'t2': 2, 't1': 1, 'stock': 0}  # G <from> <passes>
OFF = (('G 0 2', 'OK'), ('H -1', 'HAZARD'), ('W 0', 'SCORE'))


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


def values(reading):
    return {name: x for name, x in reading.items() if name != 'head_ms'}


def read_arm(engine, name, at, whole, start, end, complete, check):
    if expect(engine, f'G {at} {ARMS[name]}', 'OK') != [str(at)]:
        raise EngineError()  # the prompt is no longer live
    engine._reset_prompt()  # the mirror may describe rows that G dropped
    expect(engine, 'H 0', 'HAZARD')
    if complete:
        expect(engine, f'W {at}', 'SCORE')
    if engine.prefill(whole, check) != at or engine.ram_stats['source'] != 1:
        raise EngineError()  # not from the live prompt
    hazard = expect(engine, 'H -1', 'HAZARD')
    return measure(hazard, expect(engine, 'W 0', 'SCORE') if complete else None, at, start, end)


def compare(engine, tok, prompt, reply, *, arms=('t2', 't1', 'stock'), check=lambda: None, max_read=400_000):
    """prompt: the request as rendered. reply: the IDs sampled for it by t2 at temperature 1
    without filters; it may end inside the thought. check may raise to cancel."""
    if not arms or arms[0] != 't2' or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        raise ValueError('expected t2, then other arms')
    prompt, reply = tokens(tok, prompt), tokens(tok, reply)
    at, span = len(prompt), first_thought(tok, reply)
    if span is None:
        return dict(status='skipped', reason='no thought')
    start, end = span
    complete = end < len(reply)
    # H reports a thought once it ends. The added ID is only asked about, never scored.
    whole = prompt + (reply[:end + 1] if complete else reply + tokens(tok, [tok.special[CLOSE]]))
    read = at + (len(arms) + 1) * (end + 1)
    result = dict(thought=end - start - 1, complete=complete, steered=end - start - HOLD, prompt=at, read=read)
    identity = engine.identity
    reason = None
    if ((identity.get('profile'), identity.get('decode_plan')) != ('t2', 'mi50') or getattr(engine, 'loop', None) or
            not engine.ram_enabled):
        reason = 'not the serving configuration'
    elif engine.visual or '[IMG]' in tok.special and tok.special['[IMG]'] in whole:
        reason = 'images'
    elif result['steered'] < 1:
        reason = 'too short to be steered'
    elif len(whole) >= engine.ctx:
        reason = 'context'
    elif read > max_read:
        reason = 'budget'
    elif any(ask(engine, command)[0] != name for command, name in OFF):
        reason = 'no lab commands'
    if reason:
        return dict(status='skipped', reason=reason, **result)
    engine._reset_prompt()
    engine.prefill(prompt, check)
    before = digests(engine)
    try:
        seen = {name: read_arm(engine, name, at, whole, start, end, complete, check) for name in arms}
        again = read_arm(engine, 't2', at, whole, start, end, complete, check)
    finally:
        for command, name in OFF:
            expect(engine, command, name)
        engine._reset_prompt()
    if digests(engine) != before:
        expect(engine, 'R', 'OK')
        return dict(status='not restored', **result)
    if values(again) != values(seen['t2']):
        return dict(status='unstable', t2=[seen['t2'], again], **result)
    for reading in seen.values():
        reading['gap'] = round(reading['nats'] - again['nats'], 3) if complete else None
    return dict(status='read', arms=seen, **result)
