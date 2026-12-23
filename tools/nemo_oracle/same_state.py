"""Two successive requests of one session: what changed between them, and is resuming exact?

Library for the lab gateway, in memory only. It prints and stores nothing, and the
returned dicts hold positions, counts, control names and labels, never IDs or text.
IDs may be lists or array('i') slices:
  prompt     the first request as rendered
  reply      every ID sampled for it, controls and EOS included
  following  the second request as rendered

audit() is CPU only and describes how the second request differs from what the first
one left behind. A difference is not a bug: clients prune, compact and edit history.

replay() needs an idle lab Engine of the serving build: t2, plan mi50, no NEMO_LOOP,
started with NEMO_RAM_MIB=32768 NEMO_MTP=1 NEMO_STATE_TEST=1. The caller holds its
session. It DROPS the live prefix and all RAM donors (R).
"""

import json
import random
import re
from array import array
from collections import Counter
from decimal import Decimal

from serve.nemo.chat import EngineError
from serve.nemo.engine import COMMAND_TIMEOUT_S, common_prefix

THINK, CLOSE, CALL, ARGS = '[THINK]', '[/THINK]', '[TOOL_CALLS]', '[ARGS]'
PAYLOAD = {THINK: 'think', CALL: 'name', ARGS: 'args'}


def tokens(tok, ids):
    ids = array('i', ids)
    if not ids or min(ids) < 0 or max(ids) >= len(tok.raw):
        raise ValueError('expected token IDs')
    return ids


def items(tok, ids):
    """Controls as (name, b'') and the bytes between them as (kind, bytes), in order."""
    names = {i: name for name, i in tok.special.items()}
    found, kind = [], 'text'
    for i in ids:
        if i < tok.count:
            found.append((names[i], bytearray()))
            kind = PAYLOAD.get(names[i], 'text')
        else:
            if not found or found[-1][0] != kind:
                found.append((kind, bytearray()))
            found[-1][1].extend(tok.raw[i])
    result = []
    for kind, data in found:
        name, brace, args = bytes(data).partition(b'{')
        if kind == 'name' and brace:  # a call without [ARGS]
            result += [(kind, name)] * bool(name) + [('args', brace + args)]
        else:
            result.append((kind, bytes(data)))
    return result


def strip(data, both=False):
    # Unicode whitespace like the adapter, but never hide invalid UTF-8.
    text = data.decode('utf-8', 'surrogateescape')
    return (text.strip() if both else text.rstrip()).encode('utf-8', 'surrogateescape')


def rendered(sampled, eos):
    """The sampled turn as the adapter sends and renders it if nothing is lost, and what that took."""
    out, notes = [], set()
    for n, (kind, data) in enumerate(sampled):
        then = sampled[n + 1][0] if n + 1 < len(sampled) else None
        kept = strip(data, kind == 'name') if kind in ('think', 'name') else data
        if kept != data:
            notes.add(f'{kind} trimmed')
        if kind == 'text' and then == CALL and not strip(data):
            notes.add('blank text dropped')
            continue
        if kept or kind not in ('think', 'name', 'args', 'text'):
            out.append((kind, kept))
        if (kind == 'think' and then != CLOSE) or (kind == THINK and then not in ('think', CLOSE)):
            out.append((CLOSE, b''))
            notes.add('added ' + CLOSE)
        if kind == 'name' and then == 'args':
            out.append((ARGS, b''))
            notes.add('added ' + ARGS)
    empty = [(THINK, b''), (CLOSE, b'')]
    for n in reversed(range(len(out) - 1)):
        if out[n:n + 2] == empty:
            del out[n:n + 2]
            notes.add('empty thought dropped')
    if not out or out[-1][0] != eos:
        out.append((eos, b''))
        notes.add('added ' + eos)
    return out, notes


def number(text):
    # 1.0 and 1 are one JSON number. Keep every digit: JavaScript does not.
    sign, digits, exponent = Decimal(text).as_tuple()
    short = ''.join(map(str, digits)).rstrip('0')
    return ('#', sign, short, exponent + len(digits) - len(short)) if short else ('#', 0)


def constant(text):
    raise ValueError(text)


def meaning(item):
    """Equal for arguments that are the same JSON: other spacing, escapes, number form or key order."""
    kind, data = item
    if kind != 'args':
        return item
    try:
        value = json.loads(data.decode('utf-8'), parse_int=number, parse_float=number, parse_constant=constant,
                           object_pairs_hook=lambda pairs: ('{', sorted(pairs, key=lambda p: p[0])))
        return kind, repr(value)
    except (ValueError, ArithmeticError, RecursionError):
        return item


def compare(tok, reply, sent):
    """(verdict, labels with counts) of one assistant turn."""
    if sent == reply:
        return 'exact', {}
    eos = next(name for name, i in tok.special.items() if i == tok.eos)
    want, notes = rendered(items(tok, reply), eos)
    have = items(tok, sent)
    a, b = list(map(meaning, want)), list(map(meaning, have))
    if a == b:
        if want != have:
            notes.add('args reformatted')
        return 'equivalent', dict.fromkeys(sorted(notes or {'other token IDs'}), 1)
    if [k for k, _ in a] == [k for k, _ in b]:
        return 'changed', dict(Counter(f'{x[0]} differs' for x, y in zip(a, b) if x != y))
    missing, added = Counter(a) - Counter(b), Counter(b) - Counter(a)
    changes = Counter()
    for label, rows in (('missing', missing), ('added', added)):
        for (kind, _), count in rows.items():
            changes[f'{label} {kind}'] += count
    thoughts = [[d for k, d in x if k == 'think'] for x in (want, have)]
    if len(thoughts[0]) > len(thoughts[1]) == 1 and b''.join(thoughts[0]) == thoughts[1][0]:
        changes['thoughts merged'] = 1
    return 'changed', dict(changes) or {'order differs': 1}


def finish(tok, reply):
    if tok.special[CALL] in reply:
        return 'call'
    if reply[-1] != tok.eos:
        return 'open'
    return 'answer' if any(k == 'text' and strip(d) for k, d in items(tok, reply)) else 'empty'


def audit(tok, prompt, reply, following):
    """history: same or changed (then at/after locate the first difference, and the turn is not judged).
    turn: exact, equivalent (known adapter and client formatting), changed, or absent."""
    prompt, reply, following = (tokens(tok, x) for x in (prompt, reply, following))
    result = dict(finish=finish(tok, reply), sampled=len(reply), prompt=len(prompt), following=len(following))
    at = common_prefix(prompt, following)
    if at < len(prompt):
        names = {i: name for name, i in tok.special.items()}
        after = next((names[i] for i in reversed(following[:at]) if i < tok.count), None)
        return dict(result, history='changed', at=at, after=after, turn='not compared')
    tail = following[at:]
    inner = {tok.special[k] for k in (THINK, CLOSE, CALL, ARGS)}
    end = next((n for n, i in enumerate(tail) if i < tok.count and i not in inner), len(tail))
    end += tail[end:end + 1] == array('i', [tok.eos])
    sent, rest = tail[:end], tail[end:]
    turn, labels = compare(tok, reply, sent) if sent else ('absent', {})
    later = rest.count(tok.eos)
    if later:  # further turns of the model: this is not the very next request
        rest = rest[:rest.index(tok.eos)]
    opened, closed = tok.special['[TOOL_RESULTS]'], tok.special['[/TOOL_RESULTS]']
    return dict(result, history='same', turn=turn, labels=labels, sent=len(sent), later_turns=later,
                calls=reply.count(tok.special[CALL]), results=rest.count(opened),
                empty_results=sum(x == opened and y == closed for x, y in zip(rest, rest[1:])))


def state(engine):
    return tuple(engine._round_trip(c, COMMAND_TIMEOUT_S).strip() for c in (b'D\n', b'J\n'))


def cold(engine, ids, check):
    if engine._round_trip(b'R\n', COMMAND_TIMEOUT_S) != 'OK\n':
        raise EngineError()
    engine._reset_prompt()  # the mirror describes what R dropped
    if engine.prefill(ids, check):
        raise EngineError()


def replay(engine, tok, prompt, reply, following, seed, *, check=lambda: None, sampling=(1.0, 1.0, 0, 0.0),
           max_read=400_000, max_reply=16_384):
    """Draw the recorded reply again, then compare the resumed second request with a cold one.

    seed is what the server gave to random.Random: 'D13:<tag>:<request-number>' or an int.
    sampling is (temperature, top_p, top_k, min_p) of the request. check may raise to
    cancel; it runs at every draw and prefill boundary. status:
      skipped         see reason; nothing was learned
      unmatched       the ID at `at` differed. Wrong seed, sampling, profile, build or IDs
                      look like this, and so would a live state fault. No verdict on resuming
      equal           target and draft state of the resumed request are those of a cold read
      target differs  they are not, and two cold reads agree: an engine state fault
      draft differs   only the MTP cache differs: acceptance, not the sampled distribution
      unstable        two cold reads disagree, so the resumed one cannot be judged
    """
    if not (type(seed) is int or isinstance(seed, str) and re.fullmatch(r'D13:[^:]+:[0-9]+', seed)):
        raise ValueError('unexpected seed')
    prompt, reply, following = (tokens(tok, x) for x in (prompt, reply, following))
    identity = engine.identity
    image = tok.special.get('[IMG]')
    # Probe plus full redraw prefill and at most three following reads.
    # An evicted checkpoint need not supply any prefix to the warm arm.
    read = min(64, len(prompt)) + len(prompt) + 3 * len(following)
    reason = None
    if (identity.get('profile'), identity.get('decode_plan')) != ('t2', 'mi50') or getattr(engine, 'loop', None) or not engine.ram_enabled:
        reason = 'not the serving configuration'
    elif engine.visual or image is not None and (image in prompt or image in following):
        reason = 'images'
    elif len(prompt) + len(reply) > engine.ctx or len(following) >= engine.ctx:
        reason = 'context'
    elif len(reply) > max_reply or read > max_read:
        reason = 'budget'
    if reason:
        return dict(status='skipped', reason=reason, read=read, reply=len(reply))
    cold(engine, prompt[:64], check)  # before paying for the real one
    if not all(re.fullmatch('[0-9a-f]{64}', x) for x in state(engine)):
        return dict(status='skipped', reason='no state digests', read=read, reply=len(reply))
    cold(engine, prompt, check)
    temperature, top_p, top_k, min_p = sampling
    rng = random.Random(seed)
    for at, recorded in enumerate(reply):
        check()
        if engine.sample(temperature, top_p, top_k, rng.getrandbits(63), min_p) != recorded:
            return dict(status='unmatched', at=at, reply=len(reply))
    reused = engine.prefill(following, check)
    result = dict(reused=reused, source=engine.ram_stats['source'], following=len(following), reply=len(reply))
    warm = state(engine)
    cold(engine, following, check)
    control = state(engine)
    if not all(re.fullmatch('[0-9a-f]{64}', x) for x in warm + control):
        raise EngineError()
    if warm == control:
        return dict(result, status='equal')
    cold(engine, following, check)
    if state(engine) != control:
        return dict(result, status='unstable')
    return dict(result, status='target differs' if warm[0] != control[0] else 'draft differs')
