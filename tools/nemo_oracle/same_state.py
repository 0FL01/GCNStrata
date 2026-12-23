"""Two successive requests of one session: what changed between them, and is resuming exact?

Library for the lab gateway, in memory only. It prints and stores nothing, and the
returned dicts hold positions, counts, control names and labels, never IDs or text.
IDs may be lists or array('i') slices:
  prompt     the first request as rendered
  reply      every ID sampled for it, controls and EOS included
  following  the second request as rendered

audit() is CPU only and describes how the second request differs from what the first
one left behind. A difference is not a bug: clients prune, compact and edit history.
An assistant turn in a prompt is not proof of a generation either: a client may write
one between the results and a user block of its own. audit() reports what stands there,
and separately whether the caller's record of sampled replies accounts for it.

Does such an ending make the model go on, or stop without an answer? Every arm below
starts from the same committed state, because it shares the IDs up to evidence_end:
  A  following                          as sent
  B  following[:evidence_end]           the results are the last thing read
  C  B plus the user block of following  only the assistant turn is left out
Draw A and B with equal seeds up to [ARGS] or EOS and count finish(). Use a decision
where an independent check says the work was complete and one where it was not: more
answers on both is only brevity. C is worth drawing only if A and B differ. Copies of
the ending in earlier steps stay in all arms, so equal arms do not clear those.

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
from itertools import takewhile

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


def blocks(tok, ids):
    """Whole blocks of a prompt as (kind, IDs): result, user, assistant, or the opening control."""
    kinds = {'[TOOL_RESULTS]': 'result', '[INST]': 'user'}
    openers = {i: (kinds.get(name, name), tok.special['[/' + name[1:]]) for name, i in tok.special.items()
               if name != THINK and '[/' + name[1:] in tok.special}
    n = 0
    while n < len(ids):
        start = n
        if ids[n] == tok.bos:
            n += 1
            continue
        if ids[n] in openers:
            kind, close = openers[ids[n]]
            n = next((m for m in range(n, len(ids)) if ids[m] == close), len(ids) - 1) + 1
        else:
            kind = 'assistant'
            while n < len(ids) and ids[n] not in openers:
                n += 1
                if ids[n - 1] == tok.eos:
                    break
        yield kind, ids[start:n]


def origin(tok, turn, pending):
    """What the record says about an assistant turn. Its wording and shape say nothing."""
    if pending is None:
        return 'unknown'
    for n, reply in enumerate(pending):
        if compare(tok, reply, turn)[0] != 'changed':
            del pending[n]
            return 'matches a reply'
    return 'matches no reply'


def audit(tok, prompt, reply, following, generated=None):
    """history: same or changed. If changed, at and after locate the first difference, the turn
    is not judged, and results_lost counts tool results of prompt no longer there verbatim.
    turn: exact, equivalent (known adapter and client formatting), changed, or absent.
    results, empty_results, result_ids: the results directly behind that turn, up to evidence_end.
    Fewer results than calls is lost evidence. An empty one may be a silent command, and what
    a tool or client cut from the text before sending it cannot be seen here.
    then: the blocks behind those results. An assistant block has its own finish, whether it
    has a thought, and its origin. That is unknown unless the caller passes generated, every
    reply sampled after `reply` and before `following` (possibly none), and it is only as good
    as that record. A turn that matches no reply was written or altered outside the server,
    which does not say by whom."""
    prompt, reply, following = (tokens(tok, x) for x in (prompt, reply, following))
    result = dict(finish=finish(tok, reply), sampled=len(reply), prompt=len(prompt), following=len(following))
    at = common_prefix(prompt, following)
    if at < len(prompt):
        names = {i: name for name, i in tok.special.items()}
        after = next((names[i] for i in reversed(following[:at]) if i < tok.count), None)
        before, now = (Counter(ids.tobytes() for kind, ids in blocks(tok, x) if kind == 'result')
                       for x in (prompt, following))
        return dict(result, history='changed', at=at, after=after, turn='not compared',
                    results_before=sum(before.values()), results_lost=sum((before - now).values()))
    tail = following[at:]
    inner = {tok.special[k] for k in (THINK, CLOSE, CALL, ARGS)}
    end = next((n for n, i in enumerate(tail) if i < tok.count and i not in inner), len(tail))
    end += tail[end:end + 1] == array('i', [tok.eos])
    sent, rest = tail[:end], tail[end:]
    turn, labels = compare(tok, reply, sent) if sent else ('absent', {})
    behind = list(blocks(tok, rest))
    own = [ids for _, ids in takewhile(lambda block: block[0] == 'result', behind)]
    pending = None if generated is None else [tokens(tok, x) for x in generated]
    then = []
    for kind, ids in behind[len(own):]:
        then.append(dict(kind=kind, ids=len(ids)))
        if kind == 'assistant':
            then[-1].update(finish=finish(tok, ids), think=tok.special[THINK] in ids, origin=origin(tok, ids, pending))
    size = sum(map(len, own))
    return dict(result, history='same', turn=turn, labels=labels, sent=len(sent),
                calls=reply.count(tok.special[CALL]), results=len(own), empty_results=sum(len(x) == 2 for x in own),
                result_ids=size - 2 * len(own), evidence_end=at + end + size, then=then)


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
