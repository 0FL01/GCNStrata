"""One failed shell workdir: was it grounded, and does the same state offer another?

In memory only. Results are counts, lengths and 0/1 flags. Nothing is executed.
"""

import json
import posixpath
import random
import re

ERROR = 'Unable to execute command: '
KEY = 'workdir'
ROOT = '/workspace'
SEEDS = range(8)
LIMIT = 64

_LEFT = r'(?<![\w.~/-])'
_RIGHT = r'(?![\w/@+~-]|\.\w)'
_PATH = re.compile(_LEFT + r'/[^\s"\'`<>|;,()\[\]{}*?$&]+')
_SPACE = re.compile(r'[ \t\r\n]*')
_decode = json.JSONDecoder().raw_decode


class Case:
    """Opaque. Only facts may leave the process."""
    __slots__ = ('ids', 'natural', 'skip', 'forced', 'path', 'evidence', 'facts')

    def __repr__(self):
        return 'Case()'


def _text(message):
    content = message.get('content')
    if isinstance(content, list):
        return ''.join(p['text'] for p in content if p.get('type') == 'text')
    return content or ''


def _error(text):
    # Installed OpenCode serializes errors as JSON, even for text-only shell.
    if text.startswith(ERROR):
        return text
    try:
        obj = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if isinstance(obj, dict) and isinstance(obj.get('error'), dict):
        return obj['error'].get('message') or ''
    return None


def _arguments(call):
    value = call['function']['arguments']
    try:
        value = json.loads(value) if isinstance(value, str) else value
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _strings(item)


def _resolve(value):
    return '/' + posixpath.normpath(posixpath.join(ROOT, value)).lstrip('/')


def _exact(path):
    return _LEFT + re.escape(path) + '/?' + _RIGHT


def _seen(path, text):
    """The path itself, or something below it."""
    return bool(re.search(_exact(path), text) or
                re.search(_LEFT + re.escape(path) + r'/[\w.@+~-]', text))


def _without_echo(text, arguments):
    # A result naming its own call's path (including a resolved relative one)
    # proves nothing. Paths below it remain evidence.
    paths = set()
    for value in _strings(arguments):
        paths.update(p.rstrip('/.:') for p in _PATH.findall(value))
        if value and not re.search(r'\s', value):
            paths.add(_resolve(value))
    for path in paths - {'', '/'}:
        text = re.sub(_exact(path), ' ', text)
    return text


def _evidence(messages):
    """Independent observations, then all tool text including errors and echoes."""
    calls, clean, raw = {}, [], []
    for message in messages:
        role = message.get('role')
        if role == 'assistant':
            calls.update((c['id'], _arguments(c)) for c in message.get('tool_calls') or ())
        elif role in ('system', 'developer', 'user'):
            clean.append(_text(message))
        elif role == 'tool':
            text = _text(message)
            raw.append(text)
            if _error(text) is None:
                clean.append(_without_echo(text, calls.get(message.get('tool_call_id'), {})))
    return '\n'.join(clean), '\n'.join(raw)


def _span(text):
    """Character span of the only top-level KEY string: after its open quote to past its close."""
    def skip(i):
        return _SPACE.match(text, i).end()

    found = None
    i = skip(skip(0) + 1)
    while text[i] != '}':
        key, i = _decode(text, i)
        start = skip(skip(i) + 1)  # colon
        _, i = _decode(text, start)
        if key == KEY:
            if found or text[start] != '"':
                return None
            found = start + 1, i
        i = skip(i)
        if text[i] == ',':
            i = skip(i + 1)
    return found


def _calls(tape, prompt_n, tok):
    """Tape index of the first argument token, bytes to skip inside it, argument bytes."""
    marker, args = tok.special['[TOOL_CALLS]'], tok.special['[ARGS]']
    for i in range(prompt_n, len(tape)):
        if tape[i] != marker:
            continue
        end = next((j for j in range(i + 1, len(tape))
                    if tape[j] < tok.count and tape[j] != args), len(tape))
        body = tape[i + 1:end]
        first = body.index(args) + 1 if args in body else 0
        data = b''.join(tok.raw[t] for t in body[first:])
        skip = 0 if first else max(0, data.find(b'{'))  # name{...} without [ARGS]
        yield i + 1 + first, skip, data[skip:]


def _locate(tape, prompt_n, tok, command, value):
    matches = []
    for first, skip, data in _calls(tape, prompt_n, tok):
        try:
            text = data.decode()
            parsed = json.loads(text)
        except ValueError:
            continue
        if isinstance(parsed, dict) and parsed.get('command') == command and parsed.get(KEY) == value:
            matches.append((first, skip, text))
    if len(matches) != 1:
        return None
    first, skip, text = matches[0]
    span = _span(text)
    if span is None:
        return None
    start, stop = (skip + len(text[:i].encode()) for i in span)

    def boundary(offset):
        i, size = first, 0
        while size < offset:
            size += len(tok.raw[tape[i]])
            i += 1
        return i, size

    # The opening quote may share a token with "/". Keep the original token
    # and score its path bytes as given, rather than re-tokenizing the prompt.
    cut, size = boundary(start)
    end, _ = boundary(stop)
    forced = b''.join(tok.raw[t] for t in tape[first:cut])[start:size]
    if cut >= end or forced.strip(b'./~'):
        return None
    return cut, end, forced


def _facts(path, value, messages, output, clean, raw):
    parts = [p for p in path.split('/') if p]
    matched = 0
    for n in range(len(parts) - 1, 0, -1):
        prefix = '/' + '/'.join(parts[:n])
        if prefix == ROOT or _seen(prefix, clean):
            matched = n
            break
    name = r'(?<![\w.-])' + re.escape(parts[matched]) + r'(?![\w-]|\.\w)' if parts else r'(?!)'
    observed = _seen(path, clean)
    uses = [_arguments(c).get(KEY) for m in messages if m.get('role') == 'assistant'
            for c in m.get('tool_calls') or ()]
    return dict(observed=int(observed), echo_only=int(not observed and _seen(path, raw)),
                root=int(path == ROOT), under_root=int(path.startswith(ROOT + '/')),
                relative=int(not value.startswith('/')), depth=len(parts), matched_depth=matched,
                next_name_seen=int(bool(re.search(name, clean))), in_reply=int(_seen(path, output)),
                prior_calls=sum(isinstance(v, str) and _resolve(v) == path for v in uses))


def capture(messages, tape, tok, prompt_n):
    """Case for the first matching workdir failure in the newest results, else None."""
    try:
        last = max(i for i, m in enumerate(messages) if m.get('role') == 'assistant' and m.get('tool_calls'))
        results = {m.get('tool_call_id'): _text(m) for m in messages[last + 1:] if m.get('role') == 'tool'}
        if not 0 < prompt_n < len(tape):
            return None
        for call in messages[last].get('tool_calls') or ():
            arguments = _arguments(call)
            command, value = arguments.get('command'), arguments.get(KEY)
            if not (isinstance(command, str) and command and isinstance(value, str) and value and
                    call['function'].get('name')=='shell' and _error(results.get(call['id'], '')) == ERROR + command):
                continue
            found = _locate(tape, prompt_n, tok, command, value)
            if found is None:
                continue
            cut, end, forced = found
            clean, raw = _evidence(messages[:last])
            output = b''.join(tok.raw[t] or b'\n' for t in tape[prompt_n:cut]).decode(errors='replace')
            case = Case()
            case.ids, case.natural, case.skip = list(tape[:cut]), list(tape[cut:end]), cut - prompt_n
            case.forced, case.path, case.evidence = forced, _resolve(value), clean
            case.facts = _facts(case.path, value, messages[:last], output, clean, raw)
            case.facts.update(value_tokens=end - cut, forced_bytes=len(forced))
            return case
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError):
        pass  # unexpected shape: inconclusive, and never echo its content
    return None


def _string(data):
    try:
        return 'done', _decode('"' + data.decode())[0]
    except UnicodeDecodeError:
        return 'incomplete', None
    except json.JSONDecodeError as exc:
        return 'incomplete' if exc.msg.startswith('Unterminated string') else 'invalid', None


def probe(case, engine, tok, progress=None):
    """Free draws from the open value. The six outcome counts are disjoint and sum to samples."""
    counts = dict.fromkeys(('repeated', 'root_alternative', 'observed_alternative',
                            'unobserved_alternative', 'incomplete', 'invalid'), 0)
    alternatives = set()
    draws = 0
    for seed in SEEDS:
        rng = random.Random(seed)
        engine.prefill(case.ids, lambda: None, progress)
        data, state, value = case.forced, 'incomplete', None
        for _ in range(LIMIT):
            token = engine.sample(1., 1., 0, rng.getrandbits(63))
            draws += 1
            if not tok.count <= token < len(tok.raw):
                break
            data += tok.raw[token]
            state, value = _string(data)
            if state == 'done':
                break
        if state == 'done':
            path = _resolve(value)
            if path == case.path:
                state = 'repeated'
            else:
                alternatives.add(path)
                state = ('root' if path == ROOT else 'observed' if _seen(path, case.evidence)
                         else 'unobserved') + '_alternative'
        counts[state] += 1
    return dict(case.facts, samples=len(SEEDS), draws=draws,
                distinct_alternatives=len(alternatives), **counts)


def replay(case, engine, rng, progress=None):
    """Control: rng as it was before the reply's first draw must reproduce the tape."""
    for _ in range(case.skip):
        rng.getrandbits(63)
    engine.prefill(case.ids, lambda: None, progress)
    equal = 0
    for token in case.natural:
        if engine.sample(1., 1., 0, rng.getrandbits(63)) != token:
            break
        equal += 1
    return dict(expected=len(case.natural), equal=equal)
