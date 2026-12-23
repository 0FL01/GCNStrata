"""After an edit call failed: was its content carried over, or worked out again?

Library for the lab gateway, CPU and memory only. It prints and stores nothing. The
result holds counts, shares and the fixed names below: no IDs, text, tool or file names.

  recovery(tok, prompt, turns)
    prompt  the request, as rendered, whose reply made the failed call
    turns   (reply, after) pairs, the failed reply first. reply is what was sampled,
            controls included; after is what the next request holds behind that turn
            (results, client text), or empty. IDs may be lists or array('i') slices

Which call failed, and which later one took effect, only the caller knows.

Content is compared by line, as words and punctuation. Spacing, JSON or string escapes
and patch markers do not count, so a patch and a heredoc or script with the same code
agree. The payload is what the failed call would have added: '+' lines of a patch, else
all lines, without those the prompt already showed outside of thoughts and without
lines under LEAST lexemes. Shell wrapping is not payload of a patch, and equal wrapping
around other code keeps nothing. All shares are by lexemes.

  failed.payload        its size. Shares of a small one mean nothing
  failed.drafted        part already written out in a thought before the call
  later[].kept          part this turn's calls hold again; kept_so_far: in any turn yet
  later[].restated      part this turn's thought writes out
  later[].sources       where each line these calls propose stood first, in this order
  later[].thought       the same for runs of GRAM lexemes in the thought. Text of an
                        earlier call or result is never counted as an earlier thought

How to read a turn:
  kept high, thought long   the content was there; the cost went into something else
  kept low, sources mostly thoughts since, thought mostly new   worked out again
  kept low, sources mostly results since   read back from the environment
  thought mostly earlier thoughts or itself   repetition
kept is a lower bound: renamed code or a substitution command can hold the same change.
New words are not proof of new ideas. A single run does not say what caused any of it.
"""

import json
import re
from collections import Counter

from tools.nemo_oracle.same_state import items, tokens

LEAST, GRAM = 4, 8
LEXEME = re.compile(r'\w+|[^\w\s]')
ENVELOPE = ('*** Begin Patch', '@@', 'diff --git ')
SOURCES = ('prompt', 'failed call', 'later calls', 'results since', 'thoughts before', 'thoughts since')
THOUGHT = ('calls', 'prompt and results', 'earlier thoughts', 'itself', 'new')


def unescape(text):
    return re.sub(r'\\+t', ' ', re.sub(r'\\+[nr]', '\n', text)).replace('\\', '')


def lexemes(text):
    return LEXEME.findall(unescape(text))


def stream(texts):
    # Lexemes hold no whitespace, so ' a b ' in stream finds whole ones in sequence.
    return ' ' + ' '.join(w for text in texts for w in lexemes(text)) + ' '


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, dict)):
        for x in value.values() if isinstance(value, dict) else value:
            yield from strings(x)


def arguments(text):
    try:
        return '\n'.join(strings(json.loads(text)))
    except (ValueError, RecursionError):
        return text  # cut short, or not JSON


def proposal(text):
    """What a call would add, and whether it is written as a patch."""
    for form in (text, unescape(text)):
        rows = form.split('\n')
        if any(row.startswith(ENVELOPE) for row in rows):
            return '\n'.join(r[1:] for r in rows if r.startswith('+') and not r.startswith('+++ ')), True
    return text, False


def lines(texts):
    """Distinct lines worth comparing, with their weights."""
    found = {}
    for text in texts:
        for row in unescape(text).split('\n'):
            words = LEXEME.findall(row)
            if len(words) >= LEAST:
                found[' '.join(words)] = len(words)
    return found


def read(tok, ids):
    """(thoughts, calls, other text) in ids."""
    thoughts, calls, other = [], [], []
    for kind, data in items(tok, ids):
        text = data.decode('utf-8', 'replace')
        if kind == 'think':
            thoughts.append(text)
        elif kind == 'args':
            calls.append(arguments(text))
        elif text:
            other.append(text)
    return thoughts, calls, other


def cost(tok, reply):
    """IDs inside thoughts, and all others."""
    ends = {tok.special['[/THINK]'], tok.special['[TOOL_CALLS]'], tok.eos}
    inside, think = False, 0
    for i in reply:
        if i == tok.special['[THINK]']:
            inside = True
        elif i in ends:
            inside = False
        else:
            think += inside
    return dict(think=think, action=len(reply) - think)


def share(weights, held):
    total = sum(weights.values())
    return round(sum(w for x, w in weights.items() if held(x)) / total, 4) if total else None


def grams(texts):
    words = [w for text in texts for w in lexemes(text)]
    return [hash(tuple(words[i:i + GRAM])) for i in range(len(words) - GRAM + 1)]


def composition(thoughts, known):
    """Share of the lexemes of a thought by the first of THOUGHT that holds a run around them."""
    runs = grams(thoughts)
    if not runs:
        return None
    seen, rank = set(), [len(THOUGHT) - 1] * (len(runs) + GRAM - 1)
    for i, run in enumerate(runs):
        place = next((n for n, held in enumerate(known) if run in held), 3 if run in seen else 4)
        seen.add(run)
        for j in range(i, i + GRAM):
            rank[j] = min(rank[j], place)
    return {THOUGHT[n]: round(count / len(rank), 4) for n, count in sorted(Counter(rank).items())}


def recovery(tok, prompt, turns):
    turns = [(tokens(tok, reply), tokens(tok, after) if len(after) else after) for reply, after in turns]
    before, old_calls, other = read(tok, tokens(tok, prompt))
    evidence = old_calls + other
    (reply, after), *rest = turns
    thoughts, calls, other = read(tok, reply)
    before += thoughts
    bodies = [proposal(text) for text in calls]
    failed = calls + [body for body, patch in bodies if patch]
    shown = dict.fromkeys(SOURCES, '  ')
    shown.update({'prompt': stream(evidence), 'failed call': stream(failed), 'thoughts before': stream(before)})

    def inside(name):
        return lambda line: f' {line} ' in shown[name]

    payload = {x: w for x, w in lines(body for body, _ in bodies).items() if not inside('prompt')(x)}
    result = dict(failed=dict(cost(tok, reply), patch=any(patch for _, patch in bodies), payload=sum(payload.values()),
                              drafted=share(payload, inside('thoughts before'))), later=[])
    known = [set(grams(failed)), set(grams(evidence)), set(grams(before))]
    kept = set()

    def arrived(after, other):
        # Whatever the next thought can see that is neither a thought nor a call.
        _, _, texts = read(tok, after)
        shown['results since'] += stream(texts + other)
        known[1].update(grams(texts + other))

    arrived(after, other)
    for reply, after in rest:
        thoughts, calls, other = read(tok, reply)
        bodies = [proposal(text) for text in calls]
        written = calls + [body for body, patch in bodies if patch]
        now, thinking = stream(written), stream(thoughts)
        shown['thoughts since'] += thinking
        held = {x for x in payload if f' {x} ' in now}
        kept |= held
        proposed = lines(body for body, _ in bodies)
        first = Counter()
        for line, weight in proposed.items():
            first[next((name for name in SOURCES if inside(name)(line)), 'nowhere')] += weight
        size = sum(proposed.values())
        result['later'].append(dict(
            cost(tok, reply), calls=len(calls), patch=any(patch for _, patch in bodies),
            kept=share(payload, held.__contains__), kept_so_far=share(payload, kept.__contains__),
            restated=share(payload, lambda x: f' {x} ' in thinking), proposed=size,
            sources={name: round(weight / size, 4) for name, weight in first.items()},
            thought=composition(thoughts, known)))
        shown['later calls'] += now
        known[0].update(grams(written))
        known[2].update(grams(thoughts))
        arrived(after, other)
    return result
