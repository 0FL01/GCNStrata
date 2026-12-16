"""Find the global cutoff, then reconstruct release offsets at chunk boundaries."""


def expected(req):
    chunks, stops = req['chunks'], req['stops']
    text = ''.join(chunks)
    matches = [(pos + len(s), pos, s) for s in stops if (pos := text.find(s)) >= 0]
    end, cut, stop = min(matches, default=(len(text) + 1, len(text), None))
    prefixes = {s[:k] for s in stops for k in range(1, len(s))}
    cursor = released = 0
    deltas = []
    for i, chunk in enumerate(chunks):
        cursor += len(chunk)
        if cursor >= end or i == len(chunks) - 1:
            limit = cut
        else:
            held = max((len(p) for p in prefixes if text.endswith(p, 0, cursor)), default=0)
            limit = cursor - held
        deltas.append(text[released:limit])
        released = limit
    return dict(deltas=deltas, stop=stop)


def cases(rng):
    yield dict(chunks=[], stops=[])
    yield dict(chunks=['', 'abc', ''], stops=[])
    yield dict(chunks=['xxab', '', 'c'], stops=['bc', 'abc', 'abc'])
    yield dict(chunks=['aaa', 'a', 'ab', ''], stops=['aaaaabx', 'aaabq'])
    yield dict(chunks=['λ\n', 'λ', 'β'], stops=['Λ', '\nλ', 'λβ'])
    yield dict(chunks=['a' * 31] * 99 + ['b'], stops=['a' * 31 + 'b'])
    for _ in range(44):
        def word(lo):
            return ''.join(rng.choices('aabX', k=rng.randint(lo, 6)))
        yield dict(chunks=[word(0) for _ in range(rng.randint(1, 10))],
                   stops=[word(1) for _ in range(rng.randint(1, 6))])
