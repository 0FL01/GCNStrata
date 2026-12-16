def solve(request):
    chunks, stops = request['chunks'], request['stops']
    deltas = [''] * len(chunks)
    pending = ''
    for i, chunk in enumerate(chunks):
        for char in chunk:
            pending += char
            hits = [s for s in stops if pending.endswith(s)]
            if hits:
                stop = max(hits, key=len)
                deltas[i] += pending[:-len(stop)]
                return {'deltas': deltas, 'stop': stop}
            while pending and not any(s.startswith(pending) for s in stops):
                deltas[i] += pending[0]
                pending = pending[1:]
    if chunks:
        deltas[-1] += pending
    return {'deltas': deltas, 'stop': None}
