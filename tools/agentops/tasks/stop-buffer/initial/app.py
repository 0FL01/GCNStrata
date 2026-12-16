def solve(request):
    chunks, stops = request['chunks'], request['stops']
    deltas = [''] * len(chunks)
    for i, chunk in enumerate(chunks):
        for stop in stops:
            if stop in chunk:
                deltas[i] = chunk.split(stop, 1)[0]
                return {'deltas': deltas, 'stop': stop}
        deltas[i] = chunk
    return {'deltas': deltas, 'stop': None}
