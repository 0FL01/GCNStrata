from collections import Counter


def solve(request):
    needs = request['required']
    if not needs:
        return dict(span=[0, 0], seconds=0)

    tracks = request['tracks']
    counts = Counter()
    best = None
    start = seconds = 0
    for stop, (duration, guests) in enumerate(tracks, 1):
        seconds += duration
        counts.update(set(guests))
        while all(counts[name] >= minimum for name, minimum in needs.items()):
            choice = (seconds, stop - start, start)
            if best is None or choice < best:
                best = choice
            duration, guests = tracks[start]
            seconds -= duration
            counts.subtract(set(guests))
            start += 1

    if best is None:
        return dict(span=None, seconds=None)
    seconds, length, start = best
    return dict(span=[start, start + length], seconds=seconds)
