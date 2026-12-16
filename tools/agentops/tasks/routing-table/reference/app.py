def parts(path):
    return [s for s in path.split('/') if s]


def winner(routes, path):
    best = None
    index = None
    for i, route in enumerate(routes):
        tail = route[-1:] == ['**']
        prefix = route[:-1] if tail else route
        if len(prefix) > len(path) or (not tail and len(prefix) != len(path)):
            continue
        if all(r == '*' or r == p for r, p in zip(prefix, path)):
            score = [1 if r == '*' else 2 for r in prefix] + [0 if tail else 3]
            if best is None or score > best:
                best, index = score, i
    return index


def solve(request):
    routes = list(map(parts, request['routes']))
    return [winner(routes, parts(p)) for p in request['paths']]
