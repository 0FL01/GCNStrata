def solve(request):
    winners = []
    for path in request['paths']:
        match = None
        for i, pattern in enumerate(request['routes']):
            if path.startswith(pattern.rstrip('*')):
                match = i
                break
        winners.append(match)
    return winners
