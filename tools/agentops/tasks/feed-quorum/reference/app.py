def solve(request):
    start, end = request['window']
    reports = request['reports']
    maintenance = request['maintenance']
    edges = {start, end}
    for row in reports + maintenance:
        edges.update(t for t in row[-2:] if start < t < end)
    edges = sorted(edges)

    outage = missing = 0
    runs = []
    for left, right in zip(edges, edges[1:]):
        if any(a <= left < b for a, b in maintenance):
            continue
        online = {name for name, a, b in reports if a <= left < b}
        deficit = request['quorum'] - len(online)
        if deficit <= 0:
            continue
        outage += right - left
        missing += deficit * (right - left)
        if runs and runs[-1][1] == left:
            runs[-1][1] = right
        else:
            runs.append([left, right])

    longest = max(runs, key=lambda span: span[1] - span[0], default=None)
    return dict(outage_ms=outage, missing_replica_ms=missing, longest=longest)
