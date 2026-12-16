from collections import defaultdict, deque


def solve(request):
    window, limit = request['window_ms'], request['limit']
    records = defaultdict(deque)
    delays = []
    for now, tenant, tokens in request['calls']:
        queue = records[tenant]
        while queue and queue[0][0] <= now:
            queue.popleft()
        used = sum(cost for _, cost in queue)
        if used + tokens <= limit:
            queue.append((now + window, tokens))
            delays.append(0)
        else:
            for expiry, cost in queue:
                used -= cost
                if used + tokens <= limit:
                    delays.append(expiry - now)
                    break
    return delays
