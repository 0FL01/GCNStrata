from fractions import Fraction
import heapq


def solve(request):
    grants = {t['id']: 0 for t in request['teams']}
    queue = []

    def offer(t):
        total = t['busy'] + grants[t['id']]
        if total < t['limit']:
            heapq.heappush(queue, (Fraction(total + 1, t['weight']), t['id'], t))

    for team in request['teams']:
        offer(team)
    left = request['slots']
    while queue and left:
        _, name, team = heapq.heappop(queue)
        grants[name] += 1
        left -= 1
        offer(team)
    return dict(grants=grants, unused=left)
