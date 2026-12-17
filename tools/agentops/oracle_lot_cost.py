"""Value slices of an append-only receipt ledger using cumulative unit offsets."""
from collections import Counter, defaultdict


def expected(req):
    receipts = defaultdict(list)
    received = Counter()
    issued = Counter()
    costs = []

    def value(item, start, stop):
        return sum(price * max(0, min(stop, end) - max(start, begin))
                   for begin, end, price in receipts[item])

    for action, item, units, *args in req['events']:
        if action == 'receive':
            receipts[item].append((received[item], received[item] + units, args[0]))
            received[item] += units
        elif issued[item] + units > received[item]:
            costs.append(None)
        else:
            costs.append(value(item, issued[item], issued[item] + units))
            issued[item] += units
    stock = {item: [total - issued[item], value(item, issued[item], total)]
             for item, total in received.items() if total > issued[item]}
    return dict(costs=costs, stock=stock)


def cases(rng):
    limit = 10**9
    yield dict(events=[])
    yield dict(events=[['issue', 'a', 1]] * 128)
    yield dict(events=[['receive', 'a', limit, limit - 1]] * 127 + [['issue', 'a', 1]])
    yield dict(events=[['receive', 'a', limit - 1, limit - 1], ['receive', 'a', 1, 0],
                       ['issue', 'a', limit]])
    for first in (0, 3, 11):
        for units in range(1, 10):
            yield dict(events=[['receive', 'a', 2, first], ['receive', 'A', 1, 9],
                               ['receive', 'a', 3, 7], ['receive', 'a', 2, 0],
                               ['issue', 'a', units], ['issue', 'A', 2], ['issue', 'a', 2],
                               ['receive', 'a', 1, 6], ['issue', 'a', 1]])
    for i in range(48):
        events = []
        items = ['nut', 'bolt', 'pin', 'washer'][:1 + i % 4]
        for _ in range(rng.randint(12, 128)):
            item = rng.choice(items)
            if rng.randrange(5) < 3:
                events.append(['receive', item, rng.randint(1, 6), rng.randrange(10)])
            else:
                events.append(['issue', item, rng.randint(1, 12)])
        yield dict(events=events)
