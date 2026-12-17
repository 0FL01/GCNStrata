"""Reconstruct each route separately, then merge by closing and opening time."""
from itertools import groupby


def expected(req):
    events = req['events'] + [['depart']]
    routes = {row[1] for row in events if row[0] == 'add'}
    closed = []
    for route in sorted(routes):
        units = []  # Each unit points to its source event, not just its lot label.
        for time, row in enumerate(events):
            if row[0] == 'add' and row[1] == route:
                units.extend([time] * row[3])
                size = req['capacity']
            elif units and (row[0] == 'depart' or row == ['send', route]):
                size = len(units)
            else:
                continue
            while len(units) >= size:
                batch, units = units[:size], units[size:]
                parts = [[events[index][2], len(list(group))] for index, group in groupby(batch)]
                closed.append((time, batch[0], [route, parts]))
    # Stable ties preserve multiple crates filled from one event.
    closed.sort(key=lambda item: item[:2])
    return [crate for _, _, crate in closed]


def cases(rng):
    yield dict(capacity=100, events=[])
    yield dict(capacity=1, events=[['add', 'r', 'x', 3]] * 128)
    yield dict(capacity=100, events=[['add', 'r', 'x', 1]] * 128)
    yield dict(capacity=2, events=[['add', str(i), 'p', 1] for i in reversed(range(128))])
    for count in range(1, 13):
        yield dict(capacity=4, events=[
            ['add', 'b', 'x', 1], ['add', 'a', 'y', 2], ['add', 'c', 'z', 1],
            ['add', 'b', 'x', count], ['send', 'a'], ['add', 'a', 'y', 1],
            ['depart'], ['depart'], ['add', 'b', 'y', 2]])

    for i in range(56):
        capacity = rng.choice([1, 3, 8, 100])
        routes = ['A', 'B', 'C', 'D'][:rng.randint(1, 4)]
        events = []
        for _ in range(rng.randint(10, 64)):
            route = rng.choice(routes)
            action = rng.randrange(10)
            if action == 0:
                events.append(['depart'])
            elif action < 3:
                events.append(['send', route])
            else:
                limit = capacity * 3 if i % 2 else max(1, capacity // 2)
                events.append(['add', route, rng.choice(['p', 'q']), rng.randint(1, limit)])
        yield dict(capacity=capacity, events=events)
