"""Process one proposal at a time; each studio retains its best offers so far."""


def expected(req):
    students = req['students']
    rosters = {studio: [] for studio in req['seats']}
    scores = {name: dict(prefs) for name, prefs in students.items()}
    cursor = dict.fromkeys(students, 0)

    def ranking(studio):
        return lambda name: (-scores[name][studio], name)

    # Rejections are final: adding proposals can only improve a studio's cutoff.
    for name in sorted(students):
        while cursor[name] < len(students[name]):
            studio, _ = students[name][cursor[name]]
            cursor[name] += 1
            roster = rosters[studio]
            roster.append(name)
            if len(roster) <= req['seats'][studio]:
                break
            name = max(roster, key=ranking(studio))
            roster.remove(name)

    unplaced = set(students)
    for studio, roster in rosters.items():
        roster.sort(key=ranking(studio))
        unplaced.difference_update(roster)
    return dict(rosters=rosters, unplaced=sorted(unplaced))


def cases(rng):
    yield dict(seats={}, students={})
    yield dict(seats={}, students={'z': [], 'a': []})
    yield dict(seats={'x': 1, 'y': 1}, students={
        '2': [['x', 90], ['y', 100]], '10': [['y', 0], ['x', 90]],
        '3': [['y', 1], ['x', 100]]})
    yield dict(seats={'x': 1, 'y': 1}, students={
        'a': [['x', 0], ['y', 100]], 'b': [['y', 0], ['x', 100]]})
    # Successive evictions travel through every studio before one student loses out.
    rooms = [f'r{i}' for i in range(16)]
    chain = {f's{i}': [[room, 1], [rooms[(i + 1) % 16], 2]]
             for i, room in enumerate(rooms)}
    chain['visitor'] = [[rooms[0], 3]]
    yield dict(seats=dict.fromkeys(rooms, 1), students=chain)
    for capacity in (0, 3, 8):
        yield dict(seats=dict.fromkeys(rooms, capacity),
                   students={str(i): [[room, 0] for room in rooms] for i in reversed(range(64))})

    for i in range(64):
        studios = rooms[:rng.randint(1, 8)]
        seats = {room: rng.randint(0, 4) for room in studios}
        students = {}
        for j in rng.sample(range(100), rng.randint(1, 32)):
            count = rng.randint(0, len(studios)) if i % 2 else len(studios)
            students[str(j)] = [[room, rng.randint(0, 3 if i % 3 else 100)]
                                for room in rng.sample(studios, count)]
        yield dict(seats=seats, students=students)
