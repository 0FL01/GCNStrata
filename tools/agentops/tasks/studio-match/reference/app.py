def solve(request):
    students = request['students']
    seats = request['seats']
    held = {studio: [] for studio in seats}
    choices = {name: iter(prefs) for name, prefs in students.items()}
    pending = list(students)
    unplaced = []
    while pending:
        applying, pending = pending, []
        for name in applying:
            choice = next(choices[name], None)
            if choice is None:
                unplaced.append(name)
            else:
                studio, score = choice
                held[studio].append((-score, name))
        for studio, roster in held.items():
            roster.sort()
            limit = seats[studio]
            pending.extend(name for _, name in roster[limit:])
            del roster[limit:]

    rosters = {studio: [name for _, name in roster] for studio, roster in held.items()}
    return dict(rosters=rosters, unplaced=sorted(unplaced))
