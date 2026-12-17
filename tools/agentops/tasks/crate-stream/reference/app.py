def solve(request):
    capacity = request['capacity']
    crates = {}  # Insertion order is opening order until a crate leaves.
    output = []
    for event in request['events'] + [['depart']]:
        if event[0] == 'depart':
            output.extend([route, parts] for route, parts in crates.items())
            crates.clear()
        elif event[0] == 'send':
            route = event[1]
            if route in crates:
                output.append([route, crates.pop(route)])
        else:
            _, route, lot, units = event
            while units:
                parts = crates.setdefault(route, [])
                room = capacity - sum(count for _, count in parts)
                taken = min(room, units)
                parts.append([lot, taken])
                units -= taken
                if taken == room:
                    output.append([route, crates.pop(route)])
    return output
