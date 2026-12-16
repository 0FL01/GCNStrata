def solve(request):
    weights = request['weights']
    blocked = set(request['blocked'])
    pool = [i for i, weight in enumerate(weights) if weight and i not in blocked]
    pool.sort(key=lambda i: (-weights[i], i))
    if request['top_k']:
        pool = pool[:request['top_k']]

    target = request['p_percent'] * sum(weights[i] for i in pool)
    selected = []
    mass = 0
    for i in pool:
        selected.append(i)
        mass += weights[i]
        if mass * 100 >= target:
            break
    return {'ids': selected, 'mass': mass}
