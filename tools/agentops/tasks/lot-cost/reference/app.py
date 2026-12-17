def issue(lots, units):
    if sum(n for n, _ in lots) < units:
        return None
    cost = 0
    while units:
        count, price = lots[0]
        take = min(count, units)
        cost += take * price
        units -= take
        if take == count:
            lots.pop(0)
        else:
            lots[0] = (count - take, price)
    return cost


def solve(request):
    inventory = {}
    costs = []
    for action, item, units, *args in request['events']:
        lots = inventory.setdefault(item, [])
        if action == 'receive':
            lots.append((units, args[0]))
        else:
            costs.append(issue(lots, units))

    stock = {}
    for item, lots in inventory.items():
        value = sum(n * price for n, price in lots)
        if lots:
            stock[item] = [sum(n for n, _ in lots), value]
    return dict(costs=costs, stock=stock)
