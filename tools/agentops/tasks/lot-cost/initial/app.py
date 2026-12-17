def issue(lots, units):
    cost = 0
    while units and lots:
        count, price = lots[0]
        take = min(count, units)
        cost += count * price
        units -= take
        if take == count:
            lots.pop(0)
        else:
            lots[0] = (count - take, price)
    return None if units else cost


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
        if value:
            stock[item] = [sum(n for n, _ in lots), value]
    return dict(costs=costs, stock=stock)
