from collections import OrderedDict


def solve(request):
    resident = OrderedDict()
    loads = []
    for name in request['requests']:
        if name in resident:
            resident.move_to_end(name)
            continue
        if len(resident) == request['slots']:
            resident.popitem(last=False)
        resident[name] = None
        loads.append(name)
    return loads
