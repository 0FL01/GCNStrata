from collections import OrderedDict


def solve(request):
    resident = OrderedDict()
    loads = []
    for name in request['requests']:
        if name in resident:
            continue
        if len(resident) == request['slots']:
            resident.popitem(last=False)
        resident[name] = None
        loads.append(name)
    return loads
