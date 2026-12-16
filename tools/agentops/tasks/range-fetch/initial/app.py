def solve(request):
    reads = sorted(request['need'])
    return {'reads': reads, 'cost': sum(b - a + request['fee'] for a, b in reads)}
