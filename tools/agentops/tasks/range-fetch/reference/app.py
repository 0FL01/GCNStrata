def solve(request):
    pieces = request['need'][:]
    for left, right in request['cached']:
        out = []
        for a, b in pieces:
            if b <= left or a >= right:
                out.append((a, b))
            else:
                if a < left:
                    out.append((a, left))
                if b > right:
                    out.append((right, b))
        pieces = out
    reads = []
    fee = request['fee']
    for a, b in sorted(map(tuple, pieces)):
        if a == b:
            continue
        if reads and a <= reads[-1][1] + fee:
            reads[-1][1] = max(b, reads[-1][1])
        else:
            reads.append([a, b])
    return {'reads': reads, 'cost': sum(b - a + fee for a, b in reads)}
