def solve(request):
    samples = sorted(request['samples_ms'])
    count = len(samples)
    report = []
    for p in request['percentiles']:
        if count == 0:
            report.append(None)
            continue
        index = min(count - 1, p * count // 100)
        report.append(samples[index])
    return report
