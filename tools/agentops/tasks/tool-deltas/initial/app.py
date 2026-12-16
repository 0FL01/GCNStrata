def solve(request):
    calls = {}
    for delta in request['deltas']:
        key = delta['index']
        if key not in calls:
            calls[key] = {
                'choice': delta['choice'], 'index': delta['index'],
                'id': delta.get('id', ''), 'name': '', 'arguments': '',
            }
        call = calls[key]
        if 'name' in delta:
            call['name'] = delta['name']
        call['arguments'] += delta.get('arguments', '')
    return [calls[key] for key in sorted(calls)]
