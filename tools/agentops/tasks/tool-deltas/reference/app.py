def solve(request):
    calls = {}
    for delta in request['deltas']:
        key = (delta['choice'], delta['index'])
        if key not in calls:
            calls[key] = {
                'choice': delta['choice'], 'index': delta['index'],
                'id': '', 'name': '', 'arguments': '',
            }
        call = calls[key]
        if 'id' in delta:
            call['id'] = delta['id']
        call['name'] += delta.get('name', '')
        call['arguments'] += delta.get('arguments', '')
    return [calls[key] for key in sorted(calls)]
