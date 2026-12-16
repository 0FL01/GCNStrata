def solve(request):
    grants = {team['id']: 0 for team in request['teams']}
    return {'grants': grants, 'unused': request['slots']}
