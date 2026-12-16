"""Ordered trie traversal, backtracking if a specific branch dead-ends."""


def lookup(node, path):
    if not path:
        return node.get('', node.get('**'))
    for key in (path[0], '*'):
        if key in node:
            result = lookup(node[key], path[1:])
            if result is not None:
                return result
    return node.get('**')


def expected(req):
    root = {}
    for i, route in enumerate(req['routes']):
        node = root
        for s in filter(None, route.split('/')):
            if s == '**':
                node.setdefault(s, i)
                break
            node = node.setdefault(s, {})
        else:
            node.setdefault('', i)
    return [lookup(root, list(filter(None, p.split('/')))) for p in req['paths']]


def cases(rng):
    yield dict(routes=[], paths=['/', '/a'])
    yield dict(routes=['/**'], paths=[])
    yield dict(routes=['/**', '/', '/*', '/a/**', '/a', '/a/**'], paths=['///', '/a/', '/a/b', '/a/b'])
    yield dict(routes=['/*/b/c', '/a/**', '/a/b/d', '/a/*/c'], paths=['/a/b/c', '/a/b', '/a/b/d'])
    yield dict(routes=['/a/b/d', '/*/b/*', '/a/*/x'], paths=['/a/b/c', '/a/b/x', '/a/b/d'])
    yield dict(routes=['/x', '/x-y', '/X', '/x/**'], paths=['/xy', '/X', '/x-y', '/x-z', '/x//2'])
    for _ in range(40):
        def make(pattern):
            parts = rng.choices(['a', 'b', 'A', 'c-2'] + (['*', '*'] if pattern else []), k=rng.randrange(5))
            if pattern and rng.randrange(3) == 0:
                parts.append('**')
            return '/' + rng.choice(['/', '//']).join(parts)
        yield dict(routes=[make(True) for _ in range(17)], paths=[make(False) for _ in range(20)])
