"""Build identities. Keep the v2 source listing byte-compatible with labctl."""
import hashlib
import subprocess
import sys


B3 = ['b3sum', '--num-threads', '0', '--no-names']


def listing_row(path, digest):
    escaped = path.replace(b'\\', b'\\\\').replace(b'\n', b'\\n').replace(b'\r', b'\\r')
    return (b'\\' if escaped != path else b'') + digest + b'  ' + escaped + b'\n'


def identities(paths, prefix=b''):
    # Use the caller's ordering (host sort -z for the tree, Git for untracked).
    legacy = hashlib.sha256(prefix)
    modern = bytearray(prefix)
    for i in range(0, len(paths), 128):
        batch = paths[i:i + 128]
        sums = subprocess.check_output([*B3, '--', *batch]).splitlines()
        for path, digest in zip(batch, sums, strict=True):
            with open(path, 'rb') as f:
                h = hashlib.sha256()
                for block in iter(lambda: f.read(1 << 20), b''):
                    h.update(block)
            legacy.update(listing_row(path, h.hexdigest().encode()))
            modern.extend(listing_row(path, digest))
    return legacy.hexdigest(), subprocess.check_output(B3, input=modern).decode().strip()


if __name__ == '__main__':
    if sys.argv[1:] == ['diff']:
        diff = subprocess.check_output(['git', 'diff', 'HEAD', '--binary'])
        names = subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard', '-z'])
        print(*identities(names.split(b'\0')[:-1], diff))
    elif sys.argv[1:] == ['tree']:
        print(*identities(sys.stdin.buffer.read().split(b'\0')[:-1]))
    else:
        raise SystemExit('usage: build_identity.py diff | tree')
