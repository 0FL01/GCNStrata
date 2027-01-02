"""Build identities. Keep the v2 source listing byte-compatible with labctl."""
import hashlib
import subprocess
import sys


B3 = ['b3sum', '--num-threads', '0', '--no-names']


def listing_row(path, digest):
    escaped = path.replace(b'\\', b'\\\\').replace(b'\n', b'\\n').replace(b'\r', b'\\r')
    return (b'\\' if escaped != path else b'') + digest + b'  ' + escaped + b'\n'


def identities(paths, prefix=b'', *, legacy_v2=True):
    # Use the caller's ordering (host sort -z for the tree, Git for untracked).
    legacy = hashlib.sha256(prefix) if legacy_v2 else None
    modern = bytearray(prefix)
    for i in range(0, len(paths), 128):
        batch = paths[i:i + 128]
        sums = subprocess.check_output([*B3, '--', *batch]).splitlines()
        for path, digest in zip(batch, sums, strict=True):
            if legacy_v2:
                with open(path, 'rb') as f:
                    h = hashlib.sha256()
                    for block in iter(lambda: f.read(1 << 20), b''):
                        h.update(block)
                legacy.update(listing_row(path, h.hexdigest().encode()))
            modern.extend(listing_row(path, digest))
    return legacy.hexdigest() if legacy_v2 else None, subprocess.check_output(B3, input=modern).decode().strip()


if __name__ == '__main__':
    mode = sys.argv[1:]
    v2 = mode[-1:] != ['--blake3-only']
    if not v2:
        mode.pop()
    if mode == ['diff']:
        diff = subprocess.check_output(['git', 'diff', 'HEAD', '--binary'])
        names = subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard', '-z'])
        pair = identities(names.split(b'\0')[:-1], diff, legacy_v2=v2)
    elif mode == ['tree']:
        pair = identities(sys.stdin.buffer.read().split(b'\0')[:-1], legacy_v2=v2)
    else:
        raise SystemExit('usage: build_identity.py diff | tree [--blake3-only]')
    print(*[value for value in pair if value is not None])
