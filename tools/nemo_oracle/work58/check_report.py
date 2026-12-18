"""Additional conditional gates on the three-token 350K compare.py report."""
import math
from pathlib import Path
import re
import sys


def require(value, message):
    if not value:
        raise ValueError(message)


def check(report):
    require(report.splitlines()[-1].startswith('complete: 132 blocks'), 'incomplete run')
    seen = set()
    for row in report.splitlines():
        if not re.match(r'^p\d+_', row):
            continue
        name, *args = row.split()
        require(name not in seen, name)
        seen.add(name)
        parts = dict(v.split('=', 1) for v in args if '=' in v)
        if '_sel' in name:
            matched, size = map(int, parts['overlap'].split('/'))
            require(2040 <= matched <= size == 2048, name)
            for side in ('CPU', 'GPU'):
                distance = float(parts['disputedMaxDist' + side])
                limit = .01 * max(1., abs(float(parts['cut' + side])))
                require(0 <= distance <= limit, name + side)
        else:
            require(0 <= float(parts['relL2']) <= .01, name)
            if name.endswith(('_logits', '_mtp')):
                a, b = parts['top1'].split('/')
                kl = float(parts['KL'])
                require(a == b and math.isfinite(kl) and -1e-12 <= kl <= .0001, name)
    for tag, count in dict(b=132, mqa=27, sel=27, kv=27, ik=27, score=27,
                           matrix=32, qh=32, kh=32, vh=32, logits=3, mtp=3).items():
        require(sum(bool(re.fullmatch(r'p\d+_' + tag + r'\d*', s)) for s in seen) == count, tag)


if __name__ == '__main__':
    check(Path(sys.argv[1]).read_text())
