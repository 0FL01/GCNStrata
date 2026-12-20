"""Private lab job: compare cold and switched state, verdict sequence and continuation."""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from serve.nemo.engine import Engine

progress = Path(os.environ['STRATA_PROGRESS'])
assert __debug__ and os.environ['NEMO_STATE_TEST'] == '1'
e = Engine('./native/strata-nemo', os.environ['p'], 500000)


def prompt(ids, expected):
    start = time.monotonic()
    reused = e.prefill(ids, lambda: None)
    elapsed = time.monotonic() - start
    print(len(ids), reused, round(elapsed, 4), flush=True)
    with progress.open('a') as f:
        print(len(ids), reused, file=f)
    assert reused == expected, (reused, expected)


def state():
    return tuple(e._round_trip(cmd, 120) for cmd in (b'D\n', b'J\n'))


def continuation():
    before = state()
    trace = []
    for i in range(32):
        trace.append((e.sample(.6, .95, 32, 1234+i, .02), e.drafts_offered, e.drafts_accepted))
    return before, trace, state()


try:
    for i, expected in [(1, 0), (2, 0), (1, 2049)]:
        assert e.bind_space(bytes([i])*32)
        prompt([1111]*2049, expected)
    for n in map(int, sys.argv[1:] or [8193]):
        assert e._round_trip(b'R\n', 30) == 'OK\n'
        a = [1000 + (i*7919) % 100000 for i in range(n)]
        b = [500, 600, 700] * 765
        c = [111, 222] * 1000
        prompt(a, 0)
        ref = continuation()
        prompt(b, 0)
        prompt(a, n)
        assert continuation() == ref
        prompt(b, len(b))
        prompt(c, 0)
        prompt(a, n)
        assert continuation() == ref
        tail = a + [t for t, _, _ in ref[1]]
        prompt(tail, len(tail))
        committed = state()
        prompt(b, len(b))
        prompt(tail, len(tail))
        assert state() == committed
        prompt(a + [234, 567], n)
        fork = continuation()
        assert e._round_trip(b'R\n', 30) == 'OK\n'
        prompt(a + [234, 567], 0)
        assert continuation() == fork
        print('PASS', n, flush=True)
finally:
    e.close()
