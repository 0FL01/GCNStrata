import unittest

from window_drain import Observer, measure
from window_service import read, reconcile


TRACE = '''SPAN24 10 1 2 3 1 5 200
WIN24 4 0 1 100 60 20 10
DRAIN24 1 8 10000 12000 50000 61000 62000 63000 68000 70000 71000 72000 75000
WIN24 3 1 3 199 60 20 10
DRAIN24 2 0 0 0 0 61000 62000 63000 0 0 71000 72000 75000
SWIFT_CYCLE appended=2
SWIFT_CYCLE predrain=0 join=1
SWIFT_EARLY active=1 pairs=1 rejects=1 launches=1 ready=1 bad=0 used=1
'''


def reduce_trace(text):
    observer = Observer()
    for batch in read(text.splitlines(), observer):
        observer.add(batch[0], reconcile(batch))
    return observer.summary()['short']


class TestDrain(unittest.TestCase):
    def test_disjoint_drains(self):
        result = reduce_trace(TRACE)
        self.assertEqual(result['all']['wall']['total_us'], 200)
        self.assertEqual(result['all']['pp0_drain']['total_us'], 2)
        self.assertEqual(result['all']['pp3_drain']['total_us'], 6)
        self.assertEqual(result['first_ready']['joined']['concurrent_slack']['total_us'], 5)
        self.assertEqual(result['path']['no_pp0_pp3']['generated'], 2)

    def test_ready_before_commit(self):
        early = TRACE.replace('1 8 10000', '1 3 10000').replace('predrain=0', 'predrain=1')
        self.assertEqual(reduce_trace(early)['first_ready']['finish']['windows'], 1)

    def test_unstaged(self):
        row = measure((1, 0, 1, 100, 60, 20, 10), [0, 0, 0, 0, 61000] + [0]*7)
        self.assertFalse(row['staged'])

    def test_invalid(self):
        for old, new in [('DRAIN24 2', 'DRAIN24 1'), ('DRAIN24 2', 'missing'),
                         ('68000', '78000'), ('predrain=0', 'predrain=1'),
                         ('appended=2', 'appended=1'), ('launches=1', 'launches=0'),
                         ('1 8 10000', '1 0 10000'), (' 3 1 5 200', ' 4 1 5 200')]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                reduce_trace(TRACE.replace(old, new))
