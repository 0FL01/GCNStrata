import unittest

from window_service import read, reconcile


class WindowServiceTest(unittest.TestCase):
    def test_explicit_sampling_only(self):
        def batch(greedy, accepted=1):
            return read([f'SPAN24 104362 {greedy} 2 3 {accepted} 3 35',
                         'WIN24 1 0 1 14 13 1 0',
                         'WIN24 4 1 3 35 17 1 3'])[0]

        self.assertEqual(reconcile(batch(1)), reconcile(batch(0), 0))
        with self.assertRaisesRegex(ValueError, 'sampling policy'):
            reconcile(batch(0))
        with self.assertRaisesRegex(ValueError, 'sampling policy'):
            reconcile(batch(1), 0)
        with self.assertRaisesRegex(ValueError, 'draft totals'):
            reconcile(batch(0, accepted=2), 0)
