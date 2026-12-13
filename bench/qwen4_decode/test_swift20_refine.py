import unittest

from swift20_refine import score


class ShadowScreen(unittest.TestCase):
    def setUp(self):
        # Two anchors: first extends from 2 to 4, second hits STOP after d1.
        row = dict(tokens=[10, 11, 12, 13, 14], generated=5, read_n=3, reused=4,
                   diagnostics=dict(dflash=dict(asks=2), widths=dict(noninitial_counts=[0,0,0,2,0,0,0,0])))
        self.rows = [row, row]
        self.log = ('SWIFT20 1 7 10 4 2.0 1.9 11 0 0 0 0 0 0 11 12 13 14 0 0 0\n'
                    'SWIFT20 3 9 12 4 2.0 1.9 13 14 1 0 0 0 0 13 14 0 0 0 0 0\n') * 2

    def test_seed_excluded_and_terminal_capped(self):
        r = score(self.rows, self.log, 20)
        self.assertEqual((r['asks'], r['offered_base'], r['delta_offered'], r['delta_b8']), (2, 4, 2, 2))
        self.assertEqual(r['break_even_extra_tokens'], 1)

    def test_reject_trajectory_and_frozen_prefix_changes(self):
        for old, new in [('3 9', '3 8'), ('11 12', '15 12'), ('11 0', '11 12'), ('2.0', 'nan')]:
            with self.subTest(old=old), self.assertRaises(AssertionError):
                score(self.rows, self.log.replace(old, new), 20)
        with self.assertRaises(AssertionError):
            score(self.rows, self.log * 2, 20)


if __name__ == '__main__':
    unittest.main()
