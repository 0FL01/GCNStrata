import unittest
from rescue_score import RECORD, joined, score


def block(p, anchor, width, depth, alt):
    ids = list(range(112))
    logits = ([4, 2] + [0]*14 + [3, 2] + [0]*14 + [0]*80)
    data = RECORD.pack(p, anchor, width, depth, 2.5, 2.8, *range(0, 112, 16), *alt, *ids, *logits)
    return RECORD.unpack(data)


class RescueTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(n=10, tokens=[90, 0, 17, 0, 92], generated=5, tg_ms=35,
                        offered=4, accept=2, diagnostics=dict(
                            widths=dict(cost_mode='micro4-median', noninitial_counts=[0,1,0,1,0,0,0,0],
                                        verify_commit_mean_ms=[0,15,0,19,0,0,0,0]),
                            dflash=dict(capacity=0, asks=2, windows=3)))
        self.records = [block(10, 90, 4, 2, [0,17,0,92,0,0,0]), block(12, 17, 2, 1, [1]*7)]

    def test_gain(self):
        result = score([self.row], [self.row], joined(self.row, iter(self.records)))
        self.assertEqual(result['counts']['rank_2'], 1)
        self.assertEqual(result['counts']['advance'], 2)
        self.assertEqual(result['gates']['all']['gains'], dict(reuse_T=1, conditioned_T=2,
                         conditioned_B8=3, perfect_T=2, perfect_B8=3))
        self.assertEqual(result['gates']['margin_le_0']['fires'], 0)

    def test_reject_bad_choice_or_position(self):
        for index, field in [(0,3), (0,14), (1,0)]:
            bad = list(map(list,self.records))
            bad[index][field] += 1
            with self.assertRaises(ValueError):
                joined(self.row, map(tuple, bad))


if __name__ == '__main__':
    unittest.main()
