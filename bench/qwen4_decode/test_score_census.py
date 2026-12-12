import json
from pathlib import Path
import struct
import tempfile
import unittest

import score_census as s


class CensusTest(unittest.TestCase):
    def fixture(self, root):
        # Two live windows, one skipped frontier in each (including final cap).
        row = dict.fromkeys(('case', 'input_sha256', 'request_sha256', 'cap', 'finish', 'prompt', 'reused', 'read_n'), 0)
        row.update(n=10, generated=5, tokens=list(range(5)), tg_ms=25,
                   diagnostics=dict(widths=dict(noninitial_counts=[0, 2]+[0]*6,
                                                verify_commit_mean_ms=[0, 10]+[0]*6),
                                    dflash=dict(asks=2, windows=3, ask_mean_ms=1)))
        for name in ('clean', 'census'):
            (root/name).mkdir()
            (root/name/'requests.private.jsonl').write_text((json.dumps(row)+'\n')*4)
        raw, live = struct.pack('<q', 4), b''
        for i in range(4):
            width = 0 if i%2 else 2
            proposal = [i+1]+[15]*6 if i != 1 else [2, 3, 4]+[15]*4
            raw += s.ROW.pack(10+i, i, width, *proposal, *(list(range(16))*7), *([0.]*112))
            if width:
                live += s.LIVE.pack(10+i, i, 8, *proposal)
        (root/'census/anchors.private.bin').write_bytes(raw*4)
        (root/'census/proposals.private.bin').write_bytes(live*4)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.fixture(root)
            data = s.join(root)
            result = s.score(data)
            self.assertEqual(result['strategies']['actual']['ms'], 75)
            self.assertEqual(result['strategies']['dp_restricted']['ms'], 75)
            r = data['requests'][1]
            # Going shorter at 0 reaches the better proposal at 1.
            self.assertEqual(s.plan(r, {1: 6, 2: 8, 3: 9}), (15, [(0, 1, 1), (1, 3, 3)]))
            self.assertEqual(s.plan(r, {8: 10}, 8)[0], 20)
            r['anchors'][1]['p'] += 1
            with self.assertRaises(ValueError):
                s.score(data)
            r['anchors'].pop(1)
            with self.assertRaises(ValueError):
                s.score(data)

    def test_truncated_terminal(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.fixture(root)
            path = root/'census/anchors.private.bin'
            path.write_bytes(path.read_bytes()[:-s.ROW.size])
            with self.assertRaises(struct.error):
                s.join(root)
            self.assertFalse((root/'joined.private.json').exists())


if __name__ == '__main__':
    unittest.main()
