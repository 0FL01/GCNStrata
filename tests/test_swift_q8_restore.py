import collections
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import swift_q8_restore as pack


class SelectiveRestore(unittest.TestCase):
    def test_exact_scope(self):
        names, groups, sources = zip(*pack.roles())
        self.assertEqual(len(set(names)), 303)
        self.assertEqual(len(set(sources)), 303)
        self.assertEqual(collections.Counter(groups), {'hc': 242, 'gdn': 60, 'ple': 1})
        for name, group, src in pack.roles():
            if group == 'gdn':
                self.assertNotEqual(int(name.split('.')[1]) % 4, 3)
                self.assertIn('in_proj_a' if 'alpha' in name else 'in_proj_b', src)
            self.assertNotIn('expert', src)

    def test_gates_kv_major(self):
        x = np.repeat(np.arange(32, dtype='<u2') * 24 + 14000, 2048).reshape(32, -1)
        y = np.vstack([x[::2], x[1::2]])
        result, _ = pack.restore(x.tobytes(), (y+1).tobytes(), 'gdn')
        self.assertEqual(result, y.tobytes())
        with self.assertRaises(ValueError):
            pack.restore(x.tobytes(), (x+1).tobytes(), 'gdn')

    def test_reject_whole_or_wrong_range(self):
        with patch.object(pack.urllib.request, 'urlopen') as op:
            request = op.return_value.__enter__.return_value
            for status, span in [(200, 'bytes 4-7/9'), (206, 'bytes 3-6/9')]:
                request.status, request.headers = status, {'Content-Range': span}
                with self.assertRaises(ValueError):
                    pack.fetch('example', 4, 8)
                request.read.assert_not_called()
            request.headers = {'Content-Range': 'bytes 4-7/9'}
            request.read.return_value = b'123'
            with self.assertRaises(ValueError):
                pack.fetch('example', 4, 8)
            request.read.return_value = b'1234'
            self.assertEqual(pack.fetch('example', 4, 8), b'1234')
