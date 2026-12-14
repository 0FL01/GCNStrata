import os
import struct
import tempfile
import unittest
from unittest.mock import patch

import swift_restore_groups as s


class Restore(unittest.TestCase):
    def test_cloned_interiors_and_unaligned_edges(self):
        def clone(fd, op, arg):
            src, offset, n, dst = struct.unpack('=qQQQ', arg)
            self.assertEqual(op, s.FICLONERANGE)
            self.assertEqual(offset, dst)
            self.assertEqual((offset % 4096, n % 4096), (0, 0))
            self.assertGreater(n, 0)
            os.pwrite(fd, os.pread(src, n, offset), offset)

        original = bytes(range(251)) * 100
        candidate = bytes(x ^ 255 for x in original)
        with tempfile.TemporaryFile() as a, tempfile.TemporaryFile() as b:
            a.write(original)
            a.flush()
            for start in [0, 1, 32, 4095, 4096]:
                for n in [1, 34, 4095, 4096, 4097, 8192, 16384]:
                    with self.subTest(start=start, n=n), patch.object(s.fcntl, 'ioctl', clone):
                        b.seek(0)
                        b.write(candidate)
                        b.flush()
                        copied = s.restore(a.fileno(), b.fileno(), start, n)
                        self.assertLess(copied, 8192)
                        self.assertEqual((n-copied) % 4096, 0)
                        b.seek(0)
                        self.assertEqual(b.read(), candidate[:start] + original[start:start+n] + candidate[start+n:])

    def test_band_partition(self):
        bands = s.groups(split_routed=True)
        self.assertEqual(bands.keys(), s.groups().keys())
        for name, kind in s.groups().items():
            if kind != 'routed':
                self.assertEqual(bands[name], kind)
        for i in range(40):
            self.assertEqual(bands[f'blk.{i}.ffn_down_exps.weight'], 'routed' + str(i // 10))
        for recipe in ('routed', 'routed4', 'routed0+routed0'):
            with self.assertRaises(ValueError):
                s.build(None, None, None, [recipe], split_routed=True)

    def test_pinned_inventory(self):
        self.assertEqual(s.collections.Counter(s.groups().values()),
                         dict(input=2, mixer=40, routed=40, shared=40))
        self.assertNotIn('output.weight', s.groups())


if __name__ == '__main__':
    unittest.main()
