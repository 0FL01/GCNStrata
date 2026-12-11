import os
from pathlib import Path
import resource
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture_export as export


class LargeCaptureExportTest(unittest.TestCase):
    def test_large_capture_preserves_inode_validation_with_a_small_soft_limit(self):
        original = resource.getrlimit(resource.RLIMIT_NOFILE)
        if original[1] != resource.RLIM_INFINITY and original[1] < 160:
            self.skipTest('Host hard limit cannot admit this large capture')
        with tempfile.TemporaryDirectory() as root:
            paths = [Path(root) / f'moe-p1-d0-v0-l0-w{i}-t3.bin' for i in range(128)]
            for path in paths:
                path.write_bytes(b'x');path.chmod(0o644)
            resource.setrlimit(resource.RLIMIT_NOFILE, (64, original[1]))
            try:
                receipt = export.export(root, os.getuid(), os.getgid(), writer_uid=os.getuid())
                self.assertEqual(receipt['files'], 128)
                self.assertEqual(receipt['bytes'], 128)
                self.assertEqual(resource.getrlimit(resource.RLIMIT_NOFILE), (64, original[1]))
                self.assertTrue(all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in paths))
            finally:
                resource.setrlimit(resource.RLIMIT_NOFILE, original)

    def test_failed_validation_restores_limit_before_any_permission_change(self):
        original = resource.getrlimit(resource.RLIMIT_NOFILE)
        if original[1] != resource.RLIM_INFINITY and original[1] < 160:
            self.skipTest('Host hard limit cannot admit this large capture')
        with tempfile.TemporaryDirectory() as root:
            paths = [Path(root) / f'moe-p1-d0-v0-l0-w{i}-t3.bin' for i in range(127)]
            for path in paths:
                path.write_bytes(b'x');path.chmod(0o644)
            (Path(root) / 'unexpected-entry').write_bytes(b'x')
            resource.setrlimit(resource.RLIMIT_NOFILE, (64, original[1]))
            try:
                with self.assertRaisesRegex(RuntimeError, 'Unexpected capture entry'):
                    export.export(root, os.getuid(), os.getgid(), writer_uid=os.getuid())
                self.assertEqual(resource.getrlimit(resource.RLIMIT_NOFILE), (64, original[1]))
                self.assertTrue(all(stat.S_IMODE(path.stat().st_mode) == 0o644 for path in paths))
            finally:
                resource.setrlimit(resource.RLIMIT_NOFILE, original)


if __name__ == '__main__':
    unittest.main()
