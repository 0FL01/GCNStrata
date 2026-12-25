"""CPU-only admission, independent of GPU libraries and model files."""
import json
import os
from pathlib import Path
import socket
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch

from serve.nemo import weights


class Weights(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(weights, 'CONFIGS', tmp.name))
        self.path = self.root / 'model'
        self.path.write_bytes(b'abc')
        self.pin = '6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85'
        self.identity = weights.stamp(self.path.stat())

    def test_hash_original_descriptor_even_at_nonzero_offset(self):
        with self.path.open('rb') as f:
            f.seek(2)
            weights.verify_open(f, self.pin)
            self.assertEqual(f.tell(), 2)
            with self.assertRaises(ValueError):
                weights.verify_open(f, 'f' * 64)
            with patch.object(weights, 'leased', return_value=True):
                self.path.unlink()
                self.path.write_bytes(b'abc')
                with self.assertRaises(ValueError):
                    weights.verify_open(f, self.pin)

    def test_packaged_fallback_without_guard_or_path(self):
        with patch.object(weights, 'RELEASE_B3', shutil.which('b3sum')), \
                patch.dict(os.environ, PATH=''), patch('sys.stderr') as err, self.path.open('rb') as f:
            weights.verify_open(f, self.pin)
            self.assertIn('blake3', str(err.write.call_args_list))
            with self.assertRaises(ValueError):
                weights.verify_open(f, '0' * 64)

    def test_guard_does_not_authorize_another_inode(self):
        endpoint = self.root / '.weight-proof.sock'
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as server:
            server.bind(str(endpoint))
            server.listen()
            server.settimeout(3)
            def serve():
                for stamp in (self.identity, self.identity[:-1], None):
                    with server.accept()[0] as peer:
                        peer.sendall(json.dumps({self.pin: stamp} if stamp else {}).encode())
            thread = threading.Thread(target=serve)
            thread.start()
            with self.path.open('rb') as f, patch.object(weights.os, 'statvfs') as mount:
                mount.return_value.f_flag = 0
                self.assertFalse(weights.leased(self.pin, self.identity))
                mount.return_value.f_flag = os.ST_RDONLY
                with patch.object(weights.subprocess, 'run', side_effect=AssertionError):
                    weights.verify_open(f, self.pin)
                    with self.assertRaisesRegex(ValueError, 'lease mismatch'):
                        weights.verify_open(f, self.pin)
                self.assertFalse(weights.leased(self.pin, self.identity))
            thread.join(3)
            self.assertFalse(thread.is_alive())
