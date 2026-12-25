"""CPU-only build and receipt compatibility checks with synthetic files."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.lab.build_identity import identities
from tools.nemo_bench import snapcache
from tools.weight_digest import blake3, blake3_bytes


class Blake3Tests(unittest.TestCase):
    def test_build_identities(self):
        empty = 'af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262'
        self.assertEqual(identities([]), (hashlib.sha256(b'').hexdigest(), empty))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'a b\nc'
            path.write_bytes(b'abc')
            name = bytes(path).replace(b'\n', b'\\n')
            def listing(digest):
                return b'diff\\' + digest.encode() + b'  ' + name + b'\n'
            legacy, modern = identities([bytes(path)], b'diff')
            self.assertEqual(legacy, hashlib.sha256(listing(hashlib.sha256(b'abc').hexdigest())).hexdigest())
            self.assertEqual(modern, blake3_bytes(listing(blake3(path))))
            self.assertEqual(blake3(path, 1, 2), blake3_bytes(b'bc'))
            with self.assertRaises(ValueError):
                blake3(path, 1, 3)

    def test_snapshot_external_id(self):
        with tempfile.TemporaryDirectory() as d, patch.dict('os.environ', NEMO_SNAP_ARITH='0' * 64):
            path = Path(d) / 'model'
            path.write_bytes(b'fake')
            root = Path(d) / 'cache'
            receipt = root / 'weights.json'
            def prepare():
                return snapcache.Cache(root, path, '0' * 64, 0, prepare=True)
            with patch.dict('os.environ', STRATA_MC_BLAKE3=blake3(path)):
                with self.assertRaises(ValueError):
                    prepare()
            self.assertFalse(receipt.exists())
            with patch.object(snapcache, 'H5_BLAKE3', blake3(path)):
                self.assertEqual(prepare().model, snapcache.H5)
            self.assertEqual(json.loads(receipt.read_text()),
                             dict(sha=snapcache.H5, identity=snapcache.file_identity(path)))
            with patch.object(snapcache, 'pinned_weight', side_effect=AssertionError):
                self.assertEqual(prepare().model, snapcache.H5)
            path.write_bytes(b'other')
            with patch.object(snapcache, 'MC_BLAKE3', blake3(path)):
                self.assertEqual(prepare().model, snapcache.MC)
