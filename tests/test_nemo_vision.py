"""Optional CPU tests: run in the Pixtral serving venv; no weights or GPU."""
import base64
from collections import OrderedDict
import io
import json
import os
import struct
import unittest
from unittest.mock import Mock, patch

from serve.nemo.chat import Invalid
from tests import test_nemo_serve as fixtures

try:
    import numpy as np
    from PIL import Image
    from mistral_common.tokens.tokenizers.image import ImageEncoder, ImageConfig, ImageURLChunk, SpecialImageIDs
    from serve.nemo.vision import Vision, parse
except ImportError:
    Vision = None


def part(color, size=(55, 33), fmt='PNG'):
    buf = io.BytesIO()
    Image.new('RGB', size, color).save(buf, fmt)
    return {'url': f'data:image/{fmt.lower()};base64,'+base64.b64encode(buf.getvalue()).decode()}


@unittest.skipUnless(Vision, 'requires vision venv')
class VisionTest(fixtures.HttpFixture):
    def test_grid(self):
        oracle = ImageEncoder(ImageConfig(14, 1540, 2), SpecialImageIDs(10, 12, 13))
        for size, fmt in [((55, 33), 'JPEG'), ((1700, 201), 'WEBP'), ((1, 2000), 'PNG')]:
            value = part('red', size, fmt)
            self.assertEqual(parse(value, 9, []), oracle(ImageURLChunk(image_url=value['url'])).tokens)
        for url in ('https://example.org/a.png', 'file:///image', 'data:image/png;base64,xyz'):
            with self.assertRaises(Invalid):
                parse({'url': url}, 1, [])

    def test_offload_cancel_and_fallback(self):
        v = Vision.__new__(Vision)
        v.ptrs = None
        x = np.zeros((4, 2048), np.float32)
        v.gpu = lambda *args: -2
        self.assertFalse(v.offload(x, 1, lambda: None))
        v.gpu = lambda *args: -3 if args[4]() else 0
        with self.assertRaises(InterruptedError):
            v.offload(x, 1, Mock(side_effect=InterruptedError))
        self.assertTrue(v.offload(x, 1, lambda: None))

    def test_bind(self):
        v = Vision.__new__(Vision)
        v.cache, v.used = OrderedDict(), 0
        v.encode = Mock(return_value=np.zeros((4, 3072), np.float32))
        e = self.start_engine()
        e._round_trip = Mock(return_value='OK 4\n')
        for index, (color, offset, hits, changes) in enumerate([
                ('red', 7, 0, 1), ('red', 7, 1, 1), ('blue', 7, 0, 2),
                ('red', 7, 1, 3), ('red', 8, 1, 4)]):
            images = []
            self.assertEqual(parse(part(color), offset, images), [10, 10, 12, 10, 10, 13])
            e._mirror = [1]*5000
            self.assertEqual(v.bind(e, images, lambda: None)[:2], (4, hits))
            self.assertEqual(e._round_trip.call_count, changes)
            self.assertEqual(e._mirror is not None, index == 1)
            payload = e._round_trip.call_args.args[0]
            self.assertEqual([struct.unpack_from('<i', payload, 4+i*12292)[0] for i in range(4)],
                             [offset, offset+1, offset+3, offset+4])
        self.assertEqual(v.encode.call_count, 2)
        e._round_trip.return_value = 'OK 0\n'
        v.bind(e, [], lambda: None)
        self.assertEqual(e.visual, ())

    def test_credentials_rebind_and_return_to_text(self):
        with patch.dict(os.environ, NEMO_RAM_MIB='32768'):
            self.start_server(['fixture', 'other'])
        engine = self.server.engine
        v = self.server.vision = Vision.__new__(Vision)
        v.cache, v.used = OrderedDict(), 0
        v.encode = Mock(return_value=np.zeros((4, 3072), np.float32))
        image = fixtures.chat([{'type': 'image_url', 'image_url': part('red')}], max_tokens=1)
        logs = []
        with patch.object(self.server, 'log_progress', logs.append), \
                patch.object(engine, '_round_trip', wraps=engine._round_trip) as ipc:
            for key, hits in [('fixture', 0), ('fixture', 1), ('other', 0), ('fixture', 0)]:
                body = json.load(self.request(image, auth={'X-Api-Key': key}))
                self.assertEqual(body['timings']['vision_cache_hits'], hits)
                self.assertEqual(body['usage']['prompt_tokens_details']['image_tokens'], 4)
                self.assertEqual(v.used, 4*3072*4)
            self.assertEqual(self.request(fixtures.chat(max_tokens=1)).status, 200)
            commands = [c.args[0] for c in ipc.call_args_list]
            self.assertEqual([c[:1].decode() for c in commands], list('NVPMSPMSNVPMSNVPMSVPMS'))
            namespaces = [c for c in commands if c.startswith(b'N ')]
            self.assertNotEqual(namespaces[0], namespaces[1])
            self.assertEqual(namespaces[0], namespaces[2])
            self.assertEqual(commands[-4], b'V 0\n')
            self.assertEqual(v.encode.call_count, 3)
        seen = [line for line in logs if line.startswith('[VISION]')]
        self.assertEqual(len(seen), 4)
        for hit, line in zip([0, 1, 0, 0], seen):
            self.assertRegex(line, rf'^\[VISION\] #\d+ images=1 rows=4 hits={hit} encode_ms=\d+\.\d$')
