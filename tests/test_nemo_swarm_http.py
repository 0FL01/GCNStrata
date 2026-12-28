"""Concurrent Nemo handlers with in-memory streams, no listener or native process."""

import io
import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from serve.nemo.server import Handler, Server


class SwarmHTTP(unittest.TestCase):
    def setUp(self):
        self.ids = {}
        self.ready = threading.Barrier(3, timeout=5)
        self.release = threading.Event()
        swarm = SimpleNamespace(capacity=2, session=self.session)
        engine = SimpleNamespace(swarm=swarm, ctx=512, profile='off', identity={'profile': 'off'},
                                 proc=SimpleNamespace(poll=lambda: None))
        tok = SimpleNamespace(count=4, special={'[THINK]': 3}, raw=[None]*4 + [b'a', b'b'])
        with patch('http.server.ThreadingHTTPServer.__init__', return_value=None):
            self.server = Server(('', 0), engine, tok, 'fixture', ['first', 'second'])

    @contextmanager
    def session(self, check, space, *, exclusive):
        self.assertFalse(exclusive)
        index = self.server.spaces.index(space)

        def sample(temp, top_p, top_k, seed, min_p):
            self.assertEqual(min_p, .005)
            self.ready.wait()
            self.assertTrue(self.release.wait(5))
            return 4 + index

        yield SimpleNamespace(position=0, ram_stats=None, prefill=lambda ids, check, more: index,
                              engram_stats=dict, identity={}, profile='off', sample=sample,
                              drafts_accepted=0, drafts_offered=0)

    def request(self, key, path='/v1/chat/completions', **options):
        handler = object.__new__(Handler)
        handler.server = self.server
        handler.path = path
        handler.headers = {'x-api-key': key}
        handler.body = lambda *args: options
        def headers_for(*args):
            if hasattr(handler, 'job_id'):
                self.ids[key] = handler.job_id

        handler.headers_for = headers_for
        handler.connection = object()
        handler.wfile = io.BytesIO()
        handler.do_POST()
        return handler.wfile.getvalue()

    def exercise(self, cancel):
        with patch('serve.nemo.server.render', return_value=[1, 2]), \
                patch('serve.nemo.server.select.poll') as poll, ThreadPoolExecutor(2) as pool:
            poll.return_value.poll.return_value = []
            a, b = [pool.submit(self.request, key, max_tokens=1, reasoning_effort='max', stream=True,
                                stream_options={'include_usage': True}) for key in self.server.keys]
            try:
                self.ready.wait()
                live = self.server.metrics()['live']
                self.assertEqual((live['running'], live['queued'], len(live['lanes'])), (2, 0, 2))
                self.assertEqual([s['is_processing'] for s in self.server.slots()], [True, True])
                if cancel:
                    job = self.ids['first']
                    self.assertFalse(json.loads(self.request('second', '/v1/cancel', id=job))['cancelled'])
                    self.assertTrue(json.loads(self.request('first', '/v1/cancel', id=job))['cancelled'])
            finally:
                self.release.set()
            for i, response in enumerate((a.result(), b.result())):
                self.assertTrue(response.endswith(b'data: [DONE]\n\n'))
                events = [json.loads(line[6:]) for line in response.splitlines() if line.startswith(b'data: {')]
                self.assertEqual(events[0]['id'], self.ids[self.server.keys[i]])
                if cancel and i == 0:
                    self.assertEqual(events[-1]['error']['code'], 409)
                else:
                    self.assertEqual(events[1]['choices'][0]['delta']['content'], 'ab'[i])
                    self.assertEqual(events[-1]['timings']['cache_n'], i)
                    self.assertEqual(len({event['id'] for event in events}), 1)
        self.assertEqual(self.server.metrics()['live'], {'state': 'idle', 'running': 0, 'queued': 0})

    def test_independent_streams(self):
        self.exercise(False)

    def test_cancel_one_stream(self):
        self.exercise(True)
