"""Standalone Nemo discovery, lifecycle and single-slot HTTP compatibility."""

import http.client
import json
import os
import select
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

from serve.nemo.chat import render
from tests import test_nemo_serve as fixtures


class ServiceTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.ServingTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.request = fixture.request
        self.server = fixture.server
        self.tok = fixture.tok

    def test_props_and_slots(self):
        for path in ('/slots', '/props'):
            self.assertEqual(self.request(path=path, auth={}).status, 401)
        props = json.load(self.request(path='/props'))
        self.assertEqual(props['total_slots'], 1)
        self.assertEqual(props['default_generation_settings']['n_ctx'], 512)
        self.assertEqual(props['default_generation_settings']['params']['temperature'], 1.0)
        self.assertEqual(json.load(self.request(path='/slots')),
                         [{'id': 0, 'is_processing': False, 'n_ctx': 512, 'n_prompt_tokens': 0}])
        self.server.stopping.set()
        self.assertEqual(json.load(self.request(path='/slots')), [])
        self.assertEqual(self.request(path='/props').status, 503)

    def test_null_sampling_defaults_and_greedy(self):
        engine = self.server.engine
        with patch.object(engine, 'sample', wraps=engine.sample) as sample:
            for params, expected in [({}, (1.0, 1.0)), ({'temperature': None, 'top_p': None}, (1.0, 1.0)),
                                     ({'temperature': 0, 'top_p': None}, (0, 1.0)),
                                     ({'temperature': None, 'top_p': 0.4}, (1.0, 0.4))]:
                self.assertEqual(self.request(fixtures.chat(max_tokens=1, **params)).status, 200)
                self.assertEqual(sample.call_args.args[:2], expected)
        for params in ({'temperature': False}, {'top_p': 0}, {'top_p': False}, {'min_p': None}):
            self.assertEqual(self.request(fixtures.chat(**params)).status, 400)

    @patch('serve.nemo.server.KEEPALIVE_S', 0.025)
    def test_prefill_and_queued_heartbeats(self):
        engine = self.server.engine
        entered, release = threading.Event(), threading.Event()
        exchange = engine._exchange

        def gated(line):
            if line == 'C':
                entered.set()
                if not release.wait(5):
                    raise TimeoutError()
            return exchange(line)

        def heartbeat(response):
            self.assertIn(b'"assistant"', response.readline())
            self.assertEqual(response.readline(), b'\n')
            self.assertEqual(response.readline(), b': keep-alive\n')
            self.assertEqual(response.readline(), b'\n')

        prompt = fixtures.chat('@', stream=True)
        size = len(render(self.tok, prompt, engine.ctx))
        with patch.object(engine, '_exchange', side_effect=gated):
            try:
                active = self.request(prompt)
                self.assertTrue(entered.wait(2))
                queued = self.request(fixtures.chat('different size', stream=True))
                heartbeat(active)
                heartbeat(queued)
                self.assertEqual(json.load(self.request(path='/slots')),
                                 [{'id': 0, 'is_processing': True, 'n_ctx': 512, 'n_prompt_tokens': size}])
                self.assertEqual(self.request({'id': queued.getheader('X-Request-Id')}, '/v1/cancel').status, 200)
                self.assertIn(b'request cancelled', queued.read())
            finally:
                release.set()
            self.assertTrue(active.read().endswith(b'data: [DONE]\n\n'))
        self.assertEqual(json.load(self.request(path='/slots')),
                         [{'id': 0, 'is_processing': False, 'n_ctx': 512, 'n_prompt_tokens': size}])


class StandaloneTests(fixtures.Fixture):
    def test_discovery_and_unexpected_engine_exit(self):
        mock = self.model.with_suffix('.py')
        mock.write_text("#!/usr/bin/env python3\nprint('READY', flush=True)\ninput()\n")
        mock.chmod(0o700)
        cmd = [sys.executable, '-B', '-m', 'serve.nemo', '--model', self.model, '--engine', mock,
               '--ctx', '512', '--port', '0']
        with subprocess.Popen(cmd, env=dict(os.environ, STRATA_API_KEY='fixture'), stderr=subprocess.PIPE) as proc:
            try:
                self.assertTrue(select.select([proc.stderr], [], [], 5)[0])
                port = int(proc.stderr.readline().split()[-1])
                for path in ('/health', '/api/health'):
                    client = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
                    client.request('GET', path)
                    health = json.load(client.getresponse())
                    self.assertEqual(health['service'], 'strata')
                    self.assertTrue(health['loaded'])
                client = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
                client.request('POST', '/v1/chat/completions', json.dumps(fixtures.chat()),
                               {'X-Api-Key': 'fixture'})
                with client.getresponse() as response:
                    self.assertEqual(response.status, 502)
                self.assertNotEqual(proc.wait(timeout=5), 0)
                self.assertIn(b'engine exited unexpectedly', proc.stderr.read())
            finally:
                if proc.poll() is None:
                    proc.kill()
