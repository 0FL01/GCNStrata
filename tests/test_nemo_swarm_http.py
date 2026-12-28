"""Concurrent Nemo handlers with in-memory streams, no listener or native process."""

import io
import json
import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from serve.nemo.__main__ import StrataServer
from serve.nemo.engine import BRIDGE_SHA256, ENGRAM_SHA256, PREDICTOR_SHA256, Engine, EngineError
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


class Standalone(unittest.TestCase):
    """Use the production listener and adapter, replacing only socket and pipe I/O."""

    request = SwarmHTTP.request

    def setUp(self):
        self.ids = {}
        self.ops = []
        self.eval = 0
        self.probe = 'SWARM 3 FLOW\n'
        self.tok = SimpleNamespace(count=4, special={'[THINK]': 3}, raw=[None]*4 + [b'a'])
        for p in (patch('http.server.ThreadingHTTPServer.__init__', return_value=None),
                  patch('http.server.ThreadingHTTPServer.server_close'),
                  patch('serve.nemo.server.render', return_value=[1, 2]),
                  patch('serve.nemo.engine.verify_engram', return_value=ENGRAM_SHA256),
                  patch('os.set_blocking'), patch.object(Engine, '_round_trip', side_effect=self.reply)):
            p.start()
            self.addCleanup(p.stop)
        poll = patch('serve.nemo.server.select.poll')
        poll.start().return_value.poll.return_value = []
        self.addCleanup(poll.stop)

    def start(self, ram='32768'):
        with patch.dict(os.environ, {'NEMO_RAM_MIB': ram, 'NEMO_MTP': '1'}, clear=True), \
                patch('subprocess.Popen') as spawn:
            engine = Engine('native', 'model', 500000, decode_plan='mi50', engram='bundle')
            self.addCleanup(engine.close)
            self.assertNotIn('NEMO_STATE_TEST', spawn.call_args.kwargs['env'])
            engine.proc.poll.return_value = None
            self.assertEqual(self.ops, ['READY', 'E'])
            return engine

    def reply(self, data, timeout):
        op = data.split()[0].decode() if data else 'READY'
        self.ops.append(op)
        if op == 'READY':
            return f'READY mi50 h5mx1 lite {BRIDGE_SHA256} {PREDICTOR_SHA256}\n'
        if op == 'W?':
            return self.probe
        if op == 'E':
            n = self.eval
            return f'E {ENGRAM_SHA256} content-v3 {n} 0 {n} {2*n} 0 {n}\n'
        if op == 'N':
            self.reused = 0
            return 'OK 0\n'
        if op == 'P':
            self.eval += 2-self.reused
            self.draws = 0
            return f'OK {self.reused}\n'
        if op == 'M':
            n, self.reused = self.reused, 2
            return f'RAM {int(n>0)} {n} {n} {2-n} 0 0 0 0 0 0 0 0\n'
        if op in ('S','H'):
            self.eval += 1
            self.draws += 1
            return f'T 4 {self.draws-1} {self.draws//2}\n'
        self.fail(op)

    def test_auto_and_warm_solo(self):
        e = self.start()
        with StrataServer(('', 0), e, self.tok, 'fixture', ['first', 'second']) as self.server:
            self.assertEqual(len(self.server.slots()), 3)
            self.assertEqual(self.ops, ['READY', 'E', 'W?'])
            self.assertFalse(self.tok.cache_blocks)
            for key, cached, options in [('first',0,{}), ('first',2,{}), ('second',0,{'min_p':0}),
                                         ('second',2,{'top_k':1})]:
                self.ops.clear()
                t = json.loads(self.request(key, max_tokens=3, **options))['timings']
                self.assertEqual((t['cache_n'],t['draft_n'],t['draft_n_accepted']), (cached,2,1))
                self.assertEqual(e.ram_stats['installed'], cached)
                self.assertEqual(self.ops.count('N'), int(not cached))
                self.assertEqual([op for op in self.ops if op != 'N'],
                                 ['E','P','M'] + (['H'] if 'min_p' in options else ['S'])*3 + ['E'])
                m = self.server.metrics()
                latest, = m['requests']
                n = 5-cached
                self.assertEqual(latest['engram'], dict(evaluations=n, fired=0, reads=n, bytes=2*n,
                                                       cache_hits=0, masked=n))
                self.assertEqual(latest['sampler']['forecast'], 'min_p' in options)
                self.assertEqual(m['totals']['swarm_joint_rounds'], 0)
        self.assertFalse(self.server.swarm.worker.is_alive())

    def test_probe_only_on_auto_attachment(self):
        e = self.start()
        with Server(('', 0), e, self.tok, 'fixture') as serial:
            self.assertIsNone(serial.swarm)
        self.assertNotIn('W?', self.ops)
        self.probe = 'SWARM 3 \n'
        with self.assertRaises(EngineError):
            StrataServer(('', 0), e, self.tok, 'fixture')
        e.proc.kill.assert_called_once()

    def test_ineligible_ram(self):
        with StrataServer(('', 0), self.start('8192'), self.tok, 'fixture') as server:
            self.assertIsNone(server.swarm)
            self.assertNotIn('W?', self.ops)

    def test_bad_final_fence_is_not_published(self):
        e = self.start()
        self.server = StrataServer(('', 0), e, self.tok, 'fixture', ['first'])
        def fail_fence(data, timeout):
            if data == b'E\n' and self.eval:
                return 'ERR\n'
            return self.reply(data, timeout)
        with patch.object(e, '_round_trip', side_effect=fail_fence):
            result = json.loads(self.request('first', max_tokens=1))
        self.assertEqual(result['error']['code'], 502)
        self.assertEqual(self.server.metrics()['requests'], [])
        self.assertTrue(e.proc.kill.called)
        with self.assertRaises(EngineError):
            self.server.server_close()

    def test_bad_output_does_not_poison_exclusive_service(self):
        e = self.start()
        with StrataServer(('', 0), e, self.tok, 'fixture', ['first']) as self.server:
            with patch('serve.nemo.server.Output.feed', side_effect=EngineError()):
                result = json.loads(self.request('first', max_tokens=1, min_p=0))
            self.assertEqual(result['error']['code'], 502)
            self.assertEqual(self.server.metrics()['requests'], [])
            self.assertIn('choices', json.loads(self.request('first', max_tokens=1)))
            e.proc.kill.assert_not_called()
