"""D12 production policy and sampler edges; synthetic files and pipe only."""

import hashlib
import json
import os
import subprocess
from unittest.mock import patch

from serve.nemo import __main__ as service
from serve.nemo.engine import Engine, H5_SHA256, STEERING_SHA256
from tests.test_nemo_serve import HttpFixture, chat


class ProfileTests(HttpFixture):
    def setUp(self):
        super().setUp()
        self.vector = self.model.with_suffix('.bin')
        self.vector.write_bytes(b'fixture steering')
        self.path = self.model.with_suffix('.json')
        self.cfg = dict(arch='nemo', exe='/qualified-strata', model_name='mistral-5-nano',
                        model=str(self.model), context=500000, bind='0.0.0.0', port=8080)
        self.active = dict(profile='t2-think', steering=str(self.vector))

    def parse(self, fields, extra=(), **env):
        self.path.write_text(json.dumps(self.cfg | fields))
        with patch.dict(os.environ, {'STRATA_API_KEY': 'fixture', 'PATH': os.environ['PATH'], **env}, clear=True), patch('sys.stderr'):
            return service.parse_args(['--config', str(self.path), *extra])[0]

    def test_strict_profile(self):
        self.assertEqual(self.parse({}), self.parse({'profile': 'off'}))
        with patch.object(service, 'verify_inputs') as digest:
            for fields in [dict(profile='t1'), dict(steering=None), dict(profile='off', steering=str(self.vector)),
                           *(dict(self.active, profile=x) for x in ('T1', 'think', False, [], None)),
                           *(dict(self.active, steering=x) for x in ('relative', '//a', '/a/../b', None, 1))]:
                with self.subTest(fields=fields), self.assertRaises(SystemExit):
                    self.parse(fields)
            digest.assert_not_called()
        for name, value in [('NEMO_PROFILE', 'off'), ('NEMO_STEER', str(self.vector))]:
            with self.assertRaises(SystemExit):
                self.parse({}, **{name: value})
        with self.assertRaises(SystemExit):
            self.parse({}, ['--profile', 't2'])

    def test_exact_bytes(self):
        with self.assertRaises(SystemExit):
            self.parse(self.active)
        def pin(path):
            return subprocess.check_output(['b3sum', '--num-threads', '0', '--no-names', path], text=True).strip()
        with patch.multiple(
                service, STEERING_B3=pin(self.vector), H5_B3=pin(self.model)):
            for profile in ('t1', 't2', 't2-think'):
                args = self.parse(dict(self.active, profile=profile))
                self.assertEqual((args.profile, args.steering), (profile, str(self.vector)))
            self.model.write_bytes(b'other model')
            with self.assertRaises(SystemExit):
                self.parse(self.active)
            self.vector.unlink()
            with self.assertRaises(SystemExit):
                self.parse(self.active)

    def start_engine(self):
        mock = self.model.with_suffix('.py')
        mock.write_text('''#!/usr/bin/env python3
import os, sys
assert 'NEMO_ENGRAM' not in os.environ
assert os.getenv('NEMO_PROFILE', 'off') == %r and os.getenv('NEMO_STEER') == %r
print('READY' if 'NEMO_PROFILE' not in os.environ else 'READY ' + os.environ['NEMO_PROFILE'], flush=True)
for line in sys.stdin:
    cmd, *args = line.split()
    if cmd == 'Q': break
    if cmd == 'N': print('OK 0', flush=True)
    if cmd == 'P':
        pos = len(args)
        tokens = iter([34, 1097, 1098, 35, 1099, 2])
        print('OK 0', flush=True)
    if cmd == 'Y': print('OK', pos, flush=True)
    if cmd == 'S':
        pos += 1
        print('T', next(tokens), flush=True)
''' % (self.profile, self.steering))
        mock.chmod(0o700)
        with patch.dict(os.environ, {'NEMO_ENGRAM': 'ambient'}):
            engine = Engine(mock, self.model, 512, profile=self.profile, steering=self.steering)
        self.addCleanup(engine.close)
        return engine

    def start(self, profile='t2-think'):
        self.profile = profile
        self.steering = str(self.vector) if profile != 'off' else None
        self.start_server()
        return self.server.engine

    def test_stream_and_reset(self):
        engine = self.start()
        with patch.object(engine, '_round_trip', wraps=engine._round_trip) as ipc:
            first = json.load(self.request(chat(max_tokens=2)))
            self.assertEqual(first['timings']['y_changes'], 1)
            data = self.request(chat(stream=True, stream_options={'include_usage': True})).read()
        self.assertTrue(data.endswith(b'data: [DONE]\n\n'))
        events = [json.loads(line[6:]) for line in data.splitlines() if line.startswith(b'data: {')]
        deltas = [event['choices'][0]['delta'] for event in events[:-1]]
        self.assertEqual(''.join(d.get('reasoning_content', '') for d in deltas), 'ab')
        self.assertIn({'content': 'c'}, deltas)
        self.assertEqual(events[-1]['timings']['y_draws'], 3)
        commands = [c.args[0] for c in ipc.call_args_list]
        self.assertEqual(b''.join(c[:1] for c in commands), b'PSYSPSYSSSYSS')
        self.assertEqual([c for c in commands if c.startswith(b'Y')], [b'Y 0.5\n', b'Y 0.5\n', b'Y -1\n'])
        metrics = json.load(self.request(path='/metrics'))
        self.assertEqual(metrics['engine'], dict(context=512, profile='t2-think', model_sha256=H5_SHA256,
                                                 steering_sha256=STEERING_SHA256))
        latest, = metrics['requests']
        self.assertEqual((latest['y_changes'], latest['y_draws']), (2, 3))

    def test_open_reasoning_on_first_draw(self):
        engine = self.start()
        req = chat(max_tokens=1)
        req['messages'].append({'role': 'assistant', 'prefix': True, 'content': [
            {'type': 'thinking', 'thinking': 'r', 'closed': False}]})
        with patch.object(engine, '_round_trip', wraps=engine._round_trip) as ipc:
            self.assertEqual(self.request(req).status, 200)
        self.assertEqual([c.args[0][:1] for c in ipc.call_args_list], [b'P', b'Y', b'S'])

    def test_no_pulse_and_separate_namespaces(self):
        spaces = set()
        for profile in ('off', 't1', 't2', 't2-think'):
            engine = self.start(profile)
            self.assertTrue(engine.bind_space(bytes(32)))
            self.assertFalse(engine.bind_space(bytes(32)))
            spaces.add(engine._space)
            if profile != 't2-think':
                with patch.object(engine, 'set_think') as pulse:
                    response = json.load(self.request(chat(profile='t2-think')))
                    self.assertEqual(response['choices'][0]['message']['content'], 'c')
                    pulse.assert_not_called()
        self.assertEqual(len(spaces), 4)

    def test_wrong_y_cursor_fails_closed(self):
        engine = self.start()
        original = engine._round_trip
        with patch.object(engine, '_round_trip', side_effect=lambda c, t: 'OK 0\n' if c.startswith(b'Y') else original(c, t)):
            self.assertEqual(self.request(chat()).status, 502)
        self.assertNotEqual(engine.proc.wait(timeout=2), 0)

    def test_old_binary_cannot_accept_new_profile(self):
        from serve.nemo.chat import EngineError
        mock = self.model.with_suffix('.py')
        mock.write_text('#!/usr/bin/env python3\nprint("READY",flush=True)\ninput()\n')
        mock.chmod(0o700)
        with self.assertRaises(EngineError):
            Engine(mock, self.model, 512, profile='t1', steering=str(self.vector))

    def test_standalone(self):
        args = ['--engine', '/native', '--model', str(self.model)]
        with patch.dict(os.environ, {}, clear=True), patch('sys.stderr'):
            for extra in (['--profile','t1'], ['--steering',str(self.vector)],
                          ['--profile','t1','--steering',str(self.vector)]):
                with self.assertRaises(SystemExit):
                    service.parse_args(args+extra)
            with patch.object(service, 'verify_inputs') as verify:
                parsed, _ = service.parse_args(args+extra)
                verify.assert_called_once_with(str(self.model), str(self.vector))
                self.assertEqual(parsed.profile, 't1')


class EngramTests(HttpFixture):
    def setUp(self):
        super().setUp()
        self.root = str(self.model.parent)
        self.manifest = self.model.parent / 'SHA256SUMS'
        self.manifest.write_bytes(b'fixture manifest')
        self.digest = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        pins = patch.multiple('serve.nemo.engine', ENGRAM_ROOT=self.root, ENGRAM_SHA256=self.digest)
        pins.start()
        self.addCleanup(pins.stop)

    def test_trusted_config_only(self):
        cfg = dict(arch='nemo', exe='/qualified-strata', model_name='mistral-5-nano', model=str(self.model),
                   context=500000, bind='0.0.0.0', port=8080, profile='off', decode_plan='mi50',
                   ram_cache_mib=32768, engram=self.root, engram_scope='content-v3')
        path = self.model.with_suffix('.json')

        def load(**changes):
            path.write_text(json.dumps(cfg | changes))
            return service.production_config(path)

        with patch.object(service, 'verify_file') as verify:
            self.assertEqual(load().engram, self.root)
            verify.assert_called_once_with(str(self.model), H5_SHA256)
            for opts in (dict(engram_scope='full'), dict(engram_scope=None), dict(engram=None), dict(engram='/other'), dict(decode_plan='stock'),
                         dict(profile='t1', steering='/vector')):
                with self.subTest(opts=opts), self.assertRaises(ValueError):
                    load(**opts)
            self.manifest.write_bytes(b'wrong')
            with self.assertRaises(ValueError):
                load()
        with self.assertRaises(ValueError):
            service.production_policy({'NEMO_ENGRAM': self.root})
        with patch('sys.stderr'), self.assertRaises(SystemExit):
            service.parse_args(['--engine', '/native', '--model', '/model', '--engram', self.root])

    def start_engine(self, reply=None, suffix="", **diagnostic):
        mock = self.model.with_suffix('.py')
        mock.write_text('''#!/usr/bin/env python3
import os, sys
assert os.getenv('NEMO_ENGRAM') == %r
print('READY mi50 h5mx1' + %r, flush=True)
n = 10**18
for line in sys.stdin:
    cmd = line.split()[0]
    if cmd == 'Q': break
    if cmd == 'E': print(%r or ('E %s content-v3 ' + ' '.join(map(str, (n, n, n, n*2, n, 0)))), flush=True)
    if cmd in ('P', 'N'): print('OK 0', flush=True)
    if cmd in ('H', 'S'):
        if cmd == 'S': assert line.split()[5:] == ['0.005']
        n += 1
        print('T 2', flush=True)
''' % (self.root, suffix, reply, self.digest))
        mock.chmod(0o700)
        with patch.dict(os.environ, {'NEMO_ENGRAM': 'ambient', **diagnostic}, clear=True):
            engine = Engine(mock, self.model, 512, decode_plan='mi50', engram=self.root)
        self.addCleanup(engine.close)
        return engine

    def test_hyperloop_identity(self):
        from serve.nemo.engine import BRIDGE_SHA256, PREDICTOR_SHA256
        pins = f' {BRIDGE_SHA256} {PREDICTOR_SHA256}'
        active = self.start_engine(suffix=' t17 lite' + pins, NEMO_D17_TAIL='lite')
        baseline = self.start_engine()
        self.assertEqual(active.identity, dict(baseline.identity, hyperloop='lite',
                                              bridge_sha256=BRIDGE_SHA256, predictor_sha256=PREDICTOR_SHA256))
        raw = bytes(range(32))
        domain = f'nemo:off:{H5_SHA256}:engram:content-v3:{self.digest}'.encode('ascii')
        for engine, suffix in ((baseline, b''), (active, f':d17:lite:{BRIDGE_SHA256}:{PREDICTOR_SHA256}'.encode('ascii'))):
            with patch.object(engine, '_round_trip', wraps=engine._round_trip) as ipc:
                self.assertTrue(engine.bind_space(raw))
                self.assertFalse(engine.bind_space(raw))
                expected = hashlib.sha256(domain + suffix + raw).hexdigest().encode('ascii')
                ipc.assert_called_once()
                self.assertEqual(ipc.call_args.args[0], b'N ' + expected + b'\n')
        self.assertNotEqual(baseline._space, active._space)
        states=set()
        for data in ('a'*64, 'b'*64):
            policy = self.start_engine(suffix=' t17 policy'+pins, NEMO_D17_TAIL='policy', NEMO_D17_PIN=data)
            self.assertEqual(policy.identity['predictor_blake3'], data)
            self.assertIsNone(policy.identity['predictor_sha256'])
            self.assertTrue(policy.bind_space(raw))
            states.add(policy._space)
        self.assertEqual(len(states | {active._space,baseline._space}),4)
        for data in ('', '0'*63, 'x'*64):
            with self.assertRaises(service.EngineError):
                self.start_engine(suffix=' t17 policy'+pins, NEMO_D17_TAIL='policy', NEMO_D17_PIN=data)
        for suffix in (' t17 dual'+pins, ' t17 lite '+BRIDGE_SHA256, ' t17 lite '+'0'*64+' '+PREDICTOR_SHA256,
                       ' t17 lite '+BRIDGE_SHA256+' '+'0'*64):
            with self.assertRaises(service.EngineError):
                self.start_engine(suffix=suffix, NEMO_D17_TAIL='lite')
        for suffix in (' lite'+pins,' dual' + pins, ' lite ' + BRIDGE_SHA256, ' lite ' + '0'*64 + ' ' + PREDICTOR_SHA256,
                       ' lite ' + BRIDGE_SHA256 + ' ' + '0'*64):
            with self.subTest(suffix=suffix), self.assertRaises(service.EngineError):
                self.start_engine(suffix=suffix)

    def test_bad_handshake(self):
        for reply in ('ERR', 'E off 0 0 0 0 0', 'E ' + '0'*64 + ' 0 0 0 0 0',
                      f'E {self.digest} content-v3 0 -1 0 0 0 0', f'E {self.digest} full 1 1 1 2 1 0', f'E {self.digest} 0 0 0 0'):
            with self.subTest(reply=reply), self.assertRaises(service.EngineError):
                self.start_engine(reply)

    def test_identity_and_metrics(self):
        with patch('tests.test_nemo_serve.Server', service.StrataServer):
            self.start_server()
        engine = self.server.engine
        engine.bind_space(bytes(32))
        self.assertNotEqual(engine._space, bytes(32))
        with patch.object(engine, '_round_trip', wraps=engine._round_trip) as ipc:
            with engine.lock:
                for path in ('/health', '/v1/status'):
                    status = json.load(self.request(path=path))
                    self.assertEqual(status['engram_sha256'], self.digest)
                    self.assertEqual(status['engram_scope'], 'content-v3')
                self.assertEqual(json.load(self.request(path='/metrics'))['requests'], [])
                ipc.assert_not_called()
            for kw in ({}, {'min_p':0}):
                self.assertEqual(self.request(chat(engram='off', **kw)).status, 200)
                latest, = json.load(self.request(path='/metrics'))['requests']
                self.assertEqual(latest['engram'], dict(evaluations=1, fired=1, reads=1, bytes=2, cache_hits=1, masked=0))
                self.assertEqual(latest['sampler']['min_p'], kw.get('min_p', .005))
                self.assertEqual(latest['sampler']['forecast'], bool(kw))
            self.assertEqual([c.args[0][:1] for c in ipc.call_args_list],
                             [b'E', b'P', b'S', b'E', b'E', b'P', b'H', b'E'])
        with patch.object(engine, '_round_trip', return_value=f'E {self.digest} 0 0 0 0 0\n'):
            self.assertEqual(self.request(chat()).status, 502)
        self.assertNotEqual(engine.proc.wait(timeout=2), 0)
