"""D12 production policy and sampler edges; synthetic files and pipe only."""

import hashlib
import json
import os
from unittest.mock import patch

from serve.nemo import __main__ as service
from serve.nemo.engine import BROAD, COMBINED, Engine, H5_SHA256, STEERING_SHA256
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
        with patch.dict(os.environ, {'STRATA_API_KEY': 'fixture', **env}, clear=True), patch('sys.stderr'):
            return service.parse_args(['--config', str(self.path), *extra])[0]

    def test_broad_handshake(self):
        from serve.nemo.chat import EngineError
        from serve.nemo.engine import BROAD
        fields = dict(self.active, profile='t2-broad', ram_cache_mib=32768)
        with patch.object(service, 'verify_inputs') as verify:
            with self.assertRaises(SystemExit):
                self.parse(fields)
            self.assertEqual(self.parse(dict(fields, decode_plan='mi50')).profile, 't2-broad')
            verify.assert_called_once_with(str(self.model), str(self.vector))
        mock = self.model.with_suffix('.py')
        for recipe in ['', ' bad', ' ' + BROAD]:
            mock.write_text('#!/usr/bin/env python3\nprint("READY t2-broad mi50 h5mx1%s",flush=True)\ninput()\n' % recipe)
            mock.chmod(0o700)
            def launch():
                return Engine(mock, self.model, 512, profile='t2-broad', decode_plan='mi50', steering=str(self.vector))
            if recipe != ' ' + BROAD:
                with self.assertRaises(EngineError):
                    launch()
                continue
            e = launch()
            self.addCleanup(e.close)
            self.assertEqual(e.identity['broad_recipe'], BROAD)
            with patch.object(e, '_replace_binding'):
                e.bind_space(bytes(32))
                domain = f'nemo:t2-broad:{H5_SHA256}:{STEERING_SHA256}:{BROAD}'.encode()
                self.assertEqual(e._space, hashlib.sha256(domain + bytes(32)).digest())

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
        with patch.object(service, 'STEERING_SHA256', hashlib.sha256(self.vector.read_bytes()).hexdigest()), \
                patch.object(service, 'H5_SHA256', hashlib.sha256(self.model.read_bytes()).hexdigest()):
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
assert os.getenv('NEMO_PROFILE', 'off') == %r and os.getenv('NEMO_STEER') == %r
combined = os.getenv('NEMO_PROFILE') == 't2-think-broad'
base = 'READY' if 'NEMO_PROFILE' not in os.environ else 'READY ' + os.environ['NEMO_PROFILE']
print(base + (' mi50 h5mx1 %s' if combined else ''), flush=True)
for line in sys.stdin:
    cmd, *args = line.split()
    if cmd == 'Q': break
    if cmd == 'N': print('OK 0', flush=True)
    if cmd == 'P':
        pos = len(args)
        y = draws = 0
        tokens = iter([34, 1097, 1098, 35, 1099, 2])
        print('OK 0', flush=True)
    if cmd == 'Y':
        y = args == ['0.5']
        print('OK', pos, flush=True)
    if cmd == 'B' and combined: print('B', pos, 0, draws, 0, flush=True)
    if cmd == 'S':
        pos += 1
        draws += y
        print('T', next(tokens), flush=True)
''' % (self.profile, self.steering, BROAD))
        mock.chmod(0o700)
        engine = Engine(mock, self.model, 512, profile=self.profile, steering=self.steering,
                        decode_plan='mi50' if self.profile == COMBINED else 'stock')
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

    def test_combined(self):
        with patch.object(service, 'verify_inputs'):
            fields = dict(self.active, profile=COMBINED, ram_cache_mib=32768)
            with self.assertRaises(SystemExit):
                self.parse(fields)
            self.assertEqual(self.parse(dict(fields, decode_plan='mi50')).profile, COMBINED)
        engine = self.start(COMBINED)
        self.assertEqual(engine.identity['broad_recipe'], BROAD)
        self.assertTrue(engine.bind_space(bytes(32)))
        domain = f'nemo:{COMBINED}:{H5_SHA256}:{STEERING_SHA256}:{BROAD}'.encode()
        self.assertEqual(engine._space, hashlib.sha256(domain + bytes(32)).digest())
        with patch.object(engine, '_round_trip', wraps=engine._round_trip) as ipc:
            first = json.load(self.request(chat(max_tokens=2)))
            self.assertEqual(first['timings']['y_draws'], 1)
            data = self.request(chat(stream=True, stream_options={'include_usage': True})).read()
        cmds = [c.args[0] for c in ipc.call_args_list]
        self.assertEqual(b''.join(c[:1] for c in cmds), b'PSYSBPSYSSSYSSB')
        self.assertEqual([x for x in cmds if x.startswith(b'Y')], [b'Y 0.5\n', b'Y 0.5\n', b'Y -1\n'])
        events = [json.loads(line[6:]) for line in data.splitlines() if line.startswith(b'data: {')]
        last, = json.load(self.request(path='/metrics'))['requests']
        for stats in (last, events[-1]['timings']):
            self.assertEqual([stats[k] for k in ('y_draws','y_changes','broad_n','broad_y_n')], [3,2,0,0])
        with patch.object(engine, 'broad_counts', return_value=(1, 0, 0)):
            self.assertEqual(self.request(chat()).status, 502)

    def test_combined_invalid_coverage(self):
        from serve.nemo.chat import EngineError
        engine = self.start(COMBINED)
        engine.position = 10
        for reply in ('B 9 2 3 2', 'B 10 2 3 3', 'B 10 9 4 2', 'B 10 0 -1 0', 'B 10 0 0'):
            with patch.object(engine, '_round_trip', return_value=reply), self.assertRaises(EngineError):
                engine.broad_counts()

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
