"""D12 production policy and sampler edges; synthetic files and pipe only."""

import hashlib
import json
import os
from unittest.mock import patch

from serve.nemo import __main__ as service
from serve.nemo.engine import Engine, H5_SHA256, RENEW, STEERING_SHA256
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
print('READY' if 'NEMO_PROFILE' not in os.environ else 'READY ' + os.environ['NEMO_PROFILE'],
      *([os.environ['NEMO_DECODE_PLAN'], 'h5mx1', %r] if 'NEMO_DECODE_PLAN' in os.environ else []), flush=True)
for line in sys.stdin:
    cmd, *args = line.split()
    if cmd == 'Q': break
    if cmd == 'N': print('OK 0', flush=True)
    if cmd == 'P':
        pos = len(args)
        tokens = iter([34, 1097, 1098, 35, 1099, 2])
        print('OK 0', flush=True)
    if cmd == 'Y': print('OK', pos, flush=True)
    if cmd == 'L': print('RENEW 4 3', flush=True)
    if cmd == 'S':
        pos += 1
        print('T', next(tokens), flush=True)
''' % (self.profile, self.steering, RENEW))
        mock.chmod(0o700)
        engine = Engine(mock, self.model, 512, profile=self.profile, steering=self.steering,
                        decode_plan='mi50' if self.profile == 't2-renew' else 'stock')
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
        for profile in ('off', 't1', 't2', 't2-think', 't2-renew'):
            engine = self.start(profile)
            self.assertTrue(engine.bind_space(bytes(32)))
            self.assertFalse(engine.bind_space(bytes(32)))
            spaces.add(engine._space)
            if profile not in ('off', 't2-renew'):
                # Shipped donors stay where they were.
                domain = f'nemo:{profile}:{H5_SHA256}:{STEERING_SHA256}'.encode()
                self.assertEqual(engine._space, hashlib.sha256(domain + bytes(32)).digest())
            if profile != 't2-think':
                with patch.object(engine, 'set_think') as pulse:
                    response = json.load(self.request(chat(profile='t2-think')))
                    self.assertEqual(response['choices'][0]['message']['content'], 'c')
                    pulse.assert_not_called()
        self.assertEqual(len(spaces), 5)

    def test_renew_exposure(self):
        engine = self.start('t2-renew')
        with patch.object(engine, '_round_trip', wraps=engine._round_trip) as ipc:
            first = json.load(self.request(chat()))
            data = self.request(chat(stream=True, stream_options={'include_usage': True})).read()
        # Once per request, after its last draw.
        self.assertEqual(b''.join(c.args[0][:1] for c in ipc.call_args_list), b'PSSSSSSL' * 2)
        last = [json.loads(line[6:]) for line in data.splitlines() if line.startswith(b'data: {')][-1]
        metrics = json.load(self.request(path='/metrics'))
        for counts in (first['timings'], last['timings'], metrics['requests'][0]):
            self.assertEqual((counts['renew_n'], counts['renew_prompt_n']), (3, 4))
        self.assertEqual(metrics['engine']['renew_recipe'], RENEW)
        self.assertEqual((metrics['totals']['renew_n'], metrics['totals']['renew_prompt_n']), (6, 8))

    def test_only_renew_asks_for_exposure(self):
        for profile in ('off', 't1', 't2', 't2-think'):
            engine = self.start(profile)
            with patch.object(engine, '_round_trip', wraps=engine._round_trip) as ipc:
                timings = json.load(self.request(chat()))['timings']
            self.assertNotIn(b'L\n', [c.args[0] for c in ipc.call_args_list])
            metrics = json.load(self.request(path='/metrics'))
            for counts in (timings, metrics['engine'], metrics['totals'], metrics['requests'][0]):
                self.assertFalse([key for key in counts if key.startswith('renew')])

    def test_bad_exposure_fails_closed(self):
        # The reply has six rows, hence at most twelve reads.
        for reply in ('ERR invalid command or context\n', 'RENEW 4\n', 'RENEW 4 -1\n', 'RENEW 4 13\n', 'RENEW 99999 3\n'):
            with self.subTest(reply=reply):
                engine = self.start('t2-renew')
                original = engine._round_trip
                with patch.object(engine, '_round_trip', side_effect=lambda c, t: reply if c == b'L\n' else original(c, t)):
                    self.assertEqual(self.request(chat()).status, 502)
                self.assertNotEqual(engine.proc.wait(timeout=2), 0)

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
