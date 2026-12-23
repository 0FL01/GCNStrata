"""D12 production policy and sampler edges; synthetic files and pipe only."""

import hashlib
import json
import os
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
        for name, value in [('NEMO_PROFILE', 'off'), ('NEMO_STEER', str(self.vector)), ('NEMO_LOOP', 'replay'),
                            ('NEMO_LOOP_EXIT', 'live'), ('NEMO_LOOP_ADAPTER', str(self.vector)),
                            ('NEMO_LOOP_ADAPTER_SHA256', '0' * 64)]:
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
loop, spec = os.getenv('NEMO_LOOP'), os.getenv('NEMO_LOOP_EXIT')
print(('READY' if 'NEMO_PROFILE' not in os.environ else 'READY ' + os.environ['NEMO_PROFILE']) +
      (' loop-' + loop if loop else '') + ('=' + spec if spec else ''), flush=True)
for line in sys.stdin:
    cmd, *args = line.split()
    if cmd == 'Q': break
    if cmd == 'N': print('OK 0', flush=True)
    if cmd == 'P':
        pos = len(args)
        tokens = iter([34, 1097, 1098, 35, 1099, 2])
        print('OK 0', flush=True)
    if cmd == 'U': print('MEAN 123 64' + ' -1.23456789e-12' * 9216, flush=True)
    if cmd == 'Y': print('OK', pos, flush=True)
    if cmd == 'L': print('LOOP', loop, 9, 8, 7, 6, 5,
                         *(() if loop == 'firm' else (0, 40000, 90000, 20000, 1000000)),
                         *(range(1, 13) if spec else ()), flush=True)
    if cmd == 'S':
        pos += 1
        print('T', next(tokens), flush=True)
''' % (self.profile, self.steering))
        mock.chmod(0o700)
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

    def test_research_loop(self):
        spaces = set()
        for loop in (None, 'shadow', 'replay', 'reroute', 'fixed', 'memory', 'deep', 'steady', 'reread',
                     'circuit', 'ground', 'finish', 'outset', 'adrift', 'outset-returns', 'renew',
                     'retrace', 'broad', 'asked'):
            with patch.dict(os.environ, {'NEMO_LOOP': loop} if loop else {}):
                engine = self.start('t2')
            self.assertTrue(engine.bind_space(bytes(32)))
            spaces.add(engine._space)
            self.assertEqual(engine.identity.get('loop'), loop)
            with patch.object(engine, '_round_trip', wraps=engine._round_trip) as ipc:
                timings = json.load(self.request(chat()))['timings']
            commands = [c.args[0] for c in ipc.call_args_list]
            latest, = json.load(self.request(path='/metrics'))['requests']
            if loop:
                self.assertEqual((commands.count(b'L\n'), commands[-1]), (1, b'L\n'))
                self.assertEqual((timings['loop']['rows'], timings['loop']['switch_energy_ppm']), (9, 1000000))
                self.assertEqual(latest['loop'], timings['loop'])
            else:
                self.assertNotIn(b'L\n', commands)
                self.assertNotIn('loop', {**timings, **latest})
        self.assertEqual(len(spaces), 19)

    def test_thought_mean_pipe(self):
        engine = self.start('off')
        data = engine._round_trip(b'U 0 0\n', 5).split()
        self.assertEqual(len(data), 9219)
        self.assertTrue(engine.bind_space(bytes(32)))

    def test_research_steering(self):
        self.vector.write_bytes(bytes(9216 * 4))
        sha = hashlib.sha256(self.vector.read_bytes()).hexdigest()
        spaces = set()
        for env in ({}, dict(NEMO_STEER_SHA256=sha)):
            with patch.dict(os.environ, env):
                engine = self.start('t2')
            self.assertTrue(engine.bind_space(bytes(32)))
            spaces.add(engine._space)
            self.assertEqual(engine.identity['steering_sha256'], sha if env else STEERING_SHA256)
        self.assertEqual(len(spaces), 2)
        for profile, vector, value in (('off', None, sha), ('t2', str(self.vector), ''), ('t2', str(self.vector), sha.upper()),
                                       ('t2', str(self.vector), '0' * 64)):
            with patch.dict(os.environ, NEMO_STEER_SHA256=value), self.assertRaises(ValueError):
                Engine('/nonexistent', self.model, 512, profile=profile, steering=vector)
        args = ['--engine', '/native', '--model', str(self.model), '--profile', 't2', '--steering', str(self.vector)]
        with patch.object(service, 'H5_SHA256', hashlib.sha256(self.model.read_bytes()).hexdigest()), patch('sys.stderr'):
            for value, accepted in ((sha, True), ('0' * 64, False)):
                with patch.dict(os.environ, {'NEMO_STEER_SHA256': value}, clear=True):
                    if accepted:
                        self.assertEqual(service.parse_args(args)[0].steering, str(self.vector))
                    else:
                        with self.assertRaises(SystemExit):
                            service.parse_args(args)
            # Production keeps the shipped pin, and rejects the declaration itself.
            for fields in (self.active, {}):
                with self.assertRaises(SystemExit):
                    self.parse(fields, NEMO_STEER_SHA256=sha)

    def test_research_ready(self):
        spaces = set()
        for loop in ('ready', 'ready-shadow'):
            with patch.dict(os.environ, {'NEMO_LOOP': loop}):
                engine = self.start('t2')
            self.assertTrue(engine.bind_space(bytes(32)))
            spaces.add(engine._space)
            self.assertEqual(engine.identity['loop'], loop)
            loop = json.load(self.request(chat()))['timings']['loop']
            self.assertEqual((len(loop), loop['think_draws'], loop['proposals'], loop['second_pass_us']), (10, 9, 8, 1000000))
            self.assertNotIn('rows', loop)
        self.assertEqual(len(spaces), 2)

    def test_research_firm(self):
        spaces = set()
        for env in ({}, dict(NEMO_LOOP='firm')):
            with patch.dict(os.environ, env):
                engine = self.start('t2')
            self.assertTrue(engine.bind_space(bytes(32)))
            spaces.add(engine._space)
        self.assertEqual(len(spaces), 2)
        self.assertEqual(engine.identity['loop'], 'firm')
        self.assertEqual(json.load(self.request(chat()))['timings']['loop'], dict(
            action_draws=9, second_draws=8, changed=7, changed_through_args=6, second_draw_us=5))

    def test_research_exit(self):
        spaces = set()
        for spec in ('zero', 'live', 'witness', '0,1,0,0,0,0,0,1', '1,-1,0,0,0,0,0,2.5e-1'):
            with patch.dict(os.environ, NEMO_LOOP='exit', NEMO_LOOP_EXIT=spec):
                engine = self.start('t2')
            self.assertTrue(engine.bind_space(bytes(32)))
            spaces.add(engine._space)
            self.assertEqual((engine.identity['loop'], engine.identity['loop_exit']), ('exit', spec))
            loop = json.load(self.request(chat()))['timings']['loop']
            self.assertEqual((len(loop), loop['rows'], loop['familiar_p10_ppm'], loop['route_gain_ppm']), (22, 9, 1, 9))
        self.assertEqual(len(spaces), 5)
        # Parameters without the mode, the mode without parameters, and malformed
        # ones never reach the binary.
        steering = str(self.vector)
        bad = [dict(NEMO_LOOP='exit'), dict(NEMO_LOOP_EXIT='zero'), dict(NEMO_LOOP='fixed', NEMO_LOOP_EXIT='zero')]
        bad += [dict(NEMO_LOOP='exit', NEMO_LOOP_EXIT=x) for x in
                ('', 'Live', 'zero ', 'live\n', 'witness,1', '1', '0,0,0,0,0,0,0', '0,0,0,0,0,0,0,0,0', '0,' * 7 + '0' * 80)]
        for env in bad:
            with self.subTest(env=env), patch.dict(os.environ, env), self.assertRaises(ValueError):
                Engine('/nonexistent', self.model, 512, profile='t2', steering=steering)

    def test_research_adapter(self):
        spaces, files = set(), []
        for byte in (0, 1):
            path = self.model.with_suffix(f'.adapter{byte}')
            path.write_bytes(bytes([byte]) * 73732)
            files.append((str(path), hashlib.sha256(path.read_bytes()).hexdigest()))
        for path, sha in files:
            with patch.dict(os.environ, NEMO_LOOP='hindsight', NEMO_LOOP_ADAPTER=path, NEMO_LOOP_ADAPTER_SHA256=sha):
                engine = self.start('t2')
            self.assertTrue(engine.bind_space(bytes(32)))
            spaces.add(engine._space)
            self.assertEqual((engine.identity['loop'], engine.identity['loop_adapter_sha256']), ('hindsight', sha))
            self.assertEqual(json.load(self.request(chat()))['timings']['loop']['rows'], 9)
        self.assertEqual(len(spaces), 2)
        path, sha = files[0]
        full = dict(NEMO_LOOP='hindsight', NEMO_LOOP_ADAPTER=path, NEMO_LOOP_ADAPTER_SHA256=sha)
        bad = [{k: v for k, v in full.items() if k != name} for name in full]
        bad += [dict(full, NEMO_LOOP='broad'), dict(full, NEMO_LOOP_ADAPTER_SHA256=files[1][1]),
                dict(full, NEMO_LOOP_ADAPTER_SHA256=sha.upper()), dict(NEMO_LOOP='hindsight')]
        short = self.model.with_suffix('.short')
        short.write_bytes(bytes(73728))
        bad.append(dict(full, NEMO_LOOP_ADAPTER=str(short),
                        NEMO_LOOP_ADAPTER_SHA256=hashlib.sha256(short.read_bytes()).hexdigest()))
        for env in bad:
            with self.subTest(env=env), patch.dict(os.environ, env), self.assertRaises(ValueError):
                Engine('/nonexistent', self.model, 512, profile='t2', steering=str(self.vector))

    def test_research_loop_fails_closed(self):
        from serve.nemo.chat import EngineError
        mock = self.model.with_suffix('.py')
        mock.write_text('#!/usr/bin/env python3\nprint("READY t2",flush=True)\ninput()\n')
        mock.chmod(0o700)
        steering = str(self.vector)
        with patch.dict(os.environ, NEMO_LOOP='replay'):
            with self.assertRaises(EngineError):  # a binary that ignores the option
                Engine(mock, self.model, 512, profile='t2', steering=steering)
            for profile, vector in (('off', None), ('t1', steering), ('t2-think', steering)):
                with self.assertRaises(ValueError):
                    Engine(mock, self.model, 512, profile=profile, steering=vector)
        with patch.dict(os.environ, NEMO_LOOP=''), self.assertRaises(ValueError):
            Engine(mock, self.model, 512, profile='t2', steering=steering)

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
