"""t2-credit service contract; synthetic policy, mock engine, no weights."""

import hashlib
import json
import os
import struct
from unittest.mock import patch

from serve.nemo import __main__ as service
from serve.nemo.engine import Engine, EngineError, H5_SHA256, STEERING_SHA256, verify_credit
from tests.test_nemo_serve import HttpFixture, chat


def policy(magic=b'D13OPT02', strength=0.5, zero=0, salt=bytes(range(16)), offset=0.25, limit=1.5, direction=None):
    if direction is None:
        direction = [1.0] + [0.0] * 3071
    return struct.pack('<8sfI16s2d3072f', magic, strength, zero, salt, offset, limit, *direction)


# Hashes the file itself, as the native loader does.
MOCK = '''#!/usr/bin/env python3
import hashlib, os, sys
assert os.environ['NEMO_PROFILE'] == 't2-credit' and os.environ['NEMO_DECODE_PLAN'] == 'mi50'
sha = hashlib.sha256(open(os.environ['NEMO_CREDIT'], 'rb').read()).hexdigest()
assert sha == os.environ['NEMO_CREDIT_SHA256']
print('READY t2-credit', sha, 'STEERING_PIN', 'mi50 h5mx1', flush=True)
made = [5, 3, 1, 900]
for line in sys.stdin:
    cmd, *args = line.split()
    if cmd == 'Q': break
    if cmd == 'N': print('OK 0', flush=True)
    if cmd == 'OA': print('OA', *made, flush=True)
    if cmd == 'P':
        tokens = iter([34, 1097, 1098, 35, 1099, 2])
        print('OK 0', flush=True)
    if cmd == 'S':
        token = next(tokens)
        print('T', token, flush=True)
        if token == 1098: made = [made[0] + 1, made[1] + 1, made[2], made[3] + 7]
'''


class CreditTests(HttpFixture):
    def setUp(self):
        super().setUp()
        self.vector = self.model.with_suffix('.steer')
        self.vector.write_bytes(b'fixture steering')
        self.policy = self.model.with_suffix('.d13opt')
        self.pin = self.write(policy())
        self.path = self.model.with_suffix('.json')
        self.cfg = dict(arch='nemo', exe='/qualified-strata', model_name='mistral-5-nano',
                        model=str(self.model), context=500000, bind='0.0.0.0', port=8080)
        self.active = dict(profile='t2-credit', decode_plan='mi50', ram_cache_mib=32768,
                           steering=str(self.vector), credit=str(self.policy), credit_sha256=self.pin)

    def write(self, raw):
        self.policy.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def parse(self, fields, **env):
        self.path.write_text(json.dumps(self.cfg | fields))
        with patch.dict(os.environ, {'STRATA_API_KEY': 'fixture', **env}, clear=True), patch('sys.stderr'), \
                patch.object(service, 'verify_inputs') as inputs, patch.object(service, 'verify_file'):
            args = service.parse_args(['--config', str(self.path)])[0]
            return args, inputs

    def options(self):
        return dict(profile='t2-credit', steering=str(self.vector), decode_plan='mi50',
                    credit=str(self.policy), credit_sha256=self.pin)

    def start_engine(self):
        mock = self.model.with_suffix('.py')
        mock.write_text(MOCK.replace('STEERING_PIN', STEERING_SHA256))
        mock.chmod(0o700)
        engine = Engine(mock, self.model, 512, **self.options())
        self.addCleanup(engine.close)
        return engine

    def test_config(self):
        args, inputs = self.parse(self.active)
        inputs.assert_called_once_with(str(self.model), str(self.vector))
        self.assertEqual((args.profile, args.credit, args.credit_sha256, args.decode_plan, args.ram_cache_mib),
                         ('t2-credit', str(self.policy), self.pin, 'mi50', 32768))
        self.assertEqual(self.parse(self.active | {'vision': '/models/v.safetensors'})[0].vision, '/models/v.safetensors')
        off = dict(profile='off', decode_plan='mi50', ram_cache_mib=32768)
        self.assertFalse(hasattr(self.parse(off)[0], 'credit'))
        bad = [{k: v for k, v in self.active.items() if k != name} for name in self.active if name != 'profile']
        bad += [self.active | change for change in (
            {'decode_plan': 'stock'}, {'ram_cache_mib': 49152}, {'credit': 'relative'}, {'credit': None},
            {'credit': '/missing/policy'}, {'credit_sha256': '0' * 64}, {'credit_sha256': self.pin.upper()},
            {'credit_sha256': None}, {'credit_sha256': [self.pin]}, {'profile': 't2'}, {'profile': 't2-think'})]
        bad += [off | {'credit': str(self.policy)}, off | {'credit_sha256': self.pin}]
        for fields in bad:
            with self.subTest(fields=fields), self.assertRaises(SystemExit):
                self.parse(fields)
        for name, value in (('NEMO_CREDIT', str(self.policy)), ('NEMO_CREDIT_SHA256', self.pin)):
            for fields in (self.active, off):
                with self.assertRaises(SystemExit):
                    self.parse(fields, **{name: value})
        self.write(policy(salt=bytes(16)))
        with self.assertRaises(SystemExit):
            self.parse(self.active)

    def test_policy_bytes(self):
        good, inf, nan = policy(), float('inf'), float('nan')
        self.assertEqual(len(good), 12336)
        verify_credit(self.policy, self.write(good))
        for raw in [b'', good[:-1], good + b'\0', policy(b'D13OPT01'), policy(zero=1),
                    *(policy(strength=v) for v in (0.0, 0.25, 1.0, nan)),
                    *(policy(offset=v) for v in (inf, nan)),
                    *(policy(limit=v) for v in (0.0, -1.0, 32.5, inf, nan)),
                    policy(direction=[0.0] * 3072), policy(direction=[1.0] * 3071 + [nan])]:
            pin = self.write(raw)
            with self.subTest(pin=pin), self.assertRaises(ValueError):
                verify_credit(self.policy, pin)

    def test_engine_arguments(self):
        options = self.options()
        with patch('subprocess.Popen') as spawn:
            for change in ({'decode_plan': 'stock'}, {'credit': None}, {'credit_sha256': None},
                           {'credit_sha256': '0' * 64}, {'steering': None}, {'profile': 't2'},
                           {'profile': 'off', 'steering': None}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    Engine('engine', '/model', 512, **(options | change))
            spawn.assert_not_called()

    def start(self, reply, **options):
        ambient = {'NEMO_CREDIT': '/ambient', 'NEMO_CREDIT_SHA256': 'ambient'}
        with patch.dict(os.environ, ambient, clear=True), patch('subprocess.Popen') as spawn, \
                patch('os.set_blocking'), patch.object(Engine, '_round_trip', return_value=reply):
            engine = Engine('engine', '/model', 512, **options)
            self.addCleanup(engine.close)
            return engine, spawn.call_args.kwargs['env']

    def test_handshake_and_child_environment(self):
        _, env = self.start('READY mi50 h5mx1\n', decode_plan='mi50')
        self.assertFalse({'NEMO_CREDIT', 'NEMO_CREDIT_SHA256'} & env.keys())
        engine, env = self.start(f'READY t2-credit {self.pin} {STEERING_SHA256} mi50 h5mx1\n', **self.options())
        self.assertEqual((env['NEMO_PROFILE'], env['NEMO_CREDIT'], env['NEMO_CREDIT_SHA256']),
                         ('t2-credit', str(self.policy), self.pin))
        self.assertEqual(engine.identity, dict(
            profile='t2-credit', model_sha256=H5_SHA256, steering_sha256=STEERING_SHA256,
            decode_plan='mi50', weight_layout='h5mx1', credit_sha256=self.pin))
        with patch('http.server.ThreadingHTTPServer.__init__', return_value=None):
            server = service.StrataServer(('', 0), engine, None, 'fixture')
        self.assertEqual(server.health()['credit_sha256'], self.pin)
        for reply in ('READY t2-credit mi50 h5mx1\n', f'READY t2-credit {self.pin} mi50 h5mx1\n',
                      f'READY t2-credit {self.pin} {"0" * 64} mi50 h5mx1\n',
                      f'READY t2-credit {"0" * 64} {STEERING_SHA256} mi50 h5mx1\n',
                      f'READY t2 {self.pin} mi50 h5mx1\n', f'READY t2-credit {self.pin}\n'):
            with self.subTest(reply=reply), self.assertRaises(EngineError):
                self.start(reply, **self.options())

    def test_namespace(self):
        spaces = set()
        for salt in (bytes(16), bytes(range(16))):
            self.pin = self.write(policy(salt=salt))
            engine = self.start_engine()
            self.assertTrue(engine.bind_space(bytes(32)))
            domain = f'nemo:t2-credit:{H5_SHA256}:{STEERING_SHA256}:{self.pin}'.encode()
            self.assertEqual(engine._space, hashlib.sha256(domain + bytes(32)).digest())
            spaces.add(engine._space)
        self.assertEqual(len(spaces), 2)

    def test_decisions_in_metrics(self):
        self.start_server()
        engine = self.server.engine
        self.assertEqual(json.load(self.request(path='/metrics'))['totals'],
                         {'requests': 0, 'credit': dict(choices=0, positive=0, flipped=0, late=0)})
        with patch.object(engine, '_round_trip', wraps=engine._round_trip) as ipc:
            body = json.load(self.request(chat()))
        self.assertEqual(b''.join(c.args[0][:1] for c in ipc.call_args_list), b'POSSSSSSO')
        # Deltas for this request, although the engine had decided before it.
        expected = dict(credit_choices=1, credit_positive=1, credit_flipped=0, credit_late=7)
        self.assertEqual({k: body['timings'][k] for k in expected}, expected)
        metrics = json.load(self.request(path='/metrics'))
        self.assertEqual({k: metrics['requests'][0][k] for k in expected}, expected)
        self.assertEqual(metrics['totals'], {'requests': 1, 'credit': dict(choices=6, positive=4, flipped=1, late=907)})
        self.assertEqual(metrics['engine']['credit_sha256'], self.pin)

    def test_malformed_counters_close_the_engine(self):
        for reply in ('ERR invalid command or context\n', 'OA 6 3 1\n', 'OA 6 3 1 x\n', 'OA 6 7 1 900\n',
                      'OA 6 3 7 900\n', 'OA 901 3 1 900\n', 'OA 4 3 1 900\n'):
            engine = self.start_engine()
            self.assertEqual(engine.read_credit(), dict(choices=5, positive=3, flipped=1, late=900))
            with self.subTest(reply=reply), patch.object(engine, '_round_trip', return_value=reply), \
                    self.assertRaises(EngineError):
                engine.read_credit()
            self.assertNotEqual(engine.proc.wait(timeout=2), 0)

    def test_standalone(self):
        args = ['--engine', '/native', '--model', str(self.model), '--steering', str(self.vector)]
        credit = ['--credit', str(self.policy), '--credit-sha256', self.pin]
        plan = ['--decode-plan', 'mi50']
        with patch.dict(os.environ, {}, clear=True), patch('sys.stderr'), patch.object(service, 'verify_inputs'):
            parsed, _ = service.parse_args([*args, '--profile', 't2-credit', *plan, *credit])
            self.assertEqual((parsed.credit, parsed.credit_sha256), (str(self.policy), self.pin))
            for extra in (['--profile', 't2-credit', *credit], ['--profile', 't2-credit', *plan],
                          ['--profile', 't2-credit', *plan, *credit[:2]], ['--profile', 't2', *plan, *credit],
                          ['--profile', 't2-credit', *plan, *credit[:3], '0' * 64]):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    service.parse_args(args + extra)
