"""CPU-only decode plan contracts; no native engine or listening socket."""

import json
import os
import unittest
from unittest.mock import mock_open, patch

from serve.nemo import __main__ as service
from serve.nemo.engine import Engine, EngineError, H5_SHA256, STEERING_SHA256


class DecodePlanTests(unittest.TestCase):
    def config(self, **fields):
        cfg = dict(arch='nemo', exe='/qualified-strata', model_name='mistral-5-nano',
                   model='/model', context=500000, bind='0.0.0.0', port=8080)
        with patch('builtins.open', mock_open(read_data=json.dumps(cfg | fields))):
            return service.production_config('fixture.json')

    def test_strict_plan(self):
        self.assertEqual(self.config(), self.config(decode_plan='stock'))
        with patch.object(service, 'verify_file') as check:
            for opts in ({}, {'ram_cache_mib': 32768}, {'profile':'off'}, {'profile':'off', 'ram_cache_mib':49152}):
                with self.assertRaises(ValueError):
                    self.config(**opts, decode_plan='mi50')
            args = self.config(profile='off', ram_cache_mib=32768, decode_plan='mi50')
            check.assert_called_once_with('/model', H5_SHA256)
            self.assertEqual(args.decode_plan, 'mi50')
        for value in (None, False, 1, [], {}, '', 'Mi50', 'mi50 ', 'auto'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.config(decode_plan=value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                Engine('engine', '/model', 512, decode_plan=value)
        with patch.object(service, 'verify_inputs') as verify:
            args = self.config(profile='t2', steering='/vector', decode_plan='mi50', ram_cache_mib=32768)
            verify.assert_called_once_with('/model', '/vector')
            self.assertEqual((args.profile, args.decode_plan), ('t2', 'mi50'))
        with self.assertRaises(ValueError):
            self.config(profile='t1', decode_plan='mi50')

    def test_explicit_only(self):
        for value in ('stock', 'mi50', ''):
            with self.assertRaises(ValueError):
                service.production_policy({'NEMO_DECODE_PLAN': value})
        cli = ['--model', '/model', '--engine', 'engine', '--decode-plan']
        with patch.dict(os.environ, {}, clear=True), patch('sys.stderr'), patch.object(service, 'verify_file'):
            for plan in ('stock', 'mi50'):
                self.assertEqual(service.parse_args(cli + [plan])[0].decode_plan, plan)
            with self.assertRaises(SystemExit):
                service.parse_args(cli + ['auto'])
            with patch.object(service, 'production_config') as load:
                with self.assertRaises(SystemExit):
                    service.parse_args(['--config', 'fixture.json', '--decode-plan', 'stock'])
                load.assert_not_called()

    def start(self, reply, **options):
        with patch.dict(os.environ, {'NEMO_DECODE_PLAN': 'ambient'}, clear=True), \
                patch('subprocess.Popen') as spawn, patch('os.set_blocking'), \
                patch.object(Engine, '_round_trip', return_value=reply):
            engine = Engine('engine', '/model', 512, **options)
            self.addCleanup(engine.close)
            return engine, spawn.call_args.kwargs['env']

    def test_identity_and_child_environment(self):
        for profile in ('off', 't1', 't2', 't2-think'):
            options = {} if profile == 'off' else dict(profile=profile, steering='/vector')
            ready = 'READY' if profile == 'off' else f'READY {profile}'
            expected = dict(profile=profile)
            if profile != 'off':
                expected.update(model_sha256=H5_SHA256, steering_sha256=STEERING_SHA256)
            stock, env = self.start(ready + '\n', **options)
            self.assertNotIn('NEMO_DECODE_PLAN', env)
            self.assertEqual(stock.identity, expected)
            fast, env = self.start(ready + ' mi50 h5mx1\n', decode_plan='mi50', **options)
            self.assertEqual(env['NEMO_DECODE_PLAN'], 'mi50')
            self.assertEqual(env.get('NEMO_PROFILE', 'off'), profile)
            self.assertEqual(fast.identity, expected | {'decode_plan': 'mi50', 'weight_layout': 'h5mx1', 'model_sha256': H5_SHA256})
            with patch('http.server.ThreadingHTTPServer.__init__', return_value=None):
                server = service.StrataServer(('', 0), fast, None, 'fixture')
            self.assertEqual(server.health()['decode_plan'], 'mi50')
            self.assertEqual(server.health()['weight_layout'], 'h5mx1')
            self.assertEqual(server.metrics()['engine']['decode_plan'], 'mi50')

    def test_exposure_opt_in(self):
        active = dict(profile='t1', steering='/vector', decode_plan='mi50')
        _, env = self.start('READY t1 mi50 h5mx1\n', **active)
        self.assertNotIn('NEMO_EXPOSURE', env)
        _, env = self.start('READY t1 mi50 h5mx1 exposure\n', exposure=True, **active)
        self.assertEqual(env['NEMO_EXPOSURE'], '1')
        # An older engine ignores the variable; refuse it before serving.
        with self.assertRaises(EngineError):
            self.start('READY t1 mi50 h5mx1\n', exposure=True, **active)
        with self.assertRaises(ValueError):
            self.start('READY exposure\n', exposure=True)
        fields = dict(active, ram_cache_mib=32768)
        with patch.object(service, 'verify_inputs'):
            self.assertTrue(self.config(**fields, exposure=True).exposure)
            self.assertEqual(self.config(**fields, exposure=False), self.config(**fields))
            for value in (1, 'true', None):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    self.config(**fields, exposure=value)
        with self.assertRaises(ValueError):
            self.config(exposure=True)
        with self.assertRaises(ValueError):
            service.production_policy({'NEMO_EXPOSURE': '1'})
        with patch.dict(os.environ, {}, clear=True), patch('sys.stderr'), self.assertRaises(SystemExit):
            service.parse_args(['--model', '/model', '--engine', 'engine', '--exposure'])

    def test_exact_handshake(self):
        for reply in ('READY mi50\n', 'READY mi50 h5mx2\n', 'READY\n', 'READY off mi50\n', 'READY MI50\n', 'READY mi50 \n'):
            with self.subTest(reply=reply), self.assertRaises(EngineError):
                self.start(reply, decode_plan='mi50')
        with self.assertRaises(EngineError):
            self.start('READY mi50\n')
        for reply in ('READY t1\n', 'READY mi50\n', 'READY mi50 t1\n', 'READY t2 mi50\n'):
            with self.subTest(reply=reply), self.assertRaises(EngineError):
                self.start(reply, profile='t1', steering='/vector', decode_plan='mi50')
