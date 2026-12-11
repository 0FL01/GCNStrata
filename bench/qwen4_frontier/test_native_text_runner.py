"""Actual maintained harness/HTTP interfaces, with all execution blocked."""
import contextlib
import copy
import io
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import qualify_native_text as R
import native_text_policy as P
from test_agentops_http_candidate import Fixtures

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools/agentops'))
import harness as H


class Runner(unittest.TestCase):
    def test_real_official_argument_parser_all_three_segments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity = {'source_commit': 'a'*40, 'elf_sha256': 'b'*64, 'config_sha256': 'c'*64}
            R.C.write(root/'identity.json', identity)
            plan = {'out': directory, 'http_recipe': {'port': 18122}, 'harness': {
                'image_sha256': 'sha256:'+'d'*64, 'qualification': {'path': str(root/'qualification.json')},
                'model': 'qwen4'}}
            for stage in R.STAGES:
                seen = []
                def admitted(args):
                    self.assertEqual(H.identity_file(args.identity), identity)
                    self.assertEqual(args.base_url, 'http://127.0.0.1:18122/v1')
                    self.assertEqual(args.out, root/stage)
                    if stage.startswith('live'):
                        self.assertEqual(args.tasks, ','.join(P.TASKS))
                        self.assertEqual({k: getattr(args, k) for k in R.LIMITS}, R.LIMITS)
                        self.assertEqual((args.seed, args.reasoning_effort), (1234, 'low'))
                    else:
                        self.assertEqual(args.record, root/'own-package.private.json')
                        self.assertEqual(args.input_witness, root/'own-input-witness.private.json')
                    seen.append(args.mode)
                    return {'kind': 'cpu-dispatch-only', 'status': 'PASS'}
                with self.subTest(stage=stage), patch.object(sys, 'argv', R.client_argv(plan, stage)), \
                        patch.object(H, 'live', admitted), patch.object(H, 'replay', admitted), \
                        patch('subprocess.Popen', side_effect=AssertionError('Execution forbidden')), \
                        patch('socket.socket', side_effect=AssertionError('Network forbidden')), \
                        patch.object(H.signal, 'signal'), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(H.main(), 0)
                    self.assertEqual(len(seen), 1)

    def test_real_observation_schema_and_stable_warm_prefix_join(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); rows = []; requests = []; witnesses = []; prefixes = []
            for index, (fresh, reused) in enumerate(((42000, 0), (12, 42000)), 1):
                request = 'a'*63+str(index)
                response = {'usage': {'prompt_tokens': fresh+reused, 'completion_tokens': 8,
                                     'prompt_tokens_details': {'cached_tokens': reused}},
                            'timings': {'prompt_ms': 1.0, 'predicted_ms': 2.0, 'prompt_n': fresh,
                                        'cache_n': reused, 'predicted_n': 8}, 'ttft_s': .01, 'http_s': .02}
                before = {'totals': {'requests': index-1}, 'engine': {}}
                after = {'totals': {'requests': index}, 'engine': {}, 'requests': [{
                    'prompt_read': fresh, 'reused': reused, 'engine_generated': 8, 'output_tokens': 8}]}
                row = H.observe_turn(response, before, after)
                row.update(request_sha256=request)
                rows.append(row); requests.append({'request_sha256': request, 'task_id': 'stream-usage', 'index': index})
                witnesses.append({'request_sha256': request, 'token_count': fresh+reused})
                prefixes.append({'request_sha256': request, 'stable_turn_prefix': reused})
                path = root/'private/stream-usage'/('turn-%02d' % index)/'response.json'
                path.parent.mkdir(parents=True); R.C.write(path, response)
            package = {'rows': requests}; witness = {'rows': witnesses, 'warm_prefixes': prefixes}
            run = {'results': [{'turns': rows}]}
            joined = R.accounting(run, package, root, witness)
            self.assertEqual(P.warm_counts(joined)['warm_requests'], 1)
            bad = copy.deepcopy(witness); bad['warm_prefixes'][1]['stable_turn_prefix'] += 1
            with self.assertRaises(RuntimeError): R.accounting(run, package, root, bad)
            path = root/'private/stream-usage/turn-02/response.json'
            value = R.C.load(path); del value['usage']['prompt_tokens_details']; R.C.write(path, value)
            with self.assertRaises(RuntimeError): P.warm_counts(R.accounting(run, package, root, witness))

    def test_warm_compose_retains_existing_exact_drafter_mount(self):
        root = Path('/private/new-packet'); manifest = Fixtures.manifest(root)
        artifact = {'path': '/models/dflash.gguf', 'sha256': 'a'*64}
        recipe = manifest['recipe']
        recipe['candidate'] = {'warm_text': {'declared': True}, 'speculative_policy': {'declared': True}}
        recipe['external_pins'] = [{'path': '/installed/dflash.gguf', 'sha256': 'a'*64}]
        original = Fixtures.compose().replace('    healthcheck:',
            '      - /installed/dflash.gguf:/models/dflash.gguf:ro\n    healthcheck:')
        with patch.object(R.C.spec_policy, 'artifact_closure', return_value=[artifact]):
            text = R.C.compose_text(original, root, recipe, manifest['packet_id'])
        self.assertEqual(text.count('target: /models/dflash.gguf'), 1)
        self.assertIn('127.0.0.1:18080:18080', text)

    def test_actual_warm_port_bindings_are_narrow(self):
        recipe={'port':18122}
        bindings={'18080/tcp':[{'HostIp':'127.0.0.1','HostPort':'18122'}]}
        state={'HostConfig':{'PortBindings':bindings},'NetworkSettings':{'Ports':dict(bindings,**{'8080/tcp':None})}}
        R.C.warm_port_bindings(state,recipe)
        for mutation in ('host','target','extra','resolved'):
            bad=copy.deepcopy(state)
            if mutation=='host':bad['HostConfig']['PortBindings']['18080/tcp'][0]['HostIp']='0.0.0.0'
            if mutation=='target':bad['HostConfig']['PortBindings']['8080/tcp']=bad['HostConfig']['PortBindings'].pop('18080/tcp')
            if mutation=='extra':bad['HostConfig']['PortBindings']['9000/tcp']=[]
            if mutation=='resolved':bad['NetworkSettings']['Ports']['18080/tcp']=None
            with self.subTest(mutation=mutation),self.assertRaises(RuntimeError):R.C.warm_port_bindings(bad,recipe)

    def test_raw_tcp_chunking_and_request_half_close_preserve_response(self):
        request=bytes(range(256))*8192
        response=b'data: {"delta":"arbitrary SSE chunks"}\n\n'+bytes(range(255,-1,-1))*8192
        received=[];errors=[]
        with socket.socket() as upstream, socket.socket() as reservation:
            upstream.bind(('127.0.0.1',0));upstream.listen(1);upstream.settimeout(10)
            target=upstream.getsockname()[1]
            reservation.bind(('127.0.0.1',0));port=reservation.getsockname()[1];reservation.close()
            def target_server():
                try:
                    stream,_=upstream.accept()
                    with stream:
                        stream.settimeout(10);pieces=[]
                        while True:
                            block=stream.recv(8176)
                            if not block:break
                            pieces.append(block)
                        received.append(b''.join(pieces))
                        for offset in range(0,len(response),12345):stream.sendall(response[offset:offset+12345])
                        stream.shutdown(socket.SHUT_WR)
                except BaseException as error:errors.append(error)
            thread=threading.Thread(target=target_server,daemon=True);thread.start()
            child=subprocess.Popen([sys.executable,'-B','-c',R.C.WARM_RELAY_SOURCE,str(port),str(target)],
                                   stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            try:
                until=time.monotonic()+5
                while True:
                    try:client=socket.create_connection(('127.0.0.1',port),timeout=.2);break
                    except OSError:
                        self.assertIsNone(child.poll());self.assertLess(time.monotonic(),until);time.sleep(.02)
                with client:
                    client.settimeout(10)
                    for offset in range(0,len(request),10003):client.sendall(request[offset:offset+10003])
                    client.shutdown(socket.SHUT_WR);pieces=[]
                    while True:
                        block=client.recv(8011)
                        if not block:break
                        pieces.append(block)
                thread.join(5)
                self.assertFalse(thread.is_alive());self.assertFalse(errors)
                self.assertEqual(received,[request]);self.assertEqual(b''.join(pieces),response)
            finally:
                child.terminate();child.wait(timeout=5)
                self.assertEqual(child.stderr.read(),b'');child.stderr.close()


if __name__ == '__main__':
    unittest.main()
