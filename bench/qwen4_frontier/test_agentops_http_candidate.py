#!/usr/bin/env python3
"""CPU-only candidate-window admission and owned-process failure tests."""
import contextlib
import copy
import fcntl
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import agentops_http_candidate as C
import agentops_http_container as P
import agentops_http_window as W


class Fixtures:
    @staticmethod
    def freeze_binds(root,manifest,document):
        text='services:\n  strata:\n    volumes:\n'
        text+=''.join(C.bind_text(v['source'],v['target']) for v in document['services']['strata']['volumes'])
        text+='    image: synthetic-never-executed\n'
        path=root/'candidate.compose.yaml';path.write_text(text)
        manifest['compose_sha256']=C.sha(path)

    @staticmethod
    def config():
        return {'exe':'/qualified-strata','log':'/dev/stderr','env':{'STRATA_KEEP':'1'},
                'tokenizer':'/models/tokenizer','model':'/models/model.gguf','max_context':350000,'kv':'int8'}

    @staticmethod
    def compose():
        return ('services:\n  strata:\n    image: original-image\n    container_name: selected-api\n'
                '    restart: unless-stopped\n    ports: ["0.0.0.0:8080:8080"]\n'
                '    command: ["python3", "-m", "serve.server", "--config", "/src/configs/selected.json"]\n'
                '    environment:\n      STRATA_API_KEY: ${LLAMA_API_KEY:?required}\n'
                '    volumes:\n      - /installed/src:/src\n      - /installed/model:/models:ro\n'
                '      - /installed/native:/qualified-strata:ro\n    healthcheck:\n      test: ["CMD", "true"]\n')

    @staticmethod
    def manifest(root):
        return {'schema':1,'kind':'agentops-owned-http-packet','packet_id':'f'*32,'recipe':{
            'port':18080,'production':{'container':'selected-api','binary':{'path':'/installed/native'},
                'image':'sha256:'+'a'*64,'config':{'container_path':'/src/configs/selected.json'}}}}

    @staticmethod
    def effective(root):
        labels={'qwen4.prefill.frontier':'owned','qwen4.agentops.packet':'f'*32}
        return {'services':{'strata':{'container_name':'owned-name','image':'sha256:'+'a'*64,
            'restart':'no','labels':labels,'ports':[{'host_ip':'127.0.0.1','published':'18080','target':8080}],
            'environment':{'STRATA_API_KEY':'synthetic-secret-canary'},'volumes':[
                {'type':'bind','source':str(root/'candidate.native'),'target':'/qualified-strata','read_only':True,'bind':{'create_host_path':False}},
                {'type':'bind','source':str(root/'candidate.json'),'target':'/qualification-config.json','read_only':True,'bind':{'create_host_path':False}}]}},
            'networks':{'default':{'labels':{'qwen4.agentops.packet':'f'*32}}}}


class Admission(unittest.TestCase):
    def test_config_keeps_model_policy_and_existing_controls(self):
        base=Fixtures.config();candidate=copy.deepcopy(base);candidate['env']['STRATA_TILE']='8'
        C.config_delta(base,candidate,{'STRATA_TILE':'8'})
        for key,value in [('model','/other'),('tokenizer','/other'),('max_context',32768),('kv','fp16'),('log','/tmp/log')]:
            bad=copy.deepcopy(candidate);bad[key]=value
            with self.subTest(key=key),self.assertRaises(RuntimeError):C.config_delta(base,bad,{'STRATA_TILE':'8'})
        for delta in ({'STRATA_KEEP':'2'},{'STRATA_TRACE':'1'},{'STRATA_API_KEY':'1'},{'LD_PRELOAD':'1'},
                      {'STRATA_TILE':'$(command)'},{'STRATA_TILE':8}):
            bad=copy.deepcopy(base);bad['env'].update(delta)
            with self.subTest(delta=list(delta)),self.assertRaises(RuntimeError):C.config_delta(base,bad,delta)

    def test_compose_preserves_auth_and_only_readonly_loopback(self):
        root=Path('/private/new-packet');manifest=Fixtures.manifest(root)
        result=C.compose_text(Fixtures.compose(),root,manifest['recipe'],manifest['packet_id'])
        self.assertIn('127.0.0.1:18080:8080',result);self.assertNotIn('0.0.0.0:',result)
        self.assertIn('STRATA_API_KEY: ${LLAMA_API_KEY:?required}',result)
        for source,target in [('/installed/src','/src'),('/installed/model','/models'),
                              ('/private/new-packet/candidate.native','/qualified-strata'),
                              ('/private/new-packet/candidate.json','/qualification-config.json')]:
            self.assertIn(C.bind_text(source,target),result)
        self.assertEqual(result.count('create_host_path: false'),4)
        self.assertEqual(result.count('qwen4.agentops.packet:'),2)
        for text in (Fixtures.compose().replace('volumes:\n','volumes:\n      - named-volume:/unsafe\n'),
                     Fixtures.compose().replace('0.0.0.0:8080','127.0.0.1:8080'),
                     Fixtures.compose()+'\nnetworks:\n  default:\n    external: true\n'):
            with self.subTest(text=text[-40:]),self.assertRaises(RuntimeError):
                C.compose_text(text,root,manifest['recipe'],manifest['packet_id'])

    def test_effective_compose_rejects_remote_port_write_and_extra_resources(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);manifest=Fixtures.manifest(root);good=Fixtures.effective(root)
            Fixtures.freeze_binds(root,manifest,good)
            C.effective_compose(good,'owned-name',manifest,root)
            mutations=[lambda d:d['services']['strata']['ports'][0].update(host_ip='0.0.0.0'),
                lambda d:d['services']['strata']['volumes'][0].update(read_only=False),
                lambda d:d['services']['strata']['volumes'][0]['bind'].update(create_host_path=True),
                lambda d:d['services'].update(foreign={}),lambda d:d['networks']['default'].update(external=True),
                lambda d:d['networks']['default']['labels'].clear(),lambda d:d.update(volumes={'host-data':{}}),
                lambda d:d['services']['strata']['environment'].clear(),lambda d:d['services']['strata'].update(restart='always'),
                lambda d:d['services']['strata']['volumes'].append(copy.deepcopy(d['services']['strata']['volumes'][0])),
                lambda d:d['services']['strata']['volumes'][0].update(source='/different/source'),
                lambda d:d['services']['strata']['volumes'].pop()]
            for index,mutation in enumerate(mutations):
                bad=copy.deepcopy(good);mutation(bad)
                with self.subTest(index=index),self.assertRaises(RuntimeError):C.effective_compose(bad,'owned-name',manifest,root)

    def test_normalized_false_requires_pinned_explicit_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);manifest=Fixtures.manifest(root);good=Fixtures.effective(root)
            Fixtures.freeze_binds(root,manifest,good)
            for volume in good['services']['strata']['volumes']:volume['bind']={}
            C.effective_compose(good,'owned-name',manifest,root)
            path=root/'candidate.compose.yaml';original=path.read_text()
            for changed in (original.replace('create_host_path: false','create_host_path: true',1),
                            original.replace('          create_host_path: false\n','',1),
                            original.replace('read_only: true','read_only: false',1),
                            original+'    volumes:\n'):
                path.write_text(changed);manifest['compose_sha256']=C.sha(path)
                with self.subTest(changed=changed[-50:]),self.assertRaises(RuntimeError):
                    C.effective_compose(good,'owned-name',manifest,root)
            path.write_text(original);manifest['compose_sha256']='0'*64
            with self.assertRaises(RuntimeError):C.effective_compose(good,'owned-name',manifest,root)

    def test_normalized_bind_boolean_and_options_are_strict(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);manifest=Fixtures.manifest(root);good=Fixtures.effective(root)
            Fixtures.freeze_binds(root,manifest,good)
            for value in (True,None,0,'false'):
                bad=copy.deepcopy(good);bad['services']['strata']['volumes'][0]['bind']['create_host_path']=value
                with self.subTest(value=value),self.assertRaises(RuntimeError):
                    C.effective_compose(bad,'owned-name',manifest,root)
            for options in (None,[],{'create_host_path':False,'propagation':'rshared'}):
                bad=copy.deepcopy(good);bad['services']['strata']['volumes'][0]['bind']=options
                with self.subTest(options=options),self.assertRaises(RuntimeError):
                    C.effective_compose(bad,'owned-name',manifest,root)

    def test_owned_cleanup_refuses_foreign_or_replaced_resources(self):
        manifest=Fixtures.manifest(Path('/packet'));name='owned-name'
        state={'Id':'c'*64,'Name':'/'+name,'Config':{'Labels':{'qwen4.prefill.frontier':'owned','qwen4.agentops.packet':'f'*32}}}
        self.assertTrue(C.owned(state,name,'f'*32,'c'*64))
        for changed in ('wrong-id','wrong-packet'):
            bad=copy.deepcopy(state)
            if changed=='wrong-id':bad['Id']='b'*64
            else:bad['Config']['Labels']['qwen4.agentops.packet']='0'*32
            with self.subTest(changed=changed),patch.object(C,'inspect',return_value=bad),patch.object(C,'run') as called:
                with self.assertRaises(RuntimeError):C.cleanup(name,manifest,'c'*64,'d'*64)
                called.assert_not_called()
        network={'Id':'d'*64,'Name':name+'_default','Labels':{'com.docker.compose.project':name,
                 'com.docker.compose.network':'default','qwen4.agentops.packet':'f'*32},'Containers':{}}
        self.assertTrue(C.network_owned(network,name,'f'*32,'d'*64))
        for mutation in (lambda n:n['Labels'].clear(),lambda n:n.update(Containers={'foreign':{}}),lambda n:n.update(Id='0'*64)):
            bad=copy.deepcopy(network);mutation(bad)
            with patch.object(C,'inspect',side_effect=[None,None,bad]),patch.object(C,'run') as called:
                with self.assertRaises(RuntimeError):C.cleanup(name,manifest,'c'*64,'d'*64)
                called.assert_not_called()

    def test_cleanup_uses_exact_recorded_ids(self):
        manifest=Fixtures.manifest(Path('/packet'));name='owned-name'
        state={'Id':'c'*64,'Name':'/'+name,'Config':{'Labels':{'qwen4.prefill.frontier':'owned','qwen4.agentops.packet':'f'*32}}}
        network={'Id':'d'*64,'Name':name+'_default','Labels':{'com.docker.compose.project':name,
                 'com.docker.compose.network':'default','qwen4.agentops.packet':'f'*32},'Containers':{}}
        with (patch.object(C,'inspect',side_effect=[state,None,network,None]),patch.object(C,'run') as called,
              patch.object(Path,'iterdir',return_value=iter(()))):
            called.return_value=subprocess.CompletedProcess([],0,b'',b'')
            C.cleanup(name,manifest,'c'*64,'d'*64)
            self.assertEqual([call.args[0] for call in called.call_args_list],
                [['docker','rm','-f','c'*64],['docker','network','rm','d'*64]])

    def test_diagnostics_preserve_owned_exit_and_private_log_without_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);manifest=Fixtures.manifest(root);name='owned-name'
            state={'Id':'c'*64,'Name':'/'+name,'Config':{'Env':['SECRET=synthetic-private-value'],
                   'Labels':{'qwen4.prefill.frontier':'owned','qwen4.agentops.packet':'f'*32}},
                   'State':{'Status':'exited','Running':False,'ExitCode':1,'OOMKilled':False,'Error':''}}
            result=subprocess.CompletedProcess([],0,b'frontend start\n',b'native precise failure\n')
            with patch.object(C,'inspect',return_value=state),patch.object(C,'run',return_value=result) as called:
                receipt=C.retain_candidate_diagnostics(root,name,manifest,'c'*64)
            called.assert_called_once_with(['docker','logs','--timestamps','--tail','2000','c'*64],timeout=15)
            self.assertEqual(receipt['container_state']['ExitCode'],1)
            self.assertIn(b'native precise failure',(root/'candidate.container.private.log').read_bytes())
            self.assertEqual((root/'candidate.container.private.log').stat().st_mode&0o777,0o600)
            self.assertEqual((root/'candidate-diagnostics.private.json').stat().st_mode&0o777,0o600)
            self.assertNotIn(b'synthetic-private-value',(root/'candidate-diagnostics.private.json').read_bytes())

    def test_diagnostics_refuse_replaced_container_before_reading_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);manifest=Fixtures.manifest(root);name='owned-name'
            state={'Id':'b'*64,'Name':'/'+name,'Config':{'Labels':{
                   'qwen4.prefill.frontier':'owned','qwen4.agentops.packet':'f'*32}}}
            with patch.object(C,'inspect',return_value=state),patch.object(C,'run') as called:
                with self.assertRaises(RuntimeError):C.retain_candidate_diagnostics(root,name,manifest,'c'*64)
            called.assert_not_called();self.assertFalse(list(root.iterdir()))

    def test_unknown_docker_error_does_not_establish_absence(self):
        bad=subprocess.CompletedProcess([],1,b'[]\n',b'permission denied\n')
        with patch.object(C,'run',return_value=bad),self.assertRaises(RuntimeError):C.inspect('container','missing')
        absent=subprocess.CompletedProcess([],1,b'[]\n',b'Error: No such object: missing\n')
        with patch.object(C,'run',return_value=absent):self.assertIsNone(C.inspect('container','missing'))

    def test_inherited_lock_is_actually_exclusive_on_same_open_description(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'lock';path.write_text('')
            with path.open('r') as held,path.open('r') as unheld:
                with self.assertRaises(RuntimeError):C.lock_binding(held.fileno(),path)
                result=subprocess.run(['flock','-xn',str(held.fileno())],pass_fds=(held.fileno(),),capture_output=True)
                self.assertEqual(result.returncode,0)
                C.lock_binding(held.fileno(),path)
                with self.assertRaises(RuntimeError):C.lock_binding(unheld.fileno(),path)
                other=Path(directory)/'other';other.write_text('')
                with self.assertRaises(RuntimeError):C.lock_binding(held.fileno(),other)
                fcntl.flock(held.fileno(),fcntl.LOCK_UN)
                with self.assertRaises(RuntimeError):C.lock_binding(held.fileno(),path)

    def test_json_duplicate_nonfinite_and_unpinned_file_refused(self):
        for raw in (b'{"a":1,"a":2}',b'{"a":NaN}'):
            with self.subTest(raw=raw),self.assertRaises((ValueError,RuntimeError)):C.data(raw)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'file';path.write_bytes(b'original');binding={'path':str(path),'sha256':C.sha(path)}
            self.assertEqual(C.pin(binding),path);path.write_bytes(b'changed')
            with self.assertRaises(RuntimeError):C.pin(binding)

    def test_regular_source_and_exact_file_set_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'safe.py').write_bytes(b'x=1\n')
            expected={'safe.py':C.sha(root/'safe.py')};P.files_match(root,expected,['safe.py'])
            with self.assertRaises(RuntimeError):P.files_match(root,expected,['safe.py','extra.py'])
            (root/'link.py').symlink_to(root/'safe.py')
            with self.assertRaises(RuntimeError):P.read(root/'link.py')
            with self.assertRaises(RuntimeError):P.files_match(root,{'../safe.py':'0'*64},['../safe.py'])


class FrozenInputs(unittest.TestCase):
    def test_prepare_fresh_packet_and_all_copied_external_pins(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);prod=root/'production';prod.mkdir()
            def bind(name,contents):
                path=root/name;path.write_bytes(contents if isinstance(contents,bytes) else C.encoded(contents))
                return {'path':str(path),'sha256':C.sha(path)}
            selected=Fixtures.config();candidate=copy.deepcopy(selected);candidate['env']['STRATA_TILE']='8'
            native=bind('candidate-native',b'\x7fELFsynthetic-test-data-never-executed')
            production={'container':'selected-api','project_directory':str(prod),'credential_env_file':str(prod/'.env'),
                'source_commit':'a'*40,'image':'sha256:'+'b'*64,'model':'synthetic',
                'compose':bind('compose.yaml',Fixtures.compose().replace('/installed/native',str(root/'old-native')).encode()),
                'config':dict(bind('selected.json',selected),container_path='/src/configs/selected.json'),
                'binary':bind('old-native',b'\x7fELFsynthetic-reference'),'controller':bind('controller',b'# never executed\n')}
            recipe={'schema':1,'kind':'agentops-candidate-http-recipe','host':'test-host','port':18080,
                'harness_implementation_sha256':'c'*64,'production':production,'candidate':{'source_commit':'d'*40,
                'binary':native,'config':bind('candidate.json',candidate),'environment_delta':{'STRATA_TILE':'8'},
                'build_receipt':bind('build.json',{'source_commit':'d'*40,'elf_sha256':native['sha256']}),
                'native_qualification':bind('native-gate.json',{'status':'PASS','source_commit':'d'*40,'elf_sha256':native['sha256']})},
                'locks':[{'fd':8,'path':str(root/'lock8')},{'fd':9,'path':str(root/'lock9')}],
                'lease':bind('lease.sh',b'# admitted synthetic lease; never executed\n'),
                'renderer_admission':bind('renderer.json',{'status':'PASS','renderer':{'context':350000,'env_to_user':False}}),
                'helpers':{'render.py':bind('render.py',b'# synthetic pinned helper\n'),'common.py':bind('common.py',b'# synthetic helper\n')},
                'external_pins':[bind('frontend.py',b'# installed frontend\n')]}
            path=root/'recipe.json';path.write_bytes(C.encoded(recipe));out=root/'packet'
            with patch.object(C,'run',side_effect=AssertionError('no Docker/external command in preparation')),contextlib.redirect_stdout(io.StringIO()):
                C.prepare(path,out)
                with self.assertRaises(RuntimeError):C.prepare(path,out)
                with self.assertRaises(RuntimeError):C.prepare(path,prod/'forbidden-packet')
            manifest=C.check_pins(out);self.assertEqual(manifest['recipe'],recipe)
            self.assertFalse((prod/'.env').exists(),'preparation must not read/create credentials')
            self.assertEqual((out/'candidate.native').stat().st_mode&0o777,0o555)
            (root/'frontend.py').write_bytes(b'changed installed frontend')
            with self.assertRaises(RuntimeError):C.check_pins(out)

    def witnesses(self):
        identity={'binary':{'sha256':'a'*64},'config':{'sha256':'b'*64}}
        request={'model':'test','messages':[]};request_hash=C.digest(C.encoded(request))
        package={'schema':1,'kind':'agentops-exact-http-requests','rows':[
            {'request':request,'request_sha256':request_hash,'expected_usage':{'prompt_tokens':7}}]}
        witness={'schema':1,'kind':'agentops-rendered-input-witness','package_sha256':C.digest(C.encoded(package)),
            'config_sha256':'b'*64,'renderer':{'actual':'same'},'rows':[
                {'request_sha256':request_hash,'token_count':7,'token_ids_sha256':'c'*64}]}
        before={'status':'PASS','binding':{'elf_sha256':'a'*64,'config_sha256':'b'*64},'witness':witness}
        candidate={'binary':{'sha256':'d'*64},'config':{'sha256':'e'*64}}
        after=copy.deepcopy(before);after['binding'].update(elf_sha256='d'*64,config_sha256='e'*64)
        after['witness']['config_sha256']='e'*64
        return before,after,package,identity,candidate

    def test_same_actual_ids_admitted_across_explicit_native_identities(self):
        result=W.witness_match(*self.witnesses());self.assertEqual(result['request_count'],1)

    def test_witness_identity_count_order_and_renderer_mutations_refused(self):
        for mutation in (lambda r:r['witness']['rows'][0].update(token_count=8),
                         lambda r:r['witness']['rows'][0].update(token_ids_sha256='0'*64),
                         lambda r:r['witness']['rows'][0].update(request_sha256='0'*64),
                         lambda r:r['witness'].update(renderer={'actual':'different'}),
                         lambda r:r['binding'].update(elf_sha256='0'*64),
                         lambda r:r['witness'].update(config_sha256='0'*64),
                         lambda r:r['witness'].update(rows=[])):
            before,after,*rest=self.witnesses();mutation(after)
            with self.assertRaises(RuntimeError):W.witness_match(before,after,*rest)

    def make_reference(self,root):
        identity={'source_commit':'a'*40,'elf_sha256':'b'*64,'config_sha256':'c'*64};tasks={name:'d'*64 for name in W.TASKS}
        run={'schema':1,'kind':'agentops-live','status':'PASS','identity':identity,'sampling':W.SAMPLING,'limits':W.LIMITS,
             'tasks':tasks,'implementation_sha256':'e'*64,'runtime_policy':{},'results':[
                {'task_id':name,'status':'success','incomplete_request':False,'totals':{'counts_complete':True}}
                for name in W.TASKS]}
        request={'a':1};package={'schema':1,'kind':'agentops-exact-http-requests','tasks':tasks,'sampling':W.SAMPLING,
            'limits':W.LIMITS,'rows':[{'request':request,'request_sha256':C.digest(C.encoded(request))}]}
        replay={'schema':1,'kind':'agentops-replay','status':'PASS','identity':identity,'sampling':W.SAMPLING,'limits':W.LIMITS,
            'tasks':tasks,'implementation_sha256':'e'*64,'runtime_policy':{},'package_sha256':C.digest(C.encoded(package)),
            'rows':[{'application_exact':True,'usage_exact':True,'counters_exact':True}]}
        receipt={'status':'COMPLETE','identity':identity,'lease_exit':0,'after':{'phase':'closed'},
                 'sandbox_cleanup_complete':True,'sandboxes_before':{},'sandboxes_after':{}}
        for name,value in [('receipt.json',receipt),('live-r0/run.json',run),('live-r1/run.json',run),
                           ('live-r0/private/replay.json',package),('replay-r0/run.json',replay)]:
            path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(C.encoded(value))
        (root/'run_window.py').write_text('# frozen owner driver\n')
        return {'reference':{'directory':str(root),'files':{name:C.sha(root/name) for name in W.REFERENCE_FILES}},
                'harness':{'implementation_sha256':'e'*64}}

    def test_reference_all_cases_required_but_semantic_failure_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);plan=self.make_reference(root);W.reference(plan)
            path=root/'live-r0/run.json';run=C.load(path);run['status']='FAIL';run['results'][0]['status']='failure'
            path.write_bytes(C.encoded(run));plan['reference']['files']['live-r0/run.json']=C.sha(path)
            self.assertEqual(W.reference(plan)['live'][0]['status'],'FAIL')
            run['results'].pop();path.write_bytes(C.encoded(run));plan['reference']['files']['live-r0/run.json']=C.sha(path)
            with self.assertRaises(RuntimeError):W.reference(plan)

    def test_reference_frozen_bytes_incomplete_accounting_and_live_budget_change_refused(self):
        for field in ('bytes','accounting','budget','cleanup'):
            with self.subTest(field=field),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);plan=self.make_reference(root);path=root/'live-r0/run.json';run=C.load(path)
                if field=='bytes':path.write_bytes(path.read_bytes()+b' ')
                elif field=='accounting':run['results'][0]['totals']['counts_complete']=False
                elif field=='budget':run['limits']['max_tokens']=2048
                else:
                    path=root/'receipt.json';run=C.load(path);run['sandbox_cleanup_complete']=False
                if field!='bytes':path.write_bytes(C.encoded(run));plan['reference']['files'][path.relative_to(root).as_posix()]=C.sha(path)
                with self.assertRaises(RuntimeError):W.reference(plan)

    def test_partial_or_fatal_live_result_cannot_continue_to_more_inference(self):
        record={'kind':'agentops-live','status':'FAIL','results':[{'task_id':name,'status':'failure',
            'reason':'BoundaryError','incomplete_request':False,'totals':{'counts_complete':True}} for name in W.TASKS]}
        W.admit_live_result(record,1)
        for mutation in (lambda r:r.update(fatal_error='RuntimeError'),lambda r:r['results'].pop(),
                         lambda r:r['results'][0].update(reason='RuntimeError'),
                         lambda r:r['results'][0].update(incomplete_request=True),
                         lambda r:r['results'][0]['totals'].update(counts_complete=False)):
            bad=copy.deepcopy(record);mutation(bad)
            with self.assertRaises(RuntimeError):W.admit_live_result(bad,1)

    def test_base64_transport_preserves_python_literals(self):
        source='import json\nprint(json.dumps(["\\\\0", "$()", "`literal`", "quote\\\"\\\\"]))\n'
        command=shlex.split(W.remote_command(source))
        result=subprocess.run([sys.executable,*command[1:]],capture_output=True,timeout=5)
        self.assertEqual(result.returncode,0,result.stderr.decode());self.assertEqual(json.loads(result.stdout),['\\0','$()','`literal`','quote"\\'])

    def test_live_failure_withholds_aggregate_speed(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/agentops'))
        from compare import compare
        base={'kind':'agentops-live','implementation_sha256':'a'*64,'tasks':{'task':'b'*64},'sampling':W.SAMPLING,
            'limits':W.LIMITS,'image_sha256':'sha256:'+'c'*64,'model':'test','clock_scope':'same',
            'runtime_policy':{},'identity':{},'results':[{'task_id':'task','status':'success','ttcr_s':10,
                'trajectory_sha256':'d'*64,'final_workspace_sha256':'e'*64}]}
        candidate=copy.deepcopy(base);candidate['results'][0].update(status='timeout',ttcr_s=None)
        result=compare(base,candidate)
        self.assertFalse(result['all_tasks_successful_both_arms']);self.assertIn('aggregate_speed_claim',result)
        self.assertNotIn('ttcr_candidate_over_baseline',result)


class ProcessFailure(unittest.TestCase):
    def test_timeout_lease_loss_and_forward_loss_deliver_cleanup_signal(self):
        class Alive:
            def poll(self):return None
        class Lost:
            def __init__(self,ready):self.ready=ready;self.since=None
            def poll(self):
                if not self.ready.exists():return None
                if self.since is None:self.since=time.monotonic()
                return 0 if time.monotonic()-self.since>.1 else None
        for failure in ('deadline','lease','forward'):
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);ready=root/'ready';clean=root/'clean'
                source=('import signal,time,sys\nfrom pathlib import Path\n'
                    'def stop(*args):\n Path('+repr(str(clean))+').write_text("SIGTERM cleanup")\n sys.exit(0)\n'
                    'signal.signal(signal.SIGTERM,stop)\nPath('+repr(str(ready))+').write_text("ready")\n'
                    'while True: time.sleep(.02)\n')
                lease=Lost(ready) if failure=='lease' else Alive();forward=Lost(ready) if failure=='forward' else Alive()
                with (root/'child.log').open('wb') as log,self.assertRaises((TimeoutError,RuntimeError)):
                    W.run_monitored([sys.executable,'-B','-c',source],dict(os.environ),log,lease,forward,.8 if failure=='deadline' else 5)
                self.assertEqual(clean.read_text(),'SIGTERM cleanup')

    def test_lease_output_drains_logs_and_retains_exact_control_order(self):
        with tempfile.TemporaryDirectory() as directory:
            source='print("ordinary status")\nprint(\'AGENTOPS_CANDIDATE_READY {"n":1}\')\nprint(\'AGENTOPS_CANDIDATE_CLOSED {"n":2}\')\n'
            process=subprocess.Popen([sys.executable,'-B','-c',source],stdout=subprocess.PIPE)
            output=W.LeaseOutput(process,Path(directory)/'lease.log')
            self.assertEqual(output.message(b'AGENTOPS_CANDIDATE_READY ',5),{'n':1})
            self.assertEqual(output.message(b'AGENTOPS_CANDIDATE_CLOSED ',5),{'n':2})
            self.assertEqual(process.wait(timeout=5),0);output.thread.join(timeout=5)
            self.assertIsNone(output.error);process.stdout.close()


if __name__=='__main__':unittest.main(verbosity=2)
