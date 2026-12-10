#!/usr/bin/env python3
"""Owner-invoked candidate TTCR window; never changes the selected preset.

The remote packet contains a separately admitted maintenance lease. That lease,
not this supervisor, owns both installed locks and selected-service recovery.
All private paths, SSH routing, runtime identities and frozen reference hashes
are required plan inputs. The existing qualified AgentOps harness stays intact.
"""
import argparse
import base64
import json
import os
from pathlib import Path
import queue
import re
import signal
import socket
import subprocess
import sys
import threading
import time

sys.dont_write_bytecode=True
from agentops_http_candidate import MAX_JSON, data, digest, encoded, load, need, pin, sha, write
import agentops_spec_policy as spec_policy
import agentops_kernel_policy as kernel_policy
import agentops_head_policy as head_policy
import agentops_numerical_policy as numerical_policy

REFERENCE_FILES = ('receipt.json','run_window.py','live-r0/run.json','live-r1/run.json',
                   'live-r0/private/replay.json','replay-r0/run.json')
CANDIDATE_REFERENCE_FILES = ('receipt.private.json','live-r0/run.json','live-r1/run.json','replay-r0/run.json',
    'baseline-input-witness.private.json','candidate-input-witness.private.json','candidate-witness-binding.private.json')
TASKS = ('stream-usage','admission','cache-audit','retry-debug')
LIMITS = {'max_turns':12,'max_tools':24,'max_tokens':4096,'max_output_tokens':16384,
          'task_timeout':300,'request_timeout':180,'tool_timeout':20}
SAMPLING = {'temperature':0.0,'top_k':1,'top_p':1.0,'min_p':0.0,'repetition_penalty':1.0,
            'frequency_penalty':0.0,'presence_penalty':0.0,'seed':1234,'reasoning_effort':'low'}


def remote_command(source):
    payload=base64.b64encode(source.encode()).decode('ascii')
    return 'python3 -u -c \'import base64;exec(base64.b64decode("'+payload+'"))\''


def remote_argv(plan,argv):
    return plan['ssh']['argv']+[plan['ssh']['host'],remote_command(
        'import os\nos.chdir('+repr(plan['remote_packet'])+')\nos.execvp('+repr(argv[0])+','+repr(argv)+')\n')]


def worker_args(plan,action,*extra):
    return ['python3','-B','agentops_http_candidate.py',action,'--packet',plan['remote_packet'],
            '--manifest-sha256',plan['manifest']['sha256'],*extra]


def remote_json(plan,argv,*,payload=None,timeout=720):
    result=subprocess.run(remote_argv(plan,argv),input=payload,capture_output=True,timeout=timeout)
    need(len(result.stdout)<=MAX_JSON and len(result.stderr)<=1<<20,'remote evidence bound')
    need(result.returncode==0,'remote CPU/status action failed; no inference comparison admitted')
    value=data(result.stdout);need(value.get('status')=='PASS','remote CPU/status action refused')
    return value


def admit_decode_build(build,identity,receipt_sha256):
    """Keep the original full-build contract and one immutable historical build.

    The selected Q8 engine was linked from two overridden HIP objects and a
    verified immutable base. Its original receipt has a different schema; do
    not rewrite that receipt or treat an arbitrary incremental link as a build.
    """
    if build.get('status')=='COHERENT_DEPENDENCY_REBUILD_PASS':
        before,after=build['object_before'],build['object_after']
        changed=[name for name in before if before[name]!=after.get(name)]
        need(receipt_sha256=='728dfd1b5f71bf57193e23f78f5f3ae41fbfa54a51de10d0984a542fd12279ea' and
             build['source_commit']==identity['source_commit']=='e12e899feb9d40353267c149f2876946aa184e56' and
             build['elf_sha256']==identity['elf_sha256']=='ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2' and
             build['source_base']=='8ad93315b0eff6604fc39d5f5a4377a8ce3422e9' and
             build['source_manifest_sha256']=='422297360cd0def034fbd79697e788d24faae29c32784fd90ad4e0c23bdb9364' and
             build['gpu_execution'] is False and build['returncode']==0 and
             len(before)==len(after)==146 and set(before)==set(after) and
             changed==build['objects_changed']==['CMakeFiles/strata_engine.dir/src/core/verify.cpp.o'],
             'Immutable selected e12 dependency rebuild receipt differs')
        return
    if build.get('status')=='CPU_INCREMENTAL_ENGINE_BUILD_PASS':
        need(receipt_sha256=='176c95bf6b28432f21bf5f979469943ca9cb91c8a7a5cee31ad62d3abcd71c64' and
             build['source_commit']==identity['source_commit']=='64fd1568a70aad4d1dc1c1f59babbb9eec2f2843' and
             build['elf_sha256']==identity['elf_sha256']=='a87abb1daae7b2a4fca51114566e5bf56ad2d0fe2a530583e8ceba0a7071649d' and
             build['base_source_commit']=='406c6cdebffe9bd3b838e61d9d6b3b9f19e15bb3' and
             build['base_elf_sha256']=='3e7389c83d8885125671c548492d8d9caefd94798a7db4bf58e3099175f246b2' and
             build['source_manifest_sha256']=='2569715ba73864ad9d93623d3265814120c3d67f1d962b00aff14f6cd05a078a' and
             build['gpu_execution'] is False and build['source_files_verified']==1119 and
             build['changed_runtime_tus']==['src/core/qwen4_dense_peers.cu','src/kernels/cuda/native_mmvq.cu'] and
             build['header_changes']==['include/strata/kernels/native_mmvq.hpp','include/strata/kernels/qwen4_q8_policy.hpp'] and
             build['link_map_checks']=={'override_objects_present':True,'old_dense_archive_member_absent':True,
                                       'old_native_mmvq_archive_member_absent':True} and
             [(row['step'],row['returncode']) for row in build['steps']]==
                 [(name,0) for name in build['changed_runtime_tus']]+[('link',0)] and
             len(build['immutable_link_dependencies_sha256'])==11 and len(build['translation_unit_dependencies_sha256'])==443 and
             all('--offload-arch=gfx906' in argv and '-DSTRATA_GEOMETRY_Q4_LITE=1' in argv
                 for argv in build['compile_argv'].values()),
             'Immutable selected Q8 incremental source/ELF receipt differs')
        return
    need(build.get('status')=='COMPILE_LINK_PASS' and build['source_commit']==identity['source_commit'] and
         build['sha256']['strata']==identity['elf_sha256'] and build['gpu_execution'] is False and
         re.fullmatch('[0-9a-f]{64}',build['source_manifest_sha256']) and build['ggml_tracked_status']=='' and
         build['flags']['STRATA_GEOMETRY']=='q4_lite' and build['flags']['CMAKE_HIP_ARCHITECTURES']=='gfx906',
         'Direct decoded source/ELF build binding missing')


def candidate_reference(ref,root):
    """Admit a completed candidate window without relabelling its measured source."""
    receipt=load(root/'receipt.private.json')
    need(receipt.get('kind')=='agentops-owned-candidate-window' and receipt.get('status')=='COMPLETE' and
         receipt.get('qualification')=='PASS' and type(receipt.get('lease_exit')) is int and receipt['lease_exit']==0 and
         not receipt.get('errors') and
         receipt.get('production_selected') is False and receipt.get('owned_forward_closed') is True and
         receipt.get('candidate_closed')=={'status':'COMPLETE','owned_cleanup':True,'production_selected':False},
         'candidate reference requires complete qualified cleanup and recovery')
    need(receipt.get('sandboxes_before')==receipt.get('sandboxes_after') and 'sandboxes_before' in receipt and
         receipt['comparison']['all_tasks_successful_both_arms'] is True and receipt['comparison']['exact_frozen_replay'] is True,
         'candidate reference sandbox/task/replay closure differs')
    for key in ('production_before','production_after'):
        state=receipt[key];binding=state['binding']
        need(state['status']=='PASS' and all(binding[k] is True for k in ('loaded','idle','auth')) and
             binding['elf_sha256']==receipt['reference_identity']['elf_sha256'] and
             binding['config_sha256']==receipt['reference_identity']['config_sha256'],
             'candidate reference selected recovery was incomplete')
    need(stable_binding(receipt['production_before']['binding'])==stable_binding(receipt['production_after']['binding']),
         'candidate reference restored a different selected process/profile')
    supervisor=pin(ref['supervisor'])
    need(sha(supervisor)==receipt['supervisor_sha256'] and
         ref['supervisor']['source_commit']==receipt['wrapper_source_commit'], 'reference supervisor source binding differs')
    identity=receipt['candidate_identity'];ready=receipt['candidate_before']
    need(ready['source_commit']==identity['source_commit'] and ready['binding']['elf_sha256']==identity['elf_sha256'] and
         ready['binding']['config_sha256']==identity['config_sha256'] and
         all(ready['binding'][key] is True for key in ('loaded','idle','auth')), 'measured reference identity differs')
    if 'decode_build' in ref:
        need(ref.get('kind')==kernel_policy.REFERENCE_KIND and
             not {'canonical_build','source_bridge','public_build'}&set(ref),'Ambiguous decode source binding')
        build=load(pin(ref['decode_build']))
        admit_decode_build(build,identity,ref['decode_build']['sha256'])
        selected_identity=dict(identity)
    elif 'canonical_build' in ref:
        need('source_bridge' not in ref and 'public_build' not in ref,'Ambiguous canonical source binding')
        build=load(pin(ref['canonical_build']))
        need(build['status']=='FINAL_COMBINED_NATIVE_BUILD_PASS' and build['source_commit']==identity['source_commit'] and
             re.fullmatch('[0-9a-f]{40}',build['source_tree']) and re.fullmatch('[0-9a-f]{64}',build['source_archive_sha256']) and
             build['gpu_execution'] is False and build['production_changed'] is False and
             len([value for value in build['elfs'].values() if value.get('sha256')==identity['elf_sha256'] and
                  type(value.get('bytes')) is int and value['bytes']>0])==1,'Direct canonical measured source/ELF binding missing')
        selected_identity=dict(identity)
    else:
        bridge=load(pin(ref['source_bridge']));build=load(pin(ref['public_build']))
        need(bridge['status']=='PUBLIC_SOURCE_EXACT_ELF_BRIDGE_PASS' and
             bridge['original_qualification_source_commit']==identity['source_commit'] and
             bridge['original_elf_sha256']==bridge['rebuilt_elf_sha256']==identity['elf_sha256'] and
             bridge['public_build_receipt_sha256']==ref['public_build']['sha256'] and
             bridge['hardware_requalification_claim'] is False and bridge['qualification_receipts_rewritten'] is False and
             build['status']=='RUNTIME_BUILD_PASS' and build['source_commit']==bridge['public_source_commit'] and
             build['source_tree']==bridge['public_source_tree'] and
             build['source_archive_sha256']==bridge['public_source_archive_sha256'] and
             build['gpu_execution'] is False and build['production_changed'] is False and
             len([value for value in build['elfs'].values() if value=={'bytes':bridge['elf_bytes'],
                  'sha256':identity['elf_sha256']}])==1, 'exact public source/ELF bridge is missing')
        selected_identity={**identity,'source_commit':bridge['public_source_commit']}
    package_path=pin(ref['replay_package']);package=load(package_path)
    # This is the package the reference replay actually executed. Its own live
    # run may have generated different tool-call IDs; those bytes stay untouched.
    if 'executed_replay_package' in receipt:
        executed=receipt['executed_replay_package']
        need(isinstance(executed,dict) and set(executed)=={'sha256','request_count'} and
             type(executed['request_count']) is int and executed['request_count']==len(package['rows']) and
             executed['sha256']==receipt['reference_scope']['replay_package_sha256'],
             'explicit executed reference replay binding differs')
        executed_sha=executed['sha256']
    else:
        need(set(receipt['reference_files'])==set(REFERENCE_FILES),
             'explicit executed replay package required for a candidate-reference window')
        executed_sha=receipt['reference_files']['live-r0/private/replay.json']
    need(ref['replay_package']['sha256']==executed_sha and digest(encoded(package))==executed_sha,
         'executed reference replay package differs')
    before=load(root/'baseline-input-witness.private.json')
    after={'status':'PASS','binding':load(root/'candidate-witness-binding.private.json'),
           'witness':load(root/'candidate-input-witness.private.json')}
    need(stable_binding(before['binding'])==stable_binding(receipt['production_before']['binding']) and
         stable_binding(after['binding'])==stable_binding(ready['binding']), 'reference witness process/profile differs')
    def runtime(value):
        return {'binary':{'sha256':value['elf_sha256']},'config':{'sha256':value['config_sha256']}}
    need(witness_match(before,after,package,runtime(receipt['reference_identity']),runtime(identity))==receipt['input_identity'],
         'reference actual renderer input witness differs')
    replay=load(root/'replay-r0/run.json')
    need(replay['input_witness_sha256']==digest(encoded(after['witness'])), 'reference replay witness binding differs')
    return receipt,identity,selected_identity,package_path


def reference(plan):
    if plan['reference'].get('kind')==kernel_policy.REFERENCE_KIND:
        from agentops_kernel_reference import reference as kernel_reference
        return kernel_reference(plan)
    if plan['reference'].get('kind')=='selected-fixed-replay-v1':
        from agentops_http_selected import reference as selected_reference
        return selected_reference(plan)
    ref=plan['reference'];root=Path(ref['directory']);kind=ref.get('kind','selected-window-v1')
    need(kind in ('selected-window-v1','candidate-window-v1'),'explicit supported reference kind required')
    files=REFERENCE_FILES if kind=='selected-window-v1' else CANDIDATE_REFERENCE_FILES
    need(set(ref['files'])==set(files),'complete frozen reference file set required')
    for name,expected in ref['files'].items():pin({'path':str(root/name),'sha256':expected})
    if kind=='candidate-window-v1':
        receipt,identity,selected_identity,package_path=candidate_reference(ref,root)
    else:
        receipt=load(root/'receipt.json')
        need(receipt.get('status')=='COMPLETE' and receipt.get('lease_exit')==0 and receipt.get('after',{}).get('phase')=='closed',
             'reference API window must have completed with verified cleanup')
        need(receipt.get('sandbox_cleanup_complete') is True and receipt.get('sandboxes_before')==receipt.get('sandboxes_after'),
             'reference sandbox resources differ')
        identity=selected_identity=receipt['identity'];package_path=root/'live-r0/private/replay.json'
    runs=[load(root/(name+'/run.json')) for name in ('live-r0','live-r1')]
    replay=load(root/'replay-r0/run.json');package=load(package_path)
    for run in runs:
        need(run['kind']=='agentops-live' and run['status'] in ('PASS','FAIL') and not run.get('fatal_error') and run['identity']==identity,
             'reference live identity/completion differs')
        need(run['sampling']==SAMPLING and run['limits']==LIMITS and set(run['tasks'])==set(TASKS),
             'reference requires the explicit matched low/4096 task contract')
        need([row['task_id'] for row in run['results']]==list(TASKS),
             'reference live tasks incomplete')
        need(all(row['status'] in ('success','failure','timeout') and not row.get('incomplete_request') and
                 row['totals']['counts_complete'] for row in run['results']),'reference has incomplete request accounting')
    need(replay['kind']=='agentops-replay' and replay['status']=='PASS' and replay['identity']==identity,
         'completed exact baseline replay required')
    need(package['kind']=='agentops-exact-http-requests' and 0<len(package['rows'])<=48 and
         replay['package_sha256']==digest(encoded(package)) and len(replay['rows'])==len(package['rows']),
         'frozen replay identity/count differs')
    need(all(row['application_exact'] and row['usage_exact'] and row['counters_exact'] for row in replay['rows']),
         'baseline replay not exact')
    for run in [*runs,replay]:
        need(run['implementation_sha256']==plan['harness']['implementation_sha256'],'reference harness identity differs')
        need(run['tasks']==runs[0]['tasks'] and run['sampling']==SAMPLING and run['limits']==LIMITS and
             run['runtime_policy']==runs[0]['runtime_policy'],'reference task/policy changes')
    if kind=='candidate-window-v1':
        need(all(run['status']=='PASS' and all(row['status']=='success' for row in run['results']) for run in runs) and
             receipt['implementation_sha256']==plan['harness']['implementation_sha256'] and
             [(row['name'],row['exit_code'],row['status']) for row in receipt['runs']]==
                 [('live-r0',0,'PASS'),('live-r1',0,'PASS'),('replay-r0',0,'PASS')],
             'qualified candidate reference requires all actual live outcomes and process exits to pass')
    return {'receipt':receipt,'identity':identity,'selected_identity':selected_identity,'live':runs,'replay':replay,
            'package':package,'package_path':str(package_path),'scope':{'kind':kind,
            'ttcr':'reference live-r0/live-r1','exact_replay':'package actually executed by reference replay-r0',
            'replay_package_sha256':digest(encoded(package)),'original_receipts_unchanged':True}}


def local_binding(plan,manifest,baseline):
    harness=Path(plan['harness']['directory']).resolve();sys.path.insert(0,str(harness))
    import harness as H
    from oracle import load_task
    from compare import compare
    need(Path(H.__file__).resolve()==harness/'harness.py','qualified harness module path differs')
    qualification=load(pin(plan['harness']['qualification']))
    implementation=H.implementation_identity()
    need(implementation==plan['harness']['implementation_sha256']==manifest['recipe']['harness_implementation_sha256'],
         'qualified harness implementation changed')
    need(qualification.get('kind')=='agentops-cpu-qualification' and qualification.get('status')=='PASS' and
         qualification['implementation_sha256']==implementation,'matching CPU qualification required')
    tasks={name:load_task(name).identity for name in TASKS}
    need({row['task_id']:row['task_sha256'] for row in qualification['tasks']}==tasks and
         all(row['initial_fails'] and row['reference_passes'] for row in qualification['tasks']),
         'CPU bad/reference qualification incomplete')
    need(H.DEFAULT_SAMPLING==SAMPLING and all(run['tasks']==tasks and run['image_sha256']==qualification['image_sha256']
         for run in baseline['live']),'matched sampling/tasks/sandbox image required')
    for name in ('render.py','common.py'):
        need(sha(harness/name)==manifest['files'][name],'frozen current renderer helper differs')
    for name in ('agentops_http_candidate.py','agentops_http_container.py','agentops_spec_policy.py','agentops_kernel_policy.py','agentops_head_policy.py','agentops_numerical_policy.py','agentops_hc_bank_witness.py'):
        need(sha(Path(__file__).with_name(name))==manifest['files'][name],'remote worker source differs')
    return H,compare,qualification['image_sha256']


def witness_match(before,after,package,production,candidate):
    for result,identity in ((before,production),(after,candidate)):
        need(result['status']=='PASS','CPU witness incomplete')
        binding,witness=result['binding'],result['witness']
        need(binding['elf_sha256']==identity['binary']['sha256'] and
             binding['config_sha256']==identity['config']['sha256'] and witness['config_sha256']==identity['config']['sha256'],
             'CPU witness runtime/config binding differs')
        need(witness['kind']=='agentops-rendered-input-witness' and witness['package_sha256']==digest(encoded(package)) and
             len(witness['rows'])==len(package['rows']),'CPU witness frozen input binding differs')
        for row,frozen in zip(witness['rows'],package['rows']):
            need(row['request_sha256']==frozen['request_sha256'] and row['token_count']==frozen['expected_usage']['prompt_tokens'] and
                 re.fullmatch('[0-9a-f]{64}',row['token_ids_sha256']),'CPU witness request/count identity differs')
    need(before['witness']['renderer']==after['witness']['renderer'] and
         before['witness']['rows']==after['witness']['rows'],'actual source-bound rendered token IDs differ')
    return {'status':'PASS','request_count':len(package['rows']),'baseline_witness_sha256':digest(encoded(before['witness'])),
            'candidate_witness_sha256':digest(encoded(after['witness'])),
            'scope':'CPU rendering with actual selected sources/config/tokenizer; not a native token-buffer dump'}


def stable_binding(binding):
    return {key:value for key,value in binding.items() if key not in ('pid','start_ticks')}


def sandboxes():
    def ids(argv):return sorted(subprocess.check_output(argv,text=True,timeout=10).split())
    return {'containers':ids(['docker','ps','-aq','--filter','label=gcn.agentops']),
            'volumes':ids(['docker','volume','ls','-q','--filter','label=gcn.agentops'])}


class LeaseOutput:
    """Drain control-plane output continuously; bounded log and control queue."""
    def __init__(self,process,path):
        self.process=process;self.path=path;self.messages=queue.Queue(maxsize=4);self.error=None
        self.thread=threading.Thread(target=self._read,daemon=True);self.thread.start()

    def _read(self):
        total=0
        try:
            with self.path.open('xb') as log:
                while True:
                    raw=self.process.stdout.readline((1<<20)+1)
                    if not raw:break
                    total+=len(raw)
                    need(len(raw)<=1<<20 and total<=8<<20,'lease output bound')
                    log.write(raw);log.flush()
                    for prefix in (b'AGENTOPS_CANDIDATE_READY ',b'AGENTOPS_CANDIDATE_CLOSED '):
                        if raw.startswith(prefix):self.messages.put_nowait((prefix,data(raw[len(prefix):])))
        except BaseException as error:self.error=error

    def message(self,prefix,timeout):
        deadline=time.monotonic()+timeout
        while True:
            if self.error:raise RuntimeError('bounded lease output reader failed') from self.error
            try:
                kind,value=self.messages.get(timeout=min(.2,max(.001,deadline-time.monotonic())))
                need(kind==prefix,'unexpected lease control message');return value
            except queue.Empty:
                need(time.monotonic()<deadline,'remote lease handshake deadline')
                need(self.process.poll() is None or self.thread.is_alive(),'remote lease exited before handshake')


def run_monitored(argv,env,log,lease,tunnel,timeout,output=None):
    need(lease.poll() is None and tunnel.poll() is None,'lease or forward unavailable before workload')
    child=subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT)
    deadline=time.monotonic()+timeout
    try:
        while child.poll() is None:
            need(lease.poll() is None and tunnel.poll() is None,'lease or forward lost during workload')
            need(output is None or output.error is None,'lease output reader failed during workload')
            if time.monotonic()>=deadline:raise TimeoutError('workload deadline')
            time.sleep(.2)
        return child.returncode
    finally:
        if child.poll() is None:
            child.terminate()
            try:child.wait(timeout=90)
            except subprocess.TimeoutExpired:
                child.kill();child.wait(timeout=10)
                raise RuntimeError('owned harness cleanup exceeded grace period')


def fetch_credential(plan,cid):
    need(re.fullmatch('[0-9a-f]{64}',cid),'explicit selected container identity required')
    # This is the existing approved source: selected container's environment.
    # Bytes are consumed only by this parent and its trusted harness environment.
    result=subprocess.run(remote_argv(plan,['docker','exec',cid,'python3','-c',
        "import os,sys;sys.stdout.write(os.environ['STRATA_API_KEY'])"]),capture_output=True,timeout=20)
    need(result.returncode==0 and 0<len(result.stdout)<=4096,'selected credential unavailable')
    credential=result.stdout.decode();need('\n' not in credential and '\x00' not in credential,'invalid selected credential')
    return credential


def open_forward(plan,port,stderr):
    process=subprocess.Popen(plan['ssh']['argv']+['-N','-o','ExitOnForwardFailure=yes','-L',
        '127.0.0.1:'+str(port)+':127.0.0.1:'+str(plan['_manifest']['recipe']['port']),plan['ssh']['host']],
        stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=stderr)
    deadline=time.monotonic()+30
    try:
        while True:
            need(process.poll() is None,'owned SSH forward failed')
            try:
                with socket.create_connection(('127.0.0.1',port),timeout=1):return process
            except OSError:
                need(time.monotonic()<deadline,'SSH forward startup deadline');time.sleep(.1)
    except BaseException:
        if process.poll() is None:process.terminate()
        process.wait(timeout=10);raise


def admit_live_result(record,code):
    need(record.get('kind')=='agentops-live' and record['status'] in ('PASS','FAIL') and code in (0,1) and
         not record.get('fatal_error') and [task['task_id'] for task in record['results']]==list(TASKS),
         'live process did not finish all cases normally')
    need(not any(task['reason'] in ('RuntimeError','ValueError') or task.get('incomplete_request') or
                 not task['totals']['counts_complete'] for task in record['results']),
         'live protocol/accounting failure; further inference refused')


def compare_runs(compare,baseline,out,policy=None,harness=None,kernel_transition=None,numerical_transition=None):
    if numerical_transition:
        need(numerical_transition.get('kind') in numerical_policy.SUPPORTED_PROFILES and
             kernel_transition is None and policy is not None and harness is not None,
             'Explicit numerical comparison required')
        live=[compare(baseline['live'][i],load(out/('live-r'+str(i)+'/run.json'))) for i in range(2)]
        from protocol import canonical_message
        replay=numerical_policy.http_replay_compare(baseline['replay'],load(out/'replay-r0/run.json'),
            baseline['package'],out/'replay-r0/private',canonical_message,harness.aggregate,numerical_transition['kind'])
        for i,result in enumerate(live):write(out/('compare-live-r'+str(i)+'.json'),result,fresh=True)
        write(out/'compare-replay-r0.json',replay,fresh=True)
        return {'comparison_scope':'declared-native-arithmetic-with-live-task-acceptance',
                'numerical_transition':numerical_transition,'live':live,'replay':replay,
                'all_tasks_successful_both_arms':all(r['all_tasks_successful_both_arms'] for r in live),
                'fixed_input_accounting_pass':replay['all_rows_input_and_accounting_valid'],
                'old_target_equality_claim':False,'promotion_qualified':False}
    if kernel_transition:
        kernel_policy.transition(kernel_transition)
        need(baseline['scope']['kind']==kernel_policy.REFERENCE_KIND,'Kernel transition needs selected DFlash live reference')
    live=[compare(baseline['live'][i],load(out/('live-r'+str(i)+'/run.json')),
                  allow_policy_change=policy is not None and kernel_transition is None) for i in range(2)]
    if policy:
        need(policy['kind']==spec_policy.PROFILE and harness is not None,'Explicit qualified replay policy required')
        from protocol import canonical_message
        replay=spec_policy.replay_compare(baseline.get('canonical_replay',baseline['replay']),load(out/'replay-r0/run.json'),baseline['package'],
                                         out/'replay-r0/private',canonical_message,harness.aggregate)
    else:
        replay=compare(baseline['replay'],load(out/'replay-r0/run.json'))
    for i,result in enumerate(live):write(out/('compare-live-r'+str(i)+'.json'),result,fresh=True)
    write(out/'compare-replay-r0.json',replay,fresh=True)
    return {'live':live,'replay':replay,'all_tasks_successful_both_arms':all(row['all_tasks_successful_both_arms'] for row in live),
            'exact_frozen_replay':replay['all_rows_application_exact'],
            **({'comparison_scope':'policy+runtime','raw_harness_replay_status':replay['raw_harness_status'],
                'draft_counter_equality_claim':False} if policy else {}),
            **({'comparison_scope':'same-DFlash8-kernel-runtime','kernel_transition':kernel_transition,
                'performance_reference_identity':baseline['identity'],
                'canonical_reference_identity':baseline['canonical_identity'],
                'performance_reference_totals':baseline['replay']['totals']} if kernel_transition else {})}


def executed_package(replay,package):
    need(replay['package_sha256']==digest(encoded(package)) and len(replay['rows'])==len(package['rows']),
         'finished replay did not execute the complete admitted package')
    return {'sha256':replay['package_sha256'],'request_count':len(replay['rows'])}


def validate_plan(plan):
    need(plan.get('schema')==1 and plan.get('kind') in ('agentops-candidate-window-plan',numerical_policy.HTTP_PLAN_KIND),'plan schema')
    need(isinstance(plan['ssh']['argv'],list) and plan['ssh']['argv'][0]=='ssh' and
         all(isinstance(arg,str) and '\x00' not in arg and '\n' not in arg for arg in plan['ssh']['argv']),
         'owner-supplied SSH argument vector required')
    need(re.fullmatch('[A-Za-z0-9_@.:-]+',plan['ssh']['host']),'SSH host')
    need(Path(plan['remote_packet']).is_absolute() and '..' not in Path(plan['remote_packet']).parts,'absolute remote packet')
    manifest=load(pin(plan['manifest']))
    need(manifest.get('kind')=='agentops-owned-http-packet' and manifest.get('schema')==1,'frozen remote manifest required')
    numerical=manifest['recipe']['candidate'].get('numerical_transition')
    need((plan['kind']==numerical_policy.HTTP_PLAN_KIND)==bool(numerical),
         'Numerical HTTP requires its distinct plan kind')
    baseline=reference(plan);p=manifest['recipe']['production']
    expected={key:p[name]['sha256'] for key,name in (('elf_sha256','binary'),('config_sha256','config'))}
    expected['source_commit']=p['source_commit']
    need(baseline['selected_identity']==expected,'frozen baseline is not the recovery production identity')
    need(all(run['model']==p['model'] for run in baseline['live']),'baseline model differs')
    need(re.fullmatch('[0-9a-f]{40}',plan['wrapper_source_commit']),'explicit supervisor source commit required')
    source_names=['agentops_http_window.py','agentops_http_candidate.py','agentops_http_container.py',
                  'agentops_spec_policy.py','agentops_kernel_policy.py','agentops_head_policy.py','agentops_numerical_policy.py','agentops_hc_bank_witness.py']
    if any(manifest['recipe']['candidate'].get(k) for k in ('kernel_transition','head_transition','numerical_transition')):
        need(plan['reference'].get('kind')==kernel_policy.REFERENCE_KIND,'Explicit kernel reference kind required')
        source_names.append('agentops_kernel_reference.py')
    else:
        need(plan['reference'].get('kind')!=kernel_policy.REFERENCE_KIND,'Kernel reference needs explicit candidate transition')
    if manifest['recipe']['candidate'].get('head_transition'):
        head_policy.transition(manifest['recipe']['candidate']['head_transition'])
        source_names.append('agentops_http_head_window.py')
        qol=Path(__file__).parents[1]/'qwen4_decode/multilingual_qol.py'
        committed=subprocess.run(['git','-C',str(qol.parents[2]),'show',
            plan['wrapper_source_commit']+':bench/qwen4_decode/multilingual_qol.py'],capture_output=True,timeout=10)
        need(committed.returncode==0 and digest(committed.stdout)==sha(qol),'Multilingual screen source binding differs')
        t1=manifest['recipe']['candidate'].get('head_reference_only',False)
        need(type(t1) is bool and ('same_head_reference' in plan)!=t1,'Distinct canonical T1 and DFlash window plans required')
    for name in source_names:
        source=Path(__file__).with_name(name)
        committed=subprocess.run(['git','-C',str(source.parents[2]),'show',
            plan['wrapper_source_commit']+':bench/qwen4_frontier/'+name],capture_output=True,timeout=10)
        need(committed.returncode==0 and digest(committed.stdout)==sha(source),'wrapper source commit/bytes differ')
    if plan['reference'].get('kind')=='selected-fixed-replay-v1':
        from agentops_http_selected import source_binding
        source_binding(plan)
    plan['_manifest']=manifest
    return manifest,baseline


def window(plan_path,out):
    plan=load(plan_path);manifest,baseline=validate_plan(plan)
    H,compare,image=local_binding(plan,manifest,baseline)
    c=manifest['recipe']['candidate'];head=c.get('head_transition');t1=c.get('head_reference_only',False)
    numerical=c.get('numerical_transition')
    if head:
        import agentops_http_head_window as HW
        if not t1:baseline=HW.bind_reference(plan,baseline,c,H)
    out=Path(out).resolve();need(not out.exists() and out.parent.is_dir(),'fresh output under an existing parent required')
    out.mkdir(mode=0o700);harness=Path(plan['harness']['directory']);p=manifest['recipe']['production'];c=manifest['recipe']['candidate']
    identity={'source_commit':c['source_commit'],'elf_sha256':c['binary']['sha256'],'config_sha256':c['config']['sha256']}
    write(out/'identity.json',identity,fresh=True)
    receipt={'schema':1,'kind':'agentops-owned-candidate-window','status':'RUNNING','candidate_identity':identity,
             'reference_identity':baseline['identity'],'selected_reference_identity':baseline['selected_identity'],
             'reference_scope':baseline['scope'],'plan_sha256':sha(plan_path),
             'wrapper_source_commit':plan['wrapper_source_commit'],'supervisor_sha256':sha(__file__),
             'remote_manifest_sha256':plan['manifest']['sha256'],'implementation_sha256':H.implementation_identity(),
             'reference_files':plan['reference']['files'],'runs':[],'production_selected':False}
    if head:
        receipt.update(head_transition=head,head_reference_only=t1)
        if t1:receipt['kind']='agentops-owned-head-reference-window'
    if numerical:
        receipt.update(kind=numerical_policy.HTTP_KIND,numerical_transition=numerical,promotion_qualified=False)
    write(out/'receipt.private.json',receipt,fresh=True)
    lease=tunnel=output=None;env=None;before=None;errors=[]
    def interrupted(signum,_frame):raise KeyboardInterrupt('supervisor signal '+str(signum))
    for signum in (signal.SIGINT,signal.SIGTERM):signal.signal(signum,interrupted)
    with (out/'lease.stderr').open('xb') as lease_err,(out/'forward.stderr').open('xb') as forward_err:
        try:
            receipt['sandboxes_before']=sandboxes()
            before=remote_json(plan,worker_args(plan,'selected'))
            need(before['binding']['elf_sha256']==p['binary']['sha256'] and before['binding']['config_sha256']==p['config']['sha256'],
                 'preflight production binding differs')
            receipt['production_before']=before
            frozen=encoded(baseline['package'])
            baseline_witness=remote_json(plan,worker_args(plan,'witness','--role','production','--container-id',before['container_id']),payload=frozen)
            write(out/'baseline-input-witness.private.json',baseline_witness,fresh=True)
            env=dict(os.environ,STRATA_API_KEY=fetch_credential(plan,before['container_id']))
            if head and not t1:
                HW.baseline_qol(plan,out,env,p['model'])
                observed=remote_json(plan,worker_args(plan,'selected'))
                need(observed==before,'Selected profile changed during baseline quality screen')
            lease=subprocess.Popen(remote_argv(plan,['sh','lease.sh',*worker_args(plan,'serve')]),
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=lease_err)
            output=LeaseOutput(lease,out/'lease.stdout')
            ready=output.message(b'AGENTOPS_CANDIDATE_READY ',1350)
            need(ready['packet_id']==manifest['packet_id'] and ready['source_commit']==c['source_commit'] and
                 ready['port']==manifest['recipe']['port'] and ready['binding']['elf_sha256']==c['binary']['sha256'] and
                 ready['binding']['config_sha256']==c['config']['sha256'],'actual candidate READY identity differs')
            receipt['candidate_before']=ready
            if head:
                head_policy.runtime_transition(before['binding'],ready['binding'],t1)
                receipt['comparison_scope']='same-head-T1-canonical-reference' if t1 else 'head-only-model-revision'
                receipt['speculative_policy']=c['speculative_policy']
            elif numerical:
                numerical_policy.http_runtime_transition(before['binding'],ready['binding'],numerical['kind'],
                                                         numerical_policy.reference_context(numerical))
                numerical_policy.require_bank_summary(ready['numerical_resident_banks'],numerical['kind'])
                need(re.fullmatch('[0-9a-f]{64}',ready['numerical_bank_log_sha256']),
                     'Actual numerical HTTP bank witness incomplete')
                receipt.update(comparison_scope='declared-native-arithmetic',speculative_policy=c['speculative_policy'],
                    numerical_resident_banks=ready['numerical_resident_banks'],
                    numerical_bank_log_sha256=ready['numerical_bank_log_sha256'])
            elif c.get('kernel_transition'):
                kernel_policy.runtime_transition(before['binding'],ready['binding'])
                receipt['comparison_scope']='same-DFlash8-kernel-runtime'
                receipt['speculative_policy']=c['speculative_policy']
                receipt['kernel_transition']=c['kernel_transition']
            elif c.get('speculative_policy'):
                spec_policy.runtime_transition(before['binding'],ready['binding'])
                receipt['comparison_scope']='policy+runtime'
                receipt['speculative_policy']=c['speculative_policy']
            else:
                need(ready['binding']['runtime_policy']==before['binding']['runtime_policy'] and
                     ready['binding']['argv_sha256']==before['binding']['argv_sha256'] and
                     ready['binding']['base_environment_sha256']==before['binding']['environment_sha256'],
                     'candidate resolved runtime policy/argv/undeclared environment differs')
            candidate_witness=remote_json(plan,worker_args(plan,'witness','--role','candidate','--container-id',ready['container_id']),payload=frozen)
            receipt['input_identity']=witness_match(baseline_witness,candidate_witness,baseline['package'],p,c)
            write(out/'candidate-input-witness.private.json',candidate_witness['witness'],fresh=True)
            write(out/'candidate-witness-binding.private.json',candidate_witness['binding'],fresh=True)
            with socket.socket() as reservation:reservation.bind(('127.0.0.1',0));port=reservation.getsockname()[1]
            tunnel=open_forward(plan,port,forward_err)
            common=['--base-url','http://127.0.0.1:'+str(port)+'/v1','--key-env','STRATA_API_KEY','--identity',str(out/'identity.json')]
            for repeat in range(0 if t1 else 2):
                name='live-r'+str(repeat)
                argv=[sys.executable,str(harness/'harness.py'),'live','--image',image,'--qualification',plan['harness']['qualification']['path'],
                    '--tasks',','.join(TASKS),'--model',p['model'],'--reasoning-effort','low','--seed','1234',
                    '--out',str(out/name),*common]
                for key,value in LIMITS.items():argv.extend(['--'+key.replace('_','-'),str(value)])
                with (out/(name+'.log')).open('xb') as log:code=run_monitored(argv,env,log,lease,tunnel,1500,output)
                record=load(out/name/'run.json')
                receipt['runs'].append({'name':name,'exit_code':code,'status':record['status'],
                    'tasks':[{key:task[key] for key in ('task_id','status','reason','ttcr_s','wall_s')} for task in record['results']]})
                write(out/'receipt.private.json',receipt)
                admit_live_result(record,code)
            argv=[sys.executable,str(harness/'harness.py'),'replay','--record',baseline['package_path'],
                '--input-witness',str(out/'candidate-input-witness.private.json'),'--request-timeout','180','--out',str(out/'replay-r0'),*common]
            with (out/'replay-r0.log').open('xb') as log:code=run_monitored(argv,env,log,lease,tunnel,1800,output)
            replay=load(out/'replay-r0/run.json');receipt['runs'].append({'name':'replay-r0','exit_code':code,'status':replay['status']})
            need(replay['status'] in ('PASS','MISMATCH') and code in (0,1),'replay process did not finish normally')
            receipt['executed_replay_package']=executed_package(replay,baseline['package'])
            if head and t1:
                receipt['canonical_reference']=HW.finish_reference(baseline,replay,out,H)
                receipt['qualification']='PASS'
            elif head:
                HW.qol(['--base-url','http://127.0.0.1:'+str(port)+'/v1','--model',p['model'],
                        '--label','corrected-v3.2-head'],out/'qol-candidate.private.json',env,lease,tunnel,output)
                receipt['comparison']=HW.compare_runs(compare,baseline,out,H)
                receipt['qualification']='PASS' if receipt['comparison']['all_tasks_successful_both_arms'] and \
                    receipt['comparison']['exact_frozen_replay'] and \
                    receipt['comparison']['quality']['status']=='MECHANICAL_NONREGRESSION_PASS' else 'FAIL'
                receipt['same_head_reference']=plan['same_head_reference']
            elif numerical:
                receipt['comparison']=compare_runs(compare,baseline,out,c['speculative_policy'],H,numerical_transition=numerical)
                receipt['qualification']='PASS' if receipt['comparison']['all_tasks_successful_both_arms'] and \
                    receipt['comparison']['fixed_input_accounting_pass'] else 'FAIL'
                receipt['qualified_scope']='Matched live task acceptance and fixed-input accounting; capacity and performance promotion are separate.'
            else:
                receipt['comparison']=compare_runs(compare,baseline,out,c.get('speculative_policy'),H,c.get('kernel_transition'))
                receipt['qualification']='PASS' if receipt['comparison']['all_tasks_successful_both_arms'] and receipt['comparison']['exact_frozen_replay'] else 'FAIL'
            receipt['status']='COMPLETE'
        except BaseException as error:
            receipt.update(status='ERROR',error_type=type(error).__name__,detail=str(error)[:600]);errors.append(error)
        finally:
            for signum in (signal.SIGINT,signal.SIGTERM):signal.signal(signum,signal.SIG_IGN)
            if env is not None:env.pop('STRATA_API_KEY',None)
            if tunnel is not None:
                try:
                    if tunnel.poll() is None:tunnel.terminate()
                    try:tunnel.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        tunnel.kill();tunnel.wait(timeout=10)
                    receipt['owned_forward_closed']=True
                except BaseException as error:errors.append(error);receipt['owned_forward_closed']=False
            if lease is not None:
                try:
                    if lease.poll() is None:
                        lease.stdin.write(b'finish\n');lease.stdin.flush()
                    lease.stdin.close()
                except (BrokenPipeError,OSError) as error:errors.append(error)
                try:
                    receipt['lease_exit']=lease.wait(timeout=1200)
                    output.thread.join(timeout=5)
                    receipt['candidate_closed']=output.message(b'AGENTOPS_CANDIDATE_CLOSED ',1)
                    need(receipt['lease_exit']==0 and receipt['candidate_closed']['status']=='COMPLETE' and
                         receipt['candidate_closed']['owned_cleanup'] and output.error is None,'candidate cleanup or outer recovery failed')
                    if numerical and numerical['kind'] == numerical_policy.COMPOSITION_PROFILE:
                        numerical_policy.require_http_closed(receipt['candidate_closed'], numerical['kind'])
                except BaseException as error:errors.append(error)
            if before is not None:
                try:
                    after=remote_json(plan,worker_args(plan,'selected'))
                    need(stable_binding(after['binding'])==stable_binding(before['binding']),'restored production process/profile differs')
                    receipt['production_after']=after
                except BaseException as error:errors.append(error)
            try:
                receipt['sandboxes_after']=sandboxes()
                need(receipt['sandboxes_after']==receipt.get('sandboxes_before'),'owned NC sandbox cleanup differs')
                reference(plan);local_binding(plan,manifest,baseline)
            except BaseException as error:errors.append(error)
            if errors:
                receipt['status']='ERROR';receipt['qualification']='FAIL'
                receipt['errors']=[{'type':type(error).__name__,'detail':str(error)[:600]} for error in errors]
            write(out/'receipt.private.json',receipt)
    print(json.dumps({'status':receipt['status'],'qualification':receipt.get('qualification','FAIL'),
        'runs':receipt['runs'],'production_recovery_verified':bool(receipt.get('production_after')),
        'production_selected':False},sort_keys=True))
    return 0 if receipt['status']=='COMPLETE' and receipt['qualification']=='PASS' else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();os.umask(0o077)
    return window(args.plan,args.out)


if __name__=='__main__':sys.exit(main())
