#!/usr/bin/env python3
"""Owned candidate HTTP service under a separately admitted maintenance lease.

prepare is CPU staging only. serve requires inherited installed locks, stopped
production and empty KFD. This helper never selects, stops or restores production;
the owner-supplied, pinned outer lease owns those operations.
"""
import argparse
import copy
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid
import agentops_spec_policy as spec_policy
import agentops_kernel_policy as kernel_policy
import agentops_numerical_policy as numerical_policy
import agentops_head_policy as head_policy
import native_text_policy as warm_policy

HEX = re.compile('[0-9a-f]{64}\\Z')
SAFE_PATH = re.compile('/[A-Za-z0-9_./-]+\\Z')
SENSITIVE = re.compile('KEY|TOKEN|PASSWORD|SECRET|CREDENTIAL',re.I)
OBSERVER = re.compile('PROFILE|TIMING|TRACE|DUMP|CAPTURE|REPORT|DIRECT_LOG|STATE_HASH|SNAPSHOT_VERIFY|MEMORY_DEBUG|DEBUG')
MAX_JSON = 16 << 20
WARM_TRANSPORT = 'owned-container-tcp-relay-v1'
WARM_RELAY_PORT = 18080
WARM_RELAY_SOURCE = r'''
import select, socket, socketserver, sys
listen, target = map(int, sys.argv[1:])
class Relay(socketserver.BaseRequestHandler):
    def handle(self):
        with socket.create_connection(('127.0.0.1', target), timeout=10) as upstream:
            downstream = self.request
            for sock in (downstream, upstream): sock.settimeout(1900)
            peers = {downstream: upstream, upstream: downstream}
            readable = set(peers)
            while readable:
                ready, _, _ = select.select(list(readable), [], [], 1900)
                if not ready: raise TimeoutError('Owned TCP relay idle deadline')
                for source in ready:
                    block = source.recv(65536)
                    if block:
                        peers[source].sendall(block)
                    else:
                        readable.remove(source)
                        peers[source].shutdown(socket.SHUT_WR)
class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
with Server(('0.0.0.0', listen), Relay) as server:
    server.serve_forever()
'''


def need(value, why):
    if not value: raise RuntimeError(why)


def encoded(value):
    return (json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()


def digest(value): return hashlib.sha256(value).hexdigest()


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(1<<20),b''): result.update(block)
    return result.hexdigest()


def data(raw):
    def pairs(items):
        result={}
        for key,value in items:
            need(key not in result,'duplicate JSON key');result[key]=value
        return result
    def invalid(_): raise ValueError('nonfinite JSON')
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=invalid)


def load(path):
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<=MAX_JSON,'bounded regular JSON required')
    return data(path.read_bytes())


def write(path,value,*,fresh=False):
    path=Path(path)
    if fresh:
        with path.open('xb') as target: target.write(encoded(value))
        path.chmod(0o600)
    else:
        temporary=path.with_name(path.name+'.tmp');temporary.write_bytes(encoded(value));temporary.chmod(0o600);temporary.replace(path)


def path_safe(value):
    need(isinstance(value,str) and SAFE_PATH.fullmatch(value) and '..' not in Path(value).parts,'absolute YAML-safe path required')
    return value


def pin(item):
    path=Path(path_safe(item['path']))
    need(path.name!='.env' and HEX.fullmatch(item['sha256']) and path.is_file() and not path.is_symlink(), 'invalid static input pin')
    need(sha(path)==item['sha256'],'static input changed: '+path.name)
    return path


def config_delta(base,candidate,delta,policy=None,kernel_transition=None,head_transition=None,reference_only=False,numerical_transition=None,warm_text=None):
    if warm_text is not None:
        need(numerical_transition is None and kernel_transition is None and head_transition is None and
             reference_only is False and policy is not None and delta == {},
             'Warm text arithmetic requires its single explicit serving declaration')
        warm_policy.transition(base,candidate,warm_text)
        return
    if numerical_transition is not None:
        need(kernel_transition is None and head_transition is None and reference_only is False and policy is not None and
             delta==numerical_policy.config_transition(base,candidate,policy,numerical_transition),
             'Declared numerical transition differs')
        return
    if head_transition is not None:
        need(kernel_transition is None and policy is not None and
             delta==head_policy.config_transition(base,candidate,policy,head_transition,reference_only),
             'Declared head-only transition differs')
        return
    need(reference_only is False,'Reference-only profile requires its explicit head transition')
    if kernel_transition is not None:
        need(policy is not None and delta==kernel_policy.config_transition(base,candidate,policy,kernel_transition),
             'Declared Q8 kernel transition differs')
        return
    if policy is not None:
        need(delta==spec_policy.config_transition(base,candidate,policy),'Declared DFlash2 environment differs')
        return
    need(base.get('exe')=='/qualified-strata' and base.get('log')=='/dev/stderr','unexpected selected executable/log')
    need(isinstance(base.get('env'),dict) and isinstance(delta,dict),'explicit environment delta required')
    need(not set(delta)&set(base['env']),'this qualification only adds new kernel controls; existing policy controls remain fixed')
    for key,value in delta.items():
        need(re.fullmatch('STRATA_[A-Z0-9_]+',key) and not SENSITIVE.search(key) and not OBSERVER.search(key) and
             isinstance(value,str) and re.fullmatch('[-+0-9.,:eE]+',value),'invalid clean kernel environment delta')
    expected=copy.deepcopy(base);expected['env'].update(delta)
    need(candidate==expected,'candidate changes model/tokenizer/template/policy beyond declared kernel controls')


def replace_one(text,old,new):
    need(text.count(old)==1,'pinned Compose field not unique')
    return text.replace(old,new,1)


def bind_text(source,target):
    return ('      - type: bind\n        source: '+source+'\n        target: '+target+
            '\n        read_only: true\n        bind:\n          create_host_path: false\n')


def original_binds(section):
    """Read only the installed short binds and our exact readonly long form."""
    short=re.compile(r'      - (/[A-Za-z0-9_./-]+):(/[A-Za-z0-9_./-]+)(?::(?:ro|rw))?\n')
    long=re.compile(r'      - type: bind\n        source: (/[A-Za-z0-9_./-]+)\n'
                    r'        target: (/[A-Za-z0-9_./-]+)\n        read_only: true\n'
                    r'        bind:\n          create_host_path: false\n')
    result=[];offset=0
    while offset<len(section):
        match=short.match(section,offset) or long.match(section,offset)
        need(match is not None,'unexpected Compose bind syntax')
        source,target=match.groups();path_safe(source);path_safe(target)
        need(target not in {target for _,target in result},'duplicate installed Compose mount target')
        result.append((source,target));offset=match.end()
    return result


def compose_text(original,root,recipe,owner):
    p=recipe['production'];port=recipe['port']
    need('    labels:\n' not in original and '\nnetworks:' not in original,
         'existing service labels/networks require explicit staging review')
    auth=[line for line in original.splitlines() if re.match(r'^\s*STRATA_API_KEY\s*:',line)]
    need(len(auth)==1 and '${LLAMA_API_KEY' in auth[0],'retain selected Compose credential binding')
    text=replace_one(original,'    container_name: '+p['container']+'\n',
        '    container_name: "${QWEN4_LAB_NAME:?Admitted outer lease required}"\n'
        '    labels:\n      qwen4.prefill.frontier: "owned"\n'
        '      qwen4.agentops.packet: "'+owner+'"\n')
    target=WARM_RELAY_PORT if recipe.get('candidate',{}).get('warm_text') else 8080
    text=replace_one(text,'    ports: ["0.0.0.0:8080:8080"]\n',
        '    ports: ["127.0.0.1:'+str(port)+':'+str(target)+'"]\n')
    text=replace_one(text,'    restart: unless-stopped\n','    restart: "no"\n')
    image_lines=re.findall(r'^    image: .+$',text,re.M)
    need(len(image_lines)==1,'one explicit service image required')
    text=replace_one(text,image_lines[0],'    image: "'+p['image']+'"')
    text=replace_one(text,p['config']['container_path'],'/qualification-config.json')
    # Installed decode profiles also contain our exact readonly long binds.
    need(text.count('    volumes:\n')==1,'one explicit volumes section required')
    start=text.index('    volumes:\n')+len('    volumes:\n')
    end=start
    for line in text[start:].splitlines(keepends=True):
        if not line.startswith('      '):break
        end+=len(line)
    binds=original_binds(text[start:end]);converted=[]
    for source,target in binds:
        if source==p['binary']['path'] and target=='/qualified-strata':source=str(root/'candidate.native')
        converted.append(bind_text(source,target))
    text=text[:start]+''.join(converted)+text[end:]
    need(text.count('        source: '+str(root/'candidate.native')+'\n')==1,'candidate executable bind missing')
    extra=bind_text(str(root/'candidate.json'),'/qualification-config.json')
    if recipe.get('candidate',{}).get('speculative_policy'):
        for artifact in spec_policy.artifact_closure(recipe['candidate']['speculative_policy']):
            path=path_safe(artifact['path'])
            if any(recipe['candidate'].get(k) for k in ('kernel_transition','head_transition','numerical_transition','warm_text')):
                source=dict((target,source) for source,target in binds).get(path)
                need(source is not None and any(row['path']==source and row['sha256']==artifact['sha256']
                     for row in recipe['external_pins']), 'Selected DFlash2 dependency bind/pin differs')
            else:
                need(path not in {target for _,target in binds},'Duplicate DFlash2 dependency bind')
                extra+=bind_text(path,path)
    if recipe.get('candidate',{}).get('head_transition'):
        path=path_safe(recipe['candidate']['head_transition']['candidate_target'])
        need(path not in {target for _,target in binds},'Duplicate corrected target bind')
        extra+=bind_text(path,path)
    text=replace_one(text,'    healthcheck:\n',extra+'    healthcheck:\n')
    return text+'\nnetworks:\n  default:\n    labels:\n      qwen4.agentops.packet: "'+owner+'"\n'


def validate_recipe(recipe):
    need(recipe.get('schema')==1 and recipe.get('kind')=='agentops-candidate-http-recipe','recipe schema')
    p,c=recipe['production'],recipe['candidate']
    need(re.fullmatch('[A-Za-z0-9_.-]+',recipe['host']) and re.fullmatch('[A-Za-z0-9_.-]+',p['container']),'host/container names')
    need(re.fullmatch('sha256:[0-9a-f]{64}',p['image']) and isinstance(p['model'],str) and p['model'],'pinned image/model required')
    need(type(recipe['port']) is int and 1024<=recipe['port']<=65535 and recipe['port']!=8080,'distinct loopback candidate port required')
    need(re.fullmatch('[0-9a-f]{40}',p['source_commit']) and re.fullmatch('[0-9a-f]{40}',c['source_commit']),'full source identities required')
    need(HEX.fullmatch(recipe['harness_implementation_sha256']),'qualified harness identity required')
    need(set(recipe['helpers'])=={'render.py','common.py'},'current renderer helpers required')
    need({item['fd'] for item in recipe['locks']}=={8,9} and len(recipe['locks'])==2,'both inherited installed locks required')
    for item in recipe['locks']: path_safe(item['path'])
    for name in ('project_directory','credential_env_file'):path_safe(p[name])
    path_safe(p['config']['container_path'])
    for item in [p['compose'],p['config'],p['binary'],p['controller'],c['config'],c['binary'],c['build_receipt'],
                 c['native_qualification'],recipe['lease'],recipe['renderer_admission'],*recipe['helpers'].values(),
                 *recipe['external_pins']]:pin(item)
    need(recipe['external_pins'],'explicit selected frontend/dependency pins required')
    policy=c.get('speculative_policy')
    kernel=c.get('kernel_transition')
    numerical=c.get('numerical_transition')
    warm=c.get('warm_text')
    head=c.get('head_transition');reference_only=c.get('head_reference_only',False)
    config_delta(load(p['config']['path']),load(c['config']['path']),c['environment_delta'],policy,kernel,head,reference_only,numerical,warm)
    if head:
        need(c['source_commit']==p['source_commit'] and c['binary']['sha256']==p['binary']['sha256'],
             'Head qualification must preserve the selected source and actual ELF')
        head_policy.validate_files(head)
    if policy:
        for artifact in spec_policy.artifact_closure(policy):pin(artifact)
    gate=load(c['native_qualification']['path'])
    if warm:
        for role,item in (('reference',p),('candidate',c)):
            need(warm[role]['identity']=={'source_commit':item['source_commit'],
                 'elf_sha256':item['binary']['sha256'],'config_sha256':item['config']['sha256']},
                 'Warm declaration lost the actual source/ELF/config identity')
        warm_policy.state_gate(gate,warm['candidate'],reference=warm['reference']==warm['candidate'])
    elif numerical:
        numerical_policy.http_state_gate(gate,p,c,policy)
    elif head:
        identity=gate.get('identity',{});plan=identity.get('plan',{});profile=plan.get('candidate',{})
        need(gate.get('status')=='TARGET_STATE_AND_ROLLBACK_PASS' and identity.get('mode')=='state' and
             profile.get('source_commit')==c['source_commit'] and profile.get('elf_sha256')==c['binary']['sha256'] and
             plan.get('schema')=='qwen4.decode.spec-qualification.v1' and
             spec_policy.state_policy_matches(plan.get('policy'),policy,plan.get('mounts')) and
             gate.get('production_selected') is False and [arm['arm'] for arm in gate['arms']]==
             ['reference','candidate','forced-reject'], 'Head update needs completed same-head T1/state/rollback gates')
        checked=load(profile['config']);need(sha(profile['config'])==profile['config_sha256'],'Native corrected profile changed')
        head_policy.config_transition(load(p['config']['path']),checked,policy,head)
        if not reference_only:need(profile['config_sha256']==c['config']['sha256'],'Native and HTTP corrected DF profile differ')
        reference=load(plan['reference']['config'])
        need(sha(plan['reference']['config'])==plan['reference']['config_sha256'] and
             spec_policy.option(reference['args'],'--native')==head['candidate_target'] and
             spec_policy.option(reference['args'],'--native-dense-gguf')==head['candidate_target'],
             'Native reference is not the same corrected head')
    elif policy:
        identity=gate.get('identity',{});plan=identity.get('plan',{});profile=plan.get('candidate',{})
        need(gate.get('status')=='TARGET_STATE_AND_ROLLBACK_PASS' and identity.get('mode')=='state' and
             profile.get('source_commit')==c['source_commit'] and profile.get('elf_sha256')==c['binary']['sha256'] and
             profile.get('config_sha256')==c['config']['sha256'] and
             spec_policy.state_policy_matches(plan.get('policy'),policy,plan.get('mounts')) and
             gate.get('production_selected') is False and [arm['arm'] for arm in gate['arms']]==
             ['reference','candidate','forced-reject'],'DFlash2 needs completed source/ELF/config-bound state and rollback gates')
        if kernel:
            reference=plan.get('reference',{})
            need(plan.get('schema')==kernel_policy.NATIVE_SCHEMA and plan.get('kernel_transition')==kernel and
                 reference.get('source_commit')==p['source_commit'] and reference.get('elf_sha256')==p['binary']['sha256'] and
                 reference.get('config_sha256')==p['config']['sha256'] and
                 all(plan[key].get('spec')==8 and plan[key].get('drafter')=='dflash2' for key in ('reference','candidate')),
                 'Kernel state gate must bind selected DFlash8 and the exact Q8 transition')
        else:
            need('kernel_transition' not in plan,'Kernel state proof requires explicit HTTP transition')
    else:
        need(gate.get('status')=='PASS' and gate.get('source_commit')==c['source_commit'] and
             gate.get('elf_sha256')==c['binary']['sha256'],'candidate needs a source/ELF-bound native qualification receipt')
    build_path=Path(c['build_receipt']['path']);need(build_path.stat().st_size<=MAX_JSON,'build receipt bound')
    build=build_path.read_text()
    need(c['source_commit'] in build and c['binary']['sha256'] in build,'build receipt lacks canonical source/ELF binding')
    with Path(c['binary']['path']).open('rb') as binary:need(binary.read(4)==b'\x7fELF','candidate must be an actual ELF')
    admission=load(recipe['renderer_admission']['path'])
    need(admission.get('status')=='PASS' and admission['renderer']['context']==350000 and
         admission['renderer']['env_to_user'] is False,'actual selected renderer admission required')


def prepare(recipe_path,out):
    recipe=load(recipe_path);validate_recipe(recipe)
    out=Path(out).resolve();path_safe(str(out));need(not out.exists() and out.parent.is_dir(),'fresh packet under existing parent required')
    need(not out.is_relative_to(Path(recipe['production']['project_directory']).resolve()),'packet must be outside production selection tree')
    out.mkdir(mode=0o700);owner=uuid.uuid4().hex
    sources={'candidate.native':recipe['candidate']['binary']['path'],'candidate.json':recipe['candidate']['config']['path'],
             'lease.sh':recipe['lease']['path'],'build-receipt.json':recipe['candidate']['build_receipt']['path'],
             'native-qualification.json':recipe['candidate']['native_qualification']['path'],
             'renderer-admission.json':recipe['renderer_admission']['path'],
             'agentops_http_candidate.py':str(Path(__file__).resolve()),
             'agentops_http_container.py':str(Path(__file__).with_name('agentops_http_container.py').resolve()),
             'agentops_spec_policy.py':str(Path(__file__).with_name('agentops_spec_policy.py').resolve()),
             'agentops_kernel_policy.py':str(Path(__file__).with_name('agentops_kernel_policy.py').resolve())}
    sources['agentops_head_policy.py']=str(Path(__file__).with_name('agentops_head_policy.py').resolve())
    sources['agentops_numerical_policy.py']=str(Path(__file__).with_name('agentops_numerical_policy.py').resolve())
    sources['agentops_hc_bank_witness.py']=str(Path(__file__).with_name('agentops_hc_bank_witness.py').resolve())
    sources['native_text_policy.py']=str(Path(__file__).with_name('native_text_policy.py').resolve())
    sources.update({name:row['path'] for name,row in recipe['helpers'].items()})
    for name,path in sources.items():shutil.copyfile(path,out/name)
    original=Path(recipe['production']['compose']['path']).read_text()
    (out/'candidate.compose.yaml').write_text(compose_text(original,out,recipe,owner))
    manifest={'schema':1,'kind':'agentops-owned-http-packet','packet_id':owner,'recipe':recipe,
              'recipe_sha256':sha(recipe_path),'files':{name:sha(out/name) for name in sources},
              'compose_sha256':sha(out/'candidate.compose.yaml'),'production_selected':False}
    write(out/'manifest.private.json',manifest,fresh=True)
    external=[recipe['production'][name] for name in ('compose','config','binary','controller')]+recipe['external_pins']
    if recipe['candidate'].get('speculative_policy'):
        external.extend(spec_policy.artifact_closure(recipe['candidate']['speculative_policy']))
    if recipe['candidate'].get('head_transition'):
        external.extend(recipe['candidate']['head_transition'][key] for key in ('graft','proof'))
    with (out/'pins.sha256').open('x') as pins:
        for path in sorted(p for p in out.iterdir() if p.is_file() and p.name!='pins.sha256'):
            pins.write(sha(path)+'  '+path.name+'\n')
        for item in external:pins.write(item['sha256']+'  '+item['path']+'\n')
    for path in out.iterdir():
        if path.is_file():path.chmod(0o555 if path.name=='candidate.native' else 0o444)
    print(json.dumps({'status':'PREPARED_CPU_ONLY','manifest_sha256':sha(out/'manifest.private.json'),
                      'packet':str(out),'production_selected':False}))


def check_pins(root):
    for line in (root/'pins.sha256').read_text().splitlines():
        expected,name=line.split('  ',1);need(HEX.fullmatch(expected),'pin digest')
        path=Path(name)
        if not path.is_absolute():need(path.name==name and name not in ('.','..'),'pin path');path=root/path
        need(path.is_file() and sha(path)==expected,'packet or installed selection pin changed: '+path.name)
    manifest=load(root/'manifest.private.json')
    need(manifest.get('kind')=='agentops-owned-http-packet' and manifest.get('schema')==1,'packet schema')
    if manifest['recipe']['candidate'].get('head_transition'):
        head_policy.validate_files(manifest['recipe']['candidate']['head_transition'])
    return manifest


def run(argv,*,timeout=30,input=None):
    result=subprocess.run(argv,input=input,capture_output=True,timeout=timeout)
    need(len(result.stdout)<=MAX_JSON and len(result.stderr)<=1<<20,'subprocess evidence bound')
    return result


def inspect(kind,name):
    argv=['docker','inspect','--type','container',name] if kind=='container' else ['docker','network','inspect',name]
    result=run(argv,timeout=15)
    if result.returncode==0:
        values=data(result.stdout);need(len(values)==1,'ambiguous Docker identity');return values[0]
    errors={prefix+label+': '+name.lower() for prefix in ('error: ','error response from daemon: ')
            for label in (('no such object','no such container') if kind=='container' else ('no such network',))}
    if kind=='network':errors.add('error response from daemon: network '+name.lower()+' not found')
    need(result.returncode==1 and result.stdout.strip()==b'[]' and result.stderr.decode().strip().lower() in errors,
         'Docker inspection unavailable; absence not established')
    return None


def owned(state,name,packet_id,identity=None):
    labels=state.get('Config',{}).get('Labels',{}) if state else {}
    return bool(state and state.get('Name')=='/'+name and labels.get('qwen4.prefill.frontier')=='owned' and
                labels.get('qwen4.agentops.packet')==packet_id and (identity is None or state.get('Id')==identity))


def network_owned(state,name,packet_id,identity=None):
    labels=state.get('Labels',{}) if state else {}
    return bool(state and state.get('Name')==name+'_default' and labels.get('com.docker.compose.project')==name and
                labels.get('com.docker.compose.network')=='default' and labels.get('qwen4.agentops.packet')==packet_id and
                (identity is None or state.get('Id')==identity))


def declared_bind_mounts(root,manifest):
    # Compose 2.40 omits false create_host_path values from its JSON model.
    # Prove the explicit false policy from the pinned source, then compare the
    # complete resolved mount map. Absence alone is never policy evidence.
    path=root/'candidate.compose.yaml'
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<=MAX_JSON and
         sha(path)==manifest.get('compose_sha256'),'pinned Compose source required')
    inside=False;sections=0;lines=[]
    for line in path.read_text().splitlines(keepends=True):
        if line=='    volumes:\n':inside=True;sections+=1;continue
        if inside and line.strip() and not line.startswith('      '):inside=False
        if inside:lines.append(line)
    block=''.join(lines)
    pattern=(r'      - type: bind\n        source: (/[A-Za-z0-9_./-]+)\n'
             r'        target: (/[A-Za-z0-9_./-]+)\n        read_only: true\n'
             r'        bind:\n          create_host_path: false\n')
    rows=re.findall(pattern,block)
    need(sections==1 and rows and block==''.join(bind_text(source,target) for source,target in rows),
         'every pinned source bind must explicitly refuse writes and host-path creation')
    mounts={target:path_safe(source) for source,target in rows}
    need(len(mounts)==len(rows),'duplicate declared bind target')
    return mounts


def effective_compose(document,name,manifest,root):
    declared=declared_bind_mounts(root,manifest)
    need(set(document.get('services',{}))=={'strata'} and not document.get('volumes') and
         set(document.get('networks',{}))=={'default'},'only one service and its owned default network admitted')
    need(not document['networks']['default'].get('external') and
         document['networks']['default'].get('labels',{}).get('qwen4.agentops.packet')==manifest['packet_id'],
         'external/unowned network not admitted')
    service=document['services']['strata'];p=manifest['recipe']['production']
    need(service['container_name']==name and service['image']==p['image'] and service.get('restart')=='no' and
         not service.get('depends_on') and not service.get('network_mode'),'unexpected Compose service policy')
    labels=service['labels'];need(labels['qwen4.prefill.frontier']=='owned' and labels['qwen4.agentops.packet']==manifest['packet_id'],'Compose owner labels')
    ports=service.get('ports',[])
    target=WARM_RELAY_PORT if manifest['recipe'].get('candidate',{}).get('warm_text') else 8080
    need(len(ports)==1 and ports[0].get('host_ip')=='127.0.0.1' and int(ports[0]['published'])==manifest['recipe']['port'] and
         ports[0]['target']==target and ports[0].get('protocol','tcp')=='tcp','HTTP must publish only the declared loopback port')
    volumes=service.get('volumes',[])
    need(volumes and all(v.get('type')=='bind' and v.get('read_only') is True and
         isinstance(v.get('bind',{}),dict) and
         not set(v.get('bind',{}))-{'create_host_path'} and
         v.get('bind',{}).get('create_host_path',False) is False for v in volumes),
         'all host binds must be read-only and refuse missing host paths')
    binds={v['target']:v['source'] for v in volumes};need(len(binds)==len(volumes),'duplicate mount target')
    need(binds==declared,'resolved binds differ from the pinned explicit mount policy')
    need(binds.get('/qualified-strata')==str(root/'candidate.native') and binds.get('/qualification-config.json')==str(root/'candidate.json'),'candidate executable/config mounts')
    need(bool(service.get('environment',{}).get('STRATA_API_KEY')),'selected Compose authentication binding did not resolve')


def numerical_bank_implementation(root,manifest):
    """Resolve the complete owned profile, including retained reference controls."""
    config=root/'candidate.json'
    need(sha(config)==manifest['recipe']['candidate']['config']['sha256'],
         'Owned numerical candidate config changed')
    warm=manifest['recipe']['candidate'].get('warm_text')
    if warm:
        return warm_policy.profile(load(config)['env'],warm['candidate']['math_profile'])['implementation']
    return numerical_policy.resolved_implementation(load(config)['env'])


def helper_payload(root,manifest,action,role,record=None):
    recipe=manifest['recipe'];identity=recipe['production'] if role=='production' else recipe['candidate']
    result={'action':action,'helpers':{name:(root/name).read_text() for name in ('render.py','common.py')},
            'helper_sha256':{name:manifest['files'][name] for name in ('render.py','common.py')},
            'expected_renderer':load(root/'renderer-admission.json')['renderer'],
            'config_sha256':identity['config']['sha256'],'elf_sha256':identity['binary']['sha256'],
            'model':recipe['production']['model'],
            'environment_delta':{} if role=='production' else recipe['candidate']['environment_delta']}
    if recipe['candidate'].get('warm_text'):
        result['helpers']['native_text_policy.py']=(root/'native_text_policy.py').read_text()
        result['helper_sha256']['native_text_policy.py']=manifest['files']['native_text_policy.py']
        result.update(warm_text=recipe['candidate']['warm_text'],warm_role='reference' if role=='production' else 'candidate',
                      reference_config=load(recipe['production']['config']['path']))
    elif recipe['candidate'].get('head_transition'):
        t1=role=='candidate' and recipe['candidate'].get('head_reference_only',False)
        result.update(architecture_profile=head_policy.T1_PROFILE if t1 else head_policy.PROFILE,
                      reference_config=load(recipe['production']['config']['path']),
                      head_transition=recipe['candidate']['head_transition'],head_candidate=role=='candidate')
    elif recipe['candidate'].get('numerical_transition'):
        result.update(architecture_profile=recipe['candidate']['numerical_transition']['kind'],
                      reference_config=load(recipe['production']['config']['path']))
        context=numerical_policy.reference_context(recipe['candidate']['numerical_transition'])
        if context is not None:
            production=recipe['production']
            numerical_policy.require_reference_identity({'source_commit':production['source_commit'],
                'elf_sha256':production['binary']['sha256'],'config_sha256':production['config']['sha256']},context)
            result['numerical_reference_context']=context
    elif recipe['candidate'].get('kernel_transition'):
        result.update(architecture_profile=recipe['candidate']['kernel_transition']['kind'],
                      reference_config=load(recipe['production']['config']['path']))
    elif role=='candidate' and recipe['candidate'].get('speculative_policy'):
        result.update(architecture_profile=recipe['candidate']['speculative_policy']['kind'],
                      reference_config=load(recipe['production']['config']['path']))
    if record is not None:result.update(record=record,package_sha256=digest(encoded(record)))
    return result


def cpu_helper(root,manifest,cid,role,action,record=None):
    config=manifest['recipe']['production']['config']['container_path'] if role=='production' else '/qualification-config.json'
    env=['/usr/bin/env','-i','PATH=/usr/local/bin:/usr/bin:/bin','HOME=/tmp','LANG=C.UTF-8','PYTHONDONTWRITEBYTECODE=1'] if action=='render' else ['/usr/bin/env','PYTHONDONTWRITEBYTECODE=1']
    payload=encoded(helper_payload(root,manifest,action,role,record));need(len(payload)<=MAX_JSON,'CPU helper payload bound')
    result=run(['docker','exec','-i',cid,*env,'python3','-B','-c',(root/'agentops_http_container.py').read_text(),config],
               input=payload,timeout=210)
    value=data(result.stdout)
    need(result.returncode==0 and value.get('status')=='PASS','CPU actual renderer/profile refused: '+str(value.get('error_type',''))+': '+str(value.get('detail',''))[:600])
    return value


def snapshot(root,manifest,name,cid):
    state=inspect('container',name)
    need(owned(state,name,manifest['packet_id'],cid) and state['State']['Running'] and
         state['Image']==manifest['recipe']['production']['image'],'candidate ownership/image/state changed')
    need(state['State'].get('Health',{}).get('Status')=='healthy','candidate not healthy')
    if manifest['recipe'].get('candidate',{}).get('warm_text'):warm_port_bindings(state,manifest['recipe'])
    return cpu_helper(root,manifest,cid,'candidate','probe')['binding']


def selected_state(manifest,cid=None):
    p=manifest['recipe']['production'];state=inspect('container',p['container'])
    need(state and (cid is None or state['Id']==cid) and state['State']['Running'] and
         state['State'].get('Health',{}).get('Status')=='healthy' and state['Image']==p['image'],
         'selected production container identity/health differs')
    argv=state['Config']['Cmd'];need(argv.count('--config')==1 and
        argv[argv.index('--config')+1]==p['config']['container_path'],'selected production config differs')
    return state


def selected(root,expected_manifest):
    need(sha(root/'manifest.private.json')==expected_manifest,'remote manifest changed')
    manifest=check_pins(root);state=selected_state(manifest)
    binding=cpu_helper(root,manifest,state['Id'],'production','probe')['binding']
    selected_state(manifest,state['Id']);check_pins(root)
    print(json.dumps({'status':'PASS','container_id':state['Id'],'model':manifest['recipe']['production']['model'],
                      'binding':binding},sort_keys=True,separators=(',',':')))


def lock_binding(fd_number,path):
    fd=os.fstat(fd_number);installed=Path(path).stat()
    need((fd.st_dev,fd.st_ino)==(installed.st_dev,installed.st_ino),'inherited lock descriptor differs')
    info=Path('/proc/self/fdinfo/'+str(fd_number)).read_text()
    need(re.search(r'^lock:\s+\d+:\s+FLOCK\s+ADVISORY\s+WRITE\s+',info,re.M),
         'inherited descriptor does not hold the installed exclusive flock')


def lease(root,manifest):
    recipe=manifest['recipe'];name=os.environ.get('QWEN4_LAB_NAME','')
    need(Path.cwd().resolve()==root and socket.gethostname().split('.')[0]==recipe['host'],'wrong packet cwd/host')
    need(re.fullmatch('qwen4-prefill-frontier-[0-9]+',name),'admitted outer lease marker required')
    for row in recipe['locks']:
        lock_binding(row['fd'],row['path'])
    need(not list(Path('/sys/class/kfd/kfd/proc').iterdir()),'KFD must be empty before candidate launch')
    production=inspect('container',recipe['production']['container'])
    need(production is None or not production['State']['Running'],'outer lease must stop production first')
    need(inspect('container',name) is None and inspect('network',name+'_default') is None,'owned resource name already occupied')
    return name


def retain_candidate_diagnostics(root,name,manifest,cid):
    """Keep private native/frontend output before owned Docker removal.

    Do not serialize Config/Env or resolved Compose credentials. This bounded
    post-run read does not add an observer to the engine timing path.
    """
    state=inspect('container',name)
    if state is None:return {'status':'ABSENT'}
    need(owned(state,name,manifest['packet_id'],cid),'refuse diagnostics for foreign/replaced container')
    result=run(['docker','logs','--timestamps','--tail','2000',state['Id']],timeout=15)
    log=root/'candidate.container.private.log'
    raw=result.stdout+b'\n--- docker stderr ---\n'+result.stderr
    with log.open('xb') as target:target.write(raw)
    log.chmod(0o600)
    status=state.get('State',{})
    receipt={'status':'RETAINED','container_id':state['Id'],'docker_logs_exit':result.returncode,
             'container_state':{key:status.get(key) for key in
                 ('Status','Running','ExitCode','OOMKilled','Error','StartedAt','FinishedAt')},
             'health':status.get('Health',{}).get('Status'),
             'log':{'path':str(log),'sha256':digest(raw),'bytes':len(raw)}}
    write(root/'candidate-diagnostics.private.json',receipt,fresh=True)
    return receipt


def cleanup(name,manifest,cid,network_id):
    state=inspect('container',name)
    if state is not None:
        need(owned(state,name,manifest['packet_id'],cid),'refuse cleanup of foreign/replaced container')
        need(run(['docker','rm','-f',state['Id']],timeout=25).returncode==0,'owned container removal failed')
    need(inspect('container',name) is None,'owned container remains')
    network=inspect('network',name+'_default')
    if network is not None:
        need(network_owned(network,name,manifest['packet_id'],network_id) and not network.get('Containers'),
             'foreign network/attached container; cleanup refused')
        need(run(['docker','network','rm',network['Id']],timeout=15).returncode==0,'owned network removal failed')
    need(inspect('network',name+'_default') is None,'owned network remains')
    deadline=time.monotonic()+30
    while list(Path('/sys/class/kfd/kfd/proc').iterdir()) and time.monotonic()<deadline:time.sleep(.25)
    need(not list(Path('/sys/class/kfd/kfd/proc').iterdir()),'KFD remains; outer lease retains recovery responsibility')


def warm_port_bindings(state,recipe):
    key=str(WARM_RELAY_PORT)+'/tcp'
    binding=[{'HostIp':'127.0.0.1','HostPort':str(recipe['port'])}]
    need(state['HostConfig']['PortBindings']=={key:binding} and
         state['NetworkSettings']['Ports'].get(key)==binding and
         all(not value for name,value in state['NetworkSettings']['Ports'].items() if name!=key),
         'Actual owned warm TCP port bindings differ')


def start_warm_relay(manifest,cid):
    """Raw TCP only; owned CID cleanup also owns this relay's lifetime."""
    recipe=manifest['recipe']
    state=inspect('container',cid)
    need(state and state['Id']==cid,'Warm relay container changed')
    warm_port_bindings(state,recipe)
    started=run(['docker','exec','-d',cid,'python3','-B','-c',WARM_RELAY_SOURCE,
                 str(WARM_RELAY_PORT),'8080'],timeout=15)
    need(started.returncode==0,'Owned TCP relay failed to start')
    deadline=time.monotonic()+20
    while True:
        connection=http.client.HTTPConnection('127.0.0.1',recipe['port'],timeout=2)
        try:
            connection.request('GET','/v1/models')
            response=connection.getresponse()
            need(response.status==401,'Actual host TCP route did not reach the authenticated server')
            response.read(4096)
            return {'kind':WARM_TRANSPORT,'host':'127.0.0.1','port':recipe['port'],
                    'container_port':WARM_RELAY_PORT,'upstream':'127.0.0.1:8080',
                    'host_unauthenticated_status':401,'container_id':cid}
        except (OSError,http.client.HTTPException):
            need(time.monotonic()<deadline,'Actual owned host TCP route startup deadline')
            time.sleep(.1)
        finally:connection.close()


def serve(root,expected_manifest,startup_timeout,hold_timeout):
    need(sha(root/'manifest.private.json')==expected_manifest,'frozen remote manifest changed')
    manifest=check_pins(root);name=lease(root,manifest)
    need(not (root/'candidate-lifecycle.private.json').exists(),'fresh candidate output required')
    recipe=manifest['recipe'];p=recipe['production']
    cmd=['docker','compose','--env-file',p['credential_env_file'],'--project-directory',p['project_directory'],
         '-p',name,'-f',str(root/'candidate.compose.yaml')]
    # Resolve credentials only inside Compose's captured memory; never write the
    # rendered Compose or an environment to logs, receipts or the SSH stream.
    resolved=run(cmd+['config','--format','json'],timeout=30)
    need(resolved.returncode==0,'Compose configuration refused')
    effective_compose(data(resolved.stdout),name,manifest,root)
    del resolved
    with socket.socket() as reservation:reservation.bind(('127.0.0.1',recipe['port']))
    row={'status':'STARTING','packet_id':manifest['packet_id'],'manifest_sha256':expected_manifest,
         'candidate_source_commit':recipe['candidate']['source_commit'],'candidate_elf_sha256':recipe['candidate']['binary']['sha256'],
         'config_sha256':recipe['candidate']['config']['sha256'],'production_selected':False}
    write(root/'candidate-lifecycle.private.json',row,fresh=True)
    cid=network_id=None;attempted=False
    def interrupted(signum,_frame):raise KeyboardInterrupt('candidate worker signal '+str(signum))
    for signum in (signal.SIGINT,signal.SIGTERM):signal.signal(signum,interrupted)
    try:
        attempted=True
        started=run(cmd+['up','-d','--no-build','--pull','never','strata'],timeout=120)
        need(started.returncode==0,'owned candidate startup command failed')
        state=inspect('container',name);need(owned(state,name,manifest['packet_id']),'started candidate ownership differs');cid=state['Id']
        network=inspect('network',name+'_default');need(network_owned(network,name,manifest['packet_id']),'created network ownership differs');network_id=network['Id']
        deadline=time.monotonic()+startup_timeout
        while True:
            state=inspect('container',name)
            need(owned(state,name,manifest['packet_id'],cid) and state['State']['Running'],'candidate exited/replaced during startup')
            if state['State'].get('Health',{}).get('Status')=='healthy':break
            need(time.monotonic()<deadline,'candidate startup deadline');time.sleep(1)
        before=snapshot(root,manifest,name,cid);check_pins(root)
        if recipe['candidate'].get('warm_text'):
            row['warm_transport']=start_warm_relay(manifest,cid)
        numerical_banks={}
        bank_implementation=(numerical_bank_implementation(root,manifest) if
            recipe['candidate'].get('numerical_transition') or recipe['candidate'].get('warm_text') else None)
        if bank_implementation is not None:
            bank_deadline=min(deadline,time.monotonic()+10)
            while True:
                logs=run(['docker','logs',cid],timeout=30)
                need(logs.returncode==0,'Numerical startup log unavailable')
                raw=logs.stdout+logs.stderr
                need(len(raw)<=MAX_JSON,'Numerical startup log exceeds evidence bound')
                if numerical_policy.bank_log_ready(raw.decode('utf-8'),bank_implementation):break
                need(time.monotonic()<bank_deadline,'Numerical startup footer missing')
                time.sleep(.1)
            (root/'numerical-bank-startup.private.log').write_bytes(raw)
            banks=numerical_policy.bank_witness(raw.decode('utf-8'),bank_implementation)
            if recipe['candidate'].get('warm_text'):
                warm_policy.bank_summary(banks,recipe['candidate']['warm_text']['candidate']['math_profile'])
            numerical_banks={'numerical_resident_banks':banks,
                             'numerical_bank_log_sha256':digest(raw)}
            row.update(numerical_banks)
        row.update(status='READY',container_id=cid,network_id=network_id,before=before)
        write(root/'candidate-lifecycle.private.json',row)
        print('AGENTOPS_CANDIDATE_READY '+json.dumps({'container_id':cid,'name':name,'packet_id':manifest['packet_id'],
              'port':recipe['port'],'binding':before,'source_commit':recipe['candidate']['source_commit'],
              **({'warm_transport':row['warm_transport']} if 'warm_transport' in row else {}),
              **numerical_banks},sort_keys=True),flush=True)
        deadline=time.monotonic()+hold_timeout
        while True:
            need(time.monotonic()<deadline,'candidate control deadline')
            if not select.select([sys.stdin],[],[],min(1,max(0,deadline-time.monotonic())))[0]:continue
            line=sys.stdin.readline(256)
            need(line=='finish\n','supervisor disconnected or unexpected control command')
            break
        after=snapshot(root,manifest,name,cid)
        need(after==before,'candidate native process/profile changed during qualification')
        if recipe['candidate'].get('numerical_transition', {}).get('kind') in numerical_policy.BODY_PROFILES:
            logs=run(['docker','logs',cid],timeout=30)
            need(logs.returncode==0 and len(logs.stdout+logs.stderr)<=MAX_JSON,'Composition consumer log unavailable or oversized')
            raw=logs.stdout+logs.stderr
            (root/'numerical-runtime.private.log').write_bytes(raw)
            implementation=numerical_policy.BODY_IMPLEMENTATIONS[recipe['candidate']['numerical_transition']['kind']]
            row['numerical_runtime_witness']=numerical_policy.runtime_witness(raw.decode('utf-8'),implementation)
            row['numerical_runtime_log_sha256']=digest(raw)
        check_pins(root);row.update(status='COMPLETE',after=after)
    except BaseException as error:
        row.update(status='FAIL',error_type=type(error).__name__,detail=str(error)[:600]);raise
    finally:
        if attempted:
            try:row['diagnostics']=retain_candidate_diagnostics(root,name,manifest,cid)
            except BaseException as error:
                # Lost diagnostics must not block cleanup or selected recovery.
                row['diagnostics']={'status':'UNAVAILABLE','error_type':type(error).__name__,
                                    'detail':str(error)[:600]}
        try:
            if attempted:cleanup(name,manifest,cid,network_id)
            row['owned_cleanup']=True
        except BaseException:
            row['owned_cleanup']=False;row['status']='FAIL';raise
        finally:write(root/'candidate-lifecycle.private.json',row)
    closed={'status':row['status'],'owned_cleanup':row['owned_cleanup'],'production_selected':False}
    if 'numerical_runtime_witness' in row:
        closed.update(numerical_runtime_witness=row['numerical_runtime_witness'],numerical_runtime_log_sha256=row['numerical_runtime_log_sha256'])
    print('AGENTOPS_CANDIDATE_CLOSED '+json.dumps(closed),flush=True)


def witness(root,expected_manifest,role,cid):
    need(sha(root/'manifest.private.json')==expected_manifest,'remote manifest changed')
    manifest=check_pins(root);p=manifest['recipe']['production']
    if role=='production':
        selected_state(manifest,cid)
    else:
        lifecycle=load(root/'candidate-lifecycle.private.json')
        need(lifecycle['status']=='READY' and lifecycle['container_id']==cid,'candidate worker is not ready')
        state=inspect('container',cid)
        need(owned(state,state['Name'][1:],manifest['packet_id'],cid),'candidate ownership differs')
    before=cpu_helper(root,manifest,cid,role,'probe')['binding']
    raw=sys.stdin.buffer.read(MAX_JSON+1);need(len(raw)<=MAX_JSON,'frozen replay bound')
    result=cpu_helper(root,manifest,cid,role,'render',data(raw))
    after=cpu_helper(root,manifest,cid,role,'probe')['binding']
    need(after==before,'native process/profile changed during CPU witness')
    check_pins(root)
    print(json.dumps({'status':'PASS','binding':before,'witness':result['witness']},sort_keys=True,separators=(',',':')))


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare');p.add_argument('--recipe',required=True);p.add_argument('--out',required=True)
    for action in ('serve','witness','selected'):
        p=sub.add_parser(action);p.add_argument('--packet',required=True);p.add_argument('--manifest-sha256',required=True)
        if action=='serve':
            p.add_argument('--startup-timeout',type=int,default=900);p.add_argument('--hold-timeout',type=int,default=5700)
        elif action=='witness':
            p.add_argument('--role',choices=('production','candidate'),required=True);p.add_argument('--container-id',required=True)
    args=parser.parse_args();os.umask(0o077)
    if args.action=='prepare':prepare(args.recipe,args.out)
    elif args.action=='serve':
        need(30<=args.startup_timeout<=900 and 1<=args.hold_timeout<=5700,'bounded worker deadlines required')
        serve(Path(args.packet).resolve(),args.manifest_sha256,args.startup_timeout,args.hold_timeout)
    elif args.action=='witness':witness(Path(args.packet).resolve(),args.manifest_sha256,args.role,args.container_id)
    else:selected(Path(args.packet).resolve(),args.manifest_sha256)


if __name__=='__main__':main()
