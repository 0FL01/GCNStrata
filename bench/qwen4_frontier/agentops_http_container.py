"""Trusted CPU probe/witness inside an explicitly owned inference container.

No native process is created. Rendering uses the packaged, byte-pinned current
AgentOps renderer and the actual selected /src and tokenizer. Only probe mode
reads the existing container credential, exclusively for local status requests.
"""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import runpy
import signal
import stat
import sys
import tempfile
import urllib.error
import urllib.request

LIMIT = 16 << 20
SOURCE = Path('/src')
SENSITIVE = re.compile('KEY|TOKEN|PASSWORD|SECRET|CREDENTIAL', re.I)
OBSERVER = re.compile('PROFILE|TIMING|TRACE|DUMP|CAPTURE|REPORT|DIRECT_LOG|STATE_HASH|SNAPSHOT_VERIFY|MEMORY_DEBUG|DEBUG')
OBSERVER_ENV = {'ROCP_TOOL_ATTACH','ROCPROFILER_TOOL_LIBRARIES','HIP_TRACE_API','AMD_LOG_LEVEL',
                'ROCBLAS_LAYER','TENSILE_DB','HIP_LAUNCH_BLOCKING','AMD_SERIALIZE_KERNEL','AMD_SERIALIZE_COPY'}
INFO_FIELDS = ('context','kv','expert_slots','spec','mtp_max','prefill_cap','prefill_stages',
               'prefill_pipe','pipeline_windows')
MTP_ANNEX_PROFILE = 'qwen4-dflash2-selected-mtp1207-annex-v1'
NUMERICAL_PROFILE = 'qwen4-q4k-affine-w4a8-v1'
W4A4_PROFILE = 'qwen4-expert-affine-w4a4-midpoint-v1'
DENSE_PROFILE = 'qwen4-dense-w4a8-decode-w4f16-prefill-v1'
ROUTER_PROFILE = 'qwen4-router-f32-softmax-top8-v1'
COMPOSITION_PROFILE = 'qwen4-native-body-composition-v1'
COMPOSITION_DELTA = {'STRATA_Q4_NATIVE_COMPOSITION': '1', 'STRATA_Q4_W4A4': 'g16-g32pp',
                     'STRATA_Q4_HC_DOT2': '2', 'STRATA_Q4_DENSE_W4': '1', 'STRATA_Q4_ROUTER_F32': '1'}
ORIGINAL_DENSE_PROFILE = 'qwen4-native-body-original-dense-v1'
ORIGINAL_DENSE_DELTA = {'STRATA_Q4_NATIVE_COMPOSITION': 'dense-q8', 'STRATA_Q4_HC_DOT2': '2',
                         'STRATA_Q4_DENSE_W4': '0', 'STRATA_Q4_ROUTER_F32': '1'}
ORIGINAL_DENSE_E12_DELTA = dict(ORIGINAL_DENSE_DELTA, STRATA_Q4_W4A4='g16-g32pp')
ORIGINAL_DENSE_E12_REFERENCE = {
    'kind': 'qwen4-restored-e12-reference-v1',
    'identity': {
        'source_commit': 'e12e899feb9d40353267c149f2876946aa184e56',
        'elf_sha256': 'ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2',
        'config_sha256': '860168c06d5ca213d7853bf7291dfe827617c5cd00117364eead536f5f75b37a',
    },
}
W4A4_G16_PROFILE = 'qwen4-expert-affine-w4a4-g16-midpoint-v2'
W4A4_PHASE_PROFILE = 'qwen4-expert-affine-w4a4-g16-decode-g32-prefill-v3'
W4A4_CONTROLS = {W4A4_PROFILE: '1', W4A4_G16_PROFILE: 'g16', W4A4_PHASE_PROFILE: 'g16-g32pp',
                 'qwen4-expert-affine-w4a4-phase-coeff16-rne-v1': 'g16-g32pp-coeff16',
                 'qwen4-expert-phase-front32-iq4xs-affine16-v1': 'g16-g32pp-front32',
                 'qwen4-expert-phase-front32-coeff16-rne-v1': 'g16-g32pp-front32-coeff16'}
# This probe is copied into the owned container without importing host helpers.
# Tests keep this closed set equal to the separate admission module's contracts.
KERNEL_DELTAS = {
    'qwen4-dflash2-q8-kernel-v1': {'STRATA_Q4_Q8_POLICY':'1'},
    'qwen4-dflash2-hc-direct-kernel-v1': {'STRATA_Q4_HC_DIRECT':'1'},
    'qwen4-dflash2-ep-window-kernel-v1': {'STRATA_Q4_EP_WINDOW':'1'},
    'qwen4-dflash2-ep-window-hc-direct-kernel-v1': {'STRATA_Q4_EP_WINDOW':'1','STRATA_Q4_HC_DIRECT':'1'},
    'qwen4-dflash2-width-cost-v1': {'STRATA_DFLASH2_COST_BY_WIDTH':'1'},
    'qwen4-dflash2-ep2-window-kernel-v1': {'STRATA_Q4_EP_WINDOW':'1','STRATA_Q4_EP_RANKS':'2'},
    'qwen4-dflash2-kquant-reuse-kernel-v1': {'STRATA_Q4_KQUANT_REUSE':'1'},
    'qwen4-dflash2-selective-tp-kernel-v1': {'STRATA_Q4_TP_SELECTIVE':'1'},
    'qwen4-dflash2-micro-pipeline2-kernel-v1': {'STRATA_Q4_MICROPIPE':'2'},
    'qwen4-dflash2-micro-pipeline4-kernel-v1': {'STRATA_Q4_MICROPIPE':'4'},
}
HEAD_PROFILE='qwen4-dflash2-multilingual-head-v1'
HEAD_T1_PROFILE='qwen4-multilingual-head-t1-reference-v1'


def normalize_head(argv,env,base_argv,base_env,transition,reference_only,candidate):
    need(isinstance(transition,dict) and transition.get('kind')==HEAD_PROFILE and
         type(reference_only) is bool and type(candidate) is bool,'Explicit head reference binding required')
    old,new=transition['reference_target'],transition['candidate_target']
    need(old!=new and all(isinstance(p,str) and re.fullmatch('/[A-Za-z0-9_./-]+',p) and
         '..' not in Path(p).parts for p in (old,new)),'Head target path differs')
    expected_argv=list(base_argv);expected_env=dict(base_env)
    for key in ('--native','--native-dense-gguf','--spec'):
        need(expected_argv.count(key)==1 and expected_argv.index(key)+1<len(expected_argv),'Unique head runtime option required')
    need(expected_env.get('STRATA_DFLASH2_TARGET')==old and
         expected_argv[expected_argv.index('--spec')+1]=='8','Selected head reference is not DFlash8')
    for key in ('--native','--native-dense-gguf'):
        need(expected_argv[expected_argv.index(key)+1]==old,'Head reference target binding differs')
        if candidate:expected_argv[expected_argv.index(key)+1]=new
    if candidate:expected_env['STRATA_DFLASH2_TARGET']=new
    if reference_only:
        need(candidate,'T1 profile is reference-only')
        for key in ('--suffix-draft','--lookup-chain'):
            if key in expected_argv:
                need(expected_argv.count(key)==1 and expected_argv[expected_argv.index(key)+1]=='0','T1 reference has lookup proposals')
        expected_argv[expected_argv.index('--spec')+1]='2'
        expected_env={k:v for k,v in expected_env.items() if not k.startswith('STRATA_DFLASH2')}
    need(argv==expected_argv and env==expected_env,'Resolved head/reference argv/environment differs')
    return base_env


def need(value, reason):
    if not value:
        raise RuntimeError(reason)


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n').encode()


def sha(value):
    return hashlib.sha256(value).hexdigest()


def read(path, bound=LIMIT):
    before = path.lstat()
    need(stat.S_ISREG(before.st_mode) and not path.is_symlink() and before.st_size <= bound, 'bounded regular file required')
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), 'rb') as source:
        data = source.read(bound + 1)
        after = os.fstat(source.fileno())
    need(len(data) <= bound and (before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns) ==
         (after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns), 'file changed during read')
    return data


def files_match(root, expected, actual):
    need(set(expected) == set(actual), 'renderer/tokenizer file set differs')
    total = 0
    for name, digest in expected.items():
        path = Path(name)
        need(not path.is_absolute() and '..' not in path.parts and path.as_posix() == name, 'noncanonical source filename')
        data = read(root / name); total += len(data)
        need(total <= 32 << 20 and sha(data) == digest, 'renderer/tokenizer identity differs')


def verify_sources(config, expected, config_sha):
    raw = read(config, 1 << 20)
    need(sha(raw) == config_sha, 'actual config identity differs')
    cfg = json.loads(raw)
    need(cfg.get('env_to_user') is not True and expected['env_to_user'] is False, 'ambient rendering not admitted')
    files = [p.relative_to(SOURCE).as_posix() for p in (SOURCE/'serve').glob('*.py')]+['tools/strata_tokenizer.py']
    files_match(SOURCE, expected['renderer_files'], files)
    tokenizer = Path(cfg['tokenizer']).resolve()
    files = [p.relative_to(tokenizer).as_posix() for p in tokenizer.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    need(len(files) <= 32, 'tokenizer file-count bound')
    files_match(tokenizer, expected['tokenizer_files'], files)
    return cfg


def modules_match():
    for name, relative in {'serve.server':'serve/server.py','serve.frontend':'serve/frontend.py',
                           'strata_tokenizer':'tools/strata_tokenizer.py'}.items():
        module = sys.modules.get(name)
        need(module is not None and Path(module.__file__).resolve() == SOURCE/relative, 'actual module path differs')


def relevant(env):
    return {k:v for k,v in env.items() if not SENSITIVE.search(k) and
            (k.startswith('STRATA_') or k in {'HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','LD_LIBRARY_PATH',
             'HIP_PATH','HIP_DEVICE_LIB_PATH','LLVM_PATH'} or k in OBSERVER_ENV)}


def normalize_reference_environment(env,delta,reference,architecture_profile,reference_context=None):
    base={key:value for key,value in env.items() if key not in delta}
    removed={'STRATA_QWEN4_MTP_PREFILL_PIPE':'2','STRATA_QWEN4_MTP_PREFILL8':'1',
             'STRATA_MTP_STAGE0':'1','STRATA_QWEN4_MTP_HIDDEN_BATCH':'1'}
    need(not set(removed)&set(env),'Removed MTP controls remain in DFlash2 process')
    if reference_context is not None:
        need(architecture_profile == ORIGINAL_DENSE_PROFILE and reference_context == ORIGINAL_DENSE_E12_REFERENCE,
             'Unsupported explicit numerical reference context')
        need(delta in ({}, ORIGINAL_DENSE_E12_DELTA), 'Restored e12 requires all five original-dense controls')
        need(env.get('STRATA_Q4_HC_HPA_WEIGHTS') == reference.get('STRATA_Q4_HC_HPA_WEIGHTS') == '1' and
             'STRATA_Q4_AFFINE_GU' not in env and 'STRATA_Q4_AFFINE_GU' not in reference and
             not set(ORIGINAL_DENSE_E12_DELTA) & set(reference) and
             all(env.get(key) == value for key,value in delta.items()) and
             (delta != {} or not set(ORIGINAL_DENSE_E12_DELTA) & set(env)),
             'Original dense controls or explicit restored e12 baseline differ')
    elif architecture_profile == ORIGINAL_DENSE_PROFILE:
        need(delta in ({}, ORIGINAL_DENSE_DELTA), 'Unsupported original dense phase-reference delta')
        need(env.get('STRATA_Q4_W4A4') == reference.get('STRATA_Q4_W4A4') == 'g16-g32pp' and
             env.get('STRATA_Q4_HC_HPA_WEIGHTS') == reference.get('STRATA_Q4_HC_HPA_WEIGHTS') == '1' and
             'STRATA_Q4_AFFINE_GU' not in env and not set(ORIGINAL_DENSE_DELTA) & set(reference) and
             all(env.get(key) == value for key,value in delta.items()) and
             (delta != {} or not set(ORIGINAL_DENSE_DELTA) & set(env)),
             'Original dense controls or selected phase baseline differ')
    elif architecture_profile == COMPOSITION_PROFILE:
        need(delta in ({}, COMPOSITION_DELTA), 'Unsupported explicit native composition delta')
        need('STRATA_Q4_AFFINE_GU' not in env and env.get('STRATA_Q4_HC_HPA_WEIGHTS') == '1' and
             all(env.get(k) == v for k, v in delta.items()) and
             (delta != {} or not set(COMPOSITION_DELTA) & set(env)), 'Observed composition controls differ')
    elif architecture_profile == ROUTER_PROFILE:
        need(delta in ({},{'STRATA_Q4_ROUTER_F32':'1'}), 'Unsupported explicit FP32 router delta')
        need(not {'STRATA_Q4_AFFINE_GU','STRATA_Q4_W4A4','STRATA_Q4_DENSE_W4','STRATA_Q4_HC_DOT2'} & set(env) and
             all(env.get(key)==value for key,value in delta.items()), 'Observed router controls differ')
    elif architecture_profile == DENSE_PROFILE:
        need(delta in ({},{'STRATA_Q4_DENSE_W4':'1'}), 'Unsupported explicit dense environment delta')
        need(not {'STRATA_Q4_AFFINE_GU','STRATA_Q4_W4A4','STRATA_Q4_HC_DOT2'} & set(env) and
             all(env.get(key)==value for key,value in delta.items()), 'Observed dense controls differ')
    elif architecture_profile in W4A4_CONTROLS:
        control = W4A4_CONTROLS[architecture_profile]
        need(delta in ({},{'STRATA_Q4_W4A4':control}), 'Unsupported complete W4A4 environment delta')
        need('STRATA_Q4_AFFINE_GU' not in env and all(env.get(key)==value for key,value in delta.items()),
             'Observed W4A4 controls differ')
    elif architecture_profile == NUMERICAL_PROFILE:
        need(delta in ({},{'STRATA_Q4_AFFINE_GU':'dot4'},{'STRATA_Q4_AFFINE_GU':'dot8'}),
             'Unsupported numerical environment delta')
        need(all(env.get(key)==value for key,value in delta.items()),'Observed numerical controls differ')
    elif architecture_profile in KERNEL_DELTAS:
        need(delta in ({},KERNEL_DELTAS[architecture_profile]),'Unsupported named kernel environment delta')
        need(all(env.get(key)==value for key,value in delta.items()),'Observed candidate kernel controls differ')
    else:
        need(architecture_profile=='qwen4-dflash2-adaptive-v1','Unsupported reference normalization')
        base.update(removed)
    need(base==reference,'Normalized native environment differs from reference profile')
    return base


def probe(renderer, config_sha, expected_elf, model, delta, architecture_profile=None, reference_config=None,
          head_transition=None,head_candidate=False,numerical_reference_context=None,warm_text=None,warm_role=None):
    if warm_text is not None:
        import native_text_policy as warm_policy
        warm_policy.declaration(warm_text)
        need(warm_role in ('reference','candidate') and architecture_profile is None and delta=={} and
             head_transition is None and numerical_reference_context is None and
             warm_text[warm_role]['identity']['elf_sha256']==expected_elf and
             warm_text[warm_role]['identity']['config_sha256']==config_sha,
             'Explicit actual warm native text identity required')
    need(architecture_profile in (None,'qwen4-dflash2-adaptive-v1',HEAD_PROFILE,HEAD_T1_PROFILE,MTP_ANNEX_PROFILE,NUMERICAL_PROFILE,DENSE_PROFILE,ROUTER_PROFILE,COMPOSITION_PROFILE,ORIGINAL_DENSE_PROFILE,*W4A4_CONTROLS,*KERNEL_DELTAS),'Unsupported architectural profile')
    need(numerical_reference_context is None or
         (architecture_profile == ORIGINAL_DENSE_PROFILE and numerical_reference_context == ORIGINAL_DENSE_E12_REFERENCE),
         'Unsupported live numerical reference context')
    if numerical_reference_context is not None and delta == {}:
        need(expected_elf == ORIGINAL_DENSE_E12_REFERENCE['identity']['elf_sha256'] and
             config_sha == ORIGINAL_DENSE_E12_REFERENCE['identity']['config_sha256'],
             'Reference process must be the exact restored e12 executable and configuration')
    speculative=architecture_profile is not None or warm_text is not None
    head=architecture_profile in (HEAD_PROFILE,HEAD_T1_PROFILE)
    t1=architecture_profile==HEAD_T1_PROFILE
    S, cfg = renderer.S, renderer.cfg
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        profile = S.runtime_config.resolve_profile(cfg, resolved_args=S.engine_args(cfg), visible_devices=S.hip_visible(cfg))
        effort = S.effort_end_args(cfg,S.engine_exe(cfg),renderer.tok) or []
    argv = [S.engine_exe(cfg),'--serve',*profile.argv,*effort]
    found = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit(): continue
        try:
            if os.path.samefile(path/'exe',cfg['exe']): found.append(path)
        except OSError:
            pass
    need(len(found) == 1, 'native process count differs')
    path = found[0]
    need((path/'cmdline').read_bytes().decode().rstrip('\0').split('\0') == argv, 'native argv differs from actual resolved profile')
    env = dict(part.split('=',1) for part in (path/'environ').read_bytes().decode().split('\0') if '=' in part)
    allowed_precision='STRATA_DFLASH2_QWEN_PROFILE' if speculative else None
    need(not any(k in OBSERVER_ENV or k.startswith('STRATA_') and OBSERVER.search(k) and k!=allowed_precision for k in env), 'observer in clean task window')
    need(not {'STRATA_DFLASH2_RECORD','STRATA_DFLASH2_REPLAY'}&set(env),'Proposal recording/replay in clean task window')
    if speculative and not t1:need(env.get(allowed_precision)=='mixed','DFlash2 precision selector differs')
    if t1:need(not any(k.startswith('STRATA_DFLASH2') for k in env) and '--mtp' not in argv,'T1 reference loaded a drafter')
    need(relevant(env) == relevant(profile.environment), 'native environment differs from actual resolved profile')
    need(all(env.get(key)==value for key,value in delta.items()), 'declared kernel controls differ')
    base_environment={key:value for key,value in relevant(env).items() if key not in delta}
    base_argv=argv
    if speculative:
        need(isinstance(reference_config,dict),'Explicit pinned reference configuration required')
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ref_profile=S.runtime_config.resolve_profile(reference_config,resolved_args=S.engine_args(reference_config),
                                                        visible_devices=S.hip_visible(reference_config))
            ref_effort=S.effort_end_args(reference_config,S.engine_exe(reference_config),renderer.tok) or []
        base_argv=[S.engine_exe(reference_config),'--serve',*ref_profile.argv,*ref_effort]
        if warm_text is not None:
            base_environment=warm_policy.runtime(argv,relevant(env),base_argv,relevant(ref_profile.environment),warm_text,warm_role)
        elif head:
            base_environment=normalize_head(argv,relevant(env),base_argv,relevant(ref_profile.environment),
                                            head_transition,t1,head_candidate)
        elif architecture_profile == MTP_ANNEX_PROFILE:
            need(delta == {} and argv == base_argv and relevant(env) == relevant(ref_profile.environment),
                 'MTP-only release changed the active DFlash runtime')
            base_environment = relevant(env)
        else:
            base_environment=normalize_reference_environment(relevant(env),delta,relevant(ref_profile.environment),architecture_profile,numerical_reference_context)
        if architecture_profile in KERNEL_DELTAS or architecture_profile in (NUMERICAL_PROFILE,DENSE_PROFILE,ROUTER_PROFILE,COMPOSITION_PROFILE,ORIGINAL_DENSE_PROFILE,*W4A4_CONTROLS):
            need(base_argv==argv,'Kernel transition changed resolved argv')
    expected_spec=2 if t1 else 8 if speculative else 4
    checks = {'--prompt-cache':'0','--pipeline-windows':'0','--max-context':'350000','--prefill':'4096',
              '--kv':'int8','--spec':str(expected_spec),'--adapt-every':'0','--prefill-pipe':'512'}
    if warm_text is not None:
        checks=dict(warm_policy.NATIVE_OPTIONS)
    for key, value in checks.items():
        need(argv.count(key) == 1 and argv.index(key)+1 < len(argv), 'missing or duplicate policy option')
        actual = argv[argv.index(key)+1]
        need(float(actual) == float(value) if key == '--prefill-pipe' else actual == value, 'native policy differs')
    def file_sha(filename):
        digest = hashlib.sha256()
        with open(filename,'rb') as source:
            for block in iter(lambda:source.read(1<<20),b''): digest.update(block)
        return digest.hexdigest()
    need(file_sha(path/'exe') == file_sha(cfg['exe']) == expected_elf, 'live or mounted native ELF differs')
    key = os.environ.get('STRATA_API_KEY','')
    need(bool(key), 'existing API credential missing')
    def get(endpoint, auth=True):
        request = urllib.request.Request('http://127.0.0.1:8080'+endpoint,
            headers={'Authorization':'Bearer '+key} if auth else {})
        with urllib.request.urlopen(request,timeout=10) as response:
            data=response.read(1<<20)
        return json.loads(data)
    health, status, metrics = get('/health'), get('/v1/status'), get('/metrics')
    unauth = False
    try: get('/v1/models',False)
    except urllib.error.HTTPError as error: unauth = error.code in (401,403)
    need(health.get('api_key') and unauth, 'HTTP authentication gate failed')
    need(status['loaded'] and status['model'] == model and status['activity']['in_flight'] == 0, 'live service model/activity differs')
    need(status['context']['max_positions'] == status['context']['native'] == 350000, 'live context differs')
    need(metrics['live']['state'] == 'idle' and metrics['live']['queued'] == 0, 'HTTP service not idle')
    for field, value in {'context':350000,'kv':'int8','expert_slots':10240,'spec':expected_spec,'prefill_pipe':512}.items():
        need(metrics['engine'][field] == value, 'live runtime policy differs: '+field)
    return {'pid':int(path.name),'start_ticks':(path/'stat').read_text().rsplit(')',1)[1].split()[19],
            'elf_sha256':expected_elf,'config_sha256':config_sha,'argv_sha256':sha(encoded(argv)),
            'environment_sha256':sha(encoded(relevant(env))),
            'base_environment_sha256':sha(encoded(base_environment)),'renderer':renderer.identity,
            **({'base_argv_sha256':sha(encoded(base_argv)),'architecture_profile':architecture_profile} if speculative else {}),
            **({'numerical_reference_context':numerical_reference_context} if numerical_reference_context is not None else {}),
            **({'warm_text_identity':warm_text[warm_role], 'cache_policy':warm_text['cache_policy']} if warm_text is not None else {}),
            **({'head_target':head_transition['candidate_target' if head_candidate else 'reference_target'],
                'head_reference_only':t1} if head else {}),
            **({'actual_window_width':1,'verifier_capacity':2} if t1 else {}),
            'loaded':True,'idle':True,'auth':True,
            'runtime_policy':{key:metrics['engine'].get(key) for key in INFO_FIELDS}}


def render(root, packet, config):
    record = packet['record']
    need(record['schema'] == 1 and record['kind'] == 'agentops-exact-http-requests', 'invalid frozen replay schema')
    need(0 < len(record['rows']) <= 48 and sha(encoded(record)) == packet['package_sha256'], 'invalid replay count/identity')
    for row in record['rows']:
        need(sha(encoded(row['request'])) == row['request_sha256'], 'frozen request bytes differ')
    (root/'record.json').write_bytes(encoded(record))
    sys.argv=[str(root/'render.py'),'--source-root',str(SOURCE),'--config',str(config),
              '--record',str(root/'record.json'),'--out',str(root/'witness.json')]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        runpy.run_path(str(root/'render.py'),run_name='__main__')
    witness=json.loads(read(root/'witness.json'))
    need(witness['package_sha256'] == packet['package_sha256'] and witness['config_sha256'] == packet['config_sha256'], 'witness binding differs')
    need(witness['renderer'] == packet['expected_renderer'] and len(witness['rows']) == len(record['rows']), 'witness renderer/count differs')
    for actual, frozen in zip(witness['rows'],record['rows']):
        need(actual['request_sha256'] == frozen['request_sha256'] and actual['token_count'] == frozen['expected_usage']['prompt_tokens'], 'actual HTTP input count differs')
    if packet.get('warm_text'):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            module=runpy.run_path(str(root/'render.py'),run_name='trusted_warm_prefix_renderer')
            renderer=module['Renderer'](SOURCE,config)
            previous={};prefixes=[]
            for frozen in record['rows']:
                ids=renderer.render(frozen['request']);old=previous.get(frozen['task_id'],[])
                lcp=next((i for i,(a,b) in enumerate(zip(old,ids)) if a!=b),min(len(old),len(ids)))
                stable=max((i for i,token in enumerate(old) if token==248045 and i<=lcp),default=0)
                prefixes.append({'request_sha256':frozen['request_sha256'],'token_lcp':lcp,'stable_turn_prefix':stable})
                previous[frozen['task_id']]=ids
        witness['warm_prefixes']=prefixes
    return witness


def main():
    os.umask(0o077); sys.dont_write_bytecode=True
    def deadline(_signal,_frame): raise TimeoutError('CPU probe/render deadline')
    signal.signal(signal.SIGALRM,deadline); signal.alarm(180)
    raw=sys.stdin.buffer.read(LIMIT+1);need(len(raw)<=LIMIT,'payload bound')
    packet=json.loads(raw);config=Path(sys.argv[1])
    need(packet['action'] in ('probe','render'),'unknown CPU action')
    verify_sources(config,packet['expected_renderer'],packet['config_sha256'])
    expected_helpers={'render.py','common.py'} | ({'native_text_policy.py'} if packet.get('warm_text') else set())
    need(set(packet['helpers']) == expected_helpers,'unexpected helper set')
    with tempfile.TemporaryDirectory(prefix='agentops-http-proof-',dir='/tmp') as temporary:
        root=Path(temporary)
        for name,text in packet['helpers'].items():
            data=text.encode();need(len(data)<=65536 and sha(data)==packet['helper_sha256'][name],'helper bytes differ')
            (root/name).write_bytes(data)
        sys.path.insert(0,str(root))
        if packet['action']=='render':
            result={'witness':render(root,packet,config)}
        else:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                module=runpy.run_path(str(root/'render.py'),run_name='trusted_agentops_renderer')
                renderer=module['Renderer'](SOURCE,config)
            need(renderer.identity==packet['expected_renderer'],'actual renderer differs')
            result={'binding':probe(renderer,packet['config_sha256'],packet['elf_sha256'],packet['model'],packet['environment_delta'],
                                    packet.get('architecture_profile'),packet.get('reference_config'),
                                    packet.get('head_transition'),packet.get('head_candidate',False),packet.get('numerical_reference_context'),
                                    packet.get('warm_text'),packet.get('warm_role'))}
        modules_match()
        verify_sources(config,packet['expected_renderer'],packet['config_sha256'])
    signal.alarm(0)
    print(json.dumps({'status':'PASS','action':packet['action'],**result},sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    try: main()
    except BaseException as error:
        print(json.dumps({'status':'FAIL','error_type':type(error).__name__,'detail':str(error)[:600]}))
        sys.exit(1)
