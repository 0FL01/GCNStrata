#!/usr/bin/env python3
"""Bound Qwen4 DFlash2 promotion owner. Preparation never changes selection."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

MODALITY_KIND = 'qwen4-dflash2-immutable-modality-production-v1'


def need(ok, why):
    if not ok: raise RuntimeError(why)


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def sha(path):
    p = Path(path)
    need(p.is_file() and not p.is_symlink(), 'Regular immutable file required: ' + str(p))
    h = hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''): h.update(part)
    return h.hexdigest()


def load(path):
    p = Path(path); need(p.stat().st_size <= 64 << 20, 'JSON size bound')
    return json.loads(p.read_bytes())


def write(path, value):
    p = Path(path)
    with p.open('xb') as f: f.write(encoded(value))
    p.chmod(0o600)


def pin(item):
    need(sha(item['path']) == item['sha256'], 'Artifact changed: ' + item['path'])


def compare_native(plan, receipts):
    identity = plan['identity']
    state, perf, capacity, clean = [receipts[k] for k in ('state', 'performance', 'capacity', 'clean')]
    for value, status, mode in ((state, 'TARGET_STATE_AND_ROLLBACK_PASS', 'state'),
                               (perf, 'CLEAN_PERFORMANCE_PASS', 'performance'),
                               (capacity, 'CLEAN_CAPACITY_PASS', 'capacity')):
        need(value['status'] == status and value['production_selected'] is False and value['identity']['mode'] == mode,
             'Native qualification mode/verdict differs')
        p = value['identity']['plan']['candidate']
        need(all(p[k] == identity[k] for k in identity), 'Native qualification identity differs')
        if plan.get('kind')=='qwen4-dflash2-head-production-v1':
            native_plan=value['identity']['plan']
            need(native_plan==state['identity']['plan'] and native_plan['schema']=='qwen4.decode.spec-qualification.v1' and
                 'kernel_transition' not in native_plan and native_plan['reference']['source_commit']==identity['source_commit'] and
                 native_plan['reference']['elf_sha256']==identity['elf_sha256'],
                 'Head native gates must share the same corrected-target source/ELF state plan')
        if plan.get('kind')=='qwen4-dflash2-kernel-production-v1':
            import agentops_kernel_policy as K
            K.transition(plan['kernel_transition'])
            native_plan=value['identity']['plan'];before=plan['before'];reference=native_plan['reference']
            need(native_plan['schema']==K.NATIVE_SCHEMA and native_plan['kernel_transition']==plan['kernel_transition'] and
                 reference['source_commit']==before['source_commit'] and reference['elf_sha256']==before['binary']['sha256'] and
                 reference['config_sha256']==before['config']['sha256'] and
                 all(native_plan[key]['spec']==8 and native_plan[key]['drafter']=='dflash2' for key in ('reference','candidate')),
                 'Kernel native gate does not bind selected DFlash8 and exact Q8 transition')
    need([x['arm'] for x in state['arms']] == ['reference', 'candidate', 'forced-reject'], 'Forced rollback gate absent')
    ci = clean['identity']; cm = clean['metrics']
    need(clean['status'] == 'PASS_NATIVE_DIAGNOSTIC' and ci['mode'] == 'clean' and ci['screen_cap'] is None and
         ci['source_commit'] == identity['source_commit'] and ci['elf_sha256'] == identity['elf_sha256'] and
         ci['runtime_config_sha256'] == identity['config_sha256'] and ci['indices'] == list(range(28)) and
         cm['requests'] == 28 and (cm['generated'] > 0 if plan.get('kind')=='qwen4-dflash2-head-production-v1' else cm['generated'] == 12993),
         'Full clean actual28 identity/work differs')
    paired = {}
    for label, value, cases in [('pp64k', perf, ['pp64k/0', 'pp64k/1']), ('capacity', capacity, ['capacity/349000'])]:
        arms = {a['arm']: a for a in value['arms']}
        need(set(arms) == {'reference', 'candidate'}, 'Native paired arms differ')
        rows = []
        for case in cases:
            a, b = [arms[k]['rows'][case] for k in ('reference', 'candidate')]
            need(all(a[k] == b[k] for k in ('input_sha256', 'output_sha256', 'generated', 'n', 'read_n', 'reused')) and
                 b['tail']['experts_streamed'] == '0' and arms['candidate']['checks'][case]['output_ids_equal'],
                 'Native paired work/output/residency differs')
            if label == 'pp64k': need(a['pp_ms'] / b['pp_ms'] >= .95, 'Native 64K prefill regression')
            else: need(b['n'] == 349000 and b['generated'] == 16, 'Capacity work differs')
            rows.append({'case': case, 'reference_pp_tps': a['pp_tps'], 'candidate_pp_tps': b['pp_tps']})
        paired[label] = rows
    return {'clean_actual28': cm, **paired, 'state_status': state['status'], 'hot_scope': state['hot_scope']}


def compare_http(plan, root, harness):
    if plan['kind']=='qwen4-dflash2-head-production-v1':
        from agentops_head_promotion import compare_http as head_compare
        return head_compare(plan,root,harness)
    out = root / 'http'; receipt = load(out / 'receipt.private.json')
    kernel=plan['kind']=='qwen4-dflash2-kernel-production-v1'
    before_identity={'source_commit':plan['before']['source_commit'],'elf_sha256':plan['before']['binary']['sha256'],
                     'config_sha256':plan['before']['config']['sha256']}
    need(receipt['status'] == 'COMPLETE' and receipt['qualification'] == 'PASS' and receipt['lease_exit'] == 0 and
         receipt['production_selected'] is False and receipt['candidate_identity'] == plan['identity'] and
         receipt['comparison']['all_tasks_successful_both_arms'] and receipt['comparison']['exact_frozen_replay'],
         'Completed eight-task/exact-replay/recovered HTTP qualification required')
    need(receipt['remote_manifest_sha256'] == plan['http_manifest']['sha256'] and
         receipt['implementation_sha256'] == plan['harness_implementation_sha256'], 'HTTP/harness binding differs')
    tasks = []; live_totals = []
    for name in ('live-r0', 'live-r1'):
        run = load(out / name / 'run.json')
        need(run['status'] == 'PASS' and run['identity'] == plan['identity'] and len(run['results']) == 4 and
             all(r['status'] == 'success' and isinstance(r['ttcr_s'], (int, float)) and r['ttcr_s'] > 0 for r in run['results']),
             'All actual AgentOps tasks must succeed')
        tasks.extend({'repeat': name, 'task_id': r['task_id'], 'ttcr_s': r['ttcr_s']} for r in run['results'])
        turns = [t for r in run['results'] for t in r['turns']]
        live_totals.append(harness.aggregate(turns))
    replay = load(out / 'replay-r0/run.json'); package = load(root / 'replay-package.json')
    need(replay['status'] in ('PASS', 'MISMATCH') and replay['identity'] == plan['identity'] and
         len(replay['rows']) == len(package['rows']) == 28 and
         all(r['application_exact'] and r['usage_exact'] for r in replay['rows']), 'Frozen target-work replay incomplete')
    totals = harness.aggregate(replay['rows'])
    need(totals == replay['totals'] and totals['engine_generated'] == 12993 and totals['tg_tps'] > 0,
         'Actual pooled generated work differs')
    need(receipt['candidate_closed']['owned_cleanup'] is True and
         receipt['production_after']['binding']['elf_sha256']==plan['before']['binary']['sha256'] and
         receipt['production_after']['binding']['config_sha256']==plan['before']['config']['sha256'], 'HTTP selected-service recovery not proved')
    baseline_tasks=[]
    baseline_root=root/('performance-baseline' if kernel else 'baseline')
    if kernel:
        import agentops_kernel_policy as K
        K.transition(plan['kernel_transition'])
        need(receipt.get('kernel_transition')==plan['kernel_transition'] and
             receipt.get('comparison_scope')=='same-DFlash8-kernel-runtime' and
             receipt['reference_identity']==receipt['selected_reference_identity']==before_identity,
             'HTTP window did not qualify the declared selected DFlash kernel transition')
    for name in ('live-r0','live-r1'):
        run=load(baseline_root/name/'run.json')
        need(run['status']=='PASS' and len(run['results'])==4 and all(x['status']=='success' for x in run['results']), 'Qualified TTCR baseline incomplete')
        candidate=load(out/name/'run.json')
        need(all(candidate[k]==run[k] for k in ('tasks','sampling','limits','implementation_sha256')) and
             candidate['implementation_sha256']==plan['harness_implementation_sha256'], 'Live task/harness settings changed')
        if kernel:
            need(run['identity']==before_identity and candidate['runtime_policy']==run['runtime_policy'] and
                 run['runtime_policy']['spec']==8,'Kernel live comparison must preserve selected DFlash8 policy')
        baseline_tasks.extend({'repeat':name,'task_id':x['task_id'],'ttcr_s':x['ttcr_s']} for x in run['results'])
    need([(x['repeat'],x['task_id']) for x in tasks]==[(x['repeat'],x['task_id']) for x in baseline_tasks], 'Unmatched live task order')
    canonical_replay=load(root/'baseline/replay-r0/run.json')
    baseline_replay=load(baseline_root/'replay-r0/run.json'); baseline_totals=harness.aggregate(baseline_replay['rows'])
    need(canonical_replay['status']=='PASS' and baseline_replay['status'] in (('PASS','MISMATCH') if kernel else ('PASS',)) and
         baseline_totals==baseline_replay['totals'], 'Qualified replay baseline differs')
    import agentops_spec_policy as S
    from protocol import canonical_message
    proof=S.replay_compare(canonical_replay,replay,package,out/'replay-r0/private',canonical_message,harness.aggregate)
    need(proof['status']=='EXACT_TARGET_WORK_PASS', 'Recomputed exact HTTP target-work gate failed')
    ttcr=sum(t['ttcr_s'] for t in tasks); old_ttcr=sum(t['ttcr_s'] for t in baseline_tasks)
    if kernel:
        selected=load(root/'selected-qualification.private.json'); measured=load(baseline_root/'receipt.private.json')
        need(receipt['comparison']['replay']==proof,'Kernel HTTP canonical proof differs from the retained window receipt')
        reference_proof=S.replay_compare(canonical_replay,baseline_replay,package,baseline_root/'replay-r0/private',canonical_message,harness.aggregate)
        need(selected.get('status')=='PASS' and selected.get('detail_status')=='QUALIFIED_PRODUCTION_PASS' and
             selected['identity']==before_identity and all(selected[key]==value for key,value in before_identity.items()) and
             selected['compose_sha256']==plan['before']['compose']['sha256'] and selected['image']==plan['before']['image'] and
             baseline_replay['identity']==before_identity and replay['runtime_policy']==baseline_replay['runtime_policy'],
             'Selected installed DFlash reference identity/policy differs')
        need(measured['status']=='COMPLETE' and measured['qualification']=='PASS' and measured['lease_exit']==0 and
             not measured.get('errors') and measured['candidate_identity']==before_identity and
             measured['comparison']['all_tasks_successful_both_arms'] is True and
             measured['comparison']['replay']==reference_proof,'Qualified selected DFlash window proof differs')
        prior=selected['admission']['http']
        reference_live=harness.aggregate([t for name in ('live-r0','live-r1') for r in load(baseline_root/name/'run.json')['results'] for t in r['turns']])
        need(prior['frozen_replay']==baseline_totals and prior['live_ttcr_total_s']==old_ttcr and prior['live_pooled']==reference_live and
             receipt['reference_scope']['kind']==K.REFERENCE_KIND and receipt['reference_scope']['installed_qualification_sha256']==
             sha(root/'selected-qualification.private.json'),'Performance reference is not the actually selected qualified DFlash window')
    need(ttcr <= p_ratio(plan,'max_ttcr_ratio')*old_ttcr, 'Actual live TTCR total regression')
    need(totals['tg_tps'] >= p_ratio(plan,'min_replay_gain')*baseline_totals['tg_tps'], 'Actual frozen pooled TG gain insufficient')
    return {'live_tasks': tasks, 'live_ttcr_total_s': ttcr, 'baseline_live_tasks':baseline_tasks,
            'baseline_live_ttcr_total_s':old_ttcr,'ttcr_ratio':ttcr/old_ttcr,'baseline_replay':baseline_totals,'tg_ratio':totals['tg_tps']/baseline_totals['tg_tps'],
            'live_pooled': harness.aggregate([t for name in ('live-r0','live-r1') for r in load(out/name/'run.json')['results'] for t in r['turns']]),
            'frozen_replay': totals, 'retained_comparison': receipt['comparison'], 'raw_replay_status': replay['status'],
            **({'kernel_transition':plan['kernel_transition'],'performance_reference_identity':before_identity,
                'canonical_reference_identity':canonical_replay['identity'],'reference_raw_status':baseline_replay['status']} if kernel else {})}


def p_ratio(plan,key):
    value=plan['thresholds'][key]
    limits={'max_ttcr_ratio':(1,1.1),'min_replay_gain':(1.05,2),'min_installed_tg_ratio':(.95,1)}
    need(isinstance(value,(float,int)) and limits[key][0]<=value<=limits[key][1], 'Unreviewed performance threshold')
    return value


def alternate_release_metadata(plan):
    if plan['kind'] == 'qwen4-mtp1207-original-head-production-v1':
        import agentops_mtp_original_release as MO
        return {'release_annex_kind': MO.KIND, 'active_runtime_changed': False,
                'selected_parent_qualification_sha256': MO.SELECTED_SHA}
    if plan['kind'] == 'qwen4-dflash2-kernel-production-v1':
        import agentops_mtp_release as MR
        return {'release_annex_kind': MR.KERNEL_KIND, 'kernel_transition': plan['kernel_transition']}
    need(plan['kind'] == 'qwen4-dflash2-head-production-v1', 'Unknown alternate release metadata owner')
    return {'head_transition': plan['head_transition'], 'canonical_reference_kind': 'qwen4-same-head-t1-reference-v1'}


def checked_plan(root, expected, selected=True):
    need(sha(root / 'plan.private.json') == expected, 'Explicit promotion plan hash differs')
    p = load(root / 'plan.private.json')
    need(p['kind'] in ('qwen4-dflash2-production-v1','qwen4-dflash2-kernel-production-v1','qwen4-dflash2-head-production-v1',
                      'qwen4-mtp1207-original-head-production-v1','qwen4-dflash2-numerical-production-v1',MODALITY_KIND) and p['host'] == 'amude', 'Promotion kind/host differs')
    if p['kind']=='qwen4-dflash2-head-production-v1':
        import agentops_head_policy as HP
        HP.validate_files(p['head_transition'])
    else:need('head_transition' not in p,'Head promotion requires its distinct owner kind')
    if p['kind']=='qwen4-dflash2-kernel-production-v1':
        import agentops_kernel_policy as K
        K.transition(p['kernel_transition'])
    else:
        need('kernel_transition' not in p,'Kernel promotion requires its distinct owner kind')
    if p['kind']=='qwen4-dflash2-numerical-production-v1':
        import agentops_numerical_promotion as NP
        NP.transition(p)
    elif p['kind']==MODALITY_KIND:
        import agentops_modality_promotion as MP
        MP.transition(p)
    else:need('numerical_transition' not in p,'Numerical promotion requires its distinct owner kind')
    need(p['kind']==MODALITY_KIND or 'modality_implementation' not in p, 'Modality requires its distinct owner kind')
    for name, digest in p['files'].items():
        q = Path(name); need(not q.is_absolute() and '..' not in q.parts, 'Unsafe packet path')
        need(sha(root / q) == digest, 'Packet file changed: ' + name)
    for x in p['external_pins']:
        if not selected and x['path'] == p['before']['compose']['path']: continue
        pin(x)
    need(sha(__file__) == p['files']['promote_decode.py'], 'Owner source differs')
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--packet', type=Path, required=True); ap.add_argument('--plan-sha256', required=True)
    ap.add_argument('--admit-only', action='store_true'); a = ap.parse_args()
    os.umask(0o077); root = a.packet.resolve(); p = checked_plan(root, a.plan_sha256)
    sys.path.insert(0, str(root)); sys.path.insert(0, str(root / 'harness'))
    import agentops_http_candidate as C
    import agentops_spec_policy as S
    import harness as H
    from protocol import canonical_message
    mtp_only = p['kind'] == 'qwen4-mtp1207-original-head-production-v1'
    numerical = p['kind'] == 'qwen4-dflash2-numerical-production-v1'
    modality = p['kind'] == MODALITY_KIND
    own = numerical or modality
    if numerical:import agentops_numerical_promotion as NP
    if modality:
        import agentops_modality_promotion as MP
        MP.packet_helpers(p,root,C)
    permission=load(root/'output-permission.private.json')['receipt']
    need(permission['status']=='HOST_OWNED_OUTPUT_ROUNDTRIP_PASS' and permission['gpu_execution'] is False and permission['owned_temporary_cleaned'] is True and
         permission['image']==p['before']['image'] and {'uid':permission['host_uid'],'gid':permission['host_gid']}==p['output_owner'] and
         permission['qualified_writer_sha256']==p['files']['harness/common.py'], 'Host-readable atomic output proof required')
    need(H.implementation_identity() == p['harness_implementation_sha256'], 'Unchanged qualified harness required')
    hm = C.load(p['http_manifest']['path']); pin(p['http_manifest'])
    need(hm['recipe']['candidate']['source_commit'] == p['identity']['source_commit'] and
         hm['recipe']['candidate']['binary']['sha256'] == p['identity']['elf_sha256'] and
         hm['recipe']['candidate']['config']['sha256'] == p['identity']['config_sha256'], 'Qualified HTTP identity differs')
    if mtp_only:
        import agentops_mtp_original_release as MO
        selected_mtp_parent = MO.manifest(p, root, hm)
    else:C.validate_recipe(hm['recipe'])
    need(hm['recipe']['candidate'].get('kernel_transition')==p.get('kernel_transition'), 'Promotion/HTTP kernel transition differs')
    need(hm['recipe']['candidate'].get('head_transition')==p.get('head_transition') and
         hm['recipe']['candidate'].get('head_reference_only',False) is False,'Promotion/HTTP head transition or role differs')
    need(hm['recipe']['candidate'].get('numerical_transition')==p.get('numerical_transition'), 'Promotion/HTTP numerical transition differs')
    if p.get('kernel_transition') or p.get('head_transition') or mtp_only or own:
        need(hm['recipe']['production']==p['before'],'Kernel promotion selected profile differs from the qualified HTTP owner')
        closure={item['container_alias']:item['sha256'] for item in p['artifacts']}
        expected={'/qualified-strata':p['identity']['elf_sha256'],
                  **{item['path']:item['sha256'] for item in S.artifact_closure(hm['recipe']['candidate']['speculative_policy'])}}
        need(len(p['artifacts'])==4 and closure==expected,'Complete kernel ELF and unchanged three-pack release closure required')
    alternate = preserved = None
    if numerical:
        native, http, preserved = NP.admit(p, root, H, hm)
    elif modality:
        MP.qualified_tools(p,hm)
        bank_reader, vision_reader = MP.readers(root)
        native, http = MP.release_evidence(p, root, bank_reader, vision_reader, H, hm)
        preserved = MP.preserved_alternate(p, root)
    elif mtp_only:
        import agentops_mtp_release as MR
        native, http, alternate = MO.admit(p, root, H, selected_mtp_parent)
    else:
        native = compare_native(p, {k: load(root / v) for k, v in p['native_receipts'].items()})
        http = compare_http(p, root, H)
    if p.get('head_transition'):
        import agentops_mtp_release as MR
        alternate = MR.validate(p, root)
    elif p['kind']=='qwen4-dflash2-kernel-production-v1' and 'alternate_mtp1207' in p:
        import agentops_mtp_release as MR
        alternate = MR.validate_kernel(p, root)
    elif not mtp_only:need('alternate_mtp1207' not in p, 'MTP release annex requires its explicit owner')
    pub = load(root / 'publication.private.json')
    need(pub == p['publication'] and pub['status']=='MAIN_PUBLICATION_PASS' and pub['candidate_source_commit']==p['identity']['source_commit'] and
         pub['candidate_is_ancestor_of_main'] is True and pub['remote_main_verified'] is True, 'Published exact source proof differs')
    admission = {'status': 'DECODE_PRODUCTION_ADMISSION_PASS', 'identity': p['identity'], 'native': native, 'http': http,
                 'publication': pub, 'artifact_closure': p['artifacts'], 'plan_sha256': a.plan_sha256}
    if alternate:admission['alternate_mtp1207'] = alternate
    if own:admission.update(numerical_transition=p['numerical_transition'], own_replay_contract=p['own_replay_contract'], preserved_alternate_mtp1207=preserved)
    if modality:admission['modality_implementation'] = p['modality_implementation']
    if a.admit_only:
        print(json.dumps(admission, sort_keys=True)); return
    need(socket.gethostname().split('.')[0] == p['host'] and str(root) == p['packet'], 'Wrong host/packet')
    need(p['output_owner']=={'uid':os.getuid(),'gid':os.getgid()}, 'Output owner differs from promotion host user')
    output_user=str(p['output_owner']['uid'])+':'+str(p['output_owner']['gid'])
    locks = []
    for item in sorted(p['locks'], key=lambda r: r['fd']):
        fd = os.open(item['path'], os.O_RDONLY | os.O_NOFOLLOW); os.dup2(fd, item['fd'])
        if fd != item['fd']: os.close(fd)
        fcntl.flock(item['fd'], fcntl.LOCK_EX | fcntl.LOCK_NB); C.lock_binding(item['fd'], item['path']); locks.append(item)
    for item in locks: C.lock_binding(item['fd'], item['path'])
    checked_plan(root, a.plan_sha256)
    prod = Path(p['before']['project_directory']); release = Path(p['destinations']['release']); cfg = Path(p['destinations']['config'])
    audit = Path(p['destinations']['audit']); out = Path(p['destinations']['out']); backup = Path(p['destinations']['backup'])
    need(release.parent == prod/'releases' and cfg.parent == prod/'configs' and audit.parent == prod/'qualification' and backup.parent == prod,
         'Unexpected installed destination')
    need(all(not x.exists() for x in (release,cfg,audit,out,backup)) and not cfg.with_suffix('.shared-settings.json').exists(), 'Fresh installation/output required')
    if alternate:
        need(all(not q.exists() for q in MR.destinations(p)) and
             not Path(p['alternate_mtp1207']['profile']['installed_path']).with_suffix('.shared-settings.json').exists(),
             'Fresh MTP runtime/profile destinations required')
    out.mkdir(mode=0o700); write(out/'admission.private.json',admission)
    def run(argv, name, timeout=1200, ok=(0,), payload=None):
        with (out/name).open('xb') as log:
            r = subprocess.run([str(x) for x in argv], input=payload, cwd=prod, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, close_fds=True)
        need(r.returncode in ok, 'Command failed: '+name); return r.returncode
    def inspect(): return C.inspect('container', p['before']['container'])
    def owned(state, role, exact_id=None):
        if not state or state['Image'] != p['before']['image'] or exact_id is not None and state['Id'] != exact_id: return False
        argv = state['Config']['Cmd']; expected = p['before']['config']['container_path'] if role == 'before' else p['installed_config_alias']
        if argv.count('--config') != 1 or argv[argv.index('--config')+1] != expected: return False
        mounts = {x['Destination']:(x.get('Source'), x.get('RW')) for x in state.get('Mounts',[])}
        expected_mounts = p['before_mounts'] if role == 'before' else p['installed_mounts']
        return mounts == {k:tuple(v) for k,v in expected_mounts.items()} and state['Config'].get('Labels',{}).get('com.docker.compose.project') == 'strata'
    def no_foreign(state):
        r=C.run(['docker','top',state['Id'],'-eo','pid']); need(r.returncode==0,'Cannot prove container PID ownership')
        pids={x.strip() for x in r.stdout.decode().splitlines()[1:]};holders={x.name for x in Path('/sys/class/kfd/kfd/proc').iterdir()}
        need(holders <= pids,'Foreign KFD holder; no action permitted')
    def empty():
        end=time.monotonic()+45
        while list(Path('/sys/class/kfd/kfd/proc').iterdir()) and time.monotonic()<end:time.sleep(.5)
        need(not list(Path('/sys/class/kfd/kfd/proc').iterdir()),'KFD holders remain; recovery/start refused')
    def binding(cid, role, action='probe', record=None):
        payload=C.helper_payload(Path(p['http_packet']),hm,action,'production' if role=='before' else 'candidate',record)
        if mtp_only:
            payload.update(architecture_profile=MO.PROFILE, reference_config=load(p['before']['config']['path']),
                           environment_delta={})
        config=p['before']['config']['container_path'] if role=='before' else p['installed_config_alias']
        r=C.run(['docker','exec','-i',cid,'/usr/bin/env','PYTHONDONTWRITEBYTECODE=1','python3','-B','-c',
                 (root/'agentops_http_container.py').read_text(),config],input=encoded(payload),timeout=210)
        value=C.data(r.stdout);need(r.returncode==0 and value.get('status')=='PASS','Installed process/renderer probe failed: '+str(value.get('detail')))
        return value
    def status(name, elf):
        run([prod/'stratactl','status'],name,60);text=(out/name).read_text()
        need('health: healthy' in text and 'in flight/queued: 0\n' in text and 'Running engine SHA256: '+elf in text,'Status/readback differs')
    before=inspect();need(owned(before,'before') and before['State']['Running'],'Current selected container ownership differs')
    no_foreign(before);write(out/'before-binding.private.json',binding(before['Id'],'before'))
    status('before-status.private.log',p['before']['binary']['sha256'])
    release.mkdir(mode=0o755);audit.mkdir(mode=0o700)
    for item in p['artifacts']:
        dest=release/item['release_name'];dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(item['path'],dest);dest.chmod(0o555 if item['release_name']=='strata' else 0o444)
        need(sha(dest)==item['sha256'],'Installed artifact differs')
    shutil.copyfile(root/'candidate.json',cfg);cfg.chmod(0o444);need(sha(cfg)==p['identity']['config_sha256'],'Installed config differs')
    if alternate:MR.install(p)
    if own:
        shutil.copyfile(root/'mtp1207-alternate.compose.yaml',release/'mtp1207-alternate.compose.yaml')
        (release/'mtp1207-alternate.compose.yaml').chmod(0o444)
    shutil.copyfile(prod/'compose.yaml',backup);backup.chmod(0o444)
    vision_script = 'vision_observed_probe.py' if modality else 'vision_probe.py'
    for name in ('harness','replay-package.json','identity.json',vision_script,'red224.png'):
        q=root/name
        if q.is_dir():shutil.copytree(q,audit/name)
        else:shutil.copyfile(q,audit/name)
    compose=['docker','compose','--env-file',p['before']['credential_env_file'],'--project-directory',str(prod),'-p','strata']
    run(compose+['-f',root/'production.compose.yaml','config','-q'],'compose-validation.private.log',60)
    stopped=accepted=False;failure=None;candidate_id=None
    def interrupt(sig,_):raise RuntimeError('Interrupted by signal '+str(sig))
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,interrupt)
    try:
        checked_plan(root,a.plan_sha256);need(owned(inspect(),'before',before['Id']),'Selection replaced before stop');no_foreign(inspect())
        stopped=True;run([prod/'stratactl','stop'],'stop.private.log',240);empty()
        tmp=prod/'compose.yaml.decode199.tmp';need(not tmp.exists(),'Atomic selection temporary path occupied')
        shutil.copyfile(root/'production.compose.yaml',tmp);tmp.chmod(0o644)
        with tmp.open('rb') as f:os.fsync(f.fileno())
        os.replace(tmp,prod/'compose.yaml')
        run([prod/'stratactl','start'],'start.private.log',1100)
        state=inspect();need(owned(state,'candidate') and state['State']['Running'],'Installed candidate ownership differs');candidate_id=state['Id'];no_foreign(state)
        status('candidate-status.private.log',p['identity']['elf_sha256']);probe=binding(candidate_id,'candidate');write(out/'candidate-binding.private.json',probe)
        witness_name='http/own-input-witness.private.json' if own else 'http/candidate-input-witness.private.json'
        need(probe['binding']['renderer']==load(root/witness_name)['renderer'],'Installed renderer differs')
        if numerical:
            logs=C.run(['docker','logs',candidate_id],timeout=30)
            need(logs.returncode==0,'Installed numerical bank log unavailable')
            raw=logs.stdout+logs.stderr
            numerical_banks=NP.installed_bank_witness(raw.decode('utf-8'))
            (out/'numerical-banks.private.log').write_bytes(raw)
            write(out/'numerical-bank-readback.private.json',numerical_banks)

        modality_raw, modality_evidence = None, {}
        def modality_snapshot(stage):
            nonlocal modality_raw
            need(owned(inspect(), 'candidate', candidate_id) and binding(candidate_id, 'candidate') == probe,
                 'Installed modality backend process, renderer or selection changed')
            name = 'modality-' + stage + '-bank.private.log'
            run(['docker', 'logs', candidate_id], name, 30)
            raw_path = out/name
            need(raw_path.stat().st_size <= 64 << 20, 'Installed modality log exceeds bound')
            raw = raw_path.read_bytes()
            value = MP.bank_scope(bank_reader, raw, stage, http['replay_requests'], native['native_payloads'], modality_raw)
            modality_raw = raw
            result_path = out/('modality-' + stage + '-bank.private.json')
            write(result_path, value)
            modality_evidence[stage] = {'raw_log_sha256': sha(raw_path), 'bank_witness_sha256': sha(result_path)}
            return value
        if modality:modality_snapshot('startup')

        # Verify container-visible pack bytes, not only host release files.
        expected_packs={x['container_alias']:x['sha256'] for x in p['artifacts'] if x['release_name']!='strata'}
        if alternate:expected_packs.update(MR.readback(p,alternate))
        code="import hashlib,json;from pathlib import Path;print(json.dumps({p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in "+repr(list(expected_packs))+"}))"
        r=C.run(['docker','exec',candidate_id,'python3','-c',code],timeout=90);need(r.returncode==0,'Installed pack readback failed')
        packs=C.data(r.stdout);need(packs==expected_packs,'Container-visible closure differs');write(out/'packs.private.json',packs)
        package=load(root/'replay-package.json');w=binding(candidate_id,'candidate','render',package)['witness']
        expected=load(root/witness_name);need(w==expected,'Installed input witness differs');write(audit/'input-witness.private.json',w)
        inside=Path('/src')/audit.relative_to(prod)
        exec_audit = ['docker','exec','--user',output_user,candidate_id,'/usr/bin/env','PYTHONDONTWRITEBYTECODE=1','python3','-B']
        def replay(package_name, witness_file, name, timeout):
            run(exec_audit+[inside/'harness/harness.py','replay','--record',inside/package_name,
                '--input-witness',inside/witness_file,'--identity',inside/'identity.json','--request-timeout','180',
                '--out',inside/name], name+'.private.log',timeout,ok=(0,1))
            return load(audit/name/'run.json')
        actual=replay('replay-package.json','input-witness.private.json','replay',1800)
        expected_run=load(root/('http/own-replay-r0/run.json' if own else 'http/replay-r0/run.json'))
        if own:
            target_proof=(MP if modality else NP).installed_proof(p,actual,package,audit/'replay/private',canonical_message,H.aggregate)
        elif p.get('head_transition'):
            from agentops_head_promotion import installed_proof
            target_proof=installed_proof(root,actual,package,audit/'replay/private',canonical_message,H.aggregate)
            need(target_proof['status']=='EXACT_SAME_HEAD_T1_TARGET_PASS','Installed corrected-head canonical work/usage/finish differs')
        else:
            target_proof=S.replay_compare(load(root/'baseline/replay-r0/run.json'),actual,package,audit/'replay/private',canonical_message,H.aggregate)
            need(target_proof['status']=='EXACT_TARGET_WORK_PASS','Installed canonical work/usage/finish differs')
        need(actual['status'] in ('PASS','MISMATCH') and actual['identity']==p['identity'] and actual['runtime_policy']==expected_run['runtime_policy'] and len(actual['rows'])==(http['replay_requests'] if own else 28),'Installed replay incomplete')
        fields=('task_id','index','request_sha256','input_ids_sha256','fresh_tokens','reused_tokens','output_tokens','engine_generated')
        for old,new in zip(expected_run['rows'],actual['rows']):
            need(all(old[k]==new[k] for k in fields) and new['application_exact'] and new['usage_exact'],'Installed exact target work differs')
            need(all((new['history'].get(k) or 0)==0 for k in ('ram_blobs','file_blobs','file_mb')),'Production streamed expert data')
        totals=H.aggregate(actual['rows']);need(totals==actual['totals'] and totals['tg_tps'] >= p_ratio(p,'min_installed_tg_ratio')*http['frozen_replay']['tg_tps'],'Installed pooled TG regression')
        write(out/'replay-comparison.private.json',{'status':'PASS','expected':http['frozen_replay'],'installed':totals,'requests':len(actual['rows']),'target_work_proof':target_proof})
        if modality:
            modality_snapshot('text')
            run(exec_audit+[inside/vision_script,'--root',inside,'--model',p['before']['model'],
                '--out',inside/'vision-raw','--base-url','http://127.0.0.1:8080'], 'vision.private.log',660,ok=(0,1))
            switched=modality_snapshot('vision')
            import protocol
            vision=MP.fixed32(vision_reader,protocol,audit,audit/'vision-raw',p['before']['model'],
                              len(actual['rows']),switched['transitions'][-1])
            write(audit/'vision.private.json',vision)
            back=MP.return_package(package)
            back_witness=binding(candidate_id,'candidate','render',back)['witness']
            rows=[row for row in w['rows'] if row['request_sha256']==back['rows'][0]['request_sha256']]
            need(len(rows)==1 and back_witness=={**w,'package_sha256':S.digest(back),'rows':rows},
                 'Return text rendered input differs from qualified own replay')
            write(audit/'return-package.json',back)
            write(audit/'return-witness.private.json',back_witness)
            returned=replay('return-package.json','return-witness.private.json','return-replay',240)
            need(returned['runtime_policy']==actual['runtime_policy'] and len(returned['rows'])==1 and
                 returned['input_witness_sha256']==S.digest(back_witness) and
                 returned['rows'][0]['input_ids_sha256']==actual['rows'][0]['input_ids_sha256'],
                 'Return text runtime or rendered input differs')
            back_proof=MP.installed_proof(p,returned,back,audit/'return-replay/private',canonical_message,H.aggregate)
            restored_bank=modality_snapshot('return')
            write(out/'modality-return-proof.private.json',{'status':'PASS','own_replay':back_proof,
                'charged_transition':MP.charged(restored_bank['transitions'][-1], returned['rows'][0])})
        else:
            run(exec_audit+[inside/vision_script,'--root',inside,'--model',p['before']['model'],
                            '--out',inside/'vision.private.json'], 'vision.private.log',660)
            need(load(audit/'vision.private.json')['status']=='PASS','Functional vision gate failed')
        need(owned(inspect(),'candidate',candidate_id),'Installed container replaced');no_foreign(inspect());binding(candidate_id,'candidate');status('accepted-status.private.log',p['identity']['elf_sha256'])
        checked_plan(root,a.plan_sha256,selected=False)
        need(sha(prod/'compose.yaml')==p['installed_compose_sha256'] and sha(cfg)==p['identity']['config_sha256'] and sha(backup)==p['before']['compose']['sha256'],'Installed selection changed')
        for item in p['artifacts']:need(sha(release/item['release_name'])==item['sha256'],'Installed release changed')
        result={'status':'PASS','detail_status':'QUALIFIED_PRODUCTION_PASS',**p['identity'],'identity':p['identity'],'admission':admission,'installed_replay':totals,'container_id':candidate_id,'compose_sha256':p['installed_compose_sha256'],'artifact_closure':p['artifacts'],'plan_sha256':a.plan_sha256,'parent_identity':p['before'],'out':str(out),'audit':str(audit)}
        if alternate:
            repeated = MR.validate_original(p,root) if mtp_only else MR.validate_kernel(p,root) if p['kind']=='qwen4-dflash2-kernel-production-v1' else MR.validate(p,root)
            need(repeated==alternate,'Alternate MTP admission changed')
            result.update(alternate_mtp1207={**alternate,'installed_profile':p['alternate_mtp1207']['profile']['installed_path'],
                                             'installed_runtime':str(release/'mtp1207'),
                                             'installed_files':MR.verify_installed(p,alternate)})
            result.update(alternate_release_metadata(p))
        if own:
            need((MP if modality else NP).preserved_alternate(p,root)==preserved,'Original alternate changed during installation')
            need(sha(release/'mtp1207-alternate.compose.yaml')==preserved['selectable_compose_sha256'],'Installed alternate descriptor changed')
            result.update(numerical_transition=p['numerical_transition'],own_replay_contract=p['own_replay_contract'],
                          preserved_alternate_mtp1207=preserved)
        if numerical:
            result.update(numerical_resident_banks=numerical_banks,
                          numerical_bank_log_sha256=sha(out/'numerical-banks.private.log'),
                          numerical_bank_readback_sha256=sha(out/'numerical-bank-readback.private.json'))
        result.update(image=p['before']['image'],parent_elf_sha256=p['before']['binary']['sha256'],expert_residency=10240,max_context=350000,kv='int8',prefill_pipe=512,
                      receipts={str(q):sha(q) for q in [out/'admission.private.json',out/'candidate-binding.private.json',out/'packs.private.json',out/'replay-comparison.private.json',out/'accepted-status.private.log',audit/'replay/run.json',audit/'vision.private.json',audit/'input-witness.private.json']})
        if modality:
            result.update(modality_implementation=p['modality_implementation'], installed_modality_banks=modality_evidence)
            files = [out/'modality-return-proof.private.json', audit/'return-package.json', audit/'return-witness.private.json']
            for directory in (audit/'vision-raw', audit/'return-replay'):
                files.extend(path for path in directory.rglob('*') if path.is_file())
            result['receipts'].update({str(path):sha(path) for path in files})
        write(release/'qualification.json',result);write(release/'manifest.json',result);(release/'source.txt').write_text(p['identity']['source_commit']+'\n');write(out/'promotion.private.json',result)
        paths=[release/x['release_name'] for x in p['artifacts']]+[release/'qualification.json',release/'manifest.json',release/'source.txt',cfg,prod/'compose.yaml',backup,root/'plan.private.json']
        if alternate:paths.extend(MR.destinations(p))
        if own:paths.append(release/'mtp1207-alternate.compose.yaml')
        with (release/'SHA256SUMS').open('x') as f:
            for q in sorted(set(paths)):f.write(sha(q)+'  '+str(q)+'\n')
        for q in release.rglob('*'):
            if q.is_file() and q.name!='strata':q.chmod(0o444)
        accepted=True;print(json.dumps({'status':result['status'],'identity':p['identity'],'tg_tps':totals['tg_tps']}),flush=True)
    except BaseException as error:
        failure=repr(error)
        try:
            state=inspect()
            if owned(state,'candidate',candidate_id):
                run(['docker','logs','--tail','2000',state['Id']],'failed-container.private.log',30)
        except BaseException:pass
        raise
    finally:
        for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,signal.SIG_IGN)
        if not accepted and stopped:
            try:
                selection=sha(prod/'compose.yaml');need(selection in (p['before']['compose']['sha256'],p['installed_compose_sha256']),'Recovery refuses foreign selection')
                state=inspect()
                if selection==p['installed_compose_sha256']:
                    if state:
                        need(owned(state,'candidate',candidate_id),'Recovery refuses foreign production container')
                        if state['State']['Running']:run(compose+['-f',prod/'compose.yaml','stop','-t','120','strata'],'failed-stop.private.log',180)
                    empty();checked_plan(root,a.plan_sha256,selected=False);need(sha(backup)==p['before']['compose']['sha256'],'Rollback backup differs')
                    run([prod/'stratactl','rollback',backup],'rollback.private.log',1100)
                elif not state or not state['State']['Running']:
                    need(not state or owned(state,'before',before['Id']),'Recovery refuses foreign stopped container');empty();run([prod/'stratactl','start'],'restore.private.log',1100)
                restored=inspect();need(owned(restored,'before'),'Recovered selection ownership differs');no_foreign(restored)
                write(out/'recovered-binding.private.json',binding(restored['Id'],'before'));status('recovered-status.private.log',p['before']['binary']['sha256'])
                write(out/'failure.private.json',{'status':'FAILED_RECOVERED','error':failure,'restored_elf':p['before']['binary']['sha256']})
            except BaseException as recovery:
                write(out/'failure.private.json',{'status':'FAILED_RECOVERY_REFUSED','error':failure,'recovery_error':repr(recovery)});raise


if __name__=='__main__':main()
