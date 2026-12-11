"""One specific R16 Phase+F32-router target; its plain-Phase comparator is not e12."""
import json
import math
from pathlib import Path

import agentops_http_candidate as C
import agentops_http_window as W
import agentops_numerical_policy as N
from agentops_numerical_promotion import THRESHOLDS, preserved_alternate

need, load, sha = C.need, C.load, C.sha
KIND = 'qwen4-dflash2-phase-router-production-v1'
TRANSITION = {'kind': N.PHASE_ROUTER_PROFILE,
              'environment_delta': {'STRATA_Q4_W4A4': 'g16-g32pp', 'STRATA_Q4_ROUTER_F32':'1'}}
ROOT = Path('/home/radneon/strata-rd/qwen4-decode-frontier-20261209')
CAMPAIGN = ROOT/'selected-decode-r16'
SOURCE = ROOT/'phase-router-9dce5f97-cpu-v1'
FRONTEND = SOURCE/'staged-v1/fixed32/phase-router'
IDENTITY = dict(source_commit='9dce5f9738f20c46859a0eddeeea9a81a9ba9260',
                elf_sha256='8e4a541dae2ab4f40e3308288af31f1c082fa9c66fa1f59b54afa41a729468ba',
                config_sha256='366b2adcbbe09b82e8fad6759ec927df049aaf7f92f1ac3e39b7176ce4dc4cf7')
REFERENCE = dict(source_commit='e12e899feb9d40353267c149f2876946aa184e56',
                 elf_sha256='ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2',
                 config_sha256='860168c06d5ca213d7853bf7291dfe827617c5cd00117364eead536f5f75b37a')
QUAL = 'a83eb7deb58cdbac1136af710a6e7695c5dc69aa7847e24a0bc7a3dea847fd7b'
CPU_QUAL = '36d16714393d55820cc65962627e06282a958d82569d2a94ce011c96ebe7f631'
IMAGE = 'sha256:e760829a2fc65d6e416556a993c2b13aba7abe55fb034c39f434ce18cf49b4e5'
HARNESS = 'e150e1061d784b864427d60529e98bd36e8b856857bf331d3708186bec3665d4'


def identity(record):
    return dict(source_commit=record['source_commit'], elf_sha256=record['binary']['sha256'],
                config_sha256=record['config']['sha256'])


def transition(p):
    need(p['kind']==KIND and p['numerical_transition']==TRANSITION and p['thresholds']==THRESHOLDS and
         p['own_replay_contract']==N.ADAPTIVE_REPLAY_CONTRACT and p['identity']==IDENTITY and
         identity(p['before'])==REFERENCE and p['harness_implementation_sha256']==HARNESS and
         set(p['router_evidence'])=={'native_closure','reference_receipt','candidate_receipt'} and
         not {'alternate_mtp1207','head_transition','kernel_transition'} & p.keys(), 'Unexpected R16 release contract')


def inspect_container(name):
    # Never request Config.Env. These are the only fields the lifecycle uses.
    fields='{"Id":{{json .Id}},"Image":{{json .Image}},"State":{"Running":{{json .State.Running}}},"Mounts":{{json .Mounts}},"Config":{"Cmd":{{json .Config.Cmd}},"Labels":{{json .Config.Labels}}}}'
    r=C.run(['docker','inspect','--type','container','--format',fields,name]);
    if r.returncode==0:return C.data(r.stdout)
    need(r.returncode==1 and not r.stdout.strip() and r.stderr.decode().strip().lower() in
         {f'{prefix}no such {kind}: {name.lower()}' for prefix in ('error: ','error response from daemon: ') for kind in ('container','object')}, 'Cannot establish container absence')
    return None


def frontend(p,root,manifest):
    # 041 is the actual tested HTTP/renderer recipe, *not* a native/build certificate.
    m=FRONTEND/'manifest.private.json'; need(sha(m)=='f4f15f61b7ad1af04f46b9f41f812d09d60855feebd69639f0982916d5e9620d' and
        p['http_packet']==str(FRONTEND) and C.pin(p['http_manifest'])==m and manifest==load(m), 'Different HTTP packet')
    for name,d in manifest['files'].items():need(sha(FRONTEND/name)==d,'Changed frontend: '+name)
    need(sha(root/'agentops_http_container.py')==manifest['files']['agentops_http_container.py'] and
         sha(root/'vision_probe.py')=='86b158424f3226cc652516d5018d3805d105a3b01402865c34a26f1d02e6f2e9' and
         sha(root/'red224.png')=='bca744cb09ea50114128c16c1bf819092637a5ad238373c0aab8ff7af1ffb199','Different installed probe or vision predicate')
    recipe=manifest['recipe']; old,new=recipe['production'],recipe['candidate']
    need(old==p['before'] and identity(old)==REFERENCE and identity(new)==IDENTITY and manifest['identity']==IDENTITY and
         new['numerical_transition']==TRANSITION and new['environment_delta']==TRANSITION['environment_delta'], 'Foreign frontend control')
    for item in (old['config'],old['binary'],old['compose'],old['controller'],new['binary'],new['config'],*recipe['external_pins']):C.pin(item)
    expected=load(old['config']['path']); need(not set(TRANSITION['environment_delta']) & expected['env'].keys(),'Expected original e12');expected['env'].update(TRANSITION['environment_delta'])
    need(expected==load(new['config']['path'])==load(root/'candidate.json'),'Non-router controls changed')
    build=SOURCE/'build-receipt.private.json';need(sha(build)=='9952ce4751696f4676e3555c13eb10b45effd858e33feb1b631f5ad4fbdd1227','Different CPU build')
    b=load(build);need(b['status']=='PASS_CPU_BUILD_ONLY' and b['source_commit']==IDENTITY['source_commit'] and b['elf_sha256']==sha(new['binary']['path']),'Wrong CPU build')
    for name,d in b['files'].items():need(sha(SOURCE/name)==d,'CPU build evidence differs: '+name)


def raw_round(directory, ident, H, cpu):
    """Prove work and correctness from actual task and turn artifacts, not just totals."""
    from protocol import canonical_message
    run=load(directory/'run.json'); raw=directory/'private'; package=load(raw/'replay.json')
    tasks={t['task_id']:t['task_sha256'] for t in cpu['tasks']}; turns=[]; ttcr={}
    need(run['tasks']==tasks and run['status']=='PASS' and run['kind']=='agentops-live' and run['identity']==ident and
         run['implementation_sha256']==HARNESS and run['image_sha256']==IMAGE and run['sampling']==W.SAMPLING and
         run['limits']==W.LIMITS and [t['task_id'] for t in run['results']]==list(W.TASKS) and
         all(package[k]==run[k] for k in ('tasks','limits','sampling')), 'Live workload, verdict or budget differs')
    for task in run['results']:
        name=task['task_id']; d=raw/name; ttcr[name]=task['ttcr_s']; t=H.load_task(name)
        need(task==load(d/'summary.json') and task['status']=='success' and task['reason'] is None and not task['incomplete_request'] and
             t.identity==tasks[name]==task['task_sha256'] and 0<ttcr[name]<=task['wall_s'] and
             math.isfinite(task['wall_s']) and task['trajectory_sha256']==H.digest(load(d/'trajectory.json')), 'Incomplete task: '+name)
        files=dict(t.initial); final=load(d/'final-artifacts.json');need(set(final)<=set(t.allowed),'Unexpected final artifact')
        for path in t.allowed:
            if path in final:files[path]=final[path].encode('utf-8')
            else:files.pop(path,None)
        need(task['final_workspace_sha256']==H.workspace_digest(files) and task['totals']==dict(H.aggregate(task['turns']),counts_complete=True), 'Final task workspace/work differs')
        need(0<len(task['turns'])<=W.LIMITS['max_turns'],'Task turn inventory differs')
        for i,row in enumerate(task['turns'],1):
            turn=d/f'turn-{i:02d}'; item=package['rows'][len(turns)]; body=load(turn/'request.json'); rsp=load(turn/'response.json')
            need(item['task_id']==name and i==item['index']==row['index'] and body==item['request'] and
                 H.digest(body)==item['request_sha256']==rsp['request_sha256']==row['request_sha256'] and
                 rsp['model']==body['model']==run['model'] and item['expected_observation']==row and item['expected_usage']==rsp['usage'] and
                 item['expected_message']==canonical_message(rsp['message']) and row['finish_reason']==rsp['finish_reason'] and
                 row['history']['ram_blobs']==row['history']['file_blobs']==0 and row['reused_tokens']==0,'Live turn differs')
            N.http_raw_accounting(row,rsp,body);turns.append(row)
        # The harness can finish on a final answer or an explicit check tool.
        expected_tests=next(x['reference_tests'] for x in cpu['tasks'] if x['task_id']==name)
        last=d/f"turn-{len(task['turns']):02d}"; oracles=[]
        if (last/'final-oracle.json').is_file():oracles.append(load(last/'final-oracle.json'))
        for f in last.glob('tool-*.json'):
            tool=load(f)
            if tool['name']=='check' and tool['workspace_sha256']==task['final_workspace_sha256']:
                oracles.append(tool['result'])
        need(any(o.get('ok') is True and o.get('tests_pass') is True and o.get('tests_run')==expected_tests
                 for o in oracles),'No passing independent final-artifact oracle: '+name)
    need(len(package['rows'])==len(turns) and sum(ttcr.values())==run['total_ttcr_s'],'Live round total differs')
    return run,turns,ttcr


def installed_proof(plan,actual,package,responses,canonical_message,aggregate):
    transition(plan);need(actual['identity']==IDENTITY,'Installed router target differs')
    return N.http_own_replay(actual,package,responses,canonical_message,aggregate,N.PHASE_ROUTER_PROFILE,N.ADAPTIVE_REPLAY_CONTRACT)


def installed_bank_witness(log):
    need(len(log.encode())<=16<<20,'Oversize installed startup log'); return N.bank_witness(log,N.PHASE_ROUTER_IMPL)


def cpu_qualification(H):
    p=ROOT/'r16-remote-agentops-client-v1/cpu-qualification/qualification.json'
    need(sha(p)==CPU_QUAL,'CPU qualification bytes changed');q=load(p)
    need(q['status']=='PASS' and q['implementation_sha256']==H.implementation_identity()==HARNESS and q['image_sha256']==IMAGE and
         [x['task_id'] for x in q['tasks']]==list(W.TASKS) and sum(x['reference_tests'] for x in q['tasks'])==132 and
         all(x['initial_fails'] and x['reference_passes'] for x in q['tasks']),'Expected real bad/reference CPU suite')
    return q


def audit_arm(arm,ident,H,cpu):
    from protocol import canonical_message
    binding=load(arm/'binding-before.private.json'); need(binding==load(arm/'binding-after.private.json') and
        all(binding[k]==ident[k] for k in ('elf_sha256','config_sha256')) and load(arm/'identity.json')==ident,'Live process changed')
    summary=load(arm/'arm.private.json');need(summary['status']=='COMPLETE' and summary['identity']==ident and summary['owned_cleanup'] is True and
         summary['task_passes']==8 and summary['image_sha256']==IMAGE,'Incomplete real live/replay/cleanup')
    rounds=[raw_round(arm/f'live-r{i}',ident,H,cpu) for i in range(2)]
    keys=('tasks','limits','sampling','model','runtime_policy','image_sha256','implementation_sha256')
    policy={k:rounds[0][0][k] for k in keys};need(all(rounds[1][0][k]==v for k,v in policy.items()),'Unmatched repeats')
    totals=H.aggregate([r for _,rows,_ in rounds for r in rows]);ttcr=sum(sum(t.values()) for _,_,t in rounds)
    need(totals==summary['live_pooled'] and ttcr==summary['live_ttcr_s'],'Summary rate/work/TTCR differs')
    package=load(arm/'own-package.private.json'); witness=load(arm/'own-input-witness.private.json'); replay=load(arm/'own-replay-r0/run.json')
    need(package==load(arm/'live-r0/private/replay.json') and replay['identity']==ident and replay['runtime_policy']==policy['runtime_policy'] and
         replay['implementation_sha256']==HARNESS and replay['package_sha256']==witness['package_sha256']==H.digest(package) and
         replay['input_witness_sha256']==H.digest(witness) and witness['config_sha256']==ident['config_sha256'] and
         witness['renderer']==binding['renderer'] and len(replay['rows'])==len(witness['rows'])==len(rounds[0][1]),'Own replay not bound to observed run')
    for r,w in zip(replay['rows'],witness['rows']):need(r['request_sha256']==w['request_sha256'] and r['input_ids_sha256']==w['token_ids_sha256'] and
        r['fresh_tokens']==w['token_count'] and r['history']['ram_blobs']==r['history']['file_blobs']==0,'Replay input or residency differs')
    # The e12 comparator has original arithmetic: use the common raw-accounting
    # contract directly, not a fictional Phase label for its own replay.
    raw=summary['own_replay'];need(raw['status']=='OWN_EXACT_COMMITTED_TEXT_REPLAY_PASS' and raw['requests']==len(replay['rows']) and
        raw['totals']==H.aggregate(replay['rows'])==replay['totals'],'Own replay counters differ')
    for i,(r,f) in enumerate(zip(replay['rows'],package['rows']),1):
        response=load(arm/f'own-replay-r0/private/response-{i:04d}.json'); expected=f['expected_observation']; stable=('fresh_tokens','reused_tokens','output_tokens','engine_generated')
        N.http_raw_accounting(r,response,f['request']);need(all(r[k]==f[k] for k in ('task_id','index','request_sha256')) and
            r['request_sha256']==response['request_sha256']==H.digest(f['request']) and response['model']==f['request']['model'] and
            response['usage']==f['expected_usage'] and canonical_message(response['message'])==f['expected_message'] and
            response['finish_reason']==expected['finish_reason'] and r['application_exact'] and r['usage_exact'] and
            all(r[k]==expected[k] for k in stable) and r['counters_exact'] is all(r[k]==expected[k] for k in (*stable,'draft_accepted','draft_offered')),'Replay output differs')
    changes=sum(not r['counters_exact'] for r in replay['rows']);need(replay['status']==raw['raw_status']==('MISMATCH' if changes else 'PASS') and
        raw['changed_adaptive_draft_rows']==changes and raw['package_sha256']==replay['package_sha256'],'Adaptive counters not explained')
    return dict(live_pooled=totals,live_ttcr_s=ttcr,per_task_ttcr_s={k:sum(t[k] for _,_,t in rounds) for k in W.TASKS},
                live_requests=sum(len(rows) for _,rows,_ in rounds),own_replay=raw,policy=policy)


def native_admission(n,closed):
    hw=n['hardware'];need(n['schema']=='qwen4.phase-router-native-reparse.v1' and n['status']=='PASS_ALL_RAW_GATES' and
        n['identity']==IDENTITY and n['plan_sha256']=='93d669eb3315e9e234f899dd983d26ccf24f59ccbf03ff4228a46088b253fa4e' and
        set(hw)=={'fixed32','state','performance','decode','capacity'},'Incomplete raw native closure')
    names=dict(fixed32='041-phase-router-fixed32',state='042-phase-router-state',performance='043-phase-router-64k',
               decode='044-phase-router-decode28',capacity='045-phase-router-350k')
    for k,name in names.items():
        need(closed['native_gate_outcomes'][name]['receipt_sha256']==sha(CAMPAIGN/name/'receipt.private.json')==hw[k]['receipt_sha256'] and
             closed['native_gate_outcomes'][name]['status']=='PASS_'+k.upper() and
             hw[k]['terminal_sha256']==sha(CAMPAIGN/'jobs'/(name+'.result.json')), 'Native closure not in recovered lease')
    for path,digest in n['files_sha256'].items():C.pin(dict(path=path,sha256=digest))
    need(hw['state']['requests']==21 and hw['state']['full_gdn_witnesses']==570 and hw['capacity']['requests']==2 and
         all(a['generated']==16 and a['read_n']==349000 and not a['reused'] for a in hw['capacity']['actual'].values()) and
         hw['performance']['requests']==6 and hw['performance']['screen']['within_bound'] is True and
         0<hw['performance']['vs_e12_033']<=THRESHOLDS['max_prefill_ratio'] and hw['decode']['requests']==56 and
         hw['decode']['screen']['requests']==28 and set(hw['fixed32']['observations'])=={'e12','phase-router'},'Native actual work or cost rejected')
    return hw


def closed_campaign(p):
    path=C.pin(p['campaign_closure']);need(path==CAMPAIGN/'closure.private.json','Wrong closure directory');c=load(path)
    w=c['worker'];restore=c['production']; need(c['campaign']=='R16' and c['status']=='CLOSED_RECOVERED_SELECTED_PRODUCTION' and
         c['lease_exit']==0 and (CAMPAIGN/'lease.exit').read_text().strip()=='0' and not w['error'] and not w['pending_jobs'] and not w['unresolved_jobs'] and
         c['counts']['submitted']==w['jobs_completed']==len(c['results']) and c['counts']['unresolved']==c['counts']['timed_out']==0 and
         restore['identity']==REFERENCE and restore['final_qualification_sha256']==QUAL and restore['healthy_loaded_idle'] and
         restore['old_owner_processes_gone'] and restore['authenticated_smoke_and_unauthenticated_rejection'] and not restore['selection_changed'], 'R16 was not recovered')
    for name,d in c['evidence_sha256'].items():need(Path(name).name==name and sha(CAMPAIGN/name)==d,'Guard closure changed')
    for r in c['results']:
        name=r['job']; need(Path(name).name==name and not r['timed_out'] and r['cleanup_error'] is None and
            sha(CAMPAIGN/'jobs'/(name+'.json'))==r['job_sha256'] and sha(CAMPAIGN/'jobs'/(name+'.result.json'))==r['result_sha256'],'Unbound terminal')
    return c


def paired_cost(old,new):
    need(old['policy']==new['policy'],'Actual tasks, sampling, CPU sandbox, model or runtime policy unmatched')
    ratio=new['live_pooled']['tg_tps']/old['live_pooled']['tg_tps'];ttcr=new['live_ttcr_s']/old['live_ttcr_s']
    need(math.isfinite(ratio) and ratio>=THRESHOLDS['min_live_gain'] and 0<ttcr<=THRESHOLDS['max_ttcr_ratio'], 'R16 actual task throughput or TTCR failed')
    return ratio,ttcr


def admit(p,root,H,manifest):
    transition(p); closed=closed_campaign(p); cpu=cpu_qualification(H); evidence={k:C.pin(v) for k,v in p['router_evidence'].items()}
    hw=native_admission(load(evidence['native_closure']),closed)
    olddir=CAMPAIGN/'048-live-e12-reference'; newdir=CAMPAIGN/'055-phase-router-live-agentops'
    need(evidence['reference_receipt']==olddir/'receipt.private.json' and sha(evidence['reference_receipt'])=='5d7d4e46ed3021eb662ec8dec72b4093d9307f1de3dbb2190f02d2f4e8e540ec' and
         evidence['candidate_receipt']==newdir/'receipt.private.json','Wrong matched live windows')
    left,right=load(evidence['reference_receipt']),load(evidence['candidate_receipt'])
    live_plan=C.pin(p['router_provenance']['candidate_live_plan']);seal=C.pin(p['router_provenance']['candidate_live_seal']);lp=load(live_plan);pre=load(seal)
    need(live_plan.parent==ROOT/'phase-router-live-9dce5f97-v3' and sha(live_plan)=='afd948845f0cefbdf95199ea8f447c121ec40ee8211428162b5a1bc720c64aca' and
         live_plan.parent==seal.parent and live_plan.name=='plan.private.json' and seal.name=='prerequisites.private.json' and
         pre['plan']==p['router_provenance']['candidate_live_plan'] and pre['pre_gpu_sealed'] and
         lp['campaign']==str(CAMPAIGN) and lp['out']==str(newdir) and lp['arms']['phase-router']['identity']==IDENTITY and
         pre['candidate']==IDENTITY and pre['reference']['receipt']==p['router_evidence']['reference_receipt'] and
         lp['adaptive_replay_contract']==p['own_replay_contract']==right['adaptive_replay_contract'],'Wrong prospective live plan or seal')
    for d,receipt in ((olddir,left),(newdir,right)):
        term=load(CAMPAIGN/'jobs'/(d.name+'.result.json'));need(term['returncode']==0 and term['stop_reason'] is None and
            closed['native_gate_outcomes'][d.name]['receipt_sha256']==sha(d/'receipt.private.json') and receipt['kfd_after']['status']=='OWN_DEVICES_EMPTY','Live worker/lease closure differs')
    need(left['status']=='PASS_FRESH_E12_REFERENCE' and right['schema']=='qwen4.phase-router-live-pair.v1' and right['status']=='PASS_PHASE_ROUTER_LIVE_PAIRED' and
         right['plan_sha256']==sha(live_plan) and
         right['seal_sha256']==sha(seal) and right['reference']['receipt']==p['router_evidence']['reference_receipt'] and
         right['owner']==left['owner'] and right['candidate_identity']==IDENTITY and right['reference_identity']==REFERENCE and
         not right['historical_performance_inherited'] and right['matched_cost_qualified'] and right['task_quality_qualified'], 'No successful matched live qualification')
    need(right['native_gate_receipts'].keys()==hw.keys() and all(v['sha256']==hw[k]['receipt_sha256'] for k,v in right['native_gate_receipts'].items()),'Live window used other native gates')
    files={str(f) for f in newdir.rglob('*') if f.is_file() and f!=evidence['candidate_receipt']}
    need(files==right['raw_files_sha256'].keys(),'Candidate raw live file inventory differs')
    for path,digest in right['raw_files_sha256'].items():C.pin(dict(path=path,sha256=digest))
    oldarm,newarm=olddir/'e12',newdir/'phase-router';old,new=audit_arm(oldarm,REFERENCE,H,cpu),audit_arm(newarm,IDENTITY,H,cpu)
    after=load(newarm/'binding-after.private.json');before=load(oldarm/'binding-after.private.json')
    need(after['architecture_profile']==N.PHASE_ROUTER_PROFILE and before['auth'] and after['auth'] and after['idle'] and after['loaded'] and
         after['argv_sha256']==after['base_argv_sha256']==before['argv_sha256'] and
         after['base_environment_sha256']==before['environment_sha256']!=after['environment_sha256'], 'Observed settings changed')
    need(left['arm']==load(oldarm/'arm.private.json') and right['candidate_arm']==load(newarm/'arm.private.json'),'Live arm receipt differs')
    ratio,ttcr=paired_cost(old,new); pair=right['comparison'];need(pair['tg_ratio']==ratio and pair['ttcr_ratio']==ttcr,'Cost is not reproducible')
    for target,source in (('replay-package.json','own-package.private.json'),('identity.json','identity.json'),
                          ('http/own-input-witness.private.json','own-input-witness.private.json'),('http/own-replay-r0/run.json','own-replay-r0/run.json')):
        need(sha(root/target)==sha(newarm/source),'Install operand differs from actual new target: '+source)
    need(sha(root/'selected-qualification.private.json')==QUAL,'Selected qualification changed')
    # Compare against full readbacks, not just a count or the expected layout.
    banks=load(CAMPAIGN/'041-phase-router-fixed32/receipt.private.json')['arms'][1]['banks']
    runtime=(newarm/'native-runtime.private.log').read_text();need(json.loads(json.dumps(installed_bank_witness(runtime)))==banks and
        N.runtime_witness(runtime,N.PHASE_ROUTER_IMPL)==load(newarm/'phase-router-witness.private.json')['runtime'],'Actual task runtime/bank differs')
    http={'tasks_passed':8,'replay_requests':new['own_replay']['requests'],'frozen_replay':new['own_replay']['totals'],
          'live_pooled':new['live_pooled'],'baseline_live_pooled':old['live_pooled'],'live_ttcr_total_s':new['live_ttcr_s'],
          'baseline_live_ttcr_total_s':old['live_ttcr_s'],'live_tg_ratio':ratio,'ttcr_ratio':ttcr,
          'per_task_ttcr_s':dict(reference=old['per_task_ttcr_s'],candidate=new['per_task_ttcr_s']),
          'expected_installed_banks':banks,'changed_output_work_explicit':True}
    return hw,http,preserved_alternate(p,root)
