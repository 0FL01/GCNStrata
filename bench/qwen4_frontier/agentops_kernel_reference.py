"""Admit a qualified, installed DFlash8 window as a kernel performance baseline.

Its raw MISMATCH draft counters are retained. The original f7 replay and raw
HTTP responses remain the independent canonical target-work/finish oracle.
"""
from pathlib import Path
import sys

import agentops_kernel_policy as K
import agentops_spec_policy as S
from agentops_http_candidate import digest, encoded, load, need, pin


def reference(plan,_depth=0):
    need(_depth<8,'Selected performance-reference source chain exceeds its explicit bound')
    import agentops_http_window as W
    ref=plan['reference'];root=Path(ref['directory'])
    need(ref.get('kind')==K.REFERENCE_KIND and set(ref['files'])==set(W.CANDIDATE_REFERENCE_FILES),
         'Complete selected DFlash window file set required')
    for name,sha in ref['files'].items():pin({'path':str(root/name),'sha256':sha})
    need('decode_build' in ref and 'installed_qualification' in ref,'Selected decode build and installed qualification required')
    receipt,identity,selected_identity,package_path=W.candidate_reference(ref,root)
    canonical_ref=ref['canonical_reference']
    need(canonical_ref.get('kind') in ('selected-window-v1','candidate-window-v1','selected-fixed-replay-v1'),
         'Canonical reference must be an original exact MTP4 record')
    canonical=W.reference(dict(plan,reference=canonical_ref))
    if receipt.get('kernel_transition'):
        K.transition(receipt['kernel_transition'])
        parent_ref=ref.get('performance_parent',{})
        need(parent_ref.get('kind')==K.REFERENCE_KIND and parent_ref.get('directory')!=ref['directory'],
             'Selected kernel window needs its independently qualified performance parent')
        # A finite supplied JSON tree is the source chain, never filesystem discovery.
        parent=reference(dict(plan,reference=parent_ref),_depth+1)
        need(receipt['reference_identity']==receipt['selected_reference_identity']==parent['identity'] and
             receipt['comparison'].get('canonical_reference_identity')==canonical['identity'] and
             receipt['comparison'].get('performance_reference_identity')==parent['identity'] and
             receipt['comparison'].get('performance_reference_totals')==parent['replay']['totals'] and
             parent['package']==canonical['package'], 'Selected kernel parent/canonical source chain differs')
    else:
        need('performance_parent' not in ref and receipt['reference_identity']==canonical['identity'],
             'DFlash window canonical source differs')
    package=load(package_path)
    need(package==canonical['package'],'DFlash and canonical replay packages differ')
    runs=[load(root/name/'run.json') for name in ('live-r0','live-r1')]
    replay=load(root/'replay-r0/run.json')
    need(replay['runtime_policy'].get('spec')==8 and replay['identity']==identity and
         replay['status'] in ('PASS','MISMATCH'),'Completed selected DFlash8 replay required')
    for run in runs:
        W.admit_live_result(run,0)
        need(run['status']=='PASS' and all(row['status']=='success' for row in run['results']),
             'Selected DFlash performance reference requires all eight live tasks to pass')
    for run in [*runs,replay]:
        need(run['identity']==identity and run['implementation_sha256']==plan['harness']['implementation_sha256'] and
             run['tasks']==canonical['live'][0]['tasks'] and run['sampling']==W.SAMPLING and run['limits']==W.LIMITS and
             run['runtime_policy']==dict(canonical['replay']['runtime_policy'],spec=8),
             'Selected DFlash source/task/policy/harness differs')
    need(receipt['implementation_sha256']==plan['harness']['implementation_sha256'] and
         [(row['name'],row['exit_code'],row['status']) for row in receipt['runs']]==
         [('live-r0',0,'PASS'),('live-r1',0,'PASS'),('replay-r0',0 if replay['status']=='PASS' else 1,replay['status'])],
         'Selected DFlash reference process completion differs')
    response_names={'response-%04d.json'%i for i in range(1,len(package['rows'])+1)}
    need(set(ref['raw_responses'])==response_names,'Complete frozen raw response pins required')
    for name,sha in ref['raw_responses'].items():pin({'path':str(root/'replay-r0/private'/name),'sha256':sha})
    harness=Path(plan['harness']['directory']).resolve();sys.path.insert(0,str(harness))
    import harness as H
    from protocol import canonical_message
    need(Path(H.__file__).resolve()==harness/'harness.py' and H.implementation_identity()==plan['harness']['implementation_sha256'],
         'Qualified reference aggregation implementation differs')
    proof=S.replay_compare(canonical['replay'],replay,package,root/'replay-r0/private',canonical_message,H.aggregate)
    need(proof==receipt['comparison']['replay'],'Retained DFlash target-work proof is not reproducible')
    installed=load(pin(ref['installed_qualification']))
    need(installed.get('status')=='PASS' and installed.get('detail_status')=='QUALIFIED_PRODUCTION_PASS' and
         installed['identity']==identity and all(installed.get(key)==value for key,value in identity.items()),
         'Selected runtime has no matching installed qualification')
    http=installed['admission']['http']
    ttcr=sum(row['ttcr_s'] for run in runs for row in run['results'])
    pooled=H.aggregate([turn for run in runs for row in run['results'] for turn in row['turns']])
    need(http['frozen_replay']==replay['totals'] and http['live_ttcr_total_s']==ttcr and http['live_pooled']==pooled and
         http['raw_replay_status']==replay['status'],'Installed qualification does not bind the actual reference measurements')
    closure={item['container_alias']:item['sha256'] for item in installed['artifact_closure']}
    need(all(closure.get(item['path'])==item['sha256'] for item in S.artifact_closure(receipt['speculative_policy'])),
         'Selected installed DFlash dependency closure differs')
    return {'receipt':receipt,'identity':identity,'selected_identity':selected_identity,'live':runs,'replay':replay,
            'canonical_replay':canonical['replay'],'canonical_identity':canonical['identity'],
            'package':package,'package_path':str(package_path),'scope':{'kind':K.REFERENCE_KIND,
            'ttcr':'qualified selected DFlash live-r0/live-r1; unchanged measured identity',
            'exact_replay':'original canonical MTP4 frozen target work; raw DFlash proposal counters retained',
            'replay_package_sha256':digest(encoded(package)),'original_receipts_unchanged':True,
            'installed_qualification_sha256':ref['installed_qualification']['sha256'],
            'canonical_reference_identity':canonical['identity']}}
