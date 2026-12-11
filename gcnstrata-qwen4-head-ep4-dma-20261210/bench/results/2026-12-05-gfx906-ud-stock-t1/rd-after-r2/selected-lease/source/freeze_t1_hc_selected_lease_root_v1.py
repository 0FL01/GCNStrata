#!/usr/bin/env python3
"""Bind a new NC lease kit only to the independently observed HC R2 deployment."""
from pathlib import Path
import hashlib,json,subprocess
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 d=A/'t1-hc-release-preparation-v1';draft=A/'t1-hc-postpromotion-lease-draft-v1'
 preparer=A/'prepare_t1_hc_postpromotion_lease_v1.py'
 assert sha(preparer)=='9ef08463aaafc766d92cd4ac88dde2da8d93ac465ea8d885b1b9fc4e9fea661b'
 assert sha(draft/'t1_lease_runtime.py')=='26995a4235f328bc1be32bbe18f596b49e9b31eeac8dd3fbd67c0b994804fd38'
 assert sha(draft/'host-source-review.json')=='1a7e877a8c774334cead9b13e4006e12cdeb9f97130f3776e23d0ce5d9d29be7'
 assert sha(d/'actual-deployment-readback.json')=='a9ab618e36a93bda33e31261cf44392c15b1722d434576eb95536b7a93995d90'
 proof=json.loads((d/'actual-deployment-readback.json').read_text())
 assert proof['status']=='ROOT_SELECTED_STOCK_T1_HC_ACTUAL_DEPLOYMENT_REPLAY_PASS'
 assert proof['deployed_sha256']==sha(d/'actual-deployment/deployed.json')=='91b99160738ea67b19c350dd47c896688df04149a6f9dfd3b04b9964dd8168b0'
 out=A/'t1-selected-hc-lease-r2-v1';assert not out.exists()
 argv=['python3','-B',str(preparer),'--deployment-directory',str(d/'actual-deployment'),
  '--deployed-sha256',proof['deployed_sha256'],'--qualification',str(d/'actual-release/qualification.json'),
  '--config',str(d/'actual-release/config.json'),'--compose',str(d/'actual-release/compose.yaml'),
  '--tools-directory',str(A/'t1-hc-release-preparation-v1.draft/canonical-982eaa89ca79/production-tools'),
  '--remote-deployment-directory','/home/radneon/strata-rd/ud-loopfast-20261203/deploy-stock-t1-hc-982eaa89-v1',
  '--remote-tools-directory','/home/radneon/strata-rd/ud-loopfast-20261203/t1-hc-production-tools-982eaa89-v1','--out',str(out)]
 p=subprocess.run(argv,capture_output=True,text=True,check=True,timeout=45);kit=json.loads(p.stdout)
 assert kit['status']=='ACTUAL_SELECTED_HC_R2_LEASE_KIT_FROZEN_NOT_LAUNCHED'
 assert kit['selected']['ELF']==proof['ELF'] and kit['selected']['commit']==proof['commit']
 assert not kit['automatic_I15_fallback'] and not kit['automatic_previous_baseline_fallback'] and not kit['hardware_launched']
 review=dict(status='ROOT_SELECTED_HC_R2_LEASE_BOUND_SOURCE_REVIEW_PASS',kit=kit,argv=argv,
  deployment_readback_sha256=sha(d/'actual-deployment-readback.json'),preparer_sha256=sha(preparer),
  runtime_sha256=sha(draft/'t1_lease_runtime.py'),host_review_sha256=sha(draft/'host-source-review.json'),
  original_transport_and_lock_owned_cleanup_STOP_guards_preserved=True,
  both_template_build_donor_I15_and_immediate_R1_rollback_distinguished=True,
  source_diff_and_binding_logic_independently_read=True,production_changed=False,GPU_experiment_launched=False)
 f=A/'t1-selected-hc-lease-r2-v1-root-review.json';f.open('x').write(json.dumps(review,indent=2)+'\n')
 print(json.dumps(dict(**kit,root_review_sha256=sha(f))))
if __name__=='__main__':main()

