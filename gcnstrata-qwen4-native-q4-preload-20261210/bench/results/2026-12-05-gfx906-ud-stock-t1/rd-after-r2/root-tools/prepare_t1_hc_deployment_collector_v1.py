#!/usr/bin/env python3
"""Derive the HC deployment readback observer; no MI50 calls."""
from pathlib import Path
import ast,hashlib,json
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 donor=A/'collect_t1_pw2_deployment_v1.py';s=donor.read_text();replacements=[
 ('t1-pw2-release-preparation-v1','t1-hc-release-preparation-v1'),
 ('9b506394674ac6165c06005c78295221365a50fa','982eaa89ca79150e99f795ac1055e745a0afe242'),
 ('9b506394','982eaa89'),('deploy-stock-t1-982eaa89','deploy-stock-t1-hc-982eaa89'),
 ('t1-stock-t1-promote-982eaa89','t1-stock-t1-hc-promote-982eaa89'),
 ('t1-pw2-production-tools-982eaa89','t1-hc-production-tools-982eaa89'),
 ('QUALIFIED_STOCK_T1_SELECTED','QUALIFIED_STOCK_T1_HC_SELECTED'),
 ('ROOT_SELECTED_STOCK_T1_ACTUAL_DEPLOYMENT_REPLAY_PASS','ROOT_SELECTED_STOCK_T1_HC_ACTUAL_DEPLOYMENT_REPLAY_PASS'),
 ('4ddca5fd9eb8fe2bbfa02cb405aeedd49a91c958772c8cd64df04feba1b847f4','529dbd937add862301608338d156c25c40975b50ed79cbc89e31983bdbb680be'),
 ('verify_selected_t1.py','verify_selected_hc.py'),
 ('404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb','322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'),
 ('de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a','404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb')]
 for a,b in replacements:assert a in s,a;s=s.replace(a,b)
 anchor="assert json.loads((Q/'root-live-identity.json').read_text())==json.loads((Q/'selected-after-smoke.json').read_text())"
 extra="""live=json.loads((Q/'root-live-identity.json').read_text())
assert live==json.loads((Q/'selected-after-smoke.json').read_text())
assert live['status']=='ACTUAL_SELECTED_STOCK_T1_HC_IDENTITY_PASS'
rollback=d['rollback'];assert sha(Path(rollback['compose']))==rollback['compose_sha256']=='3ca29cf1a5d95379ef5f0d47a01643e7c958bb99f847bc2da8ba023b11ebd763'
assert sha(Path(rollback['release'])/'strata')==rollback['ELF']=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
old=json.loads((R/'deploy-stock-t1-9b506394-v1/deployed.json').read_text())['rollback']
assert sha(Path(old['compose']))==old['compose_sha256']=='28728f21aaf03a5377c08f5c79ce13670af15a762417b00a678e104da31bdec0'
assert sha(Path(old['release'])/'strata')==old['ELF']=='de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a'
(Q/'rollback-chain.json').open('x').write(json.dumps(dict(immediate_qualified_T1_R1=rollback,historical_explicit_I15_T2=old,automatic_I15_fallback=False),indent=2)+chr(10))"""
 assert s.count(anchor)==1;s=s.replace(anchor,extra)
 anchor="assert d['rollback']['ELF']=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'"
 extra=anchor+"""
assert d['rollback']['compose_sha256']=='3ca29cf1a5d95379ef5f0d47a01643e7c958bb99f847bc2da8ba023b11ebd763'
assert d['root_qualification_bundle_sha256']==q['qualification_bundle_sha256']=='7605748f95b0b01f51fcb7c29cf33b3581ddbff6006a795f4440178cc6a6c10e'
assert d['production_tools_manifest_sha256']=='529dbd937add862301608338d156c25c40975b50ed79cbc89e31983bdbb680be'
identity=json.loads(data['root-live-identity.json'])
assert identity['status']=='ACTUAL_SELECTED_STOCK_T1_HC_IDENTITY_PASS'and identity['actual_elf']==d['actual_ELF']
assert identity['logical_layers']==48 and identity['owners']==4 and not identity['loop_adapter']and identity['native_MTP_width']==2
assert identity['physical_expert_slots']==[4271,4026,4098,3549]and identity['exact_native_args']and identity['exact_control_environment']
assert all(m['readonly']for m in identity['readonly_mounts'])
assert identity['authenticated_health']['authenticated']and identity['authenticated_health']['unauthenticated']==401
assert q['HC_production_opt_in']=={'STRATA_HC_BF16_N4_SHORT':'1','STRATA_HC_BF16_N4_DIRECT_SHORT':'1','STRATA_UD_T1_HC_N4_SHORT':'1'}
assert json.loads(data['rollback-chain.json'])['immediate_qualified_T1_R1']==d['rollback']"""
 assert s.count(anchor)==1;s=s.replace(anchor,extra)
 s=s.replace("authenticated_http_smoke=s,rollback=d['rollback'],","authenticated_http_smoke=s,rollback=d['rollback'],rollback_chain=json.loads(data['rollback-chain.json']),")
 ast.parse(s);out=A/'collect_t1_hc_deployment_v1.py';assert not out.exists();out.write_text(s)
 receipt=dict(status='ROOT_SOURCE_REVIEWED_HC_DEPLOYMENT_OBSERVER_DERIVED_NOT_EXECUTED',donor_sha256=sha(donor),collector_sha256=sha(out),
  deployed_identity_readback=True,original_authenticated_verifier_replayed=True,observer_writes_only_new_provenance_receipts=True,
  immediate_qualified_rollback='R1_404b',historical_I15_rollback_rehashed=True,production_selection_changed=False)
 p=A/'t1-hc-deployment-collector-v1-root-review.json';assert not p.exists();p.write_text(json.dumps(receipt,indent=2)+'\n')
 print(json.dumps(dict(collector=str(out),sha256=sha(out),review_sha256=sha(p))))
if __name__=='__main__':main()

