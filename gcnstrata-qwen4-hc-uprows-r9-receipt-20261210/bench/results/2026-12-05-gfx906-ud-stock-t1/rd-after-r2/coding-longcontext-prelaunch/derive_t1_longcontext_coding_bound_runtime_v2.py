#!/usr/bin/env python3
"""Derive the HC R2 matrix runtime from the reviewed R1 baseline binding, NC only."""
from pathlib import Path
import ast,hashlib,json
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
META='''def metadata():
 b=BUILD;s=json.loads((D/'build/source-receipt.json').read_text());q=json.loads((D/'selected/qualification.json').read_text())
 dep=json.loads((D/'selected/deployed.json').read_text());canonical=json.loads((D/'build/canonical-manifest.json').read_text())
 assert h.sha(D/'build/build-receipt.json')=='3b6c79ff2bc5e8265057d31482ac4866d567c9ef85b6f650c143cea41f6fcb51'
 assert b['status']=='CANONICAL_T1_HC_V5_CPU_BUILD_BYTE_PARITY_PASS'and b['ELF']==ELF and b['base_ELF']==BASE_ELF
 assert b['selected_production_ELF']=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
 assert b['commit']==s['commit']==canonical['commit']==q['commit']==dep['commit']==PINS['selected']['commit']==COMMIT
 assert b['source_receipt_sha256']==h.sha(D/'build/source-receipt.json')=='0083b977763d22dc7015c56da8022735c0f2edab7945225c5a84ba79f6e73c29'
 assert b['source_manifest_sha256']==s['manifest_sha256']==h.sha(D/'build/canonical-manifest.json')=='35db72ba8ec85250b42a92c4a9f92564b471a1867ee145834e77917f08cc214d'
 for key in('all_nine_static_libraries_byte_identical_to_isolated_v5','isolated_v5_byte_identical','only_prefill_static_library_differs_from_I15','existing_N4_kernel_object_byte_identical'):assert b[key]
 assert len(b['complete_static_libraries'])==9 and set(b['libraries'])<=set(b['complete_static_libraries'])
 assert b['N4_kernel_object_sha256']=='191849b285842c17dd3539a8a106e97e25aa9665dc47802daba1625f8fa64c8c'
 assert b['image']==s['image']==IMAGE and b['configure_sha256']==s['configure_sha256']==canonical['configure_sha256']
 assert s['runtime_changed_paths']==['include/strata/prefill/prefill.hpp','src/prefill/prefill.cpp','src/program/generate.cpp']
 assert b['source_directory']==s['source_directory']
 assert dep['status']=='QUALIFIED_STOCK_T1_HC_SELECTED'and dep['actual_ELF']==q['elf']==ELF
 assert q['status']=='STOCK_T1_HC_RELEASE_PREPARED_NOT_SELECTED'and q['base_elf']==b['selected_production_ELF']and q['build_base_elf']==BASE_ELF
 assert q['HC_default_OFF']and q['HC_production_opt_in']=={n:'1'for n in HC_FLAGS}
 assert q['physical_expert_slots']==[4271,4026,4098,3549]and q['reserves_mib']==[1600,2300]
 assert dep['release']==str(SELECTED)and PINS['selected']['ELF']==ELF and PINS['selected']['source_sha256']==SOURCE
 assert h.sha(D/'selected/deployed.json')==PINS['deployed_sha256']
 assert h.sha(D/'selected/qualification.json')==dep['qualification_sha256']==PINS['selected']['qualification_sha256']=='f193551f577db73bae5398ba8005475fa78125a9a3c5023b02b89f4f1e07e77e'
 assert q['build_receipt_sha256']==h.sha(D/'build/build-receipt.json')and q['source_receipt_sha256']==b['source_receipt_sha256']
 assert not PINS['automatic_I15_fallback']and not dep['T2_snapshots_imported']
 selected={x['path']:x for x in canonical['entries']};pins=json.loads((D/'source-pins.json').read_text())['runtime_sources']
 assert pins['src/program/generate.cpp']==SOURCE and q['runtime_sources'].items()<=pins.items()
 for n,pin in pins.items():
  e=selected[n];p=D/'source'/n
  assert e['sha256']==e['git_blob_sha256']==h.sha(p)==pin and e['bytes']==p.stat().st_size
  assert int(e['mode'],8)&0o777==p.stat().st_mode&0o777,n
 return dict(status='CANONICAL_SELECTED_HC_V5_SOURCE_METADATA_PASS',commit=COMMIT,ELF=ELF,source_sha256=SOURCE,
  canonical_source_manifest_sha256=h.sha(D/'build/canonical-manifest.json'),source_files=len(pins),
  selected_deployment_sha256=PINS['deployed_sha256'],known_PP4_qualified=False,HC_short_qualified=True)
'''
def main():
 donor=A/'t1-longcontext-baseline-matrix-v1/runtime.py'
 text=donor.read_text();tree=ast.parse(text);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='metadata')
 lines=text.splitlines(True);text=''.join(lines[:node.lineno-1])+META+''.join(lines[node.end_lineno:])
 replacements=[
  ('R1-bound clean constructed long-context baseline; draft requires a later explicit root freeze.','Actual HC R2-bound clean C04 long-context benchmark; root freezes a new packet.'),
  ("D=Path(__file__).resolve().parent","D=Path(__file__).resolve().parent\nsys.path.insert(0,str(D/'fixture/canonical/tools'))"),
  ("ELF='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'","ELF='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'"),
  ("COMMIT='9b506394674ac6165c06005c78295221365a50fa'","COMMIT='982eaa89ca79150e99f795ac1055e745a0afe242'"),
  ("SOURCE='5ae295aa2fbb0ed20b69971da9d97aca49dea8df5c48d7d392b3a689afb19934'","SOURCE='029dfd7387da91c1e3e2596878ac8a60cb66964f36b648b2ed68fc2508396953'"),
  ("ARMS=('C0','N1','N1','C0');FLAG='STRATA_KNOWN_PP4'","ARMS=('C0',);FLAG='STRATA_KNOWN_PP4'\nHC_FLAGS=('STRATA_HC_BF16_N4_SHORT','STRATA_HC_BF16_N4_DIRECT_SHORT','STRATA_UD_T1_HC_N4_SHORT')"),
  ("'STRATA_HC_BF16_N4_SHADOW','STRATA_HC_BF16_N4_SHORT','STRATA_HC_BF16_N4_DIRECT_SHORT',\n 'STRATA_UD_T1_HC_N4_SHORT','STRATA_HTTP_T1_PW2_BUDGET_NATURAL_DONE'","'STRATA_HC_BF16_N4_SHADOW','STRATA_HTTP_T1_PW2_BUDGET_NATURAL_DONE'"),
  ("assert f[FLAG]=='0';f[FLAG]='1'if arm=='N1'else'0';return f","assert f[FLAG]=='0'and all(f[n]=='1'for n in HC_FLAGS);return f"),
  ("arm=arm,KNOWN_PP4=arm=='N1',stock_T1=True","arm=arm,KNOWN_PP4=False,HC_short=True,stock_T1=True"),
  ("m['schema']=='t1-longcontext-baseline-matrix-v1'","m['schema']=='t1-longcontext-coding-matrix-v2'")]
 for before,after in replacements:assert text.count(before)==1,(before,text.count(before));text=text.replace(before,after)
 text+="\ndef require_binding():\n frozen();return metadata()\n"
 ast.parse(text)
 out=A/'t1_longcontext_coding_matrix_v2_bound_src/runtime.py';assert not out.exists();out.write_text(text)
 review=A/'t1-longcontext-coding-v2-bound-runtime-derivation.json'
 review.open('x').write(json.dumps(dict(status='ROOT_DERIVED_HC_R2_BOUND_RUNTIME_TEMPLATE_NOT_FROZEN',donor_sha256=sha(donor),
  runtime_sha256=sha(out),source_replacements=len(replacements),metadata_replaced_with_HC_canonical_and_selected_checks=True,
  expected_commit='982eaa89ca79150e99f795ac1055e745a0afe242',expected_ELF='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188',
  actual_R2_deployment_lease_required=True,lease_recovery_policy_unchanged=True,hardware_launched=False),indent=2)+'\n')
 print(json.dumps(dict(runtime=str(out),sha256=sha(out),review_sha256=sha(review))))
if __name__=='__main__':main()

