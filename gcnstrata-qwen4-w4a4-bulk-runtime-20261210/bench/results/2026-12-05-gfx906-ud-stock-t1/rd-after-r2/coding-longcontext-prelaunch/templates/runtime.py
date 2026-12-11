"""Actual HC R2-bound clean C04 long-context benchmark; root freezes a new packet."""
from pathlib import Path
import json,os,sys
import helpers as h,baseline_control as bc
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'fixture/canonical/tools'))
R=Path('/home/radneon/strata-rd/ud-loopfast-20261203');P=Path('/home/radneon/strata-rd/qwen38-looped-20261201')
REL=Path('/home/radneon/strata/releases/gfx906-ud-loopfast-i15-ef72eed8-20261203')
ELF='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
COMMIT='982eaa89ca79150e99f795ac1055e745a0afe242'
SOURCE='029dfd7387da91c1e3e2596878ac8a60cb66964f36b648b2ed68fc2508396953'
BASE_ELF='de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a'
PROFILE='7f2f9d765097d6e9f031f4ae013386515e073e21db7e10313c73c29857b7daf7'
IMAGE='sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646'
FIXTURE='4e1d0410f31dafe322131f573bc4b1f82752dec25b06abe5602532ed050bec72'
BUILD=json.loads((D/'build/build-receipt.json').read_text())
PINS=json.loads((D/'t1-lease-pins.json').read_text());SELECTED=Path(PINS['selected']['release']);BINARY=SELECTED/'strata'
ARMS=('C0',);FLAG='STRATA_KNOWN_PP4'
HC_FLAGS=('STRATA_HC_BF16_N4_SHORT','STRATA_HC_BF16_N4_DIRECT_SHORT','STRATA_UD_T1_HC_N4_SHORT')
PREFIXES=('STRATA_','HIP_','CUDA_','ROCP','AMD_SERIALIZE')
FORBIDDEN=('STRATA_IQ_MT_MIN','STRATA_IQ3S_MT1','STRATA_PREFILL_PIPE','STRATA_VERIFY_PROFILE','STRATA_VERIFY_TRACE',
 'STRATA_PREFILL_TIMING','STRATA_DUMP_FIRST_LOGITS','STRATA_PIPELINE_DEBUG','STRATA_HC_BF16_N4_SHORT_SHADOW',
 'STRATA_SNAPSHOT_VERIFY','STRATA_PP4_SNAPSHOT_VERIFY','STRATA_PP4_SNAPSHOT_TRACE','STRATA_HC_BF16_N4',
 'STRATA_HC_BF16_N4_SHADOW','STRATA_HTTP_T1_PW2_BUDGET_NATURAL_DONE','STRATA_LOGPOS','STRATA_MTP_PREFILL_SYNC','ROCP_TOOL_ATTACH')
def flags(arm):
 assert arm in ARMS;f=json.loads((D/'env.json').read_text());assert f[FLAG]=='0'and all(f[n]=='1'for n in HC_FLAGS);return f
def controls(cmd):
 result={};i=0;entry=cmd.index('--entrypoint')
 while i<entry:
  if cmd[i]in('-e','--env'):
   k,sep,v=cmd[i+1].partition('=');assert sep
   if k.startswith(PREFIXES):assert k not in result,k;result[k]=v
   i+=2
  else:
   assert not cmd[i].startswith(('--env=','--env-file','-eSTRATA_','-eROCP')),cmd[i];i+=1
 return result
def command(base,arm):
 cmd,child,proof=bc.command(list(base));old=str(REL/'strata')+':/stock-t1-engine:ro';assert cmd.count(old)==1
 cmd[cmd.index(old)]=str(BINARY)+':/stock-t1-engine:ro'
 for k,v in(('--spec','6'),('--pipeline-windows','2')):assert cmd.count(k)==1;cmd[cmd.index(k)+1]=v
 assert cmd[cmd.index('--entrypoint')+2]==IMAGE
 assert cmd[cmd.index('--entrypoint')+3:]==['--serve']+json.loads((D/'native-args.json').read_text())
 assert cmd.count(FLAG+'=0')==1;cmd[cmd.index(FLAG+'=0')]=FLAG+'='+flags(arm)[FLAG]
 h.reject_unsupported(cmd,child)
 expected={k:v for k,v in flags(arm).items()if k.startswith(PREFIXES)};expected['HIP_VISIBLE_DEVICES']='0,1,2,3'
 assert controls(cmd)==expected
 assert not any(k in expected for k in FORBIDDEN)and not any(k.startswith('STRATA_STATE_HASH')for k in expected)
 assert not any(k.startswith(PREFIXES)for k in child)
 assert '--no-capture'not in cmd and '--dump-routing'not in cmd and '--no-prefill-borrow'in cmd
 assert '--prefill-pipe'not in cmd and '--cap-add'not in cmd
 assert expected['STRATA_UD_T1_CPU_ROLE_VIEW']==expected['STRATA_DECODE_TIMING']=='1'
 assert h.container_file(cmd,'--entrypoint')==BINARY
 proof.update(flags=flags(arm),controlled_native_env=expected,inference_args=json.loads((D/'native-args.json').read_text()),
  arm=arm,KNOWN_PP4=False,HC_short=True,stock_T1=True,PW2=True,CPU_grouping='IQ overrides absent/default2',
  reserves_changed=False,new_runtime_or_kernel=False,ELF=ELF,commit=COMMIT,source_sha256=SOURCE,
  selected_binary=str(BINARY),I15_paths_are_immutable_assets_only=True,selected_T1_recovery_owned_by_lease=True)
 child['PYTHONDONTWRITEBYTECODE']='1';return cmd,child,proof
def frozen(*,allow_draft=False):
 assert not sys.flags.optimize and not os.environ.get('PYTHONOPTIMIZE')
 m=json.loads((D/'manifest.json').read_text());assert m['schema']=='t1-longcontext-coding-matrix-v2'
 assert (m['frozen']and not m.get('draft',False))or(allow_draft and m.get('draft',False)and not m['frozen'])
 for n,pin in m['files'].items():
  assert not Path(n).is_absolute()and '..'not in Path(n).parts and not(D/n).is_symlink()
  # The unchanged launcher applies data_filter; NC input modes are not deployment modes.
  assert h.sha(D/n)==pin,n
 return m
def metadata():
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
def preflight(fixture):
 frozen();proof=metadata();assert h.sha(fixture)==FIXTURE
 b=BUILD;B=Path(b['build_directory']);S=Path(b['source_directory'])
 assert h.sha(BINARY)==h.sha(B/'strata')==ELF
 assert h.sha(B/'build-receipt.json')==h.sha(D/'build/build-receipt.json')
 assert h.sha(B/'source-receipt.json')==b['source_receipt_sha256']
 for n,pin in b['complete_static_libraries'].items():assert h.sha(B/n)==pin,n
 for n,pin in json.loads((D/'source-pins.json').read_text())['runtime_sources'].items():assert h.sha(S/n)==pin,n
 assert h.sha(SELECTED/'qualification.json')==PINS['selected']['qualification_sha256']
 assert h.sha(Path(PINS['deployment_receipt_directory'])/'deployed.json')==PINS['deployed_sha256']
 assert h.sha(REL/'strata')==BASE_ELF and h.sha(REL/'expert-profile.bin')==PROFILE
 assert h.sha(REL/'pack/SHA256SUMS')=='291637bd225177f0533e51c97636dc5ec2fa72e83def5476fb45438e8d0f35fe'
 return dict(**proof,canonical_build_libraries=b['complete_static_libraries'],immutable_I15_assets_checked=True,
  selected_identity_auth_idle_KFD_compact0_restore_verified_by_bound_T1_lease=True)

def require_binding():
 frozen();return metadata()
