"""Pinned pure validation and NC collection utilities for root-invoked HC operations."""
from pathlib import Path
import ast,base64,copy,hashlib,json,shlex,subprocess
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
D=A/'t1-hc-release-preparation-v1'
C=A/'t1-hc-release-preparation-v1.draft/canonical-982eaa89ca79'
R=Path('/home/radneon/strata-rd/ud-loopfast-20261203')
P=Path('/home/radneon/strata-rd/qwen38-looped-20261201')
PROD=Path('/home/radneon/strata')
COMMIT='982eaa89ca79150e99f795ac1055e745a0afe242'
ELF='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
BASE_ELF='de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a'
PROOF_SHA='7605748f95b0b01f51fcb7c29cf33b3581ddbff6006a795f4440178cc6a6c10e'
INPUTS_SHA='4097bc50e99c3e43dba669f8883876e93508f7d59c3418e7a27be6e206df007a'
PROD_TOOLS_SHA='529dbd937add862301608338d156c25c40975b50ed79cbc89e31983bdbb680be'
OPERATOR_SHA='01b0dced081a6ee27da6394f8f4448135bf9fdec380bd903fcd0ed8a442f8fd4'
BUILD= P/'ud-t1-hc-v5-main-982eaa89ca79-v1-build'
SOURCE=R/'main-t1-hc-v5-982eaa89ca79-v1-source'
DELTA=R/'main-t1-hc-v5-982eaa89ca79-v1-delta'
BUILD_LAUNCH=R/'t1-canonical-hc-v5-982eaa89ca79-launch-v1'
BUILD_TOOLS=R/'t1-canonical-hc-v5-982eaa89ca79-tools-v1'
PROD_TOOLS=R/'t1-hc-production-tools-982eaa89-v1'
PREPARE_LAUNCH=R/'t1-stock-t1-hc-prepare-982eaa89-launch-v1'
PREPARE=R/'prepare-stock-t1-hc-982eaa89-v1'
DEPLOY=R/'deploy-stock-t1-hc-982eaa89-v1'
RELEASE_DATE='20261206'
RELEASE=PROD/'releases/gfx906-ud31-stock-t1-hc-r2-982eaa89-20261206'
CONFIG=PROD/'configs/qwen38-ud31-stock-t1-hc-982eaa89-20261206.json'
COMPOSE=R/'qualified-compose-stock-t1-hc-982eaa89.yaml'
R1=dict(commit='9b506394674ac6165c06005c78295221365a50fa',
 ELF='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb',
 release=str(PROD/'releases/gfx906-ud31-stock-t1-pw2-r1-9b506394-20261205'),
 config=str(PROD/'configs/qwen38-ud31-stock-t1-pw2-9b506394-20261205.json'),
 config_sha256='b6bc36d5f70912ae91f8358512993d772193fb69316f300f15b295fc568afafc',
 compose_sha256='3ca29cf1a5d95379ef5f0d47a01643e7c958bb99f847bc2da8ba023b11ebd763',
 qualification_sha256='b54a35d88623114af8089c6a37c8354e7e5f393217119501c7b061dd3c3e3554',
 deployed_sha256='2292131d49b24255022faffd3686c7bab1c49cb2e7d566c30bcc619e7fe98133',
 root_proof_sha256='1ea0ea73abec0517a86e0f2bb6bc7f9496594cbbe8d21a083789ccb3f9aa46e2')
SERVER='9a591aa20557e524b3a803e9aca4ab11f0cd43a03eec5081426793d5c8697496'
FRONTEND='427902685155e23ea65c2a4f9be08ad37892b1697ae6e7a476a3add02b40322d'
PROFILE='7f2f9d765097d6e9f031f4ae013386515e073e21db7e10313c73c29857b7daf7'
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put_new(p,x):Path(p).open('x').write(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def literal(path,name):
 tree=ast.parse(Path(path).read_text())
 nodes=[n for n in tree.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id==name for t in n.targets)]
 assert len(nodes)==1,name
 return ast.literal_eval(nodes[0].value)
def context():
 assert sha(C/'source-inputs.json')==INPUTS_SHA
 i=read(C/'source-inputs.json');assert i['commit']==COMMIT and i['expected_ELF']==ELF and i['files']==5533
 assert i['root_qualification_proof_sha256']==PROOF_SHA and i['production_tools_manifest_sha256']==PROD_TOOLS_SHA
 assert i['remote_tools_directory']==str(BUILD_TOOLS)and i['remote_production_tools_directory']==str(PROD_TOOLS)
 for key in('source','tools','production_tools'):assert sha(i[key+'_archive'])==i[key+'_archive_sha256']
 manifests={}
 for directory,name,schema,key in((C/'tools','build-tools-manifest.json','canonical-t1-hc-v5-build-tools-v1','build_tools_manifest_sha256'),
  (C/'production-tools','production-tools-manifest.json','stock-t1-hc-v5-production-tools-v1','production_tools_manifest_sha256')):
  assert sha(directory/name)==i[key];m=read(directory/name);assert m['schema']==schema and m['commit']==COMMIT
  for n,pin in m['files'].items():assert '/'not in n and not(directory/n).is_symlink()and sha(directory/n)==pin,n
  manifests[name]=m
 canonical=read(C/'payload/manifest.json');assert sha(C/'payload/manifest.json')==i['source_manifest_sha256']
 assert canonical['commit']==COMMIT and canonical['tree']==i['tree']and len(canonical['entries'])==5533
 for n,pin in canonical['payload_sha256'].items():assert sha(C/'payload'/n)==pin,n
 assert sha(D/'root-qualification.json')==PROOF_SHA
 proof=read(D/'root-qualification.json');assert proof['status']=='STOCK_T1_HC_SHORT_PW2_RUNTIME_ROOT_VERIFIED'
 assert proof['serving_elf']==ELF and proof['base_elf']==R1['ELF']and proof['build_base_elf']==BASE_ELF
 hp=C/'tools/hc_policy.py';common=C/'production-tools/production_common.py'
 libs=literal(C/'tools/build_main_hc_v5_delta.py','ALL_STATIC_LIBRARIES');base=literal(hp,'BASE_ALL_LIBRARIES')
 assert len(libs)==9 and set(libs)==set(base)and[n for n in libs if libs[n]!=base[n]]==['libstrata_prefill.a']
 assert libs['libstrata_prefill.a']=='5cfb2a4faa8ee7b70b8e175dabc1c5c0cb32b29863b0ee5b17cbb9d85d87e3af'
 four=literal(common,'LIBRARIES');assert four==i['expected_libraries']and all(libs[n]==pin for n,pin in four.items())
 sources=dict(literal(hp,'RUNTIME_SOURCES'),**{'serve/server.py':SERVER,'serve/frontend.py':FRONTEND})
 assert len(sources)==5 and all(next(e for e in canonical['entries']if e['path']==n)['sha256']==pin for n,pin in sources.items())
 original=A/'t1-pw2-release-preparation-v1/actual-release/config.json';assert sha(original)==R1['config_sha256']
 return dict(inputs=i,canonical=canonical,libraries=libs,four_libraries=four,sources=sources,
  N4_object=literal(hp,'N4_OBJECT'),N4_sha256=literal(hp,'N4_SHA'),env=literal(common,'ENV'),HC_delta=literal(hp,'HC_ENV_DELTA'),
  native_args=literal(hp,'QUALIFIED_NATIVE_ARGS'),old_config=read(original),proof=proof,tool_manifests=manifests)
def identity_r1(x):
 assert x['status']=='ACTUAL_SELECTED_STOCK_T1_IDENTITY_PASS'
 assert x['release']==R1['release']and x['commit']==R1['commit']and x['actual_elf']==R1['ELF']and type(x['kfd_pid'])is int and x['kfd_pid']>1
 for k in('compose_sha256','qualification_sha256','config_sha256'):assert x[k]==R1[k],k
 assert x['physical_expert_slots']==[4271,4026,4098,3549]and x['logical_layers']==48 and x['owners']==4 and not x['loop_adapter']and x['native_MTP_width']==2
 assert x['exact_native_args']and x['exact_control_environment']
 health=x['authenticated_health'];assert health['authenticated']and health['unauthenticated']==401 and health['loaded']and not health['busy']and health['queued']==0
 assert health['context']==393216
def unpack(reply,names):
 assert set(reply['files'])==set(names)
 data={}
 for name,m in reply['files'].items():
  assert '/'not in name and name not in('.','..')and 0<=m['bytes']<20000000
  b=base64.b64decode(m['base64'],validate=True)
  assert len(b)==m['bytes']and hashlib.sha256(b).hexdigest()==m['sha256'];data[name]=b
 return data
def validate_build(c,reply,data):
 i=c['inputs'];b=json.loads(data['build-receipt.json']);s=json.loads(data['source-receipt.json']);t=json.loads(data['source-tree-parity.json'])
 assert data['build.exit'].strip()==data['launch-job.exit'].strip()==b'0'
 assert b['status']=='CANONICAL_T1_HC_V5_CPU_BUILD_BYTE_PARITY_PASS'and b['built']and b['commit']==s['commit']==t['commit']==COMMIT
 assert b['tree']==s['tree']==t['tree']==i['tree']and b['ELF']==ELF and b['base_ELF']==BASE_ELF
 assert b['selected_production_ELF']==R1['ELF']and b['libraries']==c['four_libraries']and b['complete_static_libraries']==c['libraries']
 assert reply['actual_binaries']==dict(strata=ELF,**c['libraries'])and reply['actual_N4_object_sha256']==c['N4_sha256']
 assert b['N4_kernel_object_sha256']==c['N4_sha256']and b['existing_N4_kernel_object_byte_identical']
 for key in('isolated_v5_byte_identical','only_prefill_static_library_differs_from_I15','all_nine_static_libraries_byte_identical_to_isolated_v5','eight_static_libraries_byte_identical_to_I15'):assert b[key]is True,key
 for key in('production_mutated','production_promoted','GPU_devices_passed','GPU_qualification_performed_by_this_build'):assert b[key]is False,key
 for key in('source_directory','build_directory','delta_directory'):assert b[key]==str({'source_directory':SOURCE,'build_directory':BUILD,'delta_directory':DELTA}[key])
 assert s['source_directory']==str(SOURCE)and s['build_directory']==str(BUILD)
 assert reply['actual_source']==c['sources']and s['runtime_changed_paths']==sorted(set(c['sources'])-{'serve/server.py','serve/frontend.py'})
 assert b['source_receipt_sha256']==hashlib.sha256(data['source-receipt.json']).hexdigest()
 assert b['source_tree_sha256']==hashlib.sha256(data['source-tree-parity.json']).hexdigest()
 assert b['source_archive_sha256']==s['archive_sha256']==i['source_archive_sha256']
 assert b['source_manifest_sha256']==s['manifest_sha256']==t['manifest_sha256']==i['source_manifest_sha256']
 assert b['build_tools_manifest_sha256']==s['build_tools_manifest_sha256']==i['build_tools_manifest_sha256']
 assert b['root_proof_sha256']==s['root_proof_sha256']==PROOF_SHA
 for name in('root-proof.json','launch-root-qualification.json'):assert hashlib.sha256(data[name]).hexdigest()==PROOF_SHA
 assert hashlib.sha256(data['canonical-manifest.json']).hexdigest()==i['source_manifest_sha256']
 assert s['image']==b['image']==c['canonical']['image']and s['configure_sha256']==b['configure_sha256']==c['canonical']['configure_sha256']
 assert s['configure']==read(C/'payload/configure.json')and not s['GPU_devices_passed']and not s['GPU_qualification_performed_by_this_build']
 fresh=reply['fresh_source_tree'];assert fresh['files']==5533 and fresh['all_paths_modes_sizes_hashes_match']
 assert t['all_files_identical_to_canonical_git_archive']and t['all_paths_modes_sizes_hashes_match']
 for k in('files','directories','bytes','all_paths_modes_sizes_hashes_match'):assert fresh[k]==t[k],k
 assert fresh['bytes']==sum(e['bytes']for e in c['canonical']['entries'])
 assert data['production-before.json']==data['production-after.json']and data['production-before-container.json']==data['production-after-container.json']
 before=json.loads(data['production-before.json']);identity_r1(before)
 container=json.loads(data['production-before-container.json']);assert container['identity']==before and container['running_containers']==['strata-api']and len(container['container_id'])==64
 evidence=b['production_before_after_evidence']
 for prefix in('before','after'):
  assert evidence[prefix+'_sha256']==hashlib.sha256(data['production-'+prefix+'.json']).hexdigest()
  assert evidence[prefix+'_container_sha256']==hashlib.sha256(data['production-'+prefix+'-container.json']).hexdigest()
 for k in('same_container_id','same_kfd_pid','same_selected_compose_config_qualification_and_ELF','authenticated_health_before_and_after'):assert evidence[k]is True
 assert reply['current_selected_compose_sha256']==R1['compose_sha256']
 command=json.loads(data['launch-build-command.json'])
 assert command==i['cpu_build_argv_prefix_for_root_review']+['--root-proof',str(BUILD_LAUNCH/'root-qualification.json'),'--root-proof-sha256',PROOF_SHA,'--attempt','v1']
 for n in('build-step-1-command.json','build-step-2-command.json'):
  step=json.loads(data[n]);argv=step['argv'];assert step['GPU_devices_passed']is False
  assert not any(x=='--privileged'or x.startswith('--device')or'/dev/kfd'in x or'/dev/dri'in x for x in argv)
  assert '--network'in argv and argv[argv.index('--network')+1]=='none'
  assert '--cpus=4'in argv and '--cpuset-cpus=16-19'in argv and '--memory=10g'in argv
 sums={line.split('  ',1)[1]:line.split('  ',1)[0]for line in data['build.sha256'].decode().splitlines()}
 assert sums==dict(strata=ELF,**c['libraries'])
 return b
def collected_build(c):
 out=C/'actual-build-v1';r=read(C/'actual-build-readback-v1.json')
 assert r['status']=='ROOT_CANONICAL_T1_HC_V5_BUILD_READBACK_PASS'
 data={n:(out/n).read_bytes()for n in r['files']}
 for n,m in r['files'].items():assert len(data[n])==m['bytes']and hashlib.sha256(data[n]).hexdigest()==m['sha256']
 b=validate_build(c,r['readback'],data);assert sha(out/'build-receipt.json')==r['build_receipt_sha256']
 return b,r,data
def validate_release(c,reply,data,b):
 q=json.loads(data['qualification.json']);cfg=json.loads(data['config.json']);p=json.loads(data['prepared.json'])
 assert data['launch-job.exit'].strip()==b'0'
 assert q['status']==p['status']=='STOCK_T1_HC_RELEASE_PREPARED_NOT_SELECTED'and q['commit']==COMMIT and q['elf']==ELF
 assert p['release']==str(RELEASE)and q['config']==str(CONFIG)and q['candidate_compose']==str(COMPOSE)
 assert q['base_elf']==R1['ELF']and q['base_commit']==R1['commit']and q['build_base_elf']==BASE_ELF
 assert q['base_compose_sha256']==R1['compose_sha256']and q['base_config_sha256']==R1['config_sha256']
 assert q['inherited_R1_qualification_sha256']==R1['qualification_sha256']and q['inherited_R1_root_proof_sha256']==R1['root_proof_sha256']
 assert q['selected_R1_deployed_sha256']==R1['deployed_sha256']and q['inherited_assets_from']==R1['release']
 assert q['qualification_bundle_sha256']==PROOF_SHA and q['build_receipt_sha256']==sha(C/'actual-build-v1/build-receipt.json')
 assert q['source_receipt_sha256']==b['source_receipt_sha256']and q['tree']==b['tree']
 assert q['runtime_sources']=={n:pin for n,pin in c['sources'].items()if n not in('serve/server.py','serve/frontend.py')}
 assert q['server_source_sha256']==SERVER and q['frontend_source_sha256']==FRONTEND
 assert q['static_libraries']==c['four_libraries']and q['all_static_libraries']==c['libraries']and q['N4_kernel_object_sha256']==c['N4_sha256']
 assert q['physical_expert_slots']==[4271,4026,4098,3549]and q['reserves_mib']==[1600,2300]
 assert q['owners']==4 and q['logical_layers']==48 and not q['loop_adapter']and q['loop_passes']==1 and q['mtp_width']==2
 assert q['configured_capacity']==393216 and q['working_context_qualified']==262144
 assert q['original_UD_weights_HC194_BF16_INT8_KV_native_MTP']and q['HC_default_OFF']and q['HC_production_opt_in']==c['HC_delta']
 assert not q['T2_conversation_snapshots_imported']and q['new_process_and_empty_T1_conversation_cache']
 assert not q['full_393216_test']and not q['full_expert_residency']and not q['sustained_256K_decode_claim']
 assert q['analysis']==c['proof']['analysis']and q['production_decision']==c['proof']['production_decision']
 prefix='/src/releases/'+RELEASE.name;expected=copy.deepcopy(c['old_config'])
 expected['args']=[x.replace('/home/radneon/strata/releases/gfx906-ud-loopfast-i15-ef72eed8-20261203',prefix)for x in c['native_args'][1:]]
 expected['tokenizer']=prefix+'/pack/tokenizer';expected['env']=c['env'];assert cfg==expected
 assert {k:v for k,v in cfg['env'].items()if c['old_config']['env'].get(k)!=v}==c['HC_delta']
 assert not any(k in cfg for k in('api_key','slot_save_path','slot-save-path','session_restore','restore_session'))
 assert '--loop-adapter'not in cfg['args']and 'STRATA_DECODE_TIMING'not in cfg['env']
 assert reply['released_assets']==dict(strata=ELF,server_py=SERVER,frontend_py=FRONTEND,expert_profile=PROFILE)
 assert data['SOURCE_COMMIT'].decode().strip()==COMMIT
 for name,key in(('qualification.json','qualification_sha256'),('config.json','config_sha256'),('compose.yaml','candidate_compose_sha256')):
  assert hashlib.sha256(data[name]).hexdigest()==p[key]
  if key!='qualification_sha256':assert q[key]==p[key]
 assert reply['current_selected_compose_sha256']==R1['compose_sha256']and not reply['production_selection_changed']
 assert data['before-identity.json']==data['after-identity.json'];identity_r1(json.loads(data['before-identity.json']))
 assert p['selection_unchanged']and p['rollback_selected_T1R1']and not p['production_mutated']
 assert p['before_identity_sha256']==p['after_identity_sha256']==hashlib.sha256(data['before-identity.json']).hexdigest()
 assert q['selection_unchanged']and q['host_server_unchanged']and q['host_frontend_unchanged']
 assert reply['asset_symlinks']=={n:str(Path('..')/Path(R1['release']).name/n)for n in('pack','native-view','expert-profile.bin')}
 return q,cfg,p
def run_remote(code,timeout):
 compile(code,'root-explicit-HC-remote-operation','exec')
 ssh=shlex.split("ssh -o BatchMode=yes -o ConnectTimeout=8 -i ~/.ssh/lain -o 'ProxyCommand=ssh -o BatchMode=yes -i ~/.ssh/lain -p 1109 -W %h:%p lain@193.181.210.172' -p 2222 radneon@127.0.0.1")
 result=subprocess.run(ssh+['python3 -B -c '+shlex.quote(code)],capture_output=True,timeout=timeout)
 assert result.returncode==0,result.stderr.decode(errors='replace')[-2500:]
 return json.loads(result.stdout)
def save_collection(out,receipt_path,data,receipt):
 out=Path(out);assert not out.exists()and not out.is_symlink()and not Path(receipt_path).exists()
 out.mkdir()
 for name,b in data.items():assert '/'not in name;(out/name).open('xb').write(b)
 put_new(receipt_path,receipt)
