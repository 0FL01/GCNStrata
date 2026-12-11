#!/usr/bin/env python3
"""Verify live selected T1 native/Python identity, exact policy and authenticated idle API."""
from pathlib import Path
import argparse,json,os,re,subprocess,sys
import production_common as c
import known_policy as hp
def main():
 ap=argparse.ArgumentParser()
 for k in('release','compose-sha256','qualification-sha256','config-sha256','out'):ap.add_argument('--'+k,required=True)
 v=ap.parse_args();assert not sys.flags.optimize and os.uname().nodename.split('.')[0]=='amude'
 release=Path(v.release);out=Path(v.out);assert release.parent==c.PROD/'releases'and not out.exists()
 assert c.sha(c.PROD/'compose.yaml')==v.compose_sha256
 assert c.sha(release/'qualification.json')==v.qualification_sha256
 q=c.read(release/'qualification.json');cfgpath=Path(q['config']);cfg=c.read(cfgpath)
 assert (release/'SOURCE_COMMIT').read_text().strip()==q['commit']
 assert q['all_static_libraries']==hp.ALL_LIBRARIES and q['image']==c.IMAGE
 hp.validate_proof(release/'root-qualification.json')
 assert q['status']=='STOCK_T1_KNOWN_R3_RELEASE_PREPARED_NOT_SELECTED'and q['elf']==c.ELF
 assert q['model']==c.MODEL and q['logical_layers']==48 and q['owners']==4 and q['loop_adapter']is False
 assert q['configured_capacity']==393216 and q['working_context_qualified']==262144
 assert q['runtime_sources']==hp.RUNTIME_SOURCES and q['N4_kernel_object_sha256']==hp.N4_SHA
 assert q['HC_default_OFF']is True and q['HC_production_opt_in']==hp.HC_ENV_DELTA
 assert q['base_elf']==c.BASE_ELF and q['inherited_R2_qualification_sha256']==c.BASE_QUAL
 assert q['KNOWN_default_OFF']is True and q['KNOWN_production_opt_in']==hp.KNOWN_ENV_DELTA
 assert q['KNOWN_admission_rows']==[7,64]and q['root_qualification_bundle_sha256']==hp.PROOF_SHA
 assert q['runtime_sources_unchanged_from_R2']is True
 assert q['config_sha256']==v.config_sha256==c.sha(cfgpath)and q['candidate_compose_sha256']==v.compose_sha256
 args=c.validate_config(cfg,release)
 container=json.loads(subprocess.check_output(['docker','inspect','strata-api'],text=True,timeout=15))[0]
 assert container['State']['Running']and container['State']['Health']['Status']=='healthy'and container['Image']==c.IMAGE
 assert '--config'in container['Args']and container['Args'][container['Args'].index('--config')+1]=='/src/configs/'+cfgpath.name
 mounts=[]
 for name,target,digest in [('strata','/qualified-strata',c.ELF),('server.py','/src/serve/server.py',c.SERVER),('frontend.py','/src/serve/frontend.py',c.FRONTEND)]:
  found=[m for m in container['Mounts']if m['Destination']==target]
  assert len(found)==1 and found[0]['Source']==str(release/name)and not found[0]['RW']
  assert c.sha(release/name)==digest
  assert subprocess.check_output(['docker','exec','strata-api','sha256sum',target],text=True,timeout=20).split()[0]==digest
  mounts.append(dict(file=name,target=target,sha256=digest,readonly=True))
 for asset in ('pack','native-view','expert-profile.bin'):assert(release/asset).resolve()==(c.BASE_RELEASE/asset).resolve()
 for name in ('server','frontend'):assert c.sha(c.PROD/'serve'/(name+'.py'))==q['host_'+name+'_source_sha256']
 owners=list(Path('/sys/class/kfd/kfd/proc').iterdir());assert len(owners)==1;pid=owners[0].name
 assert subprocess.check_output(['sudo','-n','sha256sum','/proc/'+pid+'/exe'],text=True,timeout=15).split()[0]==c.ELF
 raw=subprocess.check_output(['sudo','-n','cat','/proc/'+pid+'/cmdline'],timeout=15)
 actual_args=[x.decode()for x in raw.split(b'\0')if x];assert actual_args[1:]==['--serve',*args]
 raw=subprocess.check_output(['sudo','-n','cat','/proc/'+pid+'/environ'],timeout=15)
 env=dict(x.decode().split('=',1)for x in raw.split(b'\0')if x and b'='in x)
 for key,value in c.ENV.items():assert env.get(key)==value,key
 relevant=('STRATA_','HIP_','CUDA_','ROCP','AMD_SERIALIZE')
 actual={k:v for k,v in env.items()if k.startswith(relevant)}
 assert actual.pop('STRATA_API_KEY',None),'authentication missing'
 expected={k:v for k,v in c.ENV.items()if k.startswith(relevant)}
 expected.update(STRATA_API_ONLY='1',STRATA_HTTP_AUX_CPUS='1',HIP_VISIBLE_DEVICES='0,1,2,3')
 assert actual==expected,'unexpected engine control environment'
 log=subprocess.check_output(['docker','logs','strata-api'],stderr=subprocess.STDOUT,text=True,timeout=30)
 slots=list(map(int,re.findall(r'expert cache (\d+) slots',log)))
 assert slots==[4271,4026,4098,3549],slots
 assert log.count('STRATA_UD_T1_CPU_ROLE_VIEW enabled=1 source=mmap_native owners=4 max_view_rows=4')==1
 assert 'strata serve: layer split: layers 0-9 (CUDA0), 10-22 (CUDA1), 23-35 (CUDA2), 36-47 (CUDA3), one hand-off per window'in log
 for marker in ('STRATA_LOOP_SERVE ','LOOP_DECODE_MIXER_STACK ','UD_UNUSED_ROPE_RELEASE ','strata serve: STATE_HASH','strata decode timing:','strata verify node T='):assert marker not in log,marker
 short=re.findall(r'(?m)^HC_N4_SHORT_PREPARE owner=(\d+) enabled=1 supported=1 shadow=0 requested_device_bytes=0 scratch=call_scoped_lo min_t=1 max_t=512 direct=1$',log)
 assert short==['0','1','2','3'],short
 prepared=re.findall(r'(?m)^HC_N4_T1_PREPARE owner=(\d+) layers=([0-9:]+) tmax=4096 requested_device_bytes=0 scratch=call_scoped_lo all_owner_drain=1$',log)
 assert prepared==[('0','0:10'),('1','10:23'),('2','23:36'),('3','36:48')],prepared
 assert 'HC_N4_ALLOC'not in log and 'HC_N4_SHADOW'not in log
 code='''import json,os,urllib.request,urllib.error
base='http://127.0.0.1:8080';headers={'Authorization':'Bearer '+os.environ['STRATA_API_KEY']}
h=json.load(urllib.request.urlopen(base+'/health',timeout=10))
s=json.load(urllib.request.urlopen(urllib.request.Request(base+'/status',headers=headers),timeout=10))
m=json.load(urllib.request.urlopen(urllib.request.Request(base+'/v1/models',headers=headers),timeout=10))
assert h['loaded']and h['api_key']and h['max_context']==393216
assert s['busy']is False and s['queued']==0
assert any(x['id']==h['model']for x in m['data'])
try:urllib.request.urlopen(base+'/v1/models',timeout=10)
except urllib.error.HTTPError as e:assert e.code==401
else:raise RuntimeError('unauthenticated API accepted')
print(json.dumps(dict(model=h['model'],loaded=True,context=393216,busy=False,queued=0,authenticated=True,unauthenticated=401)))
'''
 r=subprocess.run(['docker','exec','-i','strata-api','python3','-E','-'],input=code,capture_output=True,text=True,timeout=45)
 assert r.returncode==0,'authenticated idle health failed';health=json.loads(r.stdout);assert health['model']==c.MODEL
 c.put(out,dict(status='ACTUAL_SELECTED_STOCK_T1_HC_IDENTITY_PASS',release=str(release),commit=q['commit'],actual_elf=c.ELF,kfd_pid=int(pid),compose_sha256=v.compose_sha256,qualification_sha256=v.qualification_sha256,config_sha256=v.config_sha256,readonly_mounts=mounts,source_assets_inherited_from=str(c.BASE_RELEASE),exact_native_args=True,exact_control_environment=True,physical_expert_slots=slots,logical_layers=48,owners=4,loop_adapter=False,native_MTP_width=2,KNOWN_PP4=True,KNOWN_admission_rows=[7,64],qualified_policy='stock_T1_KNOWN_R3',authenticated_health=health))
 print(json.dumps(dict(status='ACTUAL_SELECTED_STOCK_T1_HC_IDENTITY_PASS',release=release.name,actual_elf=c.ELF,healthy=True,authenticated=True)))
if __name__=='__main__':main()
