#!/usr/bin/env python3
"""Root launch of a pinned prepare or cutover operation, detached for recovery durability."""
from pathlib import Path
import argparse,hashlib,json,shlex,subprocess
ap=argparse.ArgumentParser();ap.add_argument('action',choices=('prepare','promote'));v=ap.parse_args()
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203');D=A/'t1-pw2-release-preparation-v1'
R='/home/radneon/strata-rd/ud-loopfast-20261203';commit='9b506394674ac6165c06005c78295221365a50fa'
tools=R+'/t1-pw2-production-tools-9b506394-v1';manifest='4ddca5fd9eb8fe2bbfa02cb405aeedd49a91c958772c8cd64df04feba1b847f4'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
build=D/'canonical-9b506394674a/actual-build-v2/build-receipt.json';b=json.loads(build.read_text());assert b['commit']==commit and b['status']=='CANONICAL_T1_V4_CPU_BUILD_BYTE_PARITY_PASS'
assert b['ELF']=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
proof_sha='1ea0ea73abec0517a86e0f2bb6bc7f9496594cbbe8d21a083789ccb3f9aa46e2'
proof=R+'/t1-canonical-v4-9b506394674a-launch-v2/root-qualification.json';build_remote=b['build_directory']+'/build-receipt.json'
pins={proof:proof_sha,build_remote:sha(build)}
if v.action=='prepare':
 argv=['python3','-B',tools+'/prepare_release_t1.py','--commit',commit,'--proof',proof,'--proof-sha256',proof_sha,'--build-receipt',build_remote,'--build-receipt-sha256',sha(build)]
else:
 prepared=json.loads((D/'actual-release/prepared.json').read_text());qfile=D/'actual-release/qualification.json';q=json.loads(qfile.read_text())
 assert prepared['status']=='STOCK_T1_RELEASE_PREPARED_NOT_SELECTED'and q['commit']==commit
 assert sha(qfile)==prepared['qualification_sha256']
 release='/home/radneon/strata/releases/gfx906-ud31-stock-t1-pw2-r1-9b506394-20261205';assert prepared['release']==release
 pins[release+'/qualification.json']=prepared['qualification_sha256']
 pins[q['config']]=q['config_sha256'];pins[q['candidate_compose']]=q['candidate_compose_sha256']
 argv=['python3','-B',tools+'/promote_t1.py','--release',release,'--qualification-sha256',prepared['qualification_sha256'],'--out',R+'/deploy-stock-t1-9b506394-v1','--tools-manifest-sha256',manifest]
launch=R+'/t1-stock-t1-'+v.action+'-9b506394-launch-v1'
settings=dict(action=v.action,argv=argv,pins=pins,tools=tools,manifest=manifest,launch=launch)
code='''from pathlib import Path
import hashlib,json,os,subprocess
s=SETTINGS
assert os.uname().nodename.split('.')[0]=='amude'
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha('/home/radneon/strata/stratactl')=='01b0dced081a6ee27da6394f8f4448135bf9fdec380bd903fcd0ed8a442f8fd4'
t=Path(s['tools']);assert sha(t/'production-tools-manifest.json')==s['manifest']
m=json.loads((t/'production-tools-manifest.json').read_text());assert m['schema']=='stock-t1-v4-production-tools-v1'
for n,h in m['files'].items():assert '/'not in n and sha(t/n)==h,n
for p,h in s['pins'].items():assert sha(p)==h,p
L=Path(s['launch']);assert L.parent==Path('/home/radneon/strata-rd/ud-loopfast-20261203')and not L.exists()and not L.is_symlink()
L.mkdir();(L/'operation.json').write_text(json.dumps(s,indent=2)+chr(10));(L/'command.json').write_text(json.dumps(s['argv'],indent=2)+chr(10))
wrapper="from pathlib import Path;import json,subprocess,sys;d=Path(sys.argv[1]);r=subprocess.run(json.loads((d/'command.json').read_text()));(d/'job.exit').write_text(str(r.returncode)+chr(10));raise SystemExit(r.returncode)"
compile(wrapper,'operation-wrapper','exec');env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1');env.pop('PYTHONOPTIMIZE',None)
with(L/'job.log').open('xb')as log:p=subprocess.Popen(['python3','-B','-c',wrapper,str(L)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
(L/'job.pid').write_text(str(p.pid)+chr(10))
print(json.dumps(dict(status='PINNED_T1_OPERATION_LAUNCHED',action=s['action'],pid=p.pid,launch_directory=str(L))))
'''.replace('SETTINGS',repr(settings));compile(code,'remote-operation-launch','exec')
ssh=shlex.split("ssh -o BatchMode=yes -o ConnectTimeout=8 -i ~/.ssh/lain -o 'ProxyCommand=ssh -o BatchMode=yes -i ~/.ssh/lain -p 1109 -W %h:%p lain@193.181.210.172' -p 2222 radneon@127.0.0.1")
r=subprocess.run(ssh+['python3 -B -c '+shlex.quote(code)],capture_output=True,timeout=40)
assert r.returncode==0,r.stderr.decode(errors='replace')[-2500:]
receipt=json.loads(r.stdout);(D/('operation-'+v.action+'-launch.json')).open('x').write(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
