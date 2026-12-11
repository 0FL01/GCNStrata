#!/usr/bin/env python3
"""Verify and stage a frozen T1 packet, then invoke its existing lease protocol."""
from pathlib import Path
import hashlib,json,re,shlex,subprocess,sys
A=Path(__file__).resolve().parent;name=sys.argv[1]
assert re.fullmatch('t1-[a-z0-9-]+',name)
pins=json.loads((A/(name+'-input-receipt.json')).read_text());blob=(A/(name+'-input.tar.gz')).read_bytes()
assert pins['name']==name and hashlib.sha256(blob).hexdigest()==pins['sha256']
SSH=shlex.split("ssh -o BatchMode=yes -o ConnectTimeout=8 -i ~/.ssh/lain -o 'ProxyCommand=ssh -o BatchMode=yes -i ~/.ssh/lain -p 1109 -W %h:%p lain@193.181.210.172' -p 2222 radneon@127.0.0.1")
remote='''from pathlib import Path,PurePosixPath
import fcntl,hashlib,io,json,os,subprocess,sys,tarfile
pins=PINS
blob=sys.stdin.buffer.read();assert len(blob)==pins['bytes']and hashlib.sha256(blob).hexdigest()==pins['sha256']
root=Path('/home/radneon/strata-rd');lock=(root/'gpu.lock').open('rb');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
D=root/'ud-loopfast-20261203'/pins['name'];assert not D.exists();D.mkdir()
with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz')as t:
 for m in t.getmembers():
  p=PurePosixPath(m.name);assert not p.is_absolute()and '..'not in p.parts and(m.isfile()or m.isdir())
 t.extractall(D,filter='data')
assert hashlib.sha256((D/'manifest.json').read_bytes()).hexdigest()==pins['manifest_sha256']
for n,h in json.loads((D/'manifest.json').read_text())['files'].items():assert hashlib.sha256((D/n).read_bytes()).hexdigest()==h,n
lock.close()
with(D/'launcher.log').open('xb')as log:
 p=subprocess.Popen(['sh',str(D/'run-job.sh')],cwd=D,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
(D/'job.pid').write_text(str(p.pid)+'\\n')
print(json.dumps(dict(status='T1_PACKET_LEASE_STARTED',pid=p.pid,directory=str(D),input_sha256=pins['sha256'])))
'''.replace('PINS',repr(pins))
compile(remote,'remote','exec')
r=subprocess.run(SSH+['python3 -B -c '+shlex.quote(remote)],input=blob,capture_output=True,timeout=50)
assert r.returncode==0,r.stderr.decode()[-3000:]+r.stdout.decode()[-3000:]
x=json.loads(r.stdout);(A/(name+'-launch.json')).open('x').write(json.dumps(x,indent=2)+'\n');print(json.dumps(x))
