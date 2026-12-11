#!/usr/bin/env python3
"""Collect only the owned finished harness and run, including failed receipts."""
from pathlib import Path,PurePosixPath
import hashlib,io,json,re,shlex,subprocess,sys,tarfile
A=Path(__file__).resolve().parent;name=sys.argv[1];assert name=='t1-longpp-agentops-profile-v1'
SSH=shlex.split("ssh -o BatchMode=yes -o ConnectTimeout=8 -i ~/.ssh/lain -o 'ProxyCommand=ssh -o BatchMode=yes -i ~/.ssh/lain -p 1109 -W %h:%p lain@193.181.210.172' -p 2222 radneon@127.0.0.1")
remote='''from pathlib import Path
import hashlib,json,tarfile
R=Path('/home/radneon/strata-rd/ud-loopfast-20261203');D=R/NAME
assert (D/'job.exit').is_file()and(D/'lease.exit').is_file()
run=Path((D/'last-run').read_text().strip());assert run.parent==Path('/home/radneon/strata-rd/qwen38-looped-20261201')
dest=R/(NAME+'-receipts.tar.gz');assert not dest.exists()
count=0
with tarfile.open(dest,'w:gz')as t:
 for root,prefix in((D,'harness'),(run,'run')):
  for p in sorted(root.rglob('*')):
   if not p.is_file():continue
   assert not p.is_symlink()and p.name not in('.env','id_rsa','id_ed25519')
   if '.git'in p.relative_to(root).parts:continue
   count+=1;assert count<=10000 and p.stat().st_size<1073741824
   t.add(p,arcname=prefix+'/'+str(p.relative_to(root)),recursive=False)
h=hashlib.sha256(dest.read_bytes()).hexdigest()
print(json.dumps(dict(path=str(dest),sha256=h,bytes=dest.stat().st_size,files=count,job_exit=(D/'job.exit').read_text().strip(),lease_exit=(D/'lease.exit').read_text().strip())))
'''.replace('NAME',repr(name))
r=subprocess.run(SSH+['python3 -B -c '+shlex.quote(remote)],capture_output=True,text=True,timeout=120);assert r.returncode==0,r.stderr[-2500:]
receipt=json.loads(r.stdout)
(A/(name+'-download-receipt.json')).open('x').write(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(dict(status='SEALED_PROFILE_DOWNLOAD',**receipt)),flush=True)
raw=subprocess.check_output(SSH+['cat '+shlex.quote(receipt['path'])],timeout=300)
assert len(raw)==receipt['bytes']and hashlib.sha256(raw).hexdigest()==receipt['sha256']
(A/(name+'-receipts.tar.gz')).open('xb').write(raw)
out=A/(name+'-raw');assert not out.exists();out.mkdir()
with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz')as t:
 for m in t.getmembers():
  p=PurePosixPath(m.name);assert not p.is_absolute()and '..'not in p.parts and(m.isfile()or m.isdir())
 t.extractall(out,filter='data')
(A/(name+'-archive-receipt.json')).open('x').write(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
