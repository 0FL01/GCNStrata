#!/usr/bin/env python3
"""Upload exact reviewed production tools; do not prepare/select/start production."""
from pathlib import Path
import hashlib,json,shlex,subprocess
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
D=A/'t1-pw2-release-preparation-v1'
p=json.loads((D/'production-tools-inputs.json').read_text())
assert p['status']=='PINNED_T1_V4_PRODUCTION_TOOLS_PREPARED_NOT_STAGED'
blob=Path(p['archive']).read_bytes()
assert len(blob)==p['archive_bytes'] and hashlib.sha256(blob).hexdigest()==p['archive_sha256']
assert p['manifest_sha256']=='4ddca5fd9eb8fe2bbfa02cb405aeedd49a91c958772c8cd64df04feba1b847f4'
code='''from pathlib import Path
import hashlib,io,json,os,sys,tarfile
p=PINS
assert os.uname().nodename.split('.')[0]=='amude'
d=Path(p['remote_tools_directory']);assert d==Path('/home/radneon/strata-rd/ud-loopfast-20261203/t1-pw2-production-tools-9b506394-v1')
assert not d.exists() and not d.is_symlink()
b=sys.stdin.buffer.read();assert len(b)==p['archive_bytes'] and hashlib.sha256(b).hexdigest()==p['archive_sha256']
data={}
with tarfile.open(fileobj=io.BytesIO(b),mode='r:gz')as t:
 for m in t:
  assert m.isfile() and '/'not in m.name and m.name not in ('.','..') and m.name not in data and m.size<100000
  data[m.name]=t.extractfile(m).read()
manifest=data['production-tools-manifest.json'];assert hashlib.sha256(manifest).hexdigest()==p['manifest_sha256']
j=json.loads(manifest);assert j['schema']=='stock-t1-v4-production-tools-v1' and j['commit']=='9b506394674ac6165c06005c78295221365a50fa'
assert set(data)==set(j['files'])|{'production-tools-manifest.json'}
for n,h in j['files'].items():
 assert hashlib.sha256(data[n]).hexdigest()==h,n
 compile(data[n],n,'exec')
d.mkdir()
for n,b in data.items():(d/n).open('xb').write(b)
print(json.dumps(dict(status='PINNED_T1_V4_PRODUCTION_TOOLS_STAGED_NOT_EXECUTED',directory=str(d),manifest_sha256=p['manifest_sha256'],files=len(data),production_selection_changed=False)))
'''.replace('PINS',repr(p))
compile(code,'stage-production-tools','exec')
ssh=shlex.split("ssh -o BatchMode=yes -o ConnectTimeout=8 -i ~/.ssh/lain -o 'ProxyCommand=ssh -o BatchMode=yes -i ~/.ssh/lain -p 1109 -W %h:%p lain@193.181.210.172' -p 2222 radneon@127.0.0.1")
r=subprocess.run(ssh+['python3 -B -c '+shlex.quote(code)],input=blob,capture_output=True,timeout=60)
assert r.returncode==0,r.stderr.decode(errors='replace')[-2500:]
receipt=json.loads(r.stdout)
(D/'production-tools-staged.json').open('x').write(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
