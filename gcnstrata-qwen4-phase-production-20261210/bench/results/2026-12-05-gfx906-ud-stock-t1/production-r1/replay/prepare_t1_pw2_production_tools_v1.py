#!/usr/bin/env python3
"""Freeze independently reviewed production tools; no SSH or selection changes."""
from pathlib import Path
import hashlib,io,json,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
D=A/'t1-pw2-release-preparation-v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
review=A/'t1-pw2-release-preparation-v1-independent-review.json'
assert sha(review)=='c5672f3adc68ee924d5d423b627e661c07a22c26b2813a2d300dbfac956748de'
r=json.loads(review.read_text());assert r['blockers']==[]
names=('production_common.py','prepare_release_t1.py','promote_t1.py','verify_selected_t1.py','http_smoke_t1.py')
data={}
for n in names:
 assert sha(D/n)==r['draft_files'][n],n
 data[n]=(D/n).read_bytes();compile(data[n],n,'exec')
manifest={'schema':'stock-t1-v4-production-tools-v1','commit':'9b506394674ac6165c06005c78295221365a50fa',
 'review_sha256':sha(review),'root_qualification_sha256':sha(D/'root-qualification.json'),
 'files':{n:hashlib.sha256(b).hexdigest()for n,b in sorted(data.items())}}
assert manifest['root_qualification_sha256']=='1ea0ea73abec0517a86e0f2bb6bc7f9496594cbbe8d21a083789ccb3f9aa46e2'
data['production-tools-manifest.json']=(json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode()
out=D/'production-tools-9b506394-v1';assert not out.exists();out.mkdir()
for n,b in data.items():(out/n).write_bytes(b)
archive=D/'production-tools-9b506394-v1.tar.gz';assert not archive.exists()
with tarfile.open(archive,'w:gz')as t:
 for n,b in sorted(data.items()):
  m=tarfile.TarInfo(n);m.size=len(b);m.mode=0o644;m.mtime=0;t.addfile(m,io.BytesIO(b))
with tarfile.open(archive,'r:gz')as t:
 assert {m.name:t.extractfile(m).read()for m in t}==data
receipt={'status':'PINNED_T1_V4_PRODUCTION_TOOLS_PREPARED_NOT_STAGED','archive':str(archive),
 'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,
 'manifest_sha256':hashlib.sha256(data['production-tools-manifest.json']).hexdigest(),
 'remote_tools_directory':'/home/radneon/strata-rd/ud-loopfast-20261203/t1-pw2-production-tools-9b506394-v1',
 'production_selection_changed':False}
(D/'production-tools-inputs.json').open('x').write(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
