"""Derive A2 from *sealed* A1, adding Dyluhn's three conditional selector tensors.

Immutable packed files share storage with A1 on the same SATA filesystem.
An unchanged pin is copied from the original manifest, never manufactured
from file metadata. The complete new manifest is verified at admission.
"""
import argparse
import os
import json
from pathlib import Path
from source import b3, verify_draft, header, array
from convert import Pack


def extend(base,dest,draft,pin):
    if b3(base/'BLAKE3SUMS')!=pin: raise ValueError('wrong parent')
    checks=verify_draft(draft)
    original=json.loads((base/'recipe.json').read_text())
    if original['draft']['source']!=checks.splitlines(): raise ValueError('draft mismatch')
    dest.mkdir(mode=0o700)
    lines={}
    for line in (base/'BLAKE3SUMS').read_text().splitlines():
        identity,name=line.split('  ')
        if Path(name).name!=name: raise ValueError('invalid filename')
        if name=='recipe.json': continue
        os.link(base/name,dest/name)
        lines[name]=identity
    tensors=header(draft/'model.safetensors')
    pack=Pack(dest,'selector')
    for key,rows,cols in [('hidden_projection.weight',256,2560),('predecessor_codebook',248320,256),
                          ('successor_codebook',248320,256)]:
        name='candidate_selector.'+key
        t=tensors[name]
        if t['dtype']!='BF16' or t['shape']!=[rows,cols]: raise ValueError('bad selector')
        pack.add(name,16,rows,cols,array(t))
    pack.close()
    original['draft']['selector']='bf16-rank256-k16'
    (dest/'recipe.json').write_text(json.dumps(original,indent=2,sort_keys=True)+'\n')
    for name in ['recipe.json','selector.idx','selector.bin']:
        (dest/name).chmod(0o444)
        lines[name]=b3(dest/name)
    manifest=dest/'BLAKE3SUMS'
    manifest.write_text(''.join(f'{lines[k]}  {k}\n' for k in sorted(lines)))
    manifest.chmod(0o444)
    print(json.dumps(dict(parent=pin,manifest=b3(manifest),files=len(lines),
                          bytes=sum(f.stat().st_size for f in dest.iterdir()))))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base','dest','draft'): p.add_argument(name,type=Path)
    p.add_argument('pin')
    extend(**vars(p.parse_args()))
