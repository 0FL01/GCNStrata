#!/usr/bin/env python3
"""Build isolated BF16 overrides of Swift Direct v2. Never fetch a whole shard."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
from pathlib import Path
import re
import struct
import tempfile
import time
import urllib.request

import numpy as np

REV = 'b4be5d497ee6c2ac6312aa32f88fdfead364422e'
BASE = 'https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B/resolve/' + REV + '/'
EXPERT_SHA = 'b8f3c0a812612bdd8f55f34c462ebdae17f218fb7228c3dcd89b2dfc9c16a712'
# Frozen after independent re-encoding against every Q8 block of the parent.
VARIANTS = {
    'hc': 'bf6dd6da73192c8c7ebc745514ca6a1e30d29efd59beec9144764ec9cf015102',
    'gdn': '9df314f52351439a491e2ce0bf4e252708d7e0d4685c8529fbdaaf0603649659',
    'ple': 'b338b7219e86a4637dd42ec3670842ce9a9a8cdeecc5d4c5744ca95ce765466a',
    'all': '8eb71eba8e6238422b74fa47b33924e0660755e6cf1f34e09976ccfe7adb8aba',
}
MAP_SHA = 'fab374d1875c4253b5a86fea1adb86079b594248dc0dfa27c4958442f9d00bf9'
INDEX_SHA = 'febfed966620d0150d5337f252a7d7278163cd8cc9518d146f9dd1d82145cd81'
POOL_SHA = '592b2e1fe3aca33a22e752fa0634d478d7822959d19b97b07feb6fd2ca3dbd92'


def require(ok, label):
    if not ok:
        raise ValueError(label)


def roles():
    root = 'model.language_model.'
    def hc(key, prefix, inject=True):
        yield key+'down.weight', 'hc', prefix+'input_mix_weight_down.weight'
        yield key+'up.weight', 'hc', prefix+'input_mix_weight_up.weight'
        if inject:
            yield key+'inject.weight', 'hc', prefix+'block_inject_weight.weight'
    yield from hc('output_hc_', root+'hyper_connection_mixer.', False)
    yield 'blk.1.ple_value.weight', 'ple', root+'layers.1.ple.value_proj.weight'
    for i in range(40):
        key, src = f'blk.{i}.', root+f'layers.{i}.'
        yield from hc(key+'hc_attn_', src+'attn_hyper_connection.')
        yield from hc(key+'hc_ffn_', src+'mlp_hyper_connection.')
        if i % 4 != 3:
            for name in ('beta', 'alpha'):
                yield key+'ssm_'+name+'.weight', 'gdn', src+'linear_attn.in_proj_'+name[0]+'.weight'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(shard, begin, end):
    require(0 <= begin < end <= begin + (8 << 20), 'range size')
    span = f'bytes={begin}-{end-1}'
    req = urllib.request.Request(BASE+shard, headers={'Range':span, 'Accept-Encoding':'identity'})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as f:
                require(f.status == 206 and f.headers.get('Content-Range','').split('/')[0] ==
                        f'bytes {begin}-{end-1}', 'not the requested range')
                b = f.read(end-begin+1)
                require(len(b) == end-begin, 'truncated range')
                return b
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def unique(items):
    d = dict(items)
    require(len(d) == len(items), 'duplicate header key')
    return d


def download(work, entries):
    idx = (work/'index.json').read_bytes()
    require(digest(idx) == MAP_SHA, 'wrong parent index')
    mapping = json.loads(idx, object_pairs_hook=unique)['weight_map']
    cache = work/'ranges'
    cache.mkdir(exist_ok=True)
    def header(shard):
        require(re.fullmatch(r'model-[0-9]+-(of-[0-9]+|weights)\.safetensors', shard), shard)
        size, = struct.unpack('<Q', fetch(shard, 0, 8))
        require(size < 2**20, 'header size')
        raw = fetch(shard, 8, 8+size)
        return shard, (8+size, digest(raw), json.loads(raw, object_pairs_hook=unique))
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        headers = dict(pool.map(header, sorted({mapping[r[2]] for r in roles()})))
        def one(role):
            name, group, src = role
            shard = mapping[src]
            base, header_sha, tensors = headers[shard]
            t = tensors[src]
            kind, offset, length, cols, rows = entries[name]
            a,b = t['data_offsets']
            require(t['dtype']=='BF16' and kind==4 and t['shape']==[rows,cols] and
                    a>=0 and b-a==length==rows*cols*2, name)
            path = cache/name
            pin = cache/(name+'.sha256')
            if path.exists() and pin.exists():
                data = path.read_bytes()
                require(len(data)==length and digest(data)==pin.read_text(), name)
            else:
                data = fetch(shard, base+a, base+b)
                path.write_bytes(data)
                pin.write_text(digest(data))
            return name, dict(group=group, tensor=src, shard=shard, header_sha=header_sha,
                              start=base+a, length=length, offset=offset, source_sha=digest(data))
        return dict(pool.map(one, roles()))


def restore(raw, old, group):
    # beta and alpha are separate: physical value heads are KV-major, not alternating.
    a = np.frombuffer(raw, '<u2')
    if group == 'gdn':
        a = a.reshape(32,2048).reshape(16,2,2048).transpose(1,0,2).flatten()
    def expand(words):
        return (words.astype('<u4') << 16).view('<f4')
    x = expand(a)
    y = expand(np.frombuffer(old, '<u2'))
    error = float(np.linalg.norm(x-y)/np.linalg.norm(x))
    require(0 < error < .025 and np.isfinite(x).all(), f'{group}: relative L2 {error}')
    if group == 'gdn':
        norms = np.linalg.norm(y.reshape(32,-1), axis=1)
        dist = np.linalg.norm((x-y).reshape(32,-1), axis=1)
        require(np.all(dist <= norms*.05 + .0002), 'GDN row mapping')
    return a.tobytes(), error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('work', type=Path, help='private cache with pinned model.safetensors.index.json as index.json')
    args = parser.parse_args()
    base = args.model/'pack-q8-trunk40-v2'
    experts = (base/'native_experts.txt').read_bytes()
    require(digest(experts)==EXPERT_SHA, 'native expert bindings')
    index = (base/'index.txt').read_bytes()
    original = (base/'dense.bin').read_bytes()
    require(digest(index)==INDEX_SHA and digest(original)==POOL_SHA, 'not Direct v2')
    entries = {}
    for line in index.decode().splitlines():
        if line.startswith('#') or not line.strip():
            continue
        fields = line.split()
        require(fields[0] not in entries, 'duplicate pack tensor')
        entries[fields[0]] = tuple(int(fields[i]) for i in (2,3,4,7,8))
    manifest = download(args.work, entries)
    require(len(manifest)==303, 'incomplete bindings')
    with tempfile.TemporaryDirectory(dir=args.model) as tmp:
        for group, pin in VARIANTS.items():
            dst = args.model/('pack-q8-restore-'+group)
            require(not dst.exists(), str(dst))
            folder = Path(tmp)/dst.name
            folder.mkdir()
            (folder/'index.txt').write_bytes(index)
            # Reflink required. Never rewrite a model, GGUF, or the original pack.
            expected = bytearray(original)
            changes = {}
            with (base/'dense.bin').open('rb') as src, (folder/'dense.bin').open('xb') as out:
                fcntl.ioctl(out, 0x40049409, src.fileno())  # Linux FICLONE
                for name,r in manifest.items():
                    if group not in ('all', r['group']):
                        continue
                    start = r['offset']
                    end = start+r['length']
                    raw = (args.work/'ranges'/name).read_bytes()
                    require(digest(raw)==r['source_sha'] and end<=len(original), name)
                    data, err = restore(raw, original[start:end], r['group'])
                    expected[start:end] = data
                    out.seek(start)
                    out.write(data)
                    changes[name] = dict(**r, packed_sha=digest(data), relative_L2=err)
            sha = digest(expected)
            require(pin == sha and digest((folder/'dense.bin').read_bytes())==sha, 'pack readback')
            receipt = dict(revision=REV, base=POOL_SHA, index=INDEX_SHA, dense=sha, tensors=changes)
            (folder/'restore.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
            # Session fingerprinting samples the ends of dense.bin only. Bind
            # interior-only changes (e.g. beta/alpha) via its optional manifest.
            identity = dict(swift_restore_v1=sha, experts=EXPERT_SHA)
            (folder/'manifest.json').write_text(json.dumps(identity,sort_keys=True)+'\n')
            (folder/'native_experts.txt').write_bytes(experts)
            print(group, len(changes), sha, flush=True)
        for folder in list(Path(tmp).iterdir()):
            folder.rename(args.model/folder.name)


if __name__ == '__main__':
    main()
