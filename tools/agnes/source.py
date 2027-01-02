"""Read the original, indexed safetensors without importing checkpoint code."""
import collections
import json
import math
import os
from pathlib import Path
import struct
import subprocess

import numpy as np


DRAFT_ID='192efa07c2bf435f97929196131a57e446f7c0c6'
DRAFT_B3={
    'config.json':'df7dcac2943d6808f0813b7dbf380435825547a280a2b63298fd8b7fc45e1229',
    'model.safetensors':'79553dc12a9c9a7ed8bfd4c52fb5ebc893125e3b472217848ec3665c79ff1fac',
}


def verify_draft(root):
    # Donor and Agnes have the same tensor geometry; require the full identity.
    checked={name:b3(root/name) for name in DRAFT_B3}
    if checked!=DRAFT_B3:
        raise ValueError('wrong DFlash2 artifact')
    cfg=json.loads((root/'config.json').read_text())
    dc=cfg['dflash_config']
    if not (cfg['max_position_embeddings']==262144 and cfg['sliding_window']==2048
            and dc['stream_mean']==1 and dc['block_size']==8 and dc['mask_token_id']==248077
            and dc['target_layer_ids']==[5,15,33,43,53]):
        raise ValueError('wrong DFlash2 convention')
    return ''.join(f'{pin}  {name}\n' for name,pin in checked.items())


def b3(path):
    return subprocess.check_output(['b3sum', '--num-threads', '0', '--no-names', '--', path], text=True).strip()


def unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError('duplicate key')
    return result


def header(path):
    with open(path, 'rb') as f:
        os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_RANDOM)
        length, = struct.unpack('<Q', f.read(8))
        if not 0 < length < 100_000_000:
            raise ValueError(f'bad header in {path}')
        tensors = json.loads(f.read(length), object_pairs_hook=unique)
    tensors.pop('__metadata__', None)
    end = 0
    for k, t in sorted(tensors.items(), key=lambda item: item[1]['data_offsets']):
        size = {'BF16': 2, 'I64': 8, 'F32': 4}[t['dtype']] * math.prod(t['shape'])
        if min(t['shape'], default=1) < 1 or t['data_offsets'] != [end, end+size]:
            raise ValueError(f'invalid extent: {k}')
        end += size
        t['start'] = 8+length+t['data_offsets'][0]
        t['size'] = size
        t['path'] = path
    if path.stat().st_size != end+8+length:
        raise ValueError(f'truncated/trailing data: {path}')
    return tensors


def inventory(root):
    idx = json.loads((root / 'model.safetensors.index.json').read_bytes(), object_pairs_hook=unique)
    by_file = collections.defaultdict(set)
    for key, file in idx['weight_map'].items():
        by_file[file].add(key)
    if set(by_file) != {f'model-{i:05d}-of-00139.safetensors' for i in range(1,140)}:
        raise ValueError('unexpected source shards')
    tensors = {}
    for file in sorted(by_file):
        shard = header(root / file)
        if set(shard) != by_file[file]:
            raise ValueError(f'shard does not match index: {file}')
        tensors.update(shard)
    size = sum(t['size'] for t in tensors.values())
    if len(tensors) != 1819 or size != idx['metadata']['total_size'] or size != 396263278712:
        raise ValueError(f'unexpected checkpoint: {len(tensors)} tensors, {size} bytes')
    return tensors


def array(t):
    return np.memmap(t['path'], mode='r', offset=t['start'], shape=tuple(t['shape']),
                     dtype={'BF16':'<u2', 'I64':'<i8', 'F32':'<f4'}[t['dtype']])


def fp32(words):
    x = (words.astype('<u4') << 16).view('<f4')
    if not np.isfinite(x).all():
        raise ValueError('nonfinite BF16')
    return x
