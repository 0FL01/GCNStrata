#!/usr/bin/env python3
"""CPU only: python3 tools/dflash2_dymoo_ffn.py /path/to/attn_mix-Q8_0.gguf

Run in an empty output directory. Fetch the pinned public BF16 if absent.
Preserve the Q8 header (including general.file_type); only the tensor directory
and FFN payloads change. Use the single-file native profile, not sibling loading.
"""
import argparse
from dataclasses import replace
import os
from pathlib import Path
import struct
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np

from dflash2_qwen_pack import quantize, sha256, TYPES
from gguf_reader import GGUFFile

STEM = 'Qwen4-35B-A3B-DFlash2-attn_mix-'
BF = Path(STEM + 'BF16.gguf')
OUT = Path(STEM + 'FFNQ4.gguf')
REV = '708b723b9230719d50621876677a5f0c99dd85eb'
URL = f'https://huggingface.co/dymoo/Qwen4-35B-A3B-DFlash2/resolve/{REV}/gguf/{BF}'
BF_SHA = '6c72bd524ebab43719881f074359635ee6430755586d72db1cff8cd26647e7a7'
Q8_SHA = '89282031f49476e02d004559fad160a18e222f79d3306cf66e3f1818ba25ac7e'
FFN = {f'blk.{i}.ffn_{part}.weight': shape for i in range(5) for part, shape in {
    'gate': [2048, 6144], 'up': [2048, 6144], 'down': [6144, 2048],
    'conv_proj': [2048, 512],
}.items()}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def directory(tensors):
    data = bytearray()
    for t in tensors:
        name = t.name.encode()
        data += struct.pack('<Q', len(name)) + name
        data += struct.pack(f'<I{len(t.shape)}QIQ', len(t.shape), *t.shape, t.type_id, t.offset)
    return data


def payload(g, t):
    with g.path.open('rb') as f:
        f.seek(g.data_start + t.offset)
        raw = f.read(t.expected_bytes())
    require(len(raw) == t.expected_bytes(), t.name)
    return raw


def encode(bf, t):
    require(t.type_name == 'BF16' and t.shape == FFN[t.name], t.name)
    words = np.frombuffer(payload(bf, t), '<u2').astype('<u4') << 16
    return quantize(words.view('<f4').reshape(t.shape[::-1]), 'Q4_0')


def build(q8, bf):
    # The BF16 directory order differs from Q8. Never pair by position.
    src = {t.name: t for t in bf.tensors}
    require(len(src) == len(q8.tensors) == 81 and FFN.keys() <= src.keys(), 'inventory')
    tensors = []
    offset = 0
    for t in q8.tensors:
        require(t.shape == src[t.name].shape and offset % q8.alignment == 0, t.name)
        if t.name in FFN:
            require(t.type_name == 'Q8_0', t.name)
            t = replace(t, type_name='Q4_0', type_id=TYPES['Q4_0'])
        tensors.append(replace(t, offset=offset))
        offset += t.expected_bytes()
    with q8.path.open('rb') as f:
        header = f.read(q8.data_start)
    old = directory(q8.tensors)
    require(header.count(old) == 1, 'Q8 tensor directory')
    header = header.replace(old, directory(tensors))
    with NamedTemporaryFile(dir='.') as tmp:
        tmp.write(header)
        for t in q8.tensors:
            tmp.write(encode(bf, src[t.name]) if t.name in FFN else payload(q8, t))
        tmp.flush()
        result = GGUFFile(tmp.name)
        require(result.metadata == q8.metadata and result.tensors == tensors, 'readback')
        require(result.data_start == q8.data_start and tmp.tell() == result.data_start + offset,
                'output extent')
        for t, original in zip(result.tensors, q8.tensors, strict=True):
            expected = encode(bf, src[t.name]) if t.name in FFN else payload(q8, original)
            require(payload(result, t) == expected, t.name)
        print(result.by_type(), '20 BF16→Q4_0; 61 byte-identical to Q8 donor')
        os.link(tmp.name, OUT)  # Atomic, never replace an existing file.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('q8', type=Path)
    args = parser.parse_args()
    require(not OUT.exists(), f'{OUT} already exists')
    require(sha256(args.q8) == Q8_SHA, 'Q8 SHA256')
    if not BF.exists():
        with NamedTemporaryFile(dir='.') as tmp:
            subprocess.run(['curl', '-q', '-fsSL', '--retry', '3', URL], stdout=tmp, check=True)
            require(sha256(tmp.name) == BF_SHA, 'download SHA256')
            os.link(tmp.name, BF)
    require(sha256(BF) == BF_SHA, 'BF16 SHA256')
    q8, bf = GGUFFile(args.q8), GGUFFile(BF)
    for g in (q8, bf):
        for key, value in {'block_size': 16, 'selector_top_k': 32, 'attention.causal': True,
                           'target_layers': [20, 24, 28, 32, 36]}.items():
            require(g.metadata['dflash.' + key] == value, key)
    build(q8, bf)
    print(sha256(OUT), OUT)


if __name__ == '__main__':
    main()
