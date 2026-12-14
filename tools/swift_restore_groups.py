"""Restore groups of original Swift tensors in a NEW Q8 trunk using Btrfs.

This produces a diagnostic GGUF, not a release. Rebuild the pack for the exact
output file before using Strata. The two sources must have identical directories.
"""
import argparse
import collections
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

from gguf_reader import GGUFFile

SWIFT = 'fdce12f77b1d8813f0e9200c6f3811f2cf2fb3b46a5fe87164c4b9666aa0dd05'
ORCA = '485935620d2033e84795e1b4f4d504cdfbbbd91cda03fd9af90dffaf390ee3d8'
FICLONE = 0x40049409
FICLONERANGE = 0x4020940D


def groups(split_routed=False):
    g = {'token_embd.weight': 'input', 'blk.1.ple_value.weight': 'input'}
    for i in range(40):
        out = 'attn_output' if i % 4 == 3 else 'ssm_out'
        g[f'blk.{i}.{out}.weight'] = 'mixer'
        g[f'blk.{i}.ffn_down_shexp.weight'] = 'shared'
        g[f'blk.{i}.ffn_down_exps.weight'] = f'routed{i // 10}' if split_routed else 'routed'
    return g


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(f):
    f.seek(0)
    return hashlib.file_digest(f, 'sha256').hexdigest()


def restore(src, dst, start, count):
    """Share the interior; never round a write into a neighboring tensor."""
    end = start + count
    left = min((start + 4095) & ~4095, end)
    right = max(left, end & ~4095)
    for a, b in ((start, left), (right, end)):
        if a != b:
            data = os.pread(src, b - a, a)
            require(len(data) == b-a and os.pwrite(dst, data, a) == b-a, 'short boundary I/O')
    if right > left:
        fcntl.ioctl(dst, FICLONERANGE, struct.pack('=qQQQ', src, left, right-left, left))
    return count - (right - left)


def build(swift, orca, dest, recipes, split_routed=False):
    roles = groups(split_routed)
    names = set(roles.values())
    for recipe in recipes:
        parts = recipe.split('+')
        require(set(parts) < names and len(parts) == len(set(parts)), recipe)
    require(len(set(recipes)) == len(recipes), 'duplicate output')
    with swift.open('rb') as a, orca.open('rb') as b:
        require(digest(a) == SWIFT and digest(b) == ORCA, 'source identity')
        model = GGUFFile(swift)
        size = os.fstat(a.fileno()).st_size
        require(size == os.fstat(b.fileno()).st_size == 37317592032, 'size')
        require(os.pread(a.fileno(), model.data_start, 0) == os.pread(b.fileno(), model.data_start, 0), 'header')
        ts = {t.name: t for t in model.tensors}
        require(len(ts) == len(model.tensors) == 1021 and roles.keys() <= ts.keys(), 'tensor set')
        dest.mkdir(mode=0o700, exist_ok=True)
        for recipe in recipes:
            output = dest / ('restore-' + recipe + '.gguf')
            selected = set(recipe.split('+'))
            copied = 0
            totals = collections.Counter()
            with tempfile.NamedTemporaryFile(dir=dest) as tmp:
                fcntl.ioctl(tmp, FICLONE, b.fileno())
                for name, group in roles.items():
                    if group not in selected:
                        continue
                    t = ts[name]
                    offset = model.data_start + t.offset
                    n = t.expected_bytes()
                    require(t.type_id == 8 and n and offset+n <= size, 'Q8 range')
                    copied += restore(a.fileno(), tmp.fileno(), offset, n)
                    totals[group] += n
                os.fsync(tmp.fileno())
                os.link(tmp.name, output)  # Atomic, no clobber, even on a concurrent publication.
            print(json.dumps(dict(output=output.name, restored=totals, boundary_bytes=copied)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('swift', type=Path)
    p.add_argument('orca', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('--split-routed', action='store_true',
                   help='replace routed with routed0..routed3 (ten consecutive layers per band)')
    p.add_argument('recipes', nargs='+', help='input, mixer, shared, routed, or a + combination')
    build(**vars(p.parse_args()))
