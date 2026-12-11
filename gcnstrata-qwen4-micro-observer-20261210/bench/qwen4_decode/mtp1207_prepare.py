#!/usr/bin/env python3
"""Prepare the pinned Dec-7 Qwen4 MTP component without modifying a target.

Download is bounded to the public GGUF header and blk.40 range. Build is CPU
only and must be serialized outside hardware timing. It first reproduces the
selected old native runtime with the exact donor converter, then converts the
new component with the same tooling and preserves the existing vocabulary.
"""
import argparse
from collections import Counter
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time
import urllib.request

PUBLIC_PIN = '3260a77d6f04ad2a5b227b1915b6a1d148140fad'
DONOR_PIN = '57471502fcea7db6c958c67e86915ee92ab50b7d'
URL = ('https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/' + PUBLIC_PIN +
       '/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf')
HEADER_END = 11006559
FIRST, LAST = 22180463712, 22774349919
TOTAL_BYTES = 23664328800
NATIVE_FILES = ('dense.bin', 'dense.txt', 'experts.bin', 'experts.txt', 'draft_vocab.bin')


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path, start=0, size=None):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        f.seek(start)
        while size is None or size:
            block = f.read(4 << 20 if size is None else min(4 << 20, size))
            if not block:
                need(size in (None, 0), 'Short input while hashing')
                break
            h.update(block)
            if size is not None:
                size -= len(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def download(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    records = []
    for name, first, last in [('header.gguf', 0, HEADER_END), ('mtp.payload', FIRST, LAST)]:
        out, temporary = root / name, root / (name + '.incoming')
        need(not out.exists() and not temporary.exists(), 'Download destination already exists: ' + str(out))
        req = urllib.request.Request(URL, headers={'Range': f'bytes={first}-{last}',
                                     'Accept-Encoding': 'identity', 'User-Agent': 'GCNStrata-MTP1207-component'})
        started, got, h = time.monotonic(), 0, hashlib.sha256()
        try:
            with urllib.request.urlopen(req, timeout=90) as response:
                expected = f'bytes {first}-{last}/{TOTAL_BYTES}'
                need(response.status == 206 and response.headers.get('Content-Range', '').strip() == expected,
                     'Server did not honor the exact pinned bounded range')
                need(response.headers.get('Content-Encoding', 'identity') == 'identity', 'Unexpected content encoding')
                headers = {'status': response.status, 'content_range': response.headers['Content-Range'],
                           'content_length': response.headers.get('Content-Length'), 'etag': response.headers.get('ETag')}
                with temporary.open('xb') as f:
                    while True:
                        block = response.read(min(4 << 20, last - first + 2 - got))
                        if not block:
                            break
                        got += len(block)
                        need(got <= last - first + 1, 'Server sent extra bytes outside the range')
                        h.update(block)
                        f.write(block)
                    f.flush()
                    os.fsync(f.fileno())
            need(got == last - first + 1, 'Incomplete HTTP range')
            temporary.rename(out)
        except BaseException:
            if temporary.exists():
                temporary.unlink()
            raise
        record = dict(headers, file=name, first=first, last=last, bytes=got,
                      sha256=h.hexdigest(), seconds=time.monotonic() - started)
        records.append(record)
        dump(root / 'download.private.json', {'url': URL, 'public_pin': PUBLIC_PIN, 'records': records})
        print(json.dumps(record), flush=True)


def file_id(path):
    return {'bytes': path.stat().st_size, 'sha256': sha(path)}


def build(root, original, baseline, tool_dir):
    sys.path.insert(0, str(root / 'support'))
    from gguf_reader import GGUFFile
    from gguf_writer import GGUFWriter

    need(root != original.parent and root != baseline, 'Runtime preparation must be isolated from selected inputs')
    manifest = json.loads((root / 'download.private.json').read_text())
    need(manifest['public_pin'] == PUBLIC_PIN and manifest['url'] == URL, 'Wrong public checkpoint binding')
    need([(x['file'], x['first'], x['last']) for x in manifest['records']] ==
         [('header.gguf', 0, HEADER_END), ('mtp.payload', FIRST, LAST)], 'Incomplete or unexpected download range set')
    for row in manifest['records']:
        path = root / row['file']
        need(path.stat().st_size == row['bytes'] and sha(path) == row['sha256'], 'Downloaded component changed')
    tool_manifest = json.loads((tool_dir / 'source.private.json').read_text())
    need(tool_manifest['donor_pin'] == DONOR_PIN, 'Wrong converter revision')
    for name, digest in tool_manifest['sha256'].items():
        need(sha(tool_dir / name) == digest, 'Pinned converter helper changed: ' + name)
    sys.path.insert(0, str(tool_dir))
    converter = importlib.import_module('qwen4_mtp_rt')

    old, new = GGUFFile(original), GGUFFile(root / 'header.gguf')
    need(old.data_start == new.data_start == HEADER_END + 1, 'Unexpected source data origin')
    need(new.metadata.get('general.architecture') == old.metadata.get('general.architecture') == 'qwen4exp',
         'Source architecture mismatch')
    geometry_keys = ['block_count', 'nextn_predict_layers', 'embedding_length', 'expert_feed_forward_length',
                     'expert_shared_feed_forward_length', 'expert_count', 'hyper_connection.count',
                     'hyper_connection.low_rank', 'attention.head_count', 'attention.head_count_kv', 'attention.key_length']
    for key in geometry_keys:
        full = 'qwen4exp.' + key
        need(new.metadata.get(full) == old.metadata.get(full), 'Model geometry differs: ' + full)
    token_keys = sorted(k for k in old.metadata if k.startswith('tokenizer.'))
    need(token_keys == sorted(k for k in new.metadata if k.startswith('tokenizer.')), 'Tokenizer metadata inventory differs')
    for key in token_keys:
        need(new.metadata[key] == old.metadata[key], 'Tokenizer row identity differs: ' + key)
    previous = {t.name: t for t in old.tensors if t.name.startswith('blk.40.')}
    updated = sorted((t for t in new.tensors if t.name.startswith('blk.40.')), key=lambda t: t.offset)
    need(len(previous) == len(updated) == 30, 'Expected exactly 30 MTP tensors')
    need(Counter(t.type_name for t in updated) == {'Q5_K': 17, 'F32': 11, 'BF16': 2}, 'MTP row formats changed')
    cursor, tensor_records = FIRST, []
    for t in updated:
        before = previous.get(t.name)
        need(before is not None and (before.shape, before.type_id, before.offset) == (t.shape, t.type_id, t.offset),
             'MTP descriptor changed: ' + t.name)
        size = t.expected_bytes()
        need(size is not None and new.data_start + t.offset == cursor, 'MTP range is not exactly contiguous')
        old_sha = sha(original, cursor, size)
        new_sha = sha(root / 'mtp.payload', cursor - FIRST, size)
        tensor_records.append({'name': t.name, 'shape': t.shape, 'type': t.type_name, 'bytes': size,
                               'original_offset': cursor, 'old_sha256': old_sha, 'new_sha256': new_sha})
        cursor += size
    need(cursor == LAST + 1, 'MTP extent differs from the bounded download')
    need(any(x['old_sha256'] != x['new_sha256'] for x in tensor_records), 'Checkpoint contains no MTP change')
    dump(root / 'tensor-comparison.private.json', {'tensors': tensor_records, 'tokenizer_equal': True,
          'tokenizer_keys': token_keys, 'first': FIRST, 'last': LAST})

    # Prove that the selected runtime actually derives from the inspected old
    # MTP bytes and this exact quantizer/layout before applying the new weights.
    reproduced = root / 'baseline-reproduced'
    need(not reproduced.exists(), 'Old reproduction destination already exists')
    old_info = converter.build_mtp_rt(original, reproduced, experts_fmt='native')
    old_files = {name: file_id(baseline / name) for name in NATIVE_FILES}
    reproduced_files = {name: file_id(reproduced / name) for name in NATIVE_FILES[:4]}
    equal = all(reproduced_files[name] == old_files[name] for name in NATIVE_FILES[:4])
    dump(root / 'baseline-reproduction.private.json', {'info': old_info, 'selected': old_files,
          'reproduced': reproduced_files, 'byte_equal': equal})
    need(equal, 'Pinned converter does not exactly reproduce the selected runtime; investigate before refresh')

    # Compact conversion-only GGUF: the same MTP descriptors and raw bytes,
    # with just the model geometry the converter consumes. This is not a target.
    meta = GGUFWriter()
    meta.add('general.architecture', 'qwen4exp')
    meta.add('general.name', 'Qwen4 MTP1207 component only')
    for key in geometry_keys:
        full = 'qwen4exp.' + key
        if full in new.metadata:
            meta.add(full, new.metadata[full])
    header = bytearray(struct.pack('<IIQQ', 0x46554747, 3, len(updated), len(meta.metadata)))
    for key, (kind, value) in meta.metadata.items():
        header += meta._kv_bytes(key, kind, value)
    for t in updated:
        name = t.name.encode()
        header += struct.pack('<Q', len(name)) + name + struct.pack('<I', len(t.shape))
        header += struct.pack('<' + 'Q' * len(t.shape), *t.shape)
        header += struct.pack('<IQ', t.type_id, new.data_start + t.offset - FIRST)
    header += b'\0' * (-len(header) % 32)
    compact = root / 'mtp1207-conversion-only.gguf'
    with compact.open('xb') as out, (root / 'mtp.payload').open('rb') as inp:
        out.write(header)
        shutil.copyfileobj(inp, out, 4 << 20)
    compact_id = file_id(compact)
    runtime = root / 'runtime-1207-native'
    need(not runtime.exists(), 'New runtime destination already exists')
    new_info = converter.build_mtp_rt(compact, runtime, experts_fmt='native')
    shutil.copyfile(baseline / 'draft_vocab.bin', runtime / 'draft_vocab.bin')
    new_files = {name: file_id(runtime / name) for name in NATIVE_FILES}
    need(all(new_files[name] == old_files[name] for name in ('dense.txt', 'experts.txt', 'draft_vocab.bin')),
         'Runtime descriptor or vocabulary contract changed')
    need(new_files['dense.bin'] != old_files['dense.bin'] and new_files['experts.bin'] != old_files['experts.bin'],
         'New runtime did not load changed dense and expert tensors')
    result = {'status': 'MTP1207_NATIVE_RUNTIME_PREPARED', 'runtime': str(runtime),
              'public_pin': PUBLIC_PIN, 'donor_pin': DONOR_PIN, 'source_url': URL,
              'tensor_count': 30, 'changed_tensors': sum(x['old_sha256'] != x['new_sha256'] for x in tensor_records),
              'old_reproduction_byte_equal': True, 'tokenizer_equal': True,
              'selected_files': old_files, 'new_files': new_files, 'native_info': new_info,
              'compact_component': compact_id, 'gpu_execution': False, 'production_changed': False}
    dump(root / 'runtime-receipt.private.json', result)
    # The hashes, source payload and reproducible tooling retain all evidence.
    compact.unlink()
    for name in NATIVE_FILES[:4]:
        (reproduced / name).unlink()
    reproduced.rmdir()
    print(json.dumps(result, indent=2), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('download', 'build'))
    cli.add_argument('--root', required=True, type=Path)
    cli.add_argument('--old-gguf', type=Path)
    cli.add_argument('--baseline-runtime', type=Path)
    cli.add_argument('--tools', type=Path)
    a = cli.parse_args()
    if a.mode == 'download':
        download(a.root.resolve())
    else:
        need(a.old_gguf and a.baseline_runtime and a.tools, 'Build requires old GGUF, selected runtime and pinned converter')
        build(a.root.resolve(), a.old_gguf.resolve(), a.baseline_runtime.resolve(), a.tools.resolve())


if __name__ == '__main__':
    main()
